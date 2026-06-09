#!/usr/bin/env python
"""Speech-to-Text Live — 系统音频实时转文字 + AI 翻译

Real-time system audio transcription with AI translation (en/vi → zh).
Powered by faster-whisper + DeepSeek.
"""
import sys, threading, queue, time, wave, tempfile, os, logging, json
import numpy as np
import soundcard as sc
import tkinter as tk
from tkinter import ttk, scrolledtext
from urllib.request import Request, urlopen
from urllib.error import URLError

SAMPLE_RATE = 16000
CHUNK_SECONDS = 5
MODEL_SIZE = "small"
LANGUAGE = "zh"
TRANSLATE_TARGETS = ["en", "vi"]
TRANSLATE_TO = "zh-CN"  # simplified Chinese

logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")


def _load_deepseek_config():
    """Load DeepSeek credentials from Hermes .env"""
    env_paths = [
        os.path.expandvars(r"%HERMES_HOME%\.env"),
        os.path.expandvars(r"%USERPROFILE%\.hermes\.env"),
        r"D:\hermes\.env",
    ]
    for p in env_paths:
        try:
            api_key = None
            base_url = None
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("DEEPSEEK_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    elif line.startswith("DEEPSEEK_BASE_URL="):
                        base_url = line.split("=", 1)[1].strip().strip('"').strip("'")
                if api_key:
                    return api_key, base_url or "https://api.deepseek.com"
        except:
            continue
    return None, None

DEEPSEEK_KEY, DEEPSEEK_URL = _load_deepseek_config()

# language name mapping
LANG_NAMES = {"en": "English", "vi": "Vietnamese"}

# OpenCC converter (lazy init)
_cc = None

def _to_simplified(text):
    """Convert any traditional Chinese chars to simplified"""
    global _cc
    if _cc is None:
        try:
            from opencc import OpenCC
            _cc = OpenCC('t2s')
        except ImportError:
            _cc = False
    if _cc:
        return _cc.convert(text)
    return text

def translate_to_chinese(text, source_lang):
    """Use DeepSeek for high-quality translation to Chinese"""
    if not DEEPSEEK_KEY:
        # fallback to Google Translate
        try:
            from deep_translator import GoogleTranslator
            result = GoogleTranslator(source=source_lang, target=TRANSLATE_TO).translate(text)
            try:
                from opencc import OpenCC
                result = OpenCC('t2s').convert(result)
            except ImportError:
                pass
            return result
        except:
            return f"[{source_lang}] {text}"

    try:
        src_name = LANG_NAMES.get(source_lang, source_lang)
        prompt = (
            f"Translate this {src_name} sentence to natural, colloquial Simplified Chinese. "
            f"Keep it concise and natural as spoken language. Only return the translation.\n\n{text}"
        )
        data = json.dumps({
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "You are a translator for live speech transcription. Translate to natural, colloquial Simplified Chinese. Be concise - spoken language style. Only output the translation, no explanations."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 512
        }).encode("utf-8")

        req = Request(
            f"{DEEPSEEK_URL}/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {DEEPSEEK_KEY}"
            }
        )
        with urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            translated = result["choices"][0]["message"]["content"].strip()

        # safety: traditional to simplified
        try:
            from opencc import OpenCC
            translated = OpenCC('t2s').convert(translated)
        except ImportError:
            pass
        return translated

    except Exception as e:
        logging.warning(f"DeepSeek translate error: {e}")
        return f"[{source_lang}] {text}"


class Transcriber:
    def __init__(self):
        self.audio_queue = queue.Queue()
        self.text_queue = queue.Queue()
        self.running = False
        self.model = None
        self.status_callback = None
        self.start_time = 0

    def load_model(self):
        self.status_callback("Loading model...")
        from faster_whisper import WhisperModel
        self.model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
        self.status_callback("Model ready")

    def get_loopback_mic(self):
        mics = sc.all_microphones(include_loopback=True)
        for m in mics:
            if m.isloopback:
                return m
        return sc.default_microphone()

    def audio_callback(self):
        mic = self.get_loopback_mic()
        self.status_callback(f"Mic: {mic.name}")
        with mic.recorder(samplerate=SAMPLE_RATE) as rec:
            while self.running:
                data = rec.record(numframes=SAMPLE_RATE * CHUNK_SECONDS)
                mono = data.mean(axis=1) if data.ndim > 1 else data
                self.audio_queue.put(mono.astype(np.float32))

    def transcribe_worker(self):
        # accumulate foreign text for batch translation
        buf_text = []
        buf_lang = None
        buf_ts = ""
        last_translate_time = time.time()
        
        while self.running or not self.audio_queue.empty():
            try:
                chunk = self.audio_queue.get(timeout=1)
            except queue.Empty:
                # idle: flush buffer if anything accumulated for >3s
                if buf_text and time.time() - last_translate_time > 3:
                    self._flush_translate_buf(buf_text, buf_lang, buf_ts)
                    buf_text = []
                    buf_lang = None
                continue
            chunk = chunk / max(np.abs(chunk).max(), 1e-10)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            with wave.open(tmp.name, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes((chunk * 32767).astype(np.int16).tobytes())
            try:
                segments, info = self.model.transcribe(
                    tmp.name, language=LANGUAGE or None, beam_size=5)
                text = " ".join(s.text.strip() for s in segments if s.text.strip())
                if text:
                    elapsed = int(time.time() - self.start_time)
                    mm = elapsed // 60
                    ss = elapsed % 60
                    ts = f"[{mm:02d}:{ss:02d}]"
                    detected_lang = info.language
                    
                    if detected_lang in TRANSLATE_TARGETS:
                        # accumulate for batch translation
                        if buf_lang == detected_lang:
                            buf_text.append(text)
                            last_translate_time = time.time()
                        else:
                            # language switched - flush old buffer
                            if buf_text:
                                self._flush_translate_buf(buf_text, buf_lang, buf_ts)
                            buf_text = [text]
                            buf_lang = detected_lang
                            buf_ts = ts
                            last_translate_time = time.time()
                        
                        # flush if we have enough content or sentence-ending punctuation
                        combined = " ".join(buf_text)
                        if len(buf_text) >= 3 or any(combined.rstrip().endswith(p) for p in '.!?…。！？'):
                            self._flush_translate_buf(buf_text, buf_lang, buf_ts)
                            buf_text = []
                            buf_lang = None
                    else:
                        # Chinese or other - output directly
                        text = _to_simplified(text)
                        self.text_queue.put(f"{ts} {text}")
            except Exception as e:
                logging.warning(f"transcribe error: {e}")
            finally:
                try:
                    os.unlink(tmp.name)
                except:
                    pass
    
    def _flush_translate_buf(self, texts, lang, ts):
        """Batch translate accumulated text"""
        combined = " ".join(texts)
        if combined.strip():
            translated = translate_to_chinese(combined, lang)
            translated = _to_simplified(translated)
            self.text_queue.put(f"{ts} [{lang}->zh] {translated}")

    def start(self, status_cb):
        self.status_callback = status_cb
        self.running = True
        self.start_time = time.time()
        self.load_model()
        threading.Thread(target=self.audio_callback, daemon=True).start()
        threading.Thread(target=self.transcribe_worker, daemon=True).start()

    def stop(self):
        self.running = False


def main():
    root = tk.Tk()
    root.title("Speech to Text")
    root.geometry("900x600")
    root.minsize(600, 400)
    root.configure(bg="#1a1a2e")

    transcriber = Transcriber()
    running = [False]  # mutable container for closure

    # --- status bar at top ---
    status_var = tk.StringVar(value="Ready - click Start")
    status_bar = tk.Label(
        root, textvariable=status_var, bg="#16213e", fg="#e94560",
        font=("Arial", 12, "bold"), anchor="w", padx=12, pady=6)
    status_bar.pack(fill=tk.X)

    def set_status(msg):
        root.after(0, lambda m=msg: status_var.set(m))

    # --- text area ---
    text_area = scrolledtext.ScrolledText(
        root, bg="#0f3460", fg="#e0e0e0", insertbackground="white",
        font=("Arial", 11), wrap=tk.WORD)
    text_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 10))

    # --- control panel at bottom ---
    control_frame = tk.Frame(root, bg="#1a1a2e")
    control_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

    def toggle():
        if not running[0]:
            running[0] = True
            btn.config(text="STOP", bg="#0f3460")
            set_status("Loading model...")
            threading.Thread(target=_run, daemon=True).start()
        else:
            running[0] = False
            transcriber.stop()
            btn.config(text="START", bg="#27ae60")
            set_status("Stopped")

    btn = tk.Button(
        control_frame, text="START", command=toggle,
        bg="#27ae60", fg="white",
        font=("Arial", 14, "bold"),
        relief=tk.RAISED, bd=3,
        padx=40, pady=10, cursor="hand2")
    btn.pack(side=tk.LEFT, padx=(0, 20))

    # label for shortcuts
    tk.Label(
        control_frame,
        text="Hotkeys: Ctrl+S=Start/Stop  |  Clear=Ctrl+L",
        bg="#1a1a2e", fg="#666666",
        font=("Arial", 9)).pack(side=tk.LEFT, padx=10)

    def _run():
        transcriber.start(set_status)
        set_status("[Listening...]")
        poll()

    def poll():
        if running[0]:
            while not transcriber.text_queue.empty():
                text_area.insert(tk.END, transcriber.text_queue.get() + "\n")
                text_area.see(tk.END)
            root.after(300, poll)

    # keyboard shortcuts
    def kb_toggle(event=None):
        toggle()

    def kb_clear(event=None):
        text_area.delete("1.0", tk.END)

    root.bind("<Control-s>", kb_toggle)
    root.bind("<Control-l>", kb_clear)

    def on_close():
        transcriber.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
