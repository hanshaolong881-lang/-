# Speech-to-Text Live

Real-time system audio transcription with automatic translation to Chinese.

**Speak English or Vietnamese → See Chinese in real-time**

## Features

- 🎧 Captures system audio (loopback) — transcribe any audio playing on your PC
- 🌍 Auto-detects language (English, Vietnamese, Chinese...)
- 🔄 Auto-translates English/Vietnamese to Simplified Chinese via DeepSeek AI
- 📝 Real-time display with per-minute timestamps
- ⌨️ Keyboard shortcuts: `Ctrl+S` start/stop, `Ctrl+L` clear
- 🧠 Smart batch translation — waits for complete sentences before translating
- 🖥️ Dark-themed GUI, clean and simple

## Requirements

- Python 3.10+
- Windows (uses WASAPI loopback for system audio capture)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set DeepSeek API key (or skip for Google Translate fallback)
set DEEPSEEK_API_KEY=sk-xxx

# 3. Run
python main.py
```

Click **START** and play any English or Vietnamese audio — it will transcribe and translate in real-time.

## How It Works

```
System Audio → [Whisper STT] → Text
                                   ↓
                            Language Detection
                                   ↓
                    ┌──────────────┴──────────────┐
                    ↓                              ↓
            English/Vietnamese                 Chinese/Other
                    ↓                              ↓
          [DeepSeek Translate]              [Display directly]
                    ↓
            [Display Chinese]
```

- **Whisper** (`faster-whisper`, small model) for speech recognition
- **DeepSeek API** for translation (falls back to Google Translate)
- **OpenCC** for traditional→simplified Chinese conversion
- **soundcard** for system audio loopback capture

## Configuration

Edit the constants at the top of `main.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `MODEL_SIZE` | `"small"` | Whisper model: tiny/base/small/medium/large |
| `LANGUAGE` | `"zh"` | Default transcription language, `""` = auto |
| `TRANSLATE_TARGETS` | `["en", "vi"]` | Languages to auto-translate |
| `CHUNK_SECONDS` | `5` | Audio chunk duration |

## License

MIT

## Author

Created by 通杀牌 with Hermes Agent
