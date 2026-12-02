# AI Music Player

Dark-mode desktop music player (CustomTkinter) with a Gemini-powered chat assistant that can play music on request and answer music questions. The assistant refuses everything that isn't about music.

## Features
- Search and stream audio from YouTube (`yt-dlp` + VLC) or open local files (mp3, flac, wav, ogg, m4a, opus, aac)
- Play/pause, next/previous, seek bar, volume, clickable queue
- Chat commands: "Увімкни Psychonaut 4", "Play some post-punk", "постав на паузу", "гучність 30"
- Music Q&A: artists, albums, genres, meaning of songs (no full lyrics reproduced)
- Off-topic requests get: *"Вибач, я музичний асистент і можу допомогти лише з музикою, пошуком треків або розбором сенсу пісень."*

## Project layout
| File | Role |
|---|---|
| `main.py` | Entry point, wiring |
| `player.py` | yt-dlp search/stream resolution, VLC playback, queue |
| `ai_assistant.py` | Gemini chat, tool calling, system prompt + topic classifier |
| `ui.py` | CustomTkinter GUI (player left, chat right) |

## Setup

1. **Python 3.10+** (on Linux also: `sudo apt install python3-tk`).
2. **Install VLC** (python-vlc only controls it; bitness must match your Python, usually 64-bit):
   - Windows: https://www.videolan.org/vlc/
   - macOS: `brew install --cask vlc`
   - Linux: `sudo apt install vlc`
3. **FFmpeg is not required**: VLC decodes the streams directly.
4. Install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
5. Configure the API key:
   ```bash
   cp .env.example .env             # Windows: copy .env.example .env
   ```
   Put your key from https://aistudio.google.com/apikey into `GEMINI_API_KEY`.
6. Run:
   ```bash
   python main.py
   ```

Without an API key the player still works; only the chat is disabled.

## How the guardrails work
1. Every message first goes through a small classifier call (`GUARD_CLASSIFIER=true`). Off-topic messages get the fixed Ukrainian refusal and never enter the main chat history.
2. The main model also has a strict system prompt (scope, refusal sentence, anti-jailbreak rules).

## Troubleshooting
- **YouTube search/playback errors:** YouTube changes often. Run `pip install -U yt-dlp`. Recent yt-dlp versions may also need an external JavaScript runtime (e.g. Deno) for some videos, so check the yt-dlp wiki if updating doesn't help.
- **`Failed to find libvlc`:** VLC isn't installed or its bitness doesn't match Python.
- **Gemini 429 / quota errors:** the free tier is rate-limited; wait a moment, or set `GUARD_CLASSIFIER=false` to halve the number of calls per message.
- Stream URLs expire after a few hours; the player re-resolves them automatically.

## Notes
- Only use this for content you have the right to listen to; respect YouTube's Terms of Service in your jurisdiction.
