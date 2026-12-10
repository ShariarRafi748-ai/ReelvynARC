<p align="center">
  <img src="logo.png" alt="Reelvyn ARC Logo" width="140" />
</p>

<h1 align="center">Reelvyn ARC</h1>

<p align="center">
  <strong>Turn any stream or video into viral 9:16 Shorts — 100% locally on Windows, with zero paid APIs.</strong>
</p>

<p align="center">
  <a href="https://github.com/ShariarRafi748-ai/ReelvynARC/releases/latest"><strong>Download for Windows</strong></a> ·
  <a href="https://shariarrafi748-ai.github.io/ReelvynARC/"><strong>Project Website</strong></a> ·
  <a href="#screenshots"><strong>Screenshots</strong></a> ·
  <a href="#known-limitations"><strong>Known Limitations</strong></a>
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="Reelvyn ARC Demo Workflow" width="860" />
</p>

---

## Screenshots

| Studio — Paste URL & AI Prompt | Ranked Moments & 9:16 PIP Preview |
| :---: | :---: |
| ![Reelvyn ARC Studio](docs/assets/screenshot-studio.png) | ![Reelvyn ARC Ranked Moments](docs/assets/screenshot-moments.png) |

<p align="center">
  <img src="docs/assets/screenshot-processing.png" alt="Reelvyn ARC Chat-First Processing Stages" width="760" />
  <br />
  <em>Chat-first processing stages — samples live chat first and transcribes only 90-second peak slices.</em>
</p>

---

## Features

- **Chat-First Peak Detection** — Analyzes YouTube Live Chat Replay and top comment timestamps before touching video or audio, transcribing only 90-second slices around real peaks (never downloads the full source video).
- **Meme / Funny Preset** — Prioritizes genuine viewer laughter (`KEKW`, `LMAO`, `OMEGALUL`, `💀`, `😂`), streamer laughter, and silence-to-burst comedic timing while filtering out bots, spammers, start-of-stream hellos, polls, raids, and sub/donation floods.
- **Local Humor Judge** — Runs `Qwen2.5-1.5B-Instruct` (CPU INT4 via `llama-server`) locally on the top candidates to verify setup → punchline → reaction and generate a one-line **"Why this clip"** explanation, with offline `MiniLM-L6-v2` fallback.
- **Long-Stream Two-Pass Sampling** — Handles 5–10+ hour VODs via InnerTube `playerOffsetMs` sampling (Pass 1 scans 60s windows across the stream; Pass 2 zooms into hot laughter regions) without downloading the entire chat log.
- **Multi-Facecam Detection** — Local YuNet face detection frames single or multi-cam split-screen layouts (facecam top, gameplay bottom) cleanly.
- **9:16 Shorts Export with Karaoke Captions** — Renders crisp `1080×1920` vertical MP4 Shorts with animated word-highlighted captions, `.srt` subtitles, and Intel QuickSync (`h264_qsv`) hardware acceleration (with CPU fallback).
- **Free Google Drive Upload** — Export directly to a local Google Drive sync folder or via optional OAuth upload, with zero subscription fees.
- **Fully Local & No Paid API Required** — Runs offline on everyday Windows laptops (Intel i5, 8 GB RAM, integrated graphics). Optional Gemini API mode is available if you choose to add your own key, never required.

---

## Install (Windows)

Download the latest release from the [GitHub Releases page](https://github.com/ShariarRafi748-ai/ReelvynARC/releases/latest):

- **Installer (`ReelvynARC-Setup-*-win64.exe`)** — Recommended. Adds Start Menu & Desktop shortcuts and a clean uninstaller.
- **Portable (`ReelvynARC-*-Portable-win64.zip`)** — Extract anywhere and run `ReelvynARC.exe`. All data stays inside the folder.

No Python, FFmpeg, or Git setup is needed for the release builds.

---

## Build from Source

Requires **Python 3.11** (64-bit) and **FFmpeg** on `PATH`.

```bat
git clone https://github.com/ShariarRafi748-ai/ReelvynARC.git
cd ReelvynARC
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
run.bat
```

To package the standalone Windows installer (`.exe`) and portable archive (`.zip`):

```powershell
powershell -ExecutionPolicy Bypass -File build\build_desktop.ps1
```

See [BUILD_DESKTOP.md](BUILD_DESKTOP.md) and [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md) for full details.

---

## Known Limitations

- **6+ hour streams can take ~10–15 minutes for 3 clips** (remote audio slice fetching + local CPU Whisper transcription are the main bottleneck).
- **Humor detection is automatic and imperfect** — always review the **"Why this clip"** line and Virality Score in the Moments tab before exporting.
- **Chat-first works only when the stream has Live Chat Replay**; for videos without chat replay, a lighter audio/comment fallback is used.
- **First run downloads the local humor model (~1 GB)** once into your local `models/` folder so subsequent runs work offline.

---

## FAQ: Windows SmartScreen & Antivirus

- **Windows SmartScreen ("Windows protected your PC" / "Unknown publisher"):** Reelvyn ARC is a free, open-source app and is not signed with a paid code-signing certificate. Click **More info → Run anyway** to install, and verify the file checksum against `SHA256SUMS.txt` on the Releases page.
- **Antivirus false positives:** Some antivirus engines occasionally flag unsigned PyInstaller executables. You can verify the `SHA256` hash against the release checksums or inspect and build the entire app from source above.

---

## License

MIT — see [LICENSE](LICENSE).
