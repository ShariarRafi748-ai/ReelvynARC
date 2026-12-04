# Reelvyn ARC

**Reelvyn ARC** is a free AI video clipping and YouTube Shorts generator for Windows. Paste a YouTube link or drop in a local video, and it finds the best moments, cuts them into vertical 9:16 Shorts, and adds captions — with local AI that works offline.

🌐 Website: https://reelvynarc.tech

## Download

Get the latest release from the [Releases page](https://github.com/ShariarRafi748-ai/ReelvynARC/releases) or from [reelvynarc.tech](https://reelvynarc.tech):

- **Installer** — `ReelvynARC-Setup-1.0.0-win64.exe` (recommended): installs with Start Menu and Desktop shortcuts and a clean uninstaller.
- **Portable** — `ReelvynARC-1.0.0-Portable-win64.zip`: extract anywhere and run `ReelvynARC.exe`. All data stays inside the folder.

No Python, FFmpeg, or Git needed — everything is bundled.

## Features

- **AI peak detection** — finds the moments worth clipping (reactions, laughter, big plays) from chat activity, audio, and video.
- **YouTube Shorts in 9:16** — vertical clips with animated captions, ready to upload.
- **Local AI, works offline** — Whisper transcription, MiniLM, and YuNet face detection run on your PC. No account or API key required.
- **Optional Gemini mode** — plug in a Gemini API key for cloud AI if you want it.
- **YouTube links and local files** — clip from a stream/VOD URL or a video already on your PC.
- **Fast rendering** — FFmpeg with Intel QuickSync hardware acceleration (CPU fallback included).
- **Captions included** — exports `.srt` subtitles alongside every clip.

## System Requirements

- Windows 10 (64-bit, version 1903+) or Windows 11 (64-bit)
- 8 GB RAM (16 GB recommended)
- ~800 MB free for the app, ~2 GB working space
- Internet only needed for YouTube URLs or the optional Gemini mode; local files and Local AI work fully offline

Full details: [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md)

## Running from Source (developers)

```bat
run.bat
```

Requires Python 3.11 and the packages in `requirements.txt`. See [BUILD_DESKTOP.md](BUILD_DESKTOP.md) for the full Windows build instructions (PyInstaller + Inno Setup).

## Building the Desktop App

```powershell
powershell -ExecutionPolicy Bypass -File build\build_desktop.ps1
```

Artifacts land in `release/` — the installer `.exe` and the portable `.zip`.

## License

MIT — see [LICENSE](LICENSE).
