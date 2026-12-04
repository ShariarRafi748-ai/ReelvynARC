# Reelvyn ARC v1.0.0 — Windows Desktop Build Instructions

## Architecture
Reelvyn ARC runs its existing local Flask backend, multimodal AI pipeline, and FFmpeg QuickSync renderer inside a native Windows 10/11 **PyWebView (Edge WebView2)** window (`desktop_app.py`), packaged via **PyInstaller (`--onedir`)** and **Inno Setup 6**.

- **Entrypoint:** `desktop_app.py` (embeds `reelvyn_arc.py` on an ephemeral `127.0.0.1` port, displays a Graphite Black splash screen while FFmpeg/QuickSync self-tests run, enforces single-instance mutex, and kills child processes + cleans scratch on window close).
- **Subprocess yt-dlp dispatch:** Frozen builds execute `ReelvynARC.exe --run-ytdlp ...` without spawning duplicate GUI windows.
- **Bundled FFmpeg/FFprobe & Prerequisites:** Packaged in `<app>\bin\ffmpeg.exe` and `<app>\bin\ffprobe.exe` and prepended to `PATH`. The installer also bundles Microsoft's official `vc_redist.x64.exe` and `MicrosoftEdgeWebview2Setup.exe` and runs them automatically when needed on clean Windows 10/11 machines.
- **Bundled Offline Seed Models:** `yunet`, `minilm`, and `whisper-tiny.en` are bundled and seeded on first launch so Local AI works 100% offline.
- **System Requirements:** See [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md).
- **Data Locations:**
  - **Installed Mode:** Settings/cache/models/logs in `%LOCALAPPDATA%\ReelvynARC`, exported MP4/SRT files in `%USERPROFILE%\Videos\Reelvyn ARC`.
  - **Portable Mode:** Enabled when `portable.flag` sits beside `ReelvynARC.exe` — stores everything locally in `.\data\` and `.\outputs\`.
  - **Source/Dev Mode (`run.bat`):** Preserves `D:\ReelvynARC\` layout unchanged.

## Dependencies
1. Python 3.11 (`.venv` at `D:\ReelvynARC\.venv`)
2. Python packages from `requirements.txt` (`flask`, `numpy`, `opencv-python`, `yt-dlp`, `psutil`, `faster-whisper`, `pywebview`, `pillow`, `pyinstaller`)
3. FFmpeg + FFprobe (with `h264_qsv` QuickSync support)
4. Microsoft Edge WebView2 Runtime (built into Windows 11)
5. Inno Setup 6 (`JRSoftware.InnoSetup`)

## Build Commands
Run from `D:\ReelvynARC`:
```powershell
powershell -ExecutionPolicy Bypass -File D:\ReelvynARC\build\build_desktop.ps1
```

Generated artifacts in `D:\ReelvynARC\release\`:
- `ReelvynARC-Setup-1.0.0-win64.exe` — Windows x64 installer (per-user or admin, Start Menu + Desktop shortcut, clean uninstaller)
- `ReelvynARC-1.0.0-Portable-win64.zip` — Self-contained portable build (`portable.flag` enabled)
