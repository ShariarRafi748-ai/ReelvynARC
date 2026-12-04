# Reelvyn ARC v1.0.0 — System Requirements & End-User Distribution

Reelvyn ARC is distributed as a self-contained 64-bit Windows installer (`ReelvynARC-Setup-1.0.0-win64.exe`) and Portable archive (`ReelvynARC-1.0.0-Portable-win64.zip`). End users do **not** need Python, FFmpeg, Git, or a development environment.

## Minimum System Requirements

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Windows 10 (64-bit, Version 1903+) or Windows 11 (64-bit) | Windows 11 (64-bit) |
| **Processor (CPU)** | Dual-core 64-bit x86_64 processor (AVX2 capable) | Intel Core i5 (10th Gen+) or AMD Ryzen 5+ |
| **Memory (RAM)** | 8 GB RAM | 16 GB RAM |
| **Graphics (GPU)** | Integrated GPU with Display Driver (CPU `libx264` fallback works on any x64 CPU) | Intel UHD / Iris Xe Graphics (QuickSync `h264_qsv` hardware acceleration) |
| **Storage Space** | ~800 MB free for app installation + ~2 GB working space for clips/cache | 5+ GB SSD free space |
| **Display** | 1280 × 720 (minimum window size 1024 × 680) | 1920 × 1080 or higher |
| **Internet Access** | Not required for local files or Local AI (`tiny.en` + `MiniLM` + `YuNet` bundled) | Broadband connection for processing YouTube/Twitch URLs or optional Gemini API mode |

## Bundled Components (Included Automatically)
No manual Python or FFmpeg setup is needed on target PCs:
- **Embedded Python 3.11 Runtime & AI Stack** (`faster-whisper`, `ctranslate2`, `onnxruntime`, `opencv-python`, `numpy`, `yt-dlp`, `flask`, `pywebview`)
- **Bundled FFmpeg & FFprobe** (`bin\ffmpeg.exe`, `bin\ffprobe.exe` with `h264_qsv` and `libx264` support)
- **Bundled Visual C++ Runtime DLLs & Official Prerequisites** (`vc_redist.x64.exe` and `MicrosoftEdgeWebview2Setup.exe` checked/installed cleanly during setup on Windows 10/11)
- **Pre-Seeded Offline AI Models** (`whisper-tiny.en`, `all-MiniLM-L6-v2`, `face_detection_yunet_2023mar.onnx`)
- **Optional Download:** If the user selects `base` / `base.en` Whisper models in UI settings, the app downloads that model once on demand into `%LOCALAPPDATA%\ReelvynARC\models` (portable: `.\data\models`).

## Storage Paths on Target Windows PCs
- **Installed Mode (`ReelvynARC-Setup-1.0.0-win64.exe`):**
  - App Binary: `%LOCALAPPDATA%\Programs\Reelvyn ARC` (per-user) or `C:\Program Files\Reelvyn ARC` (admin install)
  - Settings, Encrypted Key Vault, Logs & Cache: `%LOCALAPPDATA%\ReelvynARC\`
  - Exported Shorts (`.mp4`, `.srt`): `%USERPROFILE%\Videos\Reelvyn ARC\` (preserved across uninstall)
- **Portable Mode (`ReelvynARC-1.0.0-Portable-win64.zip`):**
  - All data and exports stay self-contained inside the extracted folder (`.\data\` and `.\outputs\`) whenever `portable.flag` is present beside `ReelvynARC.exe`.
