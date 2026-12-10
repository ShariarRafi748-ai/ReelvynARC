# Changelog

All notable changes to Reelvyn ARC are documented in this file.

## [v1.1.0] - 2026-12-10

### Added
- **Chat-First Peak-Only Pipeline:** Scans YouTube Live Chat Replay and liked comment timestamps first, then transcribes only 90-second audio slices around top peaks (never downloads or transcribes the full source video).
- **Two-Pass Long-Stream Chat Sampling:** Samples 5–10+ hour streams using InnerTube `playerOffsetMs` (60s windows across the stream → 7-min zoomed windows on hot laughter regions) without downloading full chat logs.
- **Meme / Funny Detection & Local Humor Judge:** Prioritizes genuine viewer laughter (`KEKW`, `LMAO`, `OMEGALUL`, `💀`, `😂`), streamer audio laughter & silence-to-burst timing, and local CPU judging via `Qwen2.5-1.5B-Instruct` (`llama-server`, downloaded once on first run) with offline `MiniLM-L6-v2` fallback.
- **No-Auto-Export Gate for Low-Score Clips:** Clips scoring below `6/10` are not auto-exported by default; shows the best 3 candidates with "Why this clip" reasons for optional manual rendering, plus an `"Include low-score clips"` toggle and optional `"Analyse from / to"` time range in Settings.
- **ClipAnything Prompt Box & Presets:** Natural-language prompt re-ranking (`funny meme moment` default) plus `Meme / Funny`, `Highlights`, and `Clutch / Wins` presets.
- **Whisper Music/Hallucination Guards:** Early vocal-band speech gate plus stricter VAD, `no_speech_prob`, `compression_ratio`, and repetition filtering.
- **In-App GitHub Releases Auto-Updater:** Checks `releases/latest` and supports silent in-place updates on Windows.
- **GitHub Pages Site & Demo Assets:** Responsive dark-themed website in `/docs` with demo video/GIF and screenshots.

### Fixed
- Eliminated cancel UI/state flicker by freezing post-cancel progress updates and cancelling background chat prefetch cleanly.
- Fixed Windows console UTF-8/emoji encoding errors on stream titles containing emojis or non-ASCII text.
- Fixed transparent PNG watermark haloing and improved desktop window sizing/hardening.

## [v1.0.0] - 2026-12-04
- Initial standalone Windows desktop release (Installer `.exe` + Portable `.zip`) with local Whisper, MiniLM, YuNet facecam framing, 9:16 Shorts rendering, and free Google Drive export.
