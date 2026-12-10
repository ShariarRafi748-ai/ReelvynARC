# Contributing to Reelvyn ARC

Thank you for your interest in contributing to Reelvyn ARC!

## Project Principles
- **Local-first & free:** Everything must work offline/locally on everyday Windows hardware (e.g. Intel i5, 8 GB RAM, integrated graphics) with no paid APIs.
- **Partial downloads only:** Never download full source videos or full long-stream chat logs when peak-only sampling works.
- **No secrets or large binaries in Git:** Never commit `models/`, `release/`, `config/`, `settings.json`, `gdrive_secret.bin`, `.env*`, or personal paths.

## Development Setup
```bat
git clone https://github.com/ShariarRafi748-ai/ReelvynARC.git
cd ReelvynARC
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
run.bat
```

## Running Tests
```bat
.venv\Scripts\python -m py_compile arc_engine.py chat_peak_engine.py config_store.py desktop_app.py gdrive_client.py gemini_client.py local_humor_judge.py reelvyn_arc.py updater.py
.venv\Scripts\python tests\test_chat_first.py
.venv\Scripts\python tests\test_meme_humor.py
.venv\Scripts\python tests\test_long_stream_and_fixes.py
```

## Pull Requests
1. Fork the repo and create a feature branch from `main`.
2. Keep commits focused and run all tests above before opening a PR.
3. Fill out the pull request template clearly.
