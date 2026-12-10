# -*- mode: python ; coding: utf-8 -*-
import os
from PyInstaller.utils.hooks import collect_all

SPEC_DIR = SPECPATH
ROOT = os.path.dirname(SPEC_DIR)

datas = [
    (os.path.join(ROOT, "logo.png"), "."),
    (os.path.join(ROOT, "assets", "app_icon.png"), "assets"),
    (os.path.join(ROOT, "assets", "startup_splash.html"), "assets"),
    (os.path.join(SPEC_DIR, "reelvyn.ico"), "."),
]
for seed_sub in ("yunet", "minilm"):
    seed_dir = os.path.join(ROOT, "models", seed_sub)
    if os.path.isdir(seed_dir):
        datas.append((seed_dir, os.path.join("models_seed", seed_sub)))

whisper_snaps = os.path.join(ROOT, "models", "models--Systran--faster-whisper-tiny.en", "snapshots")
if os.path.isdir(whisper_snaps):
    for rev in sorted(os.listdir(whisper_snaps)):
        snap_dir = os.path.join(whisper_snaps, rev)
        if os.path.isfile(os.path.join(snap_dir, "model.bin")):
            for fname in os.listdir(snap_dir):
                fpath = os.path.join(snap_dir, fname)
                if os.path.isfile(fpath):
                    datas.append((os.path.realpath(fpath), os.path.join("models_seed", "whisper-tiny.en")))
            break

binaries = []
hiddenimports = [
    "arc_engine",
    "chat_peak_engine",
    "config_store",
    "gdrive_client",
    "gemini_client",
    "local_humor_judge",
    "reelvyn_arc",
    "updater",
    "clr",
    "pythonnet",
]

for pkg in (
    "webview",
    "pythonnet",
    "clr_loader",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "av",
    "yt_dlp",
    "truststore",
    "cv2",
    "numpy",
    "psutil",
    "flask",
    "werkzeug",
    "jinja2",
):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

a = Analysis(
    [os.path.join(ROOT, "desktop_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "pandas",
        "PySide6",
        "PyQt5",
        "PyQt6",
        "torch",
        "torchaudio",
        "torchvision",
        "pytest",
        "IPython",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ReelvynARC",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(SPEC_DIR, "reelvyn.ico"),
    version=os.path.join(SPEC_DIR, "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ReelvynARC",
)
