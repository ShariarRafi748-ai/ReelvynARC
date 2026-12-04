"""Reelvyn ARC - Local, Context-Aware AI Highlight Studio & 5-Hour Batch Shorts Generator.
Optimized for Intel Core i5-10210U (8 GB RAM, Integrated Intel UHD QuickSync + CPU, zero paid APIs).
Never downloads a full YouTube video; all project data stays strictly on D:\\ReelvynARC.
"""
import argparse
import atexit
import concurrent.futures
import copy
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import wave
import webbrowser
import zipfile
from urllib.parse import quote, urlparse

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

try:
    import psutil
except Exception:
    psutil = None

from arc_engine import (
    BATCH_ACTIVATION_SEC,
    BATCH_OVERLAP_SEC,
    BATCH_SEC,
    CHUNK_SEC,
    AcousticAccumulator,
    BatchSessionStore,
    analyze_clip_facecam_bounds,
    blend_gemini_scores,
    canonical_source_id,
    compute_batches,
    detect_facecam_yunet,
    detect_facecams_yunet,
    discover_and_rank_candidates,
    extract_youtube_video_id,
    fmt_hms,
    sample_segment_frames,
    score_visual_frames,
    write_rich_ass,
)
from chat_peak_engine import analyze_chat_peaks, fetch_live_chat_replay
from config_store import ConfigStore, DEFAULT_SETTINGS
from gdrive_client import (
    CancelledUpload,
    GDriveError,
    detect_local_gdrive_dirs,
    ensure_drive_folder,
    ensure_valid_token,
    extract_folder_id,
    parse_client_json,
    run_oauth_loopback,
    upload_file_resumable,
    upload_file_to_sync_folder,
)
from gemini_client import GeminiError, analyze_candidates_gemini, list_compatible_models, test_connection

APP = "Reelvyn ARC"
APP_VERSION = "1.0.0"
IS_WIN = os.name == "nt"
SR, WIN = 16000, 0.5
KEYWORDS = ["no way", "bro", "what", "oh my god", "omg", "let's go", "lets go",
            "crazy", "insane", "gta", "wait", "yo", "chat", "scream", "dead"]
PINK = "0xFF4D8D"
ALLOWED_HOSTS = ("youtube.com", "youtu.be", "twitch.tv")
VIDEO_EXT = (".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi", ".ts", ".flv")
ALLOWED_LOGO_EXT = (".png", ".jpg", ".jpeg", ".webp")
MAX_SEG_MB = 700
MIN_FREE_DISK_BYTES = 500 * 1024 * 1024
SEG_TIMEOUT, SEG_ATTEMPT_TIMEOUT, RENDER_TIMEOUT, STALL_SEC = 900, 150, 1800, 180
SEG_FMT = "bv*[height<=1080][vcodec^=avc1]+ba[acodec^=mp4a]/bv*[height<=1080][vcodec^=avc1]+ba/bv*[height<=1080]+ba/b[height<=1080]/b"
_STREAM_CACHE_LOCK = threading.Lock()
_STREAM_CACHE: dict[str, tuple[float, list[dict]]] = {}
_NET_LOCK = threading.Lock()
ALLOW_ANY_URL = False
DYN_OK = True
QSV_OK = False
FFMPEG_VER = ""


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_exe_dir() -> str:
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def app_resource_dir() -> str:
    if is_frozen() and getattr(sys, "_MEIPASS", None):
        return os.path.abspath(sys._MEIPASS)
    return app_exe_dir()


def is_portable_mode() -> bool:
    if os.environ.get("REELVYN_PORTABLE", "").strip().lower() in ("1", "true", "yes"):
        return True
    return is_frozen() and os.path.isfile(os.path.join(app_exe_dir(), "portable.flag"))


def ytdlp_cmd() -> list[str]:
    """Returns argv prefix to invoke yt-dlp cleanly from source or frozen executable."""
    if is_frozen():
        return [sys.executable, "--run-ytdlp"]
    return [sys.executable, "-m", "yt_dlp"]


def ensure_bundled_ffmpeg_on_path() -> None:
    """Prepends bundled bin\\ (ffmpeg.exe / ffprobe.exe) before system PATH when present."""
    candidates = [
        os.path.join(app_exe_dir(), "bin"),
        os.path.join(app_resource_dir(), "bin"),
    ]
    cur_path = os.environ.get("PATH", "")
    parts = [p for p in cur_path.split(os.pathsep) if p]
    add = [c for c in candidates if os.path.isdir(c) and c not in parts]
    if add:
        os.environ["PATH"] = os.pathsep.join(add + parts)

STAGES = [
    (1, "Source validation", 3),
    (2, "Batch preparation", 6),
    (3, "Audio analysis", 22),
    (4, "Full-batch transcription", 48),
    (5, "Contextual analysis", 56),
    (6, "Visual frame analysis", 66),
    (7, "Candidate discovery", 70),
    (8, "Moment ranking", 74),
    (9, "Segment retrieval", 80),
    (10, "Caption generation", 83),
    (11, "Video rendering", 97),
    (12, "Export", 99),
    (13, "Batch completion", 100),
]
STAGE_MAP = {name: (num_id, pct_end) for num_id, name, pct_end in STAGES}

app = Flask(__name__)
BASE = OUT = TEMP = MODELS = LOGS = CACHE = UPLOADS = ""
ASSETS = CUSTOM_LOGOS = CONFIG_DIR = GEMINI_CACHE = MASKS_DIR = ""
STORE: BatchSessionStore | None = None
CFG_STORE: ConfigStore | None = None
LOGO = "logo.png"
APP_ICON = "assets/app_icon.png"
OUTPUT_TTL_SEC = max(10, int(os.environ.get("REELVYN_OUTPUT_TTL_SEC", "1800")))
BUSY = threading.Lock()
PROC_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
_REG_LOCK = threading.Lock()
_ACTIVE_RENDERS: set[str] = set()
_ACTIVE_DOWNLOADS: set[str] = set()
GDRIVE_BUSY = threading.Lock()
GDRIVE_LOCK = threading.Lock()
GDRIVE_OAUTH_LOCK = threading.Lock()
GDRIVE_CANCEL = threading.Event()
GDRIVE_STATE: dict = {
    "oauth_pending": False,
    "oauth_url": "",
    "oauth_error": "",
    "state": "idle",
    "mode": "",
    "current_file": "",
    "file_pct": 0.0,
    "done_count": 0,
    "total_count": 0,
    "overall_pct": 0.0,
    "results": [],
    "error": "",
}
_CLEANUP_STARTED = False
_SAVE_DIALOG_FN = None
CUR = []
DB = np.zeros(0, dtype=np.float32)
SP = np.zeros(0, dtype=np.float32)
AUDIO_OFFSET = 0.0

NET = {
    "metadata_nic": None, "audio_payload": 0, "audio_nic": None,
    "segments_nic": None, "segment_files": 0, "available": psutil is not None,
}
S = {
    "state": "idle", "phase": "idle", "stage_num": 0, "stage_name": "Idle",
    "overall_pct": 0.0, "eta_sec": None,
    "batch_mode": False, "batch_num": 1, "total_batches": 1, "batch_range": "00:00:00–00:00:00", "batches": [],
    "clips_done": 0, "clips_target": 0, "cur_clip": "", "clip_pct": 0.0,
    "log": [], "peaks": [], "cam": None, "cams": [], "cam_conf": 0.0, "cam_fallback": False, "cam_warning": "",
    "chat_status": "idle", "chat_message": "", "chat_peaks": [],
    "clips": [], "failed_clips": [],
    "export_summary": {"requested": 0, "succeeded": 0, "failed": 0},
    "active_ai_engine": "Local AI (faster-whisper + MiniLM-L6-v2)",
    "ai_usage": {},
    "preview": False, "meta": None, "progress": [0, 0, ""], "cancel": False,
    "job": "", "len": 28, "source": "", "video_id": "", "session_id": "", "next_batch": None,
    "last_cfg": None,
    "metrics": {
        "analysis_sec": 0.0, "render_sec": 0.0, "avg_clip_sec": 0.0,
        "cpu_pct": 0.0, "peak_ram_mb": 0.0, "sys_ram_pct": 0.0, "encoder": "libx264",
    },
}


def _new_job_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


def _clear_preview_files(work: str | None = None):
    wd = work or TEMP
    if not wd or not os.path.isdir(wd):
        return
    for fn in ("preview.jpg", "preview_normal.png", "preview_reaction.png"):
        fp = os.path.join(wd, fn)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
            except OSError:
                pass


class Cancelled(Exception):
    pass


def log(msg: str):
    with STATE_LOCK:
        S["log"].append(msg)
        if len(S["log"]) > 500:
            S["log"] = S["log"][-500:]
    print(msg, flush=True)
    try:
        if LOGS:
            with open(os.path.join(LOGS, "reelvyn.log"), "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except Exception:
        pass


def check_cancel():
    if S.get("cancel"):
        raise Cancelled()


def check_disk_space(min_bytes: int = MIN_FREE_DISK_BYTES):
    target = OUT or BASE or "D:\\"
    try:
        free = shutil.disk_usage(target).free
        if free < min_bytes:
            raise RuntimeError(f"Insufficient disk space on {os.path.splitdrive(target)[0]} "
                               f"({free / 1e6:.0f} MB free, need at least {min_bytes / 1e6:.0f} MB).")
    except RuntimeError:
        raise
    except Exception:
        pass


class ResourceMonitor:
    """Samples CPU % and process + child-tree peak RSS RAM (MB) without background overhead."""

    def __init__(self):
        self.peak_mb = 0.0
        self.cpu_samples = []
        self._stop = threading.Event()
        self._thr = None

    def sample_once(self):
        if psutil is None:
            return
        try:
            proc = psutil.Process(os.getpid())
            rss = proc.memory_info().rss
            for ch in proc.children(recursive=True):
                try:
                    rss += ch.memory_info().rss
                except Exception:
                    pass
            mb = rss / (1024 * 1024)
            if mb > self.peak_mb:
                self.peak_mb = mb
            cpu = psutil.cpu_percent(interval=None)
            if cpu > 0:
                self.cpu_samples.append(cpu)
            vm = psutil.virtual_memory()
            S["metrics"]["peak_ram_mb"] = round(max(S["metrics"].get("peak_ram_mb", 0.0), self.peak_mb), 1)
            S["metrics"]["sys_ram_pct"] = round(vm.percent, 1)
            if self.cpu_samples:
                S["metrics"]["cpu_pct"] = round(float(np.mean(self.cpu_samples[-15:])), 1)
        except Exception:
            pass

    def start(self):
        if psutil is None:
            return
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

        def _loop():
            while not self._stop.wait(1.5):
                self.sample_once()

        self._thr = threading.Thread(target=_loop, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        if self._thr and self._thr.is_alive():
            self._thr.join(timeout=1.5)
        self.sample_once()


# ---------------- Process Management ----------------
def popen(cmd, **kw):
    check_cancel()
    if IS_WIN:
        kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen(cmd, **kw)
    with PROC_LOCK:
        if S.get("cancel"):
            kill_tree(p)
            raise Cancelled()
        CUR.append(p)
    return p


def untrack(p):
    with PROC_LOCK:
        if p in CUR:
            CUR.remove(p)


def kill_tree(p):
    if p is None or p.poll() is not None:
        return
    if IS_WIN:
        try:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    if p.poll() is None and psutil is not None:
        try:
            proc = psutil.Process(p.pid)
            for ch in proc.children(recursive=True):
                try:
                    ch.kill()
                except Exception:
                    pass
            proc.kill()
        except Exception:
            pass
    if p.poll() is None:
        try:
            p.kill()
        except Exception:
            pass
    if p.poll() is None:
        try:
            p.wait(timeout=3)
        except Exception:
            pass


def kill_all():
    with PROC_LOCK:
        procs = list(CUR)
    for p in procs:
        kill_tree(p)


atexit.register(kill_all)


def _close_proc_pipes(p):
    for s in (getattr(p, "stdin", None), getattr(p, "stdout", None), getattr(p, "stderr", None)):
        if s is not None:
            try:
                s.close()
            except Exception:
                pass


def _remove_file_retry(path: str, retries: int = 6, delay: float = 0.05) -> None:
    if not path:
        return
    for attempt in range(max(1, retries)):
        try:
            if os.path.exists(path):
                os.remove(path)
            return
        except PermissionError:
            if attempt == retries - 1:
                return
            time.sleep(delay * (attempt + 1))
        except OSError:
            return


def run(cmd, timeout=RENDER_TIMEOUT, **kw):
    check_cancel()
    p = popen(cmd, **kw)
    t0 = time.time()
    try:
        while True:
            try:
                rc = p.wait(timeout=0.3)
                break
            except subprocess.TimeoutExpired:
                pass
            if S.get("cancel"):
                kill_tree(p)
                _close_proc_pipes(p)
                raise Cancelled()
            if time.time() - t0 > timeout:
                kill_tree(p)
                _close_proc_pipes(p)
                raise RuntimeError(f"Timeout ({timeout}s): {os.path.basename(str(cmd[0]))}")
    finally:
        untrack(p)
    check_cancel()
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)


def capture(cmd, timeout=120):
    check_cancel()
    p = popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    try:
        while True:
            try:
                out, err = p.communicate(timeout=0.3)
                break
            except subprocess.TimeoutExpired:
                if S.get("cancel"):
                    kill_tree(p)
                    _close_proc_pipes(p)
                    raise Cancelled()
                if time.time() - t0 > timeout:
                    kill_tree(p)
                    _close_proc_pipes(p)
                    raise RuntimeError(f"Timeout ({timeout}s): {os.path.basename(str(cmd[0]))}")
    finally:
        untrack(p)
    check_cancel()
    return p.returncode, out, err


# ---------------- Network Meter ----------------
def net_recv():
    if psutil is None:
        return None
    try:
        total = 0
        for name, c in psutil.net_io_counters(pernic=True).items():
            if not os.environ.get("REELVYN_NET_LOOPBACK") and (name == "lo" or "loopback" in name.lower()):
                continue
            total += c.bytes_recv
        return total
    except Exception:
        return None


def nic_delta(b0):
    b1 = net_recv()
    return None if (b0 is None or b1 is None) else max(0, b1 - b0)


def add_net(key, v):
    if v is not None:
        NET[key] = (NET[key] or 0) + v


def is_url(s):
    return bool(re.match(r"^https?://", s or ""))


# ---------------- Validation Helpers ----------------
def num(v, name, lo, hi, integer=False):
    if isinstance(v, bool):
        raise ValueError(f"{name}: number dao")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: number dao")
    if math.isnan(x) or math.isinf(x) or x < lo or x > hi:
        raise ValueError(f"{name}: {lo} theke {hi} er moddhe dao")
    if integer:
        if not x.is_integer():
            raise ValueError(f"{name}: purno songkha (integer) dao")
        return int(x)
    return x


def check_source(src):
    if not isinstance(src, str):
        raise ValueError("Source text hote hobe.")
    src = src.strip().strip('"')
    if not src or len(src) > 2000 or any(ord(c) < 32 for c in src):
        raise ValueError("Valid YouTube link ba local video file path dao.")
    if is_url(src):
        parsed = urlparse(src)
        host = (parsed.hostname or "").lower()
        if not ALLOW_ANY_URL and not any(host == d or host.endswith("." + d) for d in ALLOWED_HOSTS):
            raise ValueError("Unsupported URL domain. Please enter a valid YouTube (or Twitch VOD) URL.")
        is_yt = (
            host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
                     "youtu.be", "www.youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com")
            or host.endswith(".youtube.com") or host.endswith(".youtu.be")
        )
        if is_yt:
            vid = extract_youtube_video_id(src)
            if not vid:
                raise ValueError(
                    "Invalid YouTube video URL (expected a single video URL with an 11-character Video ID; "
                    "playlists and channels are not supported)."
                )
            return f"https://www.youtube.com/watch?v={vid}"
        return src
    full = os.path.abspath(src)
    if not os.path.isfile(full) or not full.lower().endswith(VIDEO_EXT):
        raise ValueError("Video file not found or unsupported format (supported: mp4, webm, mkv, mov...).")
    if TEMP and os.path.abspath(full).startswith(os.path.abspath(TEMP) + os.sep):
        raise ValueError("Cannot use temporary scratch file directly as source.")
    return full


def get_meta(src):
    b0 = net_recv()
    cid = canonical_source_id(src)
    if is_url(src):
        expected_vid = extract_youtube_video_id(src)
        rc, out, err = capture(
            [*ytdlp_cmd(), "--no-playlist", "--skip-download", "--dump-single-json", src],
            timeout=120,
        )
        add_net("metadata_nic", nic_delta(b0))
        if rc:
            emsg = err.decode(errors="ignore").strip()
            low = emsg.lower()
            if "drm" in low:
                raise RuntimeError("This video is DRM-protected and cannot be processed.")
            if "private" in low or "sign in" in low or "members-only" in low or "age" in low:
                raise RuntimeError("Video requires authentication, membership, or is private/restricted.")
            raise RuntimeError("Could not retrieve video metadata (unavailable/invalid URL/network): " + emsg[-220:])
        j = json.loads(out)
        actual_vid = str(j.get("id") or "").strip()
        if expected_vid and actual_vid and actual_vid != expected_vid:
            raise RuntimeError(
                f"Extractor returned mismatched YouTube Video ID ({actual_vid} != {expected_vid}). Aborting safely."
            )
        dur = float(j.get("duration") or 0.0)
        is_live = bool(j.get("is_live"))
        if is_live and dur < 60.0:
            raise RuntimeError(
                "This live stream does not expose a seekable DVR duration yet. "
                "Wait until DVR/VOD segments are available so partial retrieval works safely without full-stream capture."
            )
        if dur <= 0.0:
            raise RuntimeError("Source reported 0s duration — partial retrieval cannot be verified safely.")
        vid = actual_vid or expected_vid or ""
        subs = j.get("subtitles") or {}
        has_live_chat = isinstance(subs, dict) and ("live_chat" in subs)
        return {
            "video_id": vid,
            "canonical_id": cid,
            "title": j.get("title", "YouTube Video"),
            "duration": dur,
            "site": j.get("extractor_key", "YouTube"),
            "is_live": is_live,
            "has_live_chat": has_live_chat,
            "uploader": j.get("uploader") or j.get("channel") or "",
        }
    rc, out, _ = capture(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src], 30)
    try:
        dur = float(out.decode().strip())
    except ValueError:
        raise RuntimeError("Could not read local video duration (corrupt or unsupported container).")
    if dur < 3.0:
        raise RuntimeError("Video is too short (< 3 seconds).")
    return {
        "video_id": os.path.basename(src),
        "canonical_id": cid,
        "title": os.path.basename(src),
        "duration": dur,
        "site": "local",
        "is_live": False,
        "has_live_chat": False,
        "uploader": "",
    }


# ---------------- Real-Time Stage & ETA Progress Helper ----------------
_STAGE_START_T = [0.0, 0]


def set_stage(stage_name: str, done=0, total=0, unit="", sub_phase: str = ""):
    num_id, pct_end = STAGE_MAP.get(stage_name, (0, 0))
    prev_end = STAGES[num_id - 2][2] if num_id >= 2 else 0
    now = time.time()
    if S["stage_num"] != num_id:
        _STAGE_START_T[0] = now
        _STAGE_START_T[1] = done
    frac = min(1.0, max(0.0, done / total)) if total > 0 else 0.0
    overall = round(prev_end + (pct_end - prev_end) * frac, 1)

    eta = None
    if total > 0 and done > _STAGE_START_T[1] and frac > 0.04:
        elapsed = now - _STAGE_START_T[0]
        rate = (done - _STAGE_START_T[1]) / max(0.2, elapsed)
        if rate > 0:
            eta = max(1, int(round((total - done) / rate)))

    S["stage_num"] = num_id
    S["stage_name"] = stage_name
    S["phase"] = sub_phase or stage_name.lower().replace(" ", "_")
    S["progress"] = [done, total, unit]
    S["overall_pct"] = overall
    S["eta_sec"] = eta


# ---------------- Batch Audio Stream + Checkpointed Chunk Writer ----------------
def stream_batch_audio(src: str, fetch_start: float, fetch_end: float, sess_dir: str, batch_idx: int):
    """Streams ONLY [fetch_start, fetch_end] mono 16kHz audio (never video!).
    Simultaneously computes 5 acoustic/prosodic feature arrays AND writes 10-minute 16kHz WAV chunks
    for checkpointed Whisper transcription."""
    cid = canonical_source_id(src)
    npz_path = os.path.join(sess_dir, f"audio_b{batch_idx}.npz")
    chunks_meta_p = os.path.join(sess_dir, f"chunks_b{batch_idx}.json")
    total_sec = max(1.0, fetch_end - fetch_start)

    if os.path.isfile(npz_path) and os.path.isfile(chunks_meta_p):
        try:
            loaded = np.load(npz_path)
            with open(chunks_meta_p, "r", encoding="utf-8") as f:
                cmeta_raw = json.load(f)
            npz_cid = str(loaded["canonical_id"].item()) if "canonical_id" in loaded else ""
            if isinstance(cmeta_raw, dict) and cmeta_raw.get("canonical_id") == cid and npz_cid == cid:
                cmeta = cmeta_raw.get("chunks") or []
                feats = {k: loaded[k] for k in ("db", "speech", "excite", "flux", "centroid")}
                if len(feats["db"]) >= 8:
                    log(f"  Resumed cached acoustic features for Batch {batch_idx} ({len(feats['db']) * WIN:.0f}s).")
                    set_stage("Audio analysis", round(total_sec), round(total_sec), "sec audio", "audio")
                    return feats, cmeta
        except Exception:
            pass

    acc = AcousticAccumulator()
    chunk_bytes_target = int(CHUNK_SEC * SR * 2)
    cur_chunk_idx = 0
    cur_chunk_bytes = 0
    cur_wf = None
    chunk_records = []

    def _open_chunk(c_idx: int, c_start: float):
        cp = os.path.join(sess_dir, f"b{batch_idx}_chunk_{c_idx:03d}.wav")
        wf = wave.open(cp, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        chunk_records.append({"idx": c_idx, "start": round(c_start, 2), "path": cp})
        return wf

    last = [time.time()]
    stalled = [False]
    ytdlp = pump = proc = None
    b0 = net_recv()
    NET["audio_payload"] = 0

    if is_url(src):
        if fetch_start <= 1.0 and fetch_end >= (S.get("meta") or {}).get("duration", fetch_end) - 2.0:
            # Single-batch or Batch 1 covering whole video: pure stdout pipe (zero temp container file)
            ytdlp = popen(
                [*ytdlp_cmd(), "-q", "--no-playlist", "-f", "ba[ext=webm]/ba", "-o", "-", src],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        else:
            # Multi-hour batch slice: retrieve ONLY the audio-only stream for [fetch_start, fetch_end]
            ytdlp = popen(
                [*ytdlp_cmd(), "-q", "--no-playlist", "-f", "ba[ext=webm]/ba",
                 "--download-sections", f"*{fetch_start:.1f}-{fetch_end:.1f}", "-o", "-", src],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        ff = ["ffmpeg", "-v", "error", "-threads", "2", "-i", "pipe:0",
              "-t", f"{total_sec:.2f}", "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
        proc = popen(ff, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def _pump():
            try:
                while True:
                    b = ytdlp.stdout.read(65536)
                    if not b:
                        break
                    NET["audio_payload"] += len(b)
                    last[0] = time.time()
                    proc.stdin.write(b)
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        pump = threading.Thread(target=_pump, daemon=True)
        pump.start()
    else:
        ff = ["ffmpeg", "-v", "error", "-threads", "2", "-ss", f"{fetch_start:.2f}", "-t", f"{total_sec:.2f}",
              "-i", src, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
        proc = popen(ff, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    done_ev = threading.Event()

    def _watch():
        while not done_ev.wait(5):
            if time.time() - last[0] > STALL_SEC:
                stalled[0] = True
                kill_tree(ytdlp)
                kill_tree(proc)
                return

    threading.Thread(target=_watch, daemon=True).start()

    read_sz = int(SR * WIN) * 2 * 120
    try:
        cur_wf = _open_chunk(0, fetch_start)
        while True:
            if S.get("cancel"):
                kill_tree(ytdlp)
                kill_tree(proc)
                raise Cancelled()
            data = proc.stdout.read(read_sz)
            if not data:
                break
            last[0] = time.time()
            used_pcm = acc.feed(data)
            if used_pcm:
                offset = 0
                while offset < len(used_pcm):
                    space = chunk_bytes_target - cur_chunk_bytes
                    take = min(space, len(used_pcm) - offset)
                    cur_wf.writeframesraw(used_pcm[offset:offset + take])
                    cur_chunk_bytes += take
                    offset += take
                    if cur_chunk_bytes >= chunk_bytes_target:
                        cur_wf.close()
                        cur_chunk_idx += 1
                        cur_chunk_bytes = 0
                        c_start = fetch_start + cur_chunk_idx * CHUNK_SEC
                        cur_wf = _open_chunk(cur_chunk_idx, c_start)
                done_s = round(len(acc.dbs) * WIN)
                set_stage("Audio analysis", min(done_s, round(total_sec)), round(total_sec), "sec audio", "audio")
        proc.wait()
        if pump:
            pump.join(timeout=5)
        if ytdlp:
            ytdlp.wait()
    finally:
        done_ev.set()
        if cur_wf is not None:
            try:
                cur_wf.close()
            except Exception:
                pass
        kill_tree(ytdlp)
        kill_tree(proc)
        untrack(proc)
        if ytdlp:
            untrack(ytdlp)

    NET["audio_nic"] = nic_delta(b0)
    check_cancel()
    if stalled[0]:
        raise RuntimeError(f"Audio stream stalled for {STALL_SEC}s. Check network and retry/resume.")
    if ytdlp and ytdlp.returncode not in (0, None) and len(acc.dbs) * WIN < total_sec * 0.85:
        raise RuntimeError(
            "Audio-only partial retrieval failed or stopped early. Stopping safely (Reelvyn ARC will never "
            "silently fall back to downloading a full multi-hour source video)."
        )
    if len(acc.dbs) < 6:
        raise RuntimeError("Could not decode usable audio from source (silent or corrupt audio stream).")

    # Remove empty trailing chunk file if 0 audio frames
    valid_chunks = []
    for rec in chunk_records:
        if os.path.isfile(rec["path"]) and os.path.getsize(rec["path"]) > 1024:
            valid_chunks.append(rec)
        elif os.path.isfile(rec["path"]):
            try:
                os.remove(rec["path"])
            except OSError:
                pass

    feats = acc.arrays()
    np.savez_compressed(npz_path, canonical_id=np.array(cid), **feats)
    with open(chunks_meta_p, "w", encoding="utf-8") as f:
        json.dump({
            "canonical_id": cid,
            "fetch_start": round(fetch_start, 2),
            "fetch_end": round(fetch_end, 2),
            "chunks": valid_chunks,
        }, f, indent=2)
    return feats, valid_chunks


# ---------------- Full-Batch Checkpointed Transcription ----------------
def _resolve_whisper_source(w_id: str) -> tuple[str, bool]:
    """Returns (model_path_or_id, is_local_dir) preferring bundled offline tiny.en when available."""
    if w_id == "tiny.en":
        cands = [
            os.path.join(MODELS, "whisper-tiny.en"),
            os.path.join(app_resource_dir(), "models_seed", "whisper-tiny.en"),
            os.path.join(app_exe_dir(), "models_seed", "whisper-tiny.en"),
        ]
        for d in cands:
            if d and os.path.isfile(os.path.join(d, "model.bin")):
                return d, True
    return w_id, False


def transcribe_batch_checkpointed(
    chunks: list[dict], sess_dir: str, batch_idx: int, model_name: str = "tiny.en", canonical_id: str = ""
) -> list[dict]:
    """Transcribes all 10-minute audio chunks sequentially using faster-whisper int8 on CPU,
    checkpointing after EVERY chunk so RAM stays low and interrupted runs resume cleanly."""
    ckpt_p = os.path.join(sess_dir, f"transcript_b{batch_idx}.json")
    done_map = {}
    if os.path.isfile(ckpt_p):
        try:
            with open(ckpt_p, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if (
                isinstance(saved, dict)
                and saved.get("canonical_id") == canonical_id
                and saved.get("model") == model_name
            ):
                done_map = {int(k): v for k, v in saved.get("chunks", {}).items()}
        except Exception:
            done_map = {}

    total_c = max(1, len(chunks))
    pending = [c for c in chunks if c["idx"] not in done_map]
    if not pending:
        log(f"  Resumed complete cached transcript for Batch {batch_idx}.")
        set_stage("Full-batch transcription", total_c, total_c, "chunks", "transcript")
        all_segs = []
        for idx in sorted(done_map):
            all_segs.extend(done_map[idx])
        return all_segs

    from faster_whisper import WhisperModel
    w_id = model_name if model_name in ("tiny", "tiny.en", "base", "base.en") else "tiny.en"
    w_src, w_local = _resolve_whisper_source(w_id)
    tx_lang = "en" if w_id.endswith(".en") else None
    log(f"  Loading faster-whisper '{w_id}' ({'bundled offline ' if w_local else ''}{'EN' if tx_lang else 'auto-multilingual'} INT8 CPU, sequential low-RAM mode)...")
    wm = WhisperModel(
        w_src, device="cpu", compute_type="int8", cpu_threads=4,
        download_root=MODELS, local_files_only=w_local,
    )
    try:
        for n_done, ch_info in enumerate(chunks, 1):
            check_cancel()
            c_idx = ch_info["idx"]
            if c_idx in done_map:
                set_stage("Full-batch transcription", n_done, total_c, "chunks", "transcript")
                continue
            wav_p = ch_info["path"]
            c_off = float(ch_info["start"])
            c_segs = []
            if os.path.isfile(wav_p):
                segs_gen, _ = wm.transcribe(
                    wav_p,
                    language=tx_lang,
                    beam_size=1,
                    best_of=1,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=420),
                    word_timestamps=True,
                    condition_on_previous_text=False,
                )
                for s in segs_gen:
                    check_cancel()
                    # Do not invent dialogue when transcription is uncertain (filter Whisper hallucinations)
                    if getattr(s, "no_speech_prob", 0.0) > 0.78 or getattr(s, "avg_logprob", 0.0) < -1.65:
                        continue
                    txt = (s.text or "").strip()
                    if not txt:
                        continue
                    words = []
                    for w in (getattr(s, "words", None) or []):
                        wt = (w.word or "").strip()
                        if wt and getattr(w, "probability", 1.0) >= 0.18:
                            words.append({
                                "start": round(c_off + float(w.start), 2),
                                "end": round(c_off + float(w.end), 2),
                                "word": wt,
                            })
                    c_segs.append({
                        "start": round(c_off + float(s.start), 2),
                        "end": round(c_off + float(s.end), 2),
                        "text": txt,
                        "words": words,
                    })
                # Remove chunk WAV after checkpointing to save disk space
                done_map[c_idx] = c_segs
                tmp_ck = ckpt_p + ".tmp"
                with open(tmp_ck, "w", encoding="utf-8") as f:
                    json.dump({
                        "canonical_id": canonical_id,
                        "model": model_name,
                        "chunks": {str(k): v for k, v in done_map.items()},
                    }, f)
                os.replace(tmp_ck, ckpt_p)
                try:
                    os.remove(wav_p)
                except OSError:
                    pass
            set_stage("Full-batch transcription", n_done, total_c, "chunks", "transcript")
    finally:
        del wm
        gc.collect()

    all_segs = []
    for idx in sorted(done_map):
        all_segs.extend(done_map[idx])
    return all_segs


# ---------------- Safe Partial Segment Retrieval ----------------
def media_duration(path):
    rc, out, _ = capture(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], 60)
    try:
        return float(out.decode().strip())
    except ValueError:
        return 0.0


def has_video(path):
    rc, out, _ = capture(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
        60,
    )
    return b"video" in out


def _seg_source_hash(src: str) -> str:
    cid = canonical_source_id(src)
    return hashlib.sha256(cid.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _seg_cache_name(src: str, start: float, dur: float) -> str:
    return f"seg_{_seg_source_hash(src)}_{int(round(start))}_{int(round(dur))}.mp4"


def resolve_stream_formats(src: str, force_refresh: bool = False) -> list[dict]:
    """Resolves direct DASH/HTTP stream URLs once per batch (cached 20m) preferring 1080p H.264 + M4A."""
    if not is_url(src):
        return []
    cid = canonical_source_id(src)
    expected_vid = extract_youtube_video_id(src)
    now = time.time()
    if not force_refresh:
        with _STREAM_CACHE_LOCK:
            cached = _STREAM_CACHE.get(cid)
            if cached and (now - cached[0]) < 1200.0 and cached[1]:
                return cached[1]
    _, out, err = capture(
        [*ytdlp_cmd(), "--no-playlist", "-f", SEG_FMT, "-j", src],
        timeout=45,
    )
    txt = out.decode("utf-8", errors="ignore").strip()
    if not txt:
        raise RuntimeError(f"Could not resolve stream URLs: {err.decode(errors='ignore').strip()[-180:]}")
    info = json.loads(txt.splitlines()[0])
    actual_vid = str(info.get("id") or "").strip()
    if expected_vid and actual_vid and actual_vid != expected_vid:
        raise RuntimeError(f"Stream resolver returned mismatched Video ID ({actual_vid} != {expected_vid}).")
    req_fmts = [f for f in (info.get("requested_formats") or [info]) if f.get("url")]
    if not req_fmts:
        raise RuntimeError("No playable stream URLs returned by extractor.")
    with _STREAM_CACHE_LOCK:
        _STREAM_CACHE[cid] = (time.time(), req_fmts)
    return req_fmts


def probe_segment_sync(path: str) -> tuple[float, float, float, bool]:
    """Probes segment stream start_time/duration via ffprobe.
    Returns (sync_offset, usable_dur, total_dur, has_vid) so cut() seeks cleanly past keyframe preroll."""
    if not os.path.isfile(path) or os.path.getsize(path) < 1024:
        return 0.0, 0.0, 0.0, False
    rc, out, _ = capture(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration", "-of", "json", path],
        timeout=30,
    )
    if rc:
        return 0.0, 0.0, 0.0, False
    try:
        streams = json.loads(out.decode(errors="ignore")).get("streams") or []
    except Exception:
        return 0.0, 0.0, 0.0, False
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not vs:
        return 0.0, 0.0, 0.0, False
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    v_st = max(0.0, float(vs.get("start_time") or 0.0))
    v_dur = max(0.0, float(vs.get("duration") or 0.0))
    if aus:
        a_st = max(0.0, float(aus.get("start_time") or 0.0))
        a_dur = max(0.0, float(aus.get("duration") or 0.0))
        sync_offset = round(max(0.0, v_st, a_st), 3)
        usable_dur = max(0.0, min(v_st + v_dur, a_st + a_dur) - sync_offset)
        total_dur = max(v_dur, a_dur)
    else:
        sync_offset = round(v_st, 3)
        usable_dur = v_dur
        total_dur = v_dur
    return sync_offset, usable_dur, total_dur, True


def rm_partials(work, tag):
    for f in os.listdir(work) if os.path.isdir(work) else []:
        if f.startswith(f"seg_{tag}."):
            try:
                os.remove(os.path.join(work, f))
            except OSError:
                pass


def _valid_cached_segment(path: str, dur: float) -> tuple[float, float] | None:
    if not os.path.isfile(path) or os.path.getsize(path) < 1024:
        return None
    sync_off, usable, total, has_vid = probe_segment_sync(path)
    if has_vid and usable >= max(3.0, dur * 0.70) and total <= dur + 25.0:
        return sync_off, total
    return None


def fetch_segment(src, start, dur, work, tag, stream_fmts=None, progress_cb=None):
    """Retrieves ONLY [start, start+dur] via fast stream-copy (-c:v copy) without re-encoding,
    preserving original timestamps via sync_offset and reusing valid cached segments."""
    if not is_url(src):
        if progress_cb:
            progress_cb(100.0)
        return src, start, False

    cache_name = _seg_cache_name(src, start, dur)
    cache_path = os.path.join(work, cache_name)
    cached_hit = _valid_cached_segment(cache_path, dur)
    if cached_hit is not None:
        if progress_cb:
            progress_cb(100.0)
        return cache_path, cached_hit[0], True

    part_path = os.path.join(work, f"{cache_name}.part.mp4")
    b0 = net_recv()
    ok = False
    try:
        # Attempt 1 & 2: fast direct FFmpeg input-seek stream-copy (0% AV1->x264 re-encode CPU waste)
        for attempt in range(2):
            check_cancel()
            try:
                fmts = stream_fmts if (attempt == 0 and stream_fmts) else resolve_stream_formats(src, force_refresh=(attempt > 0))
                req_dur = dur + 0.6
                cmd = ["ffmpeg", "-y", "-v", "error", "-progress", "pipe:1", "-nostats"]
                for f in fmts:
                    hdrs = "".join(f"{k}: {v}\r\n" for k, v in (f.get("http_headers") or {}).items())
                    if hdrs:
                        cmd += ["-headers", hdrs]
                    cmd += [
                        "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "3",
                        "-ss", f"{start:.2f}", "-t", f"{req_dur:.2f}", "-i", f["url"],
                    ]
                if len(fmts) >= 2:
                    ac = str(fmts[1].get("acodec") or "")
                    a_args = ["-c:a", "copy"] if ("mp4a" in ac or "aac" in ac) else ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"]
                    cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"] + a_args
                else:
                    cmd += ["-c", "copy"]
                cmd += ["-avoid_negative_ts", "make_zero", "-movflags", "+faststart", part_path]
                _run_ffmpeg_with_progress(cmd, req_dur, work, progress_cb=progress_cb, timeout=SEG_ATTEMPT_TIMEOUT)
                sync_off, usable, total, has_vid = probe_segment_sync(part_path)
                size = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
                mb = size / 1e6
                if total > dur + 25 or mb > MAX_SEG_MB:
                    raise RuntimeError(
                        f"Partial segment retrieval safety check failed (got {total:.0f}s / {mb:.0f}MB for {dur:.0f}s request). "
                        "Aborting rather than downloading full source video."
                    )
                if usable < max(3.0, dur * 0.45) or not has_vid:
                    raise RuntimeError(f"Stream-copied segment incomplete (usable={usable:.1f}s, {mb:.2f}MB)")
                os.replace(part_path, cache_path)
                with _NET_LOCK:
                    add_net("segments_nic", nic_delta(b0))
                    NET["segment_files"] += size
                if progress_cb:
                    progress_cb(100.0)
                ok = True
                return cache_path, sync_off, True
            except Cancelled:
                raise
            except Exception as direct_err:
                if os.path.isfile(part_path):
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                if attempt == 0:
                    continue
                last_direct_err = direct_err

        # Fallback: yt-dlp partial section retrieval WITHOUT CPU-heavy --force-keyframes-at-cuts
        tmpl = os.path.join(work, f"seg_{tag}.%(ext)s")
        run(
            [*ytdlp_cmd(), "-q", "--no-playlist", "--retries", "2",
             "-f", SEG_FMT, "--merge-output-format", "mp4",
             "--download-sections", f"*{start:.1f}-{start + dur + 0.6:.1f}",
             "-o", tmpl, src],
            timeout=SEG_ATTEMPT_TIMEOUT,
        )
        for f in os.listdir(work):
            if f.startswith(f"seg_{tag}.") and not f.endswith((".part", ".ytdl", ".temp")):
                path = os.path.join(work, f)
                sync_off, usable, total, has_vid = probe_segment_sync(path)
                size = os.path.getsize(path)
                mb = size / 1e6
                with _NET_LOCK:
                    add_net("segments_nic", nic_delta(b0))
                    NET["segment_files"] += size
                if total > dur + 25 or mb > MAX_SEG_MB:
                    raise RuntimeError(
                        f"Partial segment retrieval safety check failed (got {total:.0f}s / {mb:.0f}MB for {dur:.0f}s request). "
                        "Aborting rather than downloading full source video."
                    )
                if usable < max(3.0, dur * 0.45) or not has_vid:
                    raise RuntimeError(
                        f"Retrieved segment is incomplete ({usable:.1f}s usable, {mb:.2f}MB). "
                        f"Direct error: {last_direct_err}"
                    )
                os.replace(path, cache_path)
                if progress_cb:
                    progress_cb(100.0)
                ok = True
                return cache_path, sync_off, True
        raise RuntimeError(f"Segment retrieval produced no output file ({last_direct_err}).")
    finally:
        if not ok:
            rm_partials(work, tag)
            if os.path.isfile(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass


# ---------------- Captions & Reaction Windows ----------------
def srt_time(t):
    ms = max(0, int(round(t * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def slice_segs_dict(segs, clip_abs_start, dur):
    out = []
    for s in segs or []:
        a = float(s["start"]) if isinstance(s, dict) else float(s[0])
        b = float(s["end"]) if isinstance(s, dict) else float(s[1])
        txt = str(s["text"] if isinstance(s, dict) else s[2]).strip()
        if b > clip_abs_start and a < clip_abs_start + dur and txt:
            out.append((max(0.0, a - clip_abs_start), min(dur, b - clip_abs_start), txt))
    return out


def write_srt(segs, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, (a, b, text) in enumerate(segs, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n\n")


def reaction_intervals(db, clip_start, dur, ramp, sp=None, audio_offset=0.0, peak_t=None):
    i0 = max(0, int((clip_start - audio_offset) / WIN))
    i1 = min(len(db), int((clip_start + dur - audio_offset) / WIN))
    seg = db[i0:i1]
    if len(seg) < 6:
        if peak_t is not None:
            rel_t = float(peak_t) - float(clip_start)
            if 0.0 <= rel_t <= dur:
                return [(max(0.0, rel_t - 0.85 - ramp), min(dur, rel_t + 1.55 + ramp))], 0.5
        return [], 0.0
    med, peak = float(np.median(seg)), float(seg.max())
    rise = peak - med
    jump = float(np.max(np.diff(seg))) if len(seg) > 1 else 0.0
    speech = float(np.mean(sp[i0:i1])) if sp is not None and len(sp) >= i1 and i1 > i0 else 0.5
    conf = 0.6 * min(1.0, max(0.0, rise) / 14.0) + 0.25 * min(1.0, max(0.0, jump) / 9.0) + 0.15 * min(1.0, speech / 0.6)
    if rise >= 4.8:
        hot = seg >= med + 0.52 * rise
        ivs, s = [], None
        for k, h in enumerate(hot):
            if h and s is None:
                s = k
            if s is not None and (not h or k == len(hot) - 1):
                ivs.append([s * WIN, (k if not h else k + 1) * WIN])
                s = None
        merged = []
        for a, b in ivs:
            if merged and a - merged[-1][1] < 1.0:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        merged = [(max(0.0, a - ramp), min(dur, b + ramp + 0.4)) for a, b in merged if b - a >= 0.5]
        merged.sort(key=lambda ab: ab[1] - ab[0], reverse=True)
        if merged:
            return sorted(merged[:3]), round(conf, 2)
    if rise >= 2.2:
        pk_idx = int(np.argmax(seg))
        thr = med + 0.45 * rise
        l_idx, r_idx = pk_idx, pk_idx
        while l_idx > 0 and seg[l_idx - 1] >= thr:
            l_idx -= 1
        while r_idx + 1 < len(seg) and seg[r_idx + 1] >= thr:
            r_idx += 1
        a = max(0.0, l_idx * WIN - ramp)
        b = min(dur, (r_idx + 1) * WIN + ramp + 0.4)
        return [(a, b)], round(conf, 2)
    if peak_t is not None and rise >= 1.5:
        rel_t = float(peak_t) - float(clip_start)
        if 0.0 <= rel_t <= dur:
            return [(max(0.0, rel_t - 0.85 - ramp), min(dur, rel_t + 1.55 + ramp))], round(conf, 2)
    return [], round(conf, 2)


def env_expr(ivs, ramp):
    r = max(0.1, ramp)
    terms = [f"(0.5-0.5*cos(PI*min(1,max(0,min((t-{a:.2f})/{r:.2f},({b:.2f}-t)/{r:.2f})))))" for a, b in ivs]
    if not terms:
        return "0"
    e = terms[0]
    for x in terms[1:]:
        e = f"max({e},{x})"
    return e


# ---------------- Layout, Rounded Square PIP, Custom Branding & Filtergraph ----------------
CAPTION_STYLES = ("bold_yellow", "neon_cyan", "clean_white", "streamer_pink", "bold", "neon", "yellow", "minimal")
DEFAULT_OPTS = {
    "dyn": False,
    "pos": "full",          # "full" (Full Frame Clean Matte default) | "sq" | "split" | "tl" | "tc"
    "pip_pos": "bl",        # "bl" | "br" | "tl" | "tr" | "custom"
    "pip_size": 320,        # 180..480 px
    "pip_x": -1,            # -1 = auto from pip_pos
    "pip_y": -1,            # -1 = auto from pip_pos
    "normal_zoom": 1.00,    # static 1.00 (reaction zoom removed)
    "react_zoom": 1.00,     # static 1.00 (reaction zoom removed)
    "nw": 400,              # used when pos in ("tl", "tc")
    "rw": 400,
    "ramp": 0.45,
    "border": 5,            # 0..16 px
    "res": "1080p",
    "aspect": "9:16",
    "cap_style": "bold_yellow",
}


def norm_opts(o):
    if o is None:
        o = {}
    if not isinstance(o, dict):
        raise ValueError("opts must be a JSON object.")
    d = dict(DEFAULT_OPTS)
    # Apply saved layout defaults from config store when present
    if CFG_STORE is not None:
        lay = CFG_STORE.load().get("layout", {})
        for k in ("pos", "pip_pos", "pip_size", "pip_x", "pip_y", "border", "normal_zoom", "react_zoom", "ramp", "cap_style"):
            if k in lay:
                d[k] = lay[k]
    d.update({k: v for k, v in o.items() if k in d and v is not None})
    if not isinstance(d["dyn"], bool):
        raise ValueError("dyn must be true/false.")
    if d["pos"] not in ("full", "sq", "split", "tl", "tc"):
        raise ValueError("pos must be full, sq, split, tl, or tc.")
    if d["pip_pos"] not in ("bl", "br", "tl", "tr", "custom"):
        raise ValueError("pip_pos must be bl, br, tl, tr, or custom.")
    if d["res"] not in ("1080p", "720p"):
        raise ValueError("res must be 1080p or 720p.")
    if d["aspect"] not in ("9:16", "1:1", "4:5", "16:9"):
        raise ValueError("aspect must be 9:16, 1:1, 4:5, or 16:9.")
    if d["cap_style"] not in CAPTION_STYLES:
        raise ValueError("Invalid caption style.")
    d["pip_size"] = num(d["pip_size"], "PIP size", 180, 480, True)
    d["pip_x"] = num(d["pip_x"], "PIP X", -1, 1080, True)
    d["pip_y"] = num(d["pip_y"], "PIP Y", -1, 1920, True)
    # Reaction zoom & dynamic shake removed: always enforce clean static 1.0x framing
    d["dyn"] = False
    d["normal_zoom"] = 1.0
    d["react_zoom"] = 1.0
    d["nw"] = num(d["nw"], "Normal size", 180, 900, True)
    d["rw"] = d["nw"]
    d["ramp"] = num(d["ramp"], "Zoom duration", 0.15, 1.5)
    d["border"] = num(d["border"], "Border", 0, 16, True)
    return d


def _draw_rounded_rect_mask(w: int, h: int, r: int, supersample: int = 4) -> np.ndarray:
    """Renders an anti-aliased grayscale rounded rectangle mask (0..255) using 4x supersampling."""
    sw, sh, sr = w * supersample, h * supersample, min(r * supersample, min(w, h) * supersample // 2)
    canvas = np.zeros((sh, sw), dtype=np.uint8)
    if sr <= 1:
        canvas[:, :] = 255
    else:
        cv2.rectangle(canvas, (sr, 0), (sw - sr - 1, sh - 1), 255, -1)
        cv2.rectangle(canvas, (0, sr), (sw - 1, sh - sr - 1), 255, -1)
        for cx, cy in ((sr, sr), (sw - sr - 1, sr), (sr, sh - sr - 1), (sw - sr - 1, sh - sr - 1)):
            cv2.circle(canvas, (cx, cy), sr, 255, -1)
    if supersample > 1:
        return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    return canvas


def ensure_pip_masks(outer: int, border: int) -> tuple[str, str, int]:
    """Generates and caches anti-aliased rounded mask PNG (inner x inner) and border frame PNG (outer x outer)."""
    os.makedirs(MASKS_DIR or TEMP, exist_ok=True)
    mdir = MASKS_DIR or TEMP
    outer = max(96, (int(outer) // 2) * 2)
    border = max(0, min(16, int(border)))
    inner = max(80, ((outer - 2 * border) // 2) * 2)
    outer = inner + 2 * border
    r_out = max(10, int(round(outer * 0.11)))
    r_in = max(6, r_out - border)

    mask_p = os.path.join(mdir, f"sq_mask_{inner}_{r_in}.png")
    if not os.path.isfile(mask_p):
        m = _draw_rounded_rect_mask(inner, inner, r_in)
        cv2.imwrite(mask_p, m)

    frame_p = os.path.join(mdir, f"sq_frame_{outer}_{border}_{r_out}.png")
    if not os.path.isfile(frame_p):
        rgba = np.zeros((outer, outer, 4), dtype=np.uint8)
        outer_m = _draw_rounded_rect_mask(outer, outer, r_out)
        # Subtle dark slate backing with crisp bright pink/lavender rim highlight
        rgba[:, :, 0] = 36   # B
        rgba[:, :, 1] = 28   # G
        rgba[:, :, 2] = 44   # R
        rgba[:, :, 3] = (outer_m.astype(np.float32) * 0.94).astype(np.uint8)
        # Draw subtle bright inner-rim tint (1.5px ring inside outer edge)
        if border >= 2:
            rim_mask = _draw_rounded_rect_mask(outer, outer, r_out)
            inner_hole = np.zeros_like(rim_mask)
            ins = max(1, min(border - 1, 3))
            hole_sub = _draw_rounded_rect_mask(outer - 2 * ins, outer - 2 * ins, max(6, r_out - ins))
            inner_hole[ins:outer - ins, ins:outer - ins] = hole_sub
            ring = np.clip(rim_mask.astype(np.int16) - inner_hole.astype(np.int16), 0, 255).astype(np.uint8)
            ring_f = ring.astype(np.float32) / 255.0
            # Accent soft pink-magenta border ring (#FF4D8D blended smoothly)
            rgba[:, :, 0] = np.clip(rgba[:, :, 0] * (1 - ring_f) + 141 * ring_f, 0, 255).astype(np.uint8)
            rgba[:, :, 1] = np.clip(rgba[:, :, 1] * (1 - ring_f) + 77 * ring_f, 0, 255).astype(np.uint8)
            rgba[:, :, 2] = np.clip(rgba[:, :, 2] * (1 - ring_f) + 255 * ring_f, 0, 255).astype(np.uint8)
        cv2.imwrite(frame_p, rgba)

    return mask_p, frame_p, inner


def compute_full_game_rect(o: dict, cw_out: int, ch_out: int) -> tuple[int, int, int, int] | None:
    """Returns centered 16:9 gameplay rectangle (gx, gy, gw, gh) for Full Gameplay portrait mode, else None."""
    if o.get("pos") == "full" and ch_out > cw_out:
        fg_h = min(ch_out, int(round(cw_out * 9 / 16 / 2)) * 2)
        fg_y = (ch_out - fg_h) // 2
        return 0, fg_y, cw_out, fg_h
    return None


def compute_pip_rect(o: dict, cw_out: int, ch_out: int, sc: float) -> tuple[int, int, int, int, int]:
    """Computes clamped 1:1 Square PIP geometry (px, py, outer, inner, border) inside safe canvas margins."""
    game_rect = compute_full_game_rect(o, cw_out, ch_out)
    border = max(0, int(round(o["border"] * sc)))
    if game_rect is not None:
        gx, gy, gw, gh = game_rect
        fg_bottom = gy + gh
        max_in_game = max(140, int(round(gh * 0.44 / 2)) * 2)
        outer = max(140, min(max_in_game, int(round(o["pip_size"] * 0.72 * sc / 2)) * 2))
        inner = max(120, ((outer - 2 * border) // 2) * 2)
        outer = inner + 2 * border

        pad_x = max(14, int(round(18 * sc)))
        pad_y = max(14, int(round(18 * sc)))
        ppos = o.get("pip_pos", "bl")
        if ppos == "custom" or o["pip_x"] >= 0 or o["pip_y"] >= 0:
            raw_x = int(round(o["pip_x"] * sc)) if o["pip_x"] >= 0 else (gx + pad_x)
            raw_y = int(round(o["pip_y"] * sc)) if o["pip_y"] >= 0 else (fg_bottom - outer - pad_y)
            px = max(12, min(cw_out - outer - 12, raw_x))
            py = max(16, min(ch_out - outer - 16, raw_y)) if o["pip_y"] >= 0 else max(gy + 10, min(fg_bottom - outer - 10, raw_y))
            return px, py, outer, inner, border
        if ppos == "br":
            raw_x, raw_y = cw_out - outer - pad_x, fg_bottom - outer - pad_y
        elif ppos == "tl":
            raw_x, raw_y = gx + pad_x, gy + pad_y
        elif ppos == "tr":
            raw_x, raw_y = cw_out - outer - pad_x, gy + pad_y
        else:  # "bl" default: bottom-left INSIDE the main gameplay frame
            raw_x, raw_y = gx + pad_x, fg_bottom - outer - pad_y

        px = max(12, min(cw_out - outer - 12, raw_x))
        py = max(gy + 10, min(fg_bottom - outer - 10, raw_y))
        return px, py, outer, inner, border

    outer = max(140, min(cw_out - 48, int(round(o["pip_size"] * sc / 2)) * 2))
    inner = max(120, ((outer - 2 * border) // 2) * 2)
    outer = inner + 2 * border

    safe_mx = max(20, int(round(32 * sc)))
    safe_my_top = max(24, int(round(115 * sc))) if ch_out > cw_out else max(20, int(round(28 * sc)))
    safe_my_bot = max(24, int(round(145 * sc))) if ch_out > cw_out else max(20, int(round(32 * sc)))

    ppos = o.get("pip_pos", "bl")
    if ppos == "custom" or o["pip_x"] >= 0 or o["pip_y"] >= 0:
        raw_x = int(round(o["pip_x"] * sc)) if o["pip_x"] >= 0 else safe_mx
        raw_y = int(round(o["pip_y"] * sc)) if o["pip_y"] >= 0 else (ch_out - outer - safe_my_bot)
    elif ppos == "br":
        raw_x, raw_y = cw_out - outer - safe_mx, ch_out - outer - safe_my_bot
    elif ppos == "tl":
        raw_x, raw_y = safe_mx, safe_my_top
    elif ppos == "tr":
        raw_x, raw_y = cw_out - outer - safe_mx, safe_my_top
    else:  # "bl" default Bottom-Left
        raw_x, raw_y = safe_mx, ch_out - outer - safe_my_bot

    px = max(16, min(cw_out - outer - 16, raw_x))
    py = max(16, min(ch_out - outer - 16, raw_y))
    return px, py, outer, inner, border


def _norm_cams_arg(cam) -> list[list[float]]:
    if not cam:
        return []
    if isinstance(cam, (list, tuple)) and len(cam) == 4 and all(isinstance(v, (int, float)) for v in cam):
        return [[float(v) for v in cam]]
    out: list[list[float]] = []
    if isinstance(cam, (list, tuple)):
        for c in cam:
            if isinstance(c, (list, tuple)) and len(c) == 4 and all(isinstance(v, (int, float)) for v in c):
                out.append([float(v) for v in c])
    return out


def compute_multi_pip_rects(o: dict, cw_out: int, ch_out: int, sc: float, n_cams: int) -> list[tuple[int, int, int, int, int]]:
    """Computes N non-overlapping rounded 1:1 PIP rects along the safe edge for multi-facecam renders."""
    if n_cams <= 1:
        return [compute_pip_rect(o, cw_out, ch_out, sc)]
    game_rect = compute_full_game_rect(o, cw_out, ch_out)
    border = max(0, int(round(o["border"] * sc)))
    gap = max(12, int(round(16 * sc)))
    ppos = o.get("pip_pos", "bl")

    if game_rect is not None:
        gx, gy, gw, gh = game_rect
        fg_bottom = gy + gh
        pad_x = max(14, int(round(18 * sc)))
        pad_y = max(12, int(round(14 * sc)))
        max_each = max(96, int((gw - pad_x * 2 - gap * (n_cams - 1)) // n_cams))
        max_in_game = max(100, int(round(gh * 0.40 / 2)) * 2)
        outer = max(96, min(max_each, max_in_game, int(round(o["pip_size"] * 0.66 * sc / 2)) * 2))
        inner = max(80, ((outer - 2 * border) // 2) * 2)
        outer = inner + 2 * border
        row_y = (gy + pad_y) if ppos in ("tl", "tr") else (fg_bottom - outer - pad_y)
        row_y = max(gy + 8, min(fg_bottom - outer - 8, row_y))
        if n_cams == 2:
            xs = [gx + pad_x, cw_out - pad_x - outer]
        else:
            tot_w = n_cams * outer + (n_cams - 1) * gap
            x0 = gx + max(pad_x, (gw - tot_w) // 2)
            xs = [max(10, min(cw_out - outer - 10, x0 + i * (outer + gap))) for i in range(n_cams)]
        return [(x, row_y, outer, inner, border) for x in xs]

    safe_mx = max(18, int(round(24 * sc)))
    safe_my_top = max(24, int(round(115 * sc))) if ch_out > cw_out else max(20, int(round(28 * sc)))
    safe_my_bot = max(24, int(round(145 * sc))) if ch_out > cw_out else max(20, int(round(32 * sc)))
    max_each = max(96, int((cw_out - safe_mx * 2 - gap * (n_cams - 1)) // n_cams))
    outer = max(96, min(max_each, int(round(o["pip_size"] * 0.85 * sc / 2)) * 2))
    inner = max(80, ((outer - 2 * border) // 2) * 2)
    outer = inner + 2 * border
    row_y = safe_my_top if ppos in ("tl", "tr") else (ch_out - outer - safe_my_bot)
    row_y = max(16, min(ch_out - outer - 16, row_y))
    if n_cams == 2:
        xs = [safe_mx, cw_out - safe_mx - outer]
    else:
        tot_w = n_cams * outer + (n_cams - 1) * gap
        x0 = max(safe_mx, (cw_out - tot_w) // 2)
        xs = [max(12, min(cw_out - outer - 12, x0 + i * (outer + gap))) for i in range(n_cams)]
    return [(x, row_y, outer, inner, border) for x in xs]


def resolve_active_logo(branding_cfg: dict | None = None, logo_override=None) -> tuple[str | None, dict]:
    """Resolves the active watermark source path and style dict without ever modifying D:\\ReelvynARC\\logo.png."""
    saved = CFG_STORE.load()["branding"] if CFG_STORE is not None else dict(DEFAULT_SETTINGS["branding"])
    cfg = dict(saved)
    if isinstance(branding_cfg, dict):
        cfg.update({k: v for k, v in branding_cfg.items() if v is not None})

    # Support legacy explicit tuple (pos, width) override used in some callers
    if isinstance(logo_override, (tuple, list)) and len(logo_override) >= 2:
        pos, w = logo_override[0], int(logo_override[1])
        if pos == "off":
            return None, cfg
        cfg["logo_pos"] = pos if pos in ("tr", "tl", "br", "bl") else "tr"
        cfg["logo_w"] = w
        if cfg.get("branding_mode") == "none":
            cfg["branding_mode"] = "reelvyn"
    elif logo_override is False:
        return None, cfg

    mode = cfg.get("branding_mode", "reelvyn")
    if mode == "none" or cfg.get("logo_pos") == "off":
        return None, cfg
    if mode == "custom":
        cname = os.path.basename(str(cfg.get("custom_logo_file", "") or "")).strip()
        if cname and CUSTOM_LOGOS:
            cpath = os.path.join(CUSTOM_LOGOS, cname)
            if os.path.isfile(cpath):
                return cpath, cfg
    if LOGO and os.path.isfile(LOGO):
        return LOGO, cfg
    return None, cfg


def prepare_watermark_png(
    src_path: str,
    bcfg: dict,
    cw_out: int,
    ch_out: int,
    sc: float,
    pip_rect: tuple[int, int, int, int] | None = None,
) -> tuple[str, int, int, int, int] | None:
    """Renders an anti-aliased RGBA watermark PNG (preserving PNG alpha + optional contrast backdrop)
    and returns (png_path, lx, ly, wm_w, wm_h)."""
    if not src_path or not os.path.isfile(src_path):
        return None
    img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)

    lw = max(72, min(int(cw_out * 0.44), int(round(int(bcfg.get("logo_w", 270)) * sc))))
    ih, iw = img.shape[:2]
    lh = max(12, int(round(ih * (lw / max(1, iw)))))
    resized = cv2.resize(img, (lw, lh), interpolation=cv2.INTER_AREA)

    op = max(0.15, min(1.0, float(bcfg.get("logo_opacity", 0.95))))
    contrast = bool(bcfg.get("logo_contrast", True))
    pad = max(8, int(round(11 * sc))) if contrast else 0
    out_w, out_h = lw + 2 * pad, lh + 2 * pad

    if contrast:
        pill_mask = _draw_rounded_rect_mask(out_w, out_h, max(10, int(round(14 * sc))))
        bg = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        bg[:, :, 0] = 18
        bg[:, :, 1] = 15
        bg[:, :, 2] = 24
        bg[:, :, 3] = np.clip(pill_mask.astype(np.float32) * (0.46 * op), 0, 255).astype(np.uint8)

        fg_a = (resized[:, :, 3].astype(np.float32) / 255.0) * op
        roi = bg[pad:pad + lh, pad:pad + lw].astype(np.float32)
        bg_a = roi[:, :, 3] / 255.0
        out_a = fg_a + bg_a * (1.0 - fg_a)
        safe_a = np.where(out_a > 1e-4, out_a, 1.0)
        for ch_i in range(3):
            roi[:, :, ch_i] = (resized[:, :, ch_i].astype(np.float32) * fg_a + roi[:, :, ch_i] * bg_a * (1.0 - fg_a)) / safe_a
        roi[:, :, 3] = np.clip(out_a * 255.0, 0, 255)
        bg[pad:pad + lh, pad:pad + lw] = np.clip(roi, 0, 255).astype(np.uint8)
        final_rgba = bg
    else:
        resized[:, :, 3] = np.clip(resized[:, :, 3].astype(np.float32) * op, 0, 255).astype(np.uint8)
        final_rgba = resized

    os.makedirs(MASKS_DIR or TEMP, exist_ok=True)
    mtime = int(os.path.getmtime(src_path) * 1000)
    key = f"{os.path.basename(src_path)}_{mtime}_{lw}_{op:.2f}_{int(contrast)}_{cw_out}x{ch_out}"
    wm_hash = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    wm_path = os.path.join(MASKS_DIR or TEMP, f"wm_{wm_hash}.png")
    if not os.path.isfile(wm_path):
        cv2.imwrite(wm_path, final_rgba)

    mx = max(8, int(round(int(bcfg.get("logo_mx", 28)) * sc)))
    my = max(8, int(round(int(bcfg.get("logo_my", 28)) * sc)))
    lpos = bcfg.get("logo_pos", "tr")
    bot_safe = my if lpos in ("tr", "tl") else max(my, int(round(120 * sc)) if ch_out > cw_out else my)
    if lpos == "tl":
        lx, ly = mx, my
    elif lpos == "br":
        lx, ly = cw_out - out_w - mx, ch_out - out_h - bot_safe
    elif lpos == "bl":
        lx, ly = mx, ch_out - out_h - bot_safe
    else:  # "tr" default
        lx, ly = cw_out - out_w - mx, my
    lx = max(8, min(cw_out - out_w - 8, lx))
    ly = max(8, min(ch_out - out_h - 8, ly))
    return wm_path, lx, ly, out_w, out_h


def _portrait_bg_crop(
    cw_out: int, ch_out: int, cam: list[float] | None, bg_x_norm: float | None,
    in_pad: str = "g", out_pad: str = "bg",
) -> str:
    """Builds a gameplay-only 9:16 / 4:5 crop from `[in_pad]`, shifted cleanly away from any corner facecam."""
    bg_w = f"min(iw,trunc(ih*{cw_out}/{ch_out}/2)*2)"
    bg_h = f"min(ih,trunc(iw*{ch_out}/{cw_out}/2)*2)"
    if bg_x_norm is not None:
        x_expr = f"min(iw-ow,max(0,iw*{float(bg_x_norm):.4f}))"
    elif cam:
        x, _, w, _ = [float(v) for v in cam]
        cam_cx = x + min(w, 1.0 - x) * 0.5
        if cam_cx >= 0.55:
            safe_r = min(0.57, x - 0.06)
            x_expr = f"max(0,min((iw-ow)*0.5,iw*{safe_r:.4f}-ow))"
        elif cam_cx <= 0.45:
            safe_l = max(0.43, x + min(w, 1.0 - x) + 0.06)
            x_expr = f"min(iw-ow,max((iw-ow)*0.5,iw*{safe_l:.4f}))"
        else:
            x_expr = "(iw-ow)/2"
    else:
        x_expr = "(iw-ow)/2"
    return f"[{in_pad}]crop='{bg_w}':'{bg_h}':'{x_expr}':'(ih-oh)/2',scale={cw_out}:{ch_out},setsar=1[{out_pad}]"


def _dynamic_zoom_shake_chain(target_w: int, target_h: int, nz: float, rz: float, E: str) -> str:
    """Center-locked per-frame dynamic zoom with subtle envelope-gated clamped camera shake."""
    z_expr = f"({nz:.3f}+({rz:.3f}-{nz:.3f})*{E})"
    sw_e = f"trunc(max({target_w},{target_w}*{z_expr})/2)*2"
    sh_e = f"trunc(max({target_h},{target_h}*{z_expr})/2)*2"
    amp_x = round(max(2.0, min(6.0, target_w * 0.012)), 2)
    amp_y = round(max(1.8, min(5.0, target_h * 0.010)), 2)
    sx = f"({amp_x}*{E}*(0.65*sin(2*PI*8.5*t)+0.35*sin(2*PI*13.7*t)))"
    sy = f"({amp_y}*{E}*(0.65*cos(2*PI*7.1*t)+0.35*sin(2*PI*11.3*t)))"
    ox = f"max(0,min({sw_e}-{target_w},({sw_e}-{target_w})/2+{sx}))"
    oy = f"max(0,min({sh_e}-{target_h},({sh_e}-{target_h})/2+{sy}))"
    return f"scale=w='{sw_e}':h='{sh_e}':eval=frame,crop={target_w}:{target_h}:'{ox}':'{oy}'"


def _blurred_full_gameplay_bg(
    cw_out: int, ch_out: int, sc: float, cam: list[float] | None, bg_x_norm: float | None,
    o: dict | None = None, ivs: list | None = None, inplace_cam: list[float] | None = None,
    src_dims: tuple[int, int] | None = None, hide_expr: str = "",
) -> str:
    """Composes full proportional uncropped video cleanly onto a solid dark matte canvas `[bg]`
    (no blurred vertical fill and no in-place reaction zoom overlay patches)."""
    return (
        f"[gf]scale={cw_out}:{ch_out}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,"
        f"pad={cw_out}:{ch_out}:(ow-iw)/2:(oh-ih)/2:color=0x080A10,setsar=1[bg]"
    )


def build_vf(
    cam, logo, ass_name, opts, ivs, branding_cfg=None, bg_x_norm=None, hide_pip_ivs=None,
    inplace_cam=None, src_dims=None,
):
    """Builds the unified filtergraph for both Preview and Final Render:
    - `pos='full'` (Default): Full Gameplay (No Crop) proportionally scaled onto blurred enlarged vertical fill + optional single 1:1 BL Square PIP inside gameplay when source has no existing facecam.
    - `pos='sq'`: Fill Screen (Crop) over facecam-free gameplay + 1:1 Rounded Square PIP.
    - `pos='split'`: 9:16 Split-Screen (38% Cam / 62% Game) or Classic Floating PIP (`tl` / `tc`).
    - Official Reelvyn ARC watermark (1.5x default size, top-right) or Custom Uploaded Logo.
    - Safe-zone ASS Captions & Streamer Name badge.
    Returns: (vf, out_pad, cw_out, ch_out, split_y, pip_rect, logo_rect, extra_inputs)
    """
    o = norm_opts(opts)
    base_p = 1080 if o["res"] == "1080p" else 720
    sc = base_p / 1080.0

    if o["aspect"] == "9:16":
        cw_out, ch_out = base_p, int(round(base_p * 16 / 9 / 2)) * 2
    elif o["aspect"] == "4:5":
        cw_out, ch_out = base_p, int(round(base_p * 5 / 4 / 2)) * 2
    elif o["aspect"] == "1:1":
        cw_out = ch_out = base_p
    else:
        cw_out, ch_out = int(round(base_p * 16 / 9 / 2)) * 2, base_p

    split_y = 0
    pip_rect = None
    extra_inputs: list[str] = []
    next_in = 1
    hide_expr = ""
    if hide_pip_ivs:
        terms = [f"between(t,{float(a):.2f},{float(b):.2f})" for a, b in hide_pip_ivs]
        if terms:
            hide_expr = f":enable='not({'+'.join(terms)})'"

    cam_list = _norm_cams_arg(cam)
    cam_single = cam_list[0] if cam_list else None
    n_cams = len(cam_list)

    if o["pos"] in ("full", "sq"):
        # Background preparation: Full Frame (Clean Matte, No Crop) or Fill Screen (Crop)
        if o["pos"] == "full":
            bg_chain = _blurred_full_gameplay_bg(
                cw_out, ch_out, sc, cam_single, bg_x_norm,
                o=o, ivs=[], inplace_cam=None, src_dims=src_dims, hide_expr=hide_expr,
            )
            if n_cams <= 1:
                split_src = f"[0:v]setpts=PTS-STARTPTS,split={'2[gf][c]' if cam_single else '1[gf]'};{bg_chain};"
            else:
                c_pads = "".join(f"[c{i}]" for i in range(n_cams))
                split_src = f"[0:v]setpts=PTS-STARTPTS,split={1 + n_cams}[gf]{c_pads};{bg_chain};"
        else:
            if ch_out > cw_out:
                bg_chain = _portrait_bg_crop(cw_out, ch_out, cam_single, bg_x_norm)
            else:
                bg_chain = f"[g]scale={cw_out}:{ch_out}:force_original_aspect_ratio=increase,crop={cw_out}:{ch_out},setsar=1[bg]"
            if n_cams <= 1:
                split_src = f"[0:v]setpts=PTS-STARTPTS,split={'2[g][c]' if cam_single else '1[g]'};{bg_chain};"
            else:
                c_pads = "".join(f"[c{i}]" for i in range(n_cams))
                split_src = f"[0:v]setpts=PTS-STARTPTS,split={1 + n_cams}[g]{c_pads};{bg_chain};"

        if n_cams == 1:
            # 1:1 Rounded Square PIP (default Bottom-Left) with zero stretch and strictly contained reaction zoom
            x, y, w, h = cam_single
            w, h = min(w, 1.0 - x), min(h, 1.0 - y)
            fcx, fcy = x + w * 0.50, y + h * 0.50

            px, py, outer, inner, border = compute_pip_rect(o, cw_out, ch_out, sc)
            pip_rect = (px, py, outer, outer)
            mask_p, frame_p, inner = ensure_pip_masks(outer, border)

            sq_side = f"trunc(min(iw,min(ih,max(iw*{w:.4f},ih*{h:.4f})))/2)*2"
            cam_scale = f"scale={inner}:{inner}:flags=lanczos"

            mask_idx = next_in
            extra_inputs.append(mask_p)
            next_in += 1

            vf = (
                f"{split_src}"
                f"[c]crop='{sq_side}':'{sq_side}':'min(iw-ow,max(0,iw*{fcx:.4f}-ow/2))':'min(ih-oh,max(0,ih*{fcy:.4f}-oh/2))',"
                f"setsar=1,{cam_scale},format=rgba[cz];"
                f"[{mask_idx}:v]format=gray[mg];"
                f"[cz][mg]alphamerge=eof_action=repeat:shortest=0[cz_r];"
            )
            if border > 0:
                frame_idx = next_in
                extra_inputs.append(frame_p)
                next_in += 1
                vf += (
                    f"[bg][{frame_idx}:v]overlay=x={px}:y={py}:eof_action=repeat:format=auto{hide_expr}[bg_f];"
                    f"[bg_f][cz_r]overlay=x={px + border}:y={py + border}:eof_action=repeat:format=auto{hide_expr}[v0]"
                )
            else:
                vf += f"[bg][cz_r]overlay=x={px}:y={py}:eof_action=repeat:format=auto{hide_expr}[v0]"
        elif n_cams >= 2:
            rects = compute_multi_pip_rects(o, cw_out, ch_out, sc, n_cams)
            _, _, outer, inner, border = rects[0]
            pip_rect = rects[0][:4]
            mask_p, frame_p, inner = ensure_pip_masks(outer, border)
            cam_scale = f"scale={inner}:{inner}:flags=lanczos"
            mask_idx = next_in
            extra_inputs.append(mask_p)
            next_in += 1
            mg_pads = "".join(f"[mg{i}]" for i in range(n_cams))
            parts = [f"[{mask_idx}:v]format=gray,split={n_cams}{mg_pads}"]
            if border > 0:
                frame_idx = next_in
                extra_inputs.append(frame_p)
                next_in += 1
                fr_pads = "".join(f"[fr{i}]" for i in range(n_cams))
                parts.append(f"[{frame_idx}:v]split={n_cams}{fr_pads}")

            cur_bg = "bg"
            for i, (cb_i, rect_i) in enumerate(zip(cam_list, rects)):
                px_i, py_i, _, _, _ = rect_i
                x_i, y_i, w_i, h_i = cb_i
                w_i, h_i = min(w_i, 1.0 - x_i), min(h_i, 1.0 - y_i)
                fcx_i, fcy_i = x_i + w_i * 0.50, y_i + h_i * 0.50
                sq_side = f"trunc(min(iw,min(ih,max(iw*{w_i:.4f},ih*{h_i:.4f})))/2)*2"
                parts.append(
                    f"[c{i}]crop='{sq_side}':'{sq_side}':'min(iw-ow,max(0,iw*{fcx_i:.4f}-ow/2))':'min(ih-oh,max(0,ih*{fcy_i:.4f}-oh/2))',"
                    f"setsar=1,{cam_scale},format=rgba[cz{i}]"
                )
                parts.append(f"[cz{i}][mg{i}]alphamerge=eof_action=repeat:shortest=0[czr{i}]")
                out_tag = "v0" if i == n_cams - 1 else f"bg_m{i}"
                if border > 0:
                    parts.append(f"[{cur_bg}][fr{i}]overlay=x={px_i}:y={py_i}:eof_action=repeat:format=auto{hide_expr}[bg_f{i}]")
                    parts.append(f"[bg_f{i}][czr{i}]overlay=x={px_i + border}:y={py_i + border}:eof_action=repeat:format=auto{hide_expr}[{out_tag}]")
                else:
                    parts.append(f"[{cur_bg}][czr{i}]overlay=x={px_i}:y={py_i}:eof_action=repeat:format=auto{hide_expr}[{out_tag}]")
                cur_bg = out_tag
            vf = split_src + ";".join(parts)
        else:
            vf = f"{split_src}[bg]null[v0]"

    elif n_cams == 1 and o["aspect"] == "9:16" and o["pos"] == "split":
        x, y, w, h = cam_single
        w, h = min(w, 1.0 - x), min(h, 1.0 - y)
        cam_h = int(round(ch_out * 0.38 / 2)) * 2
        game_h = ch_out - cam_h
        split_y = cam_h
        gx_bias = 0.56 if x < 0.25 else (0.44 if x + w > 0.75 else 0.50)
        bar_h = max(2, int(round(4 * sc)))
        vf = (
            f"[0:v]setpts=PTS-STARTPTS,split=2[g][c];"
            f"[c]crop='min(iw,max(2,trunc(iw*{w:.4f}/2)*2))':'min(ih,max(2,trunc(ih*{h:.4f}/2)*2))':"
            f"'min(iw-2,max(0,iw*{x:.4f}))':'min(ih-2,max(0,ih*{y:.4f}))',"
            f"scale={cw_out}:{cam_h}:force_original_aspect_ratio=increase,crop={cw_out}:{cam_h},setsar=1[cf];"
        )
        vf += "[cf]null[cam];"
        vf += (
            f"[g]scale={cw_out}:{game_h}:force_original_aspect_ratio=increase,"
            f"crop={cw_out}:{game_h}:'(iw-{cw_out})*{gx_bias:.2f}':'(ih-{game_h})*0.50',"
            f"drawbox=x=0:y=0:w=iw:h={bar_h}:color={PINK}:t=fill,setsar=1[gm];"
            f"[cam][gm]vstack=inputs=2[v0]"
        )
    elif n_cams >= 2 and o["aspect"] == "9:16" and o["pos"] == "split":
        cam_h = int(round(ch_out * 0.38 / 2)) * 2
        game_h = ch_out - cam_h
        split_y = cam_h
        bar_h = max(2, int(round(4 * sc)))
        c_pads = "".join(f"[c{i}]" for i in range(n_cams))
        parts = [f"[0:v]setpts=PTS-STARTPTS,split={1 + n_cams}[g]{c_pads}"]
        base_tw = (cw_out // n_cams) // 2 * 2
        cam_tile_pads = []
        for i, cb_i in enumerate(cam_list):
            x_i, y_i, w_i, h_i = cb_i
            w_i, h_i = min(w_i, 1.0 - x_i), min(h_i, 1.0 - y_i)
            tw = (cw_out - base_tw * (n_cams - 1)) if i == n_cams - 1 else base_tw
            parts.append(
                f"[c{i}]crop='min(iw,max(2,trunc(iw*{w_i:.4f}/2)*2))':'min(ih,max(2,trunc(ih*{h_i:.4f}/2)*2))':"
                f"'min(iw-2,max(0,iw*{x_i:.4f}))':'min(ih-2,max(0,ih*{y_i:.4f}))',"
                f"scale={tw}:{cam_h}:force_original_aspect_ratio=increase,crop={tw}:{cam_h},setsar=1[cam{i}]"
            )
            cam_tile_pads.append(f"[cam{i}]")
        parts.append(f"{''.join(cam_tile_pads)}hstack=inputs={n_cams}[cam]")
        parts.append(
            f"[g]scale={cw_out}:{game_h}:force_original_aspect_ratio=increase,"
            f"crop={cw_out}:{game_h}:'(iw-{cw_out})*0.50':'(ih-{game_h})*0.50',"
            f"drawbox=x=0:y=0:w=iw:h={bar_h}:color={PINK}:t=fill,setsar=1[gm]"
        )
        parts.append("[cam][gm]vstack=inputs=2[v0]")
        vf = ";".join(parts)
    else:
        if o["aspect"] == "9:16":
            bg = _portrait_bg_crop(cw_out, ch_out, cam_single, bg_x_norm)
            cam_k, oy = 1.0, int(round(96 * sc))
        elif o["aspect"] == "4:5":
            bg = _portrait_bg_crop(cw_out, ch_out, cam_single, bg_x_norm)
            cam_k, oy = 0.90, int(round(56 * sc))
        elif o["aspect"] == "1:1":
            bg = f"[g]crop='min(iw,ih)':'min(iw,ih)',scale={cw_out}:{ch_out},setsar=1[bg]"
            cam_k, oy = 0.82, int(round(32 * sc))
        else:
            bg = f"[g]scale={cw_out}:{ch_out}:force_original_aspect_ratio=increase,crop={cw_out}:{ch_out},setsar=1[bg]"
            cam_k, oy = 0.65, int(round(26 * sc))

        if n_cams == 1:
            x, y, w, h = cam_single
            w, h = min(w, 1.0 - x), min(h, 1.0 - y)
            b = max(0, int(round(o["border"] * sc)))
            nw_s = max(80, int(round(o["nw"] * sc * cam_k / 2)) * 2)
            full = max(nw_s, int(round(o["rw"] * sc * cam_k / 2)) * 2)
            inner = max(2, (full - 2 * b) // 2 * 2)
            vf = (
                f"[0:v]setpts=PTS-STARTPTS,split=2[g][c];{bg};"
                f"[c]crop='min(iw,max(2,trunc(iw*{w:.4f}/2)*2))':'min(ih,max(2,trunc(ih*{h:.4f}/2)*2))':"
                f"'min(iw-2,max(0,iw*{x:.4f}))':'min(ih-2,max(0,ih*{y:.4f}))',scale={inner}:-2,"
                f"pad=iw+{2*b}:ih+{2*b}:{b}:{b}:color={PINK},setsar=1[cf];"
            )
            pos_pip = "tc" if o["pos"] == "tc" else "tl"
            vf += f"[cf]scale={nw_s}:-2[cam];"
            ox = "(W-w)/2" if pos_pip == "tc" else "30"
            vf += f"[bg][cam]overlay=x='{ox}':y={oy}{hide_expr}[v0]"
        elif n_cams >= 2:
            b = max(0, int(round(o["border"] * sc)))
            gap = max(12, int(round(16 * sc)))
            margin = max(20, int(round(28 * sc)))
            max_tile = max(96, int((cw_out - margin * 2 - gap * (n_cams - 1)) // n_cams // 2) * 2)
            nw_s = min(max_tile, max(80, int(round(o["nw"] * 0.72 * sc * cam_k / 2)) * 2))
            full = min(max_tile, max(nw_s, int(round(o["rw"] * 0.72 * sc * cam_k / 2)) * 2))
            inner = max(48, (full - 2 * b) // 2 * 2)
            c_pads = "".join(f"[c{i}]" for i in range(n_cams))
            parts = [f"[0:v]setpts=PTS-STARTPTS,split={1 + n_cams}[g]{c_pads}", bg]
            tot_w = n_cams * full + (n_cams - 1) * gap
            x0 = max(margin, (cw_out - tot_w) // 2)
            cur_bg = "bg"
            for i, cb_i in enumerate(cam_list):
                x_i, y_i, w_i, h_i = cb_i
                w_i, h_i = min(w_i, 1.0 - x_i), min(h_i, 1.0 - y_i)
                parts.append(
                    f"[c{i}]crop='min(iw,max(2,trunc(iw*{w_i:.4f}/2)*2))':'min(ih,max(2,trunc(ih*{h_i:.4f}/2)*2))':"
                    f"'min(iw-2,max(0,iw*{x_i:.4f}))':'min(ih-2,max(0,ih*{y_i:.4f}))',scale={inner}:{inner}:force_original_aspect_ratio=increase,crop={inner}:{inner},"
                    f"pad=iw+{2*b}:ih+{2*b}:{b}:{b}:color={PINK},setsar=1[cf{i}]"
                )
                parts.append(f"[cf{i}]scale={nw_s}:-2[cam{i}]")
                ox_i = x0 + i * (full + gap)
                out_tag = "v0" if i == n_cams - 1 else f"bg_t{i}"
                parts.append(f"[{cur_bg}][cam{i}]overlay=x={ox_i}:y={oy}{hide_expr}[{out_tag}]")
                cur_bg = out_tag
            vf = ";".join(parts)
        else:
            vf = f"[0:v]setpts=PTS-STARTPTS,split=1[g];{bg};[bg]null[v0]"

    cur = "v0"
    logo_rect = None
    src_logo, active_bcfg = resolve_active_logo(branding_cfg, logo_override=logo)
    if src_logo:
        wm_info = prepare_watermark_png(src_logo, active_bcfg, cw_out, ch_out, sc, pip_rect=pip_rect)
        if wm_info:
            wm_path, lx, ly, wm_w, wm_h = wm_info
            logo_idx = next_in
            extra_inputs.append(wm_path)
            next_in += 1
            logo_rect = (lx, ly, wm_w, wm_h)
            vf += f";[{cur}][{logo_idx}:v]overlay=x={lx}:y={ly}:eof_action=repeat:format=auto[v2]"
            cur = "v2"

    if ass_name:
        vf += f";[{cur}]ass={ass_name}[v1]"
        cur = "v1"
    vf += f";[{cur}]format=yuv420p[vout]"
    return vf, "vout", cw_out, ch_out, split_y, pip_rect, logo_rect, extra_inputs


def ffmpeg_selftest():
    global DYN_OK, QSV_OK, FFMPEG_VER
    try:
        rc, out, _ = capture(["ffmpeg", "-version"], 15)
        FFMPEG_VER = out.decode(errors="ignore").splitlines()[0]
    except Exception:
        FFMPEG_VER = "unknown"
    DYN_OK = True
    vf, cur, _, _, _, _, _, extra_inputs = build_vf([0.7, 0.7, 0.25, 0.25], False, None, DEFAULT_OPTS, [(0.2, 0.8)])
    in_args = []
    for ep in extra_inputs:
        in_args += ["-i", ep]
    try:
        rc, _, _ = capture(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10:duration=1"]
            + in_args
            + ["-filter_complex", vf, "-map", f"[{cur}]", "-frames:v", "8", "-f", "null", "-"],
            60,
        )
        DYN_OK = (rc == 0)
    except Exception:
        DYN_OK = False

    # Probe Intel QuickSync H.264 hardware encoder on integrated Intel UHD Graphics
    try:
        rc_q, _, _ = capture(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=1"]
            + in_args
            + ["-filter_complex", vf, "-map", f"[{cur}]", "-pix_fmt", "nv12", "-c:v", "h264_qsv",
               "-global_quality", "23", "-frames:v", "10", "-f", "null", "-"],
            30,
        )
        QSV_OK = (rc_q == 0)
    except Exception:
        QSV_OK = False
    S["metrics"]["encoder"] = "h264_qsv (Intel QuickSync)" if QSV_OK else "libx264 (CPU superfast)"


# ---------------- Fast Progress-Tracked Video Rendering ----------------
def _run_ffmpeg_with_progress(cmd: list[str], dur: float, cwd: str, progress_cb=None, timeout: float = RENDER_TIMEOUT):
    check_cancel()
    p = popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    err_chunks = []

    def _read_err():
        try:
            data = p.stderr.read()
            if data:
                err_chunks.append(data)
        except Exception:
            pass

    def _read_prog():
        try:
            for raw_line in iter(p.stdout.readline, b""):
                line = raw_line.decode(errors="ignore").strip()
                if line.startswith("out_time_us="):
                    try:
                        us = int(line.split("=", 1)[1])
                        pct = min(99.0, max(0.0, (us / (max(0.5, dur) * 1_000_000.0)) * 100.0))
                        if progress_cb:
                            progress_cb(pct)
                    except ValueError:
                        pass
        except Exception:
            pass

    te = threading.Thread(target=_read_err, daemon=True)
    tp = threading.Thread(target=_read_prog, daemon=True)
    te.start()
    tp.start()
    try:
        while True:
            try:
                rc = p.wait(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                pass
            if S.get("cancel"):
                kill_tree(p)
                _close_proc_pipes(p)
                raise Cancelled()
            if time.time() - t0 > timeout:
                kill_tree(p)
                _close_proc_pipes(p)
                raise RuntimeError(f"FFmpeg timeout ({timeout}s)")
        te.join(timeout=2)
        tp.join(timeout=2)
    finally:
        untrack(p)
    check_cancel()
    if rc:
        emsg = b"".join(err_chunks).decode(errors="ignore").strip()[-240:]
        raise RuntimeError(f"FFmpeg exit {rc}: {emsg}")


def cut(video, start, dur, outname, cam, segs=None, head=0.0, captions=False, streamer_name="",
        logo=None, opts=None, ivs=None, work_tag="00", progress_cb=None, branding_cfg=None):
    o = norm_opts(opts)
    need_ass = bool((captions and segs) or (streamer_name and streamer_name.strip()))
    ass_basename = f"sub_{work_tag}.ass" if need_ass else None
    bounds = (
        analyze_clip_facecam_bounds(video, start, dur, cam, MODELS, o["aspect"], cancel_cb=check_cancel)
        if (cam and o["pos"] in ("full", "sq", "tl", "tc"))
        else {"bg_x_norm": None, "hide_pip_ivs": [], "has_source_facecam": False, "src_w": 0, "src_h": 0}
    )
    effective_cam = cam
    src_dims = (int(bounds.get("src_w") or 0), int(bounds.get("src_h") or 0))
    cam_cnt = len(_norm_cams_arg(cam))
    if o["pos"] == "full" and cam_cnt >= 1:
        if bounds.get("has_source_facecam", False) or S.get("cam_fallback", False):
            effective_cam = None
            log("   [Full Frame: clean uncropped source video on dark matte canvas]")
        else:
            log(f"   [Full Frame: enabled {cam_cnt}x 1:1 Square PIP]")
    vf, cur, cw_out, ch_out, split_y, pip_rect, logo_rect, extra_inputs = build_vf(
        effective_cam, logo, ass_basename, o, [], branding_cfg=branding_cfg,
        bg_x_norm=bounds.get("bg_x_norm"), hide_pip_ivs=bounds.get("hide_pip_ivs"),
        inplace_cam=None, src_dims=src_dims,
    )

    if need_ass:
        ass_full = os.path.join(TEMP, ass_basename)
        write_rich_ass(
            segs=segs or [], head=head, dur=dur, ass_path=ass_full,
            cw=cw_out, ch=ch_out, cap_style=o["cap_style"],
            captions_on=captions, streamer_name=streamer_name, split_y=split_y,
            pip_rect=pip_rect, logo_rect=logo_rect,
            game_rect=compute_full_game_rect(o, cw_out, ch_out),
        )

    fade_out_st = max(0.05, dur - 0.16)
    af = f"asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.16"

    def _make_cmd(use_qsv: bool):
        c = [
            "ffmpeg", "-y", "-v", "error", "-progress", "pipe:1", "-nostats",
            "-threads", "3", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", os.path.abspath(video),
        ]
        for ep in extra_inputs:
            c += ["-i", os.path.abspath(ep)]
        c += ["-filter_complex", vf, "-filter_threads", "3", "-map", f"[{cur}]", "-map", "0:a?", "-af", af]
        if use_qsv:
            c += ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "23", "-look_ahead", "0", "-pix_fmt", "nv12"]
        else:
            c += ["-c:v", "libx264", "-preset", "superfast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "4"]
        c += [
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k", "-t", f"{dur:.2f}",
            "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", os.path.abspath(outname),
        ]
        return c

    try:
        if QSV_OK:
            try:
                _run_ffmpeg_with_progress(_make_cmd(True), dur, TEMP, progress_cb)
                return
            except Cancelled:
                raise
            except Exception as qsv_err:
                log(f"   [QSV fallback -> libx264: {qsv_err}]")
                if os.path.exists(outname):
                    try:
                        os.remove(outname)
                    except OSError:
                        pass
        _run_ffmpeg_with_progress(_make_cmd(False), dur, TEMP, progress_cb)
    except BaseException:
        _remove_file_retry(outname)
        raise
    finally:
        if need_ass:
            _remove_file_retry(os.path.join(TEMP, ass_basename))


def render_preview(p, cam, opts, logo, state, streamer_name="", branding_cfg=None):
    """Instant 1-frame preview rendered through the exact same filtergraph as final Shorts."""
    o = norm_opts(opts)
    dur = float(p.get("dur") or S["len"])
    seek_t = float(p["off"]) + min(1.0, dur * 0.15)
    sample_cap = [{"start": 0.0, "end": 2.0, "text": "Wait what just happened?!"}]
    ass_name = f"pv_{state}.ass"
    bounds = (
        analyze_clip_facecam_bounds(p["seg"], p["off"], dur, cam, MODELS, o["aspect"], cancel_cb=check_cancel)
        if (cam and o["pos"] in ("full", "sq", "tl", "tc"))
        else {"bg_x_norm": None, "hide_pip_ivs": [], "has_source_facecam": False, "src_w": 0, "src_h": 0}
    )
    has_src_cam = bool(
        o["pos"] == "full" and _norm_cams_arg(cam)
        and (bounds.get("has_source_facecam", False) or S.get("cam_fallback", False))
    )
    pv_cam = None if has_src_cam else cam
    pv_dims = (int(bounds.get("src_w") or 0), int(bounds.get("src_h") or 0))
    vf, cur, cw_out, ch_out, split_y, pip_rect, logo_rect, extra_inputs = build_vf(
        pv_cam, logo, ass_name, o, [], branding_cfg=branding_cfg,
        bg_x_norm=bounds.get("bg_x_norm"), hide_pip_ivs=None,
        inplace_cam=None, src_dims=pv_dims,
    )
    write_rich_ass(
        sample_cap, 0.0, 2.0, os.path.join(TEMP, ass_name), cw_out, ch_out,
        o["cap_style"], True, streamer_name, split_y, pip_rect=pip_rect, logo_rect=logo_rect,
        game_rect=compute_full_game_rect(o, cw_out, ch_out),
    )
    out = os.path.join(TEMP, f"preview_{state}.png")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{seek_t:.2f}", "-i", os.path.abspath(p["seg"])]
    for ep in extra_inputs:
        cmd += ["-i", os.path.abspath(ep)]
    cmd += ["-filter_complex", vf, "-map", f"[{cur}]", "-frames:v", "1", out]
    try:
        run(cmd, cwd=TEMP, timeout=60)
    finally:
        try:
            os.remove(os.path.join(TEMP, ass_name))
        except OSError:
            pass
    return out


def slug(s):
    s = re.sub(r"[^A-Za-z0-9]+", "-", s or "").strip("-")[:28]
    return s or "video"


def unique(path):
    if not os.path.exists(path):
        return path
    b, e = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{b}_{k}{e}"):
        k += 1
    return f"{b}_{k}{e}"


# ---------------- Temp & Segment Lifecycle ----------------
def work_dir():
    os.makedirs(TEMP, exist_ok=True)
    return TEMP


def wipe_temp(keep_segments: bool = False, keep_previews: bool = False, keep_prefix: str = ""):
    if not os.path.isdir(TEMP):
        return
    pv_files = ("preview.jpg", "preview_normal.png", "preview_reaction.png")
    for f in os.listdir(TEMP):
        if keep_previews and f in pv_files:
            continue
        if keep_segments and (f.startswith("seg_") or f in pv_files):
            continue
        if keep_prefix and f.startswith(keep_prefix) and not f.endswith((".part", ".part.mp4", ".ytdl", ".temp")):
            continue
        pth = os.path.join(TEMP, f)
        try:
            shutil.rmtree(pth) if os.path.isdir(pth) else os.remove(pth)
        except OSError:
            pass


def cleanup_segments(keep_paths: set[str] | None = None, keep_prefix: str = ""):
    keep = {os.path.abspath(k) for k in (keep_paths or set()) if k}
    for p in S.get("peaks", []):
        seg_p = p.get("seg", "")
        if p.get("tmp") and seg_p and os.path.abspath(seg_p) not in keep and os.path.exists(seg_p):
            if keep_prefix and os.path.basename(seg_p).startswith(keep_prefix):
                continue
            try:
                os.remove(seg_p)
            except OSError:
                pass
    for f in os.listdir(TEMP) if os.path.isdir(TEMP) else []:
        if f.startswith("seg_") or f.endswith(".ass"):
            if keep_prefix and f.startswith(keep_prefix) and not f.endswith((".part", ".part.mp4", ".ytdl", ".temp")):
                continue
            fp = os.path.abspath(os.path.join(TEMP, f))
            if fp not in keep:
                try:
                    os.remove(fp)
                except OSError:
                    pass


def sync_batches_view(sess_state: dict):
    done = sess_state.get("completed_batches", {})
    cur_b = int(sess_state.get("current_batch", 1))
    batch_mode = bool(sess_state.get("batch_mode", False) or int(sess_state.get("total_batches", 1)) > 1)
    view = []
    for b in sess_state.get("batches", []):
        idx = b["index"]
        info = done.get(str(idx))
        st_lbl = "completed" if info else ("running" if idx == cur_b and S["state"] == "running" else "pending")
        view.append({
            "index": idx,
            "start": b["start"],
            "end": b["end"],
            "label": b["label"],
            "status": st_lbl,
            "clips_count": len(info.get("clips", [])) if info else 0,
        })
    S["batch_mode"] = batch_mode
    S["batches"] = view
    S["total_batches"] = len(view) or 1
    S["batch_num"] = cur_b
    cur_obj = next((x for x in view if x["index"] == cur_b), view[0] if view else None)
    if cur_obj:
        S["batch_range"] = f"{fmt_hms(cur_obj['start'])}–{fmt_hms(cur_obj['end'])}"


def _clip_filename(title: str, batch_mode: bool, batch_idx: int, clip_idx: int, ts_tag: str) -> str:
    if batch_mode:
        return f"ReelvynARC_{title}_B{batch_idx}_clip{clip_idx:02d}_{ts_tag}.mp4"
    return f"ReelvynARC_{title}_clip{clip_idx:02d}_{ts_tag}.mp4"


def _verify_disk_clips(clip_names: list[str]) -> list[str]:
    return [c for c in clip_names if os.path.isfile(os.path.join(OUT, c)) and os.path.getsize(os.path.join(OUT, c)) > 1000]


# ---------------- Core Batch Analysis & Rendering Pipeline ----------------
def _execute_render_stage(sel_ids: set[int], cam, captions: bool, credit: str, model_name: str,
                          logo, opts: dict, use_len: float, sess_state: dict | None, batch_idx: int,
                          branding_cfg: dict | None = None, is_retry: bool = False):
    """Executes Stages 10–13 (Caption generation, Video rendering, Export, Batch completion)
    with explicit failure tracking, verified disk export counts, retry support, and post-render cleanup."""
    t_render_0 = time.time()
    o = norm_opts(opts)
    bcfg = dict(branding_cfg or (CFG_STORE.load()["branding"] if CFG_STORE else DEFAULT_SETTINGS["branding"]))
    src_logo, _ = resolve_active_logo(bcfg, logo_override=logo)
    if logo is not None and logo is not False and not src_logo:
        log("WARNING: Selected watermark logo missing, rendering without watermark.")

    batch_mode = bool(S.get("batch_mode", False) or (sess_state and sess_state.get("batch_mode", False)))
    chosen = [p for p in S["peaks"] if p["i"] in sel_ids]
    if not chosen:
        raise RuntimeError("No valid candidate moments selected for rendering.")

    S["_last_render_args"] = {
        "cam": cam, "captions": captions, "credit": credit, "model_name": model_name,
        "logo": logo, "opts": o, "use_len": use_len, "branding_cfg": bcfg,
    }

    already_rendered = {}
    if sess_state and not is_retry:
        partial_renders = sess_state.get("partial_renders", {}).get(str(batch_idx), {})
        for k_id, cname in partial_renders.items():
            fp = os.path.join(OUT, cname)
            if os.path.isfile(fp) and os.path.getsize(fp) > 1000:
                already_rendered[int(k_id)] = cname

    if is_retry:
        base_clips = _verify_disk_clips(list(S.get("clips", [])))
        S["clips"] = base_clips
        req_total = max(len(base_clips) + len(chosen), int(S.get("export_summary", {}).get("requested", len(chosen))))
    else:
        S["clips"] = []
        req_total = len(chosen)

    S["failed_clips"] = []
    S["clips_target"] = len(chosen)
    S["clips_done"] = len(already_rendered)
    S["clip_pct"] = 0.0
    set_stage("Caption generation", 0, len(chosen), "clips", "captions")

    missing_tx = [p for p in chosen if captions and not p.get("segs") and p["i"] not in already_rendered]
    if missing_tx:
        try:
            from faster_whisper import WhisperModel
            w_id = "tiny.en" if model_name in ("tiny", "tiny.en") else "base.en"
            w_src, w_local = _resolve_whisper_source(w_id)
            wm = WhisperModel(
                w_src, device="cpu", compute_type="int8", cpu_threads=4,
                download_root=MODELS, local_files_only=w_local,
            )
            try:
                for idx_m, p in enumerate(missing_tx, 1):
                    check_cancel()
                    if not os.path.isfile(p.get("seg", "")):
                        continue
                    tmp_w = os.path.join(TEMP, f"cap_{p['i']:02d}.wav")
                    try:
                        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{p['off']:.2f}", "-t", f"{p['dur']:.2f}",
                             "-i", p["seg"], "-vn", "-ac", "1", "-ar", str(SR), tmp_w], timeout=180)
                        sgen, _ = wm.transcribe(tmp_w, language="en", beam_size=1, vad_filter=True, word_timestamps=True)
                        segs_tmp = []
                        for s in sgen:
                            check_cancel()
                            txt_s = (s.text or "").strip()
                            if not txt_s:
                                continue
                            segs_tmp.append({
                                "start": p["start"] + float(s.start),
                                "end": p["start"] + float(s.end),
                                "text": txt_s,
                                "words": [
                                    {"start": p["start"] + float(w.start), "end": p["start"] + float(w.end), "word": w.word.strip()}
                                    for w in (getattr(s, "words", None) or []) if w.word.strip()
                                ],
                            })
                        p["segs"] = segs_tmp
                    finally:
                        if os.path.exists(tmp_w):
                            try:
                                os.remove(tmp_w)
                            except OSError:
                                pass
                    set_stage("Caption generation", idx_m, len(missing_tx), "clips", "captions")
            finally:
                del wm
                gc.collect()
        except Cancelled:
            raise
        except Exception as e:
            log(f"WARNING: Fallback caption pass skipped ({e}).")

    set_stage("Video rendering", len(already_rendered), len(chosen), "clips", "render")

    avail_mb = (psutil.virtual_memory().available / (1024 * 1024)) if psutil else 500.0
    workers = 2 if (avail_mb >= 620.0 and len(chosen) - len(already_rendered) >= 2) else 1
    log(f"Rendering {len(chosen)} clip(s) using {S['metrics']['encoder']} ({workers} worker{'s' if workers > 1 else ''}, "
        f"free RAM {avail_mb:.0f} MB)...")

    title = slug((S.get("meta") or {}).get("title", ""))
    clip_prog_map = {p["i"]: (100.0 if p["i"] in already_rendered else 0.0) for p in chosen}
    notes = []
    failed_list = []
    done_lock = threading.Lock()

    for p in chosen:
        if p["i"] in already_rendered:
            cname = already_rendered[p["i"]]
            if cname not in S["clips"]:
                S["clips"].append(cname)
            b_lbl = f" | Batch {batch_idx}" if batch_mode else ""
            notes.append(f"{cname}{b_lbl} @ {fmt_hms(p['start'])} | score {p['score']:.1f} | {p.get('category','')}")

    todo = [p for p in chosen if p["i"] not in already_rendered]

    def _render_one(p):
        check_cancel()
        check_disk_space()
        # Re-fetch segment if missing (e.g. during retry or simulated test)
        if not os.path.isfile(p.get("seg", "")) or os.path.getsize(p.get("seg", "")) < 1024:
            if is_url(S.get("source", "")):
                seg_p, off, is_tmp = fetch_segment(S["source"], p["start"], p["dur"], work_dir(), f"b{batch_idx}_{p['i']:02d}_r")
                p["seg"], p["off"], p["tmp"] = seg_p, off, is_tmp
            else:
                raise FileNotFoundError(f"Source segment missing for clip #{p['i']}: {p.get('seg', '')}")

        base_dur = float(p.get("dur") or S["len"])
        dur = float(min(max(use_len, 8.0), base_dur)) if (use_len and use_len > 0) else base_dur
        head_trim = max(0.0, (base_dur - dur) / 2.0)
        c_start = p["start"] + head_trim
        off = p["off"] + head_trim
        ts_tag = f"{int(c_start // 3600):02d}h{int((c_start % 3600) // 60):02d}m{int(c_start % 60):02d}s"
        raw_name = _clip_filename(title, batch_mode, batch_idx, p["i"], ts_tag)
        with done_lock:
            out_path = unique(os.path.join(OUT, raw_name))
            open(out_path, "wb").close()
        name = os.path.basename(out_path)
        with STATE_LOCK:
            S["cur_clip"] = name

        def _on_pct(pct_val: float):
            with done_lock:
                clip_prog_map[p["i"]] = pct_val
                S["clip_pct"] = round(pct_val, 1)
                S["cur_clip"] = name
                avg_done = sum(clip_prog_map.values()) / (100.0 * len(chosen))
                set_stage("Video rendering", round(avg_done * len(chosen), 2), len(chosen), "clips", "render")

        try:
            _mark_render_active(name, True)
            cut(
                video=p["seg"], start=off, dur=dur, outname=out_path,
                cam=cam, segs=p.get("segs"), head=c_start, captions=captions,
                streamer_name=credit, logo=logo, opts=o, ivs=[],
                work_tag=f"b{batch_idx}_{p['i']:02d}", progress_cb=_on_pct, branding_cfg=bcfg,
            )
            if not os.path.isfile(out_path) or os.path.getsize(out_path) <= 1000:
                raise RuntimeError("Rendered MP4 file missing or empty on disk.")
        except BaseException:
            _remove_file_retry(out_path)
            _mark_render_active(name, False)
            raise

        srt_file = None
        if captions and p.get("segs"):
            sl = slice_segs_dict(p["segs"], c_start, dur)
            if sl:
                write_srt(sl, out_path[:-4] + ".srt")
                srt_file = os.path.basename(out_path[:-4] + ".srt")
        register_output(name, srt_name=srt_file)
        _mark_render_active(name, False)

        with done_lock:
            clip_prog_map[p["i"]] = 100.0
            S["clips"].append(name)
            S["clips_done"] = len(already_rendered) + sum(1 for q in todo if clip_prog_map[q["i"]] >= 100.0)
            S["clip_pct"] = 100.0
            b_lbl = f" | Batch {batch_idx}" if batch_mode else ""
            notes.append(f"{name}{b_lbl} @ {fmt_hms(c_start)} ({dur:.1f}s) | "
                         f"score {p['score']:.1f} | {p.get('category', 'Highlight')}")
            if sess_state is not None and STORE is not None:
                sess_state.setdefault("partial_renders", {}).setdefault(str(batch_idx), {})[str(p["i"])] = name
                STORE.save(S["source"], sess_state)
            set_stage("Video rendering", S["clips_done"], len(chosen), "clips", "render")
        log(f"  [{S['clips_done']}/{len(chosen)}] Exported {name} ({dur:.1f}s)")
        return p, name

    def _record_failure(p, err: Exception):
        failed_list.append({
            "i": p["i"],
            "start": round(p["start"], 1),
            "end": round(p["end"], 1),
            "dur": round(p.get("dur", S["len"]), 1),
            "score": round(p["score"], 1),
            "category": p.get("category", "Highlight"),
            "error": str(err)[:220],
        })
        log(f"  ERROR exporting clip #{p['i']}: {err}")

    if workers == 1:
        for p in todo:
            check_cancel()
            try:
                _render_one(p)
            except Cancelled:
                raise
            except Exception as e:
                _record_failure(p, e)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_render_one, p): p for p in todo}
            for fut in concurrent.futures.as_completed(futs):
                p = futs[fut]
                try:
                    fut.result()
                except Cancelled:
                    kill_all()
                    for other in futs:
                        other.cancel()
                    raise
                except Exception as e:
                    _record_failure(p, e)

    # Verify actual files on disk and sort cleanly
    S["clips"] = sorted(_verify_disk_clips(S["clips"]))
    S["failed_clips"] = sorted(failed_list, key=lambda x: x["i"])
    failed_cnt = len(S["failed_clips"])
    S["export_summary"] = {
        "requested": req_total,
        "succeeded": len(S["clips"]),
        "failed": failed_cnt,
    }

    set_stage("Export", 1, 1, "manifest", "export")
    render_elapsed = round(max(0.05, time.time() - t_render_0), 2)
    rendered_cnt = max(1, len(todo) - failed_cnt)
    S["metrics"]["render_sec"] = render_elapsed
    S["metrics"]["avg_clip_sec"] = round(render_elapsed / rendered_cnt, 2) if todo else 0.0

    if S["clips"]:
        sum_name = (
            f"ReelvynARC_{S['job']}_B{batch_idx}_summary.txt"
            if batch_mode else f"ReelvynARC_{S['job']}_summary.txt"
        )
        desc_path = unique(os.path.join(OUT, sum_name))
        head_batch = f"Batch {batch_idx}/{S['total_batches']} ({S['batch_range']})\n" if batch_mode else ""
        with open(desc_path, "w", encoding="utf-8") as f:
            f.write(
                f"Creator: {credit or 'STREAMER'}\nSource: {S.get('source', '')}\n"
                f"AI Engine: {S.get('active_ai_engine', 'Local AI')}\n"
                f"{head_batch}"
                f"Analysis time: {S['metrics']['analysis_sec']:.1f}s | Render time: {render_elapsed:.1f}s "
                f"(avg {S['metrics']['avg_clip_sec']:.1f}s/clip)\n"
                f"Exported: {len(S['clips'])}/{req_total} succeeded, {failed_cnt} failed\n\n"
                + "\n".join(notes) + "\n"
            )

    # Clean temporary segment files cleanly after rendering (keep only failed clips' segments if retry needed)
    failed_ids = {fc["i"] for fc in S["failed_clips"]}
    keep_segs = {p["seg"] for p in S.get("peaks", []) if p["i"] in failed_ids and p.get("seg")}
    cleanup_segments(keep_paths=keep_segs)
    wipe_temp(keep_segments=bool(keep_segs), keep_previews=True)

    set_stage("Batch completion", 1, 1, "batch", "done")
    S["cur_clip"] = ""
    if not S["clips"] and failed_cnt > 0:
        if sess_state is not None and STORE is not None:
            sess_state["status"] = "Failed"
            STORE.save(S["source"], sess_state)
        S["eta_sec"] = None
        S["state"] = "done"
        log(f"Export finished with {failed_cnt} failed clip(s). You can click 'Retry Failed Clips' below.")
        return

    if sess_state is not None and STORE is not None:
        sess_state["interrupted_stage"] = None
        sess_state["status"] = "Completed"
        if not failed_cnt:
            sess_state.get("partial_renders", {}).pop(str(batch_idx), None)
        sess_state["completed_batches"][str(batch_idx)] = {
            "clips": list(S["clips"]),
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "analysis_sec": S["metrics"]["analysis_sec"],
            "render_sec": render_elapsed,
        }
        for p in chosen:
            sess_state["selected_moments"].append({
                "batch": batch_idx, "start": p["start"], "end": p["end"],
                "center": p["center"], "score": p["score"],
            })
        if batch_mode and batch_idx < S["total_batches"]:
            sess_state["current_batch"] = batch_idx + 1
            STORE.save(S["source"], sess_state)
            sync_batches_view(sess_state)
            S["next_batch"] = batch_idx + 1
            S["state"] = "awaiting_approval"
            log(f"Batch {batch_idx}/{S['total_batches']} complete! {len(S['clips'])} clip(s) exported in {render_elapsed:.1f}s "
                f"({S['metrics']['avg_clip_sec']:.1f}s/clip). Waiting for your approval to start Batch {batch_idx + 1}.")
            return
        else:
            STORE.save(S["source"], sess_state)
            sync_batches_view(sess_state)

    S["next_batch"] = None
    S["state"] = "done"
    log(f"Done! {len(S['clips'])}/{req_total} clip(s) exported on disk in {render_elapsed:.1f}s "
        f"(avg {S['metrics']['avg_clip_sec']:.1f}s/clip" + (f", {failed_cnt} failed — retry available)." if failed_cnt else ")."))


def _ai_engine_label(ai_cfg: dict) -> str:
    mode = (ai_cfg or {}).get("ai_mode", "local")
    mdl = (ai_cfg or {}).get("gemini_model", "gemini-4-hydrogen")
    if mode == "gemini":
        return f"Gemini API ({mdl})"
    if mode == "auto":
        return f"Auto Mode ({mdl} + Local Fallback)"
    return "Local AI (faster-whisper + MiniLM-L6-v2)"


def _apply_cancelled_state(sess_state: dict | None, source: str, msg: str) -> None:
    """Terminates children, removes temporary scratch files, and resets live progress state on cancellation."""
    prev_stage = S.get("stage_name") or "interrupted"
    kill_all()
    cleanup_segments()
    wipe_temp(keep_segments=False, keep_previews=False)
    verified_clips = sorted(_verify_disk_clips(list(S.get("clips") or [])))
    with STATE_LOCK:
        target_cnt = int(S.get("clips_target") or len(verified_clips))
        failed_cnt = len(S.get("failed_clips") or [])
        S.update(
            state="cancelled",
            phase="cancelled",
            stage_num=0,
            stage_name="Cancelled",
            overall_pct=0.0,
            eta_sec=None,
            progress=[0, 0, ""],
            cur_clip="",
            clip_pct=0.0,
            cancel=False,
            chat_status="cancelled" if S.get("chat_status") == "loading" else S.get("chat_status", "idle"),
            clips=verified_clips,
            clips_done=len(verified_clips),
            export_summary={
                "requested": max(target_cnt, len(verified_clips)),
                "succeeded": len(verified_clips),
                "failed": failed_cnt,
            },
        )
    if sess_state is not None and STORE is not None and source:
        sess_state["interrupted_stage"] = prev_stage
        sess_state["status"] = "Cancelled"
        try:
            STORE.save(source, sess_state)
        except Exception:
            pass
    log(msg)


def job_analyze(
    source, top, ln, min_score, whisper_model, batch_idx, auto_make, render_cfg, resume_flag, job,
    chat_cfg=None, multi_cam_auto=None,
):
    global DB, SP, AUDIO_OFFSET
    mon = ResourceMonitor()
    mon.start()
    sess_state = None
    b_num = batch_idx or 1
    try:
        t_an_0 = time.time()
        all_cfg = CFG_STORE.load() if CFG_STORE else copy.deepcopy(DEFAULT_SETTINGS)
        ai_cfg = all_cfg["ai"]
        ai_mode = ai_cfg.get("ai_mode", "local")
        g_model = ai_cfg.get("gemini_model", "gemini-4-hydrogen")
        auto_fb = bool(ai_cfg.get("auto_fallback", True))
        api_key = CFG_STORE.load_gemini_key() if CFG_STORE else ""
        ef_chat = dict(all_cfg.get("chat") or DEFAULT_SETTINGS["chat"])
        if isinstance(chat_cfg, dict):
            ef_chat.update({k: v for k, v in chat_cfg.items() if v is not None})
        chat_enabled = bool(ef_chat.get("enabled", False))
        chat_win_sec = max(5, min(60, int(ef_chat.get("pre_peak_window_sec", 20) or 20)))
        chat_sens = ef_chat.get("sensitivity", "medium")
        if chat_sens not in ("low", "medium", "high"):
            chat_sens = "medium"
        use_multi_cam = bool(all_cfg.get("layout", {}).get("multi_facecam_auto", True)) if multi_cam_auto is None else bool(multi_cam_auto)

        with STATE_LOCK:
            if S.get("job") != job:
                return
            S.update(
                state="running", phase="metadata", stage_num=0, stage_name="Starting",
                overall_pct=0.0, eta_sec=None, progress=[0, 0, ""],
                log=[] if not resume_flag else S["log"], peaks=[],
                cam=None, cams=[], cam_conf=0.0, cam_fallback=False, cam_warning="",
                chat_status="disabled" if not chat_enabled else "idle",
                chat_message="", chat_peaks=[],
                clips=[], failed_clips=[], export_summary={"requested": 0, "succeeded": 0, "failed": 0},
                active_ai_engine=_ai_engine_label(ai_cfg), ai_usage={},
                preview=False, source=source, video_id=extract_youtube_video_id(source) or "",
                len=ln, cancel=False, meta=None, job=job,
                clips_done=0, clips_target=top, cur_clip="", clip_pct=0.0, next_batch=None,
            )
            if not resume_flag:
                S.update(
                    batch_mode=False, batch_num=1, total_batches=1,
                    batch_range="00:00:00–00:00:00", batches=[],
                    session_id="", _last_render_args=None,
                )
            S["metrics"].update(analysis_sec=0.0, render_sec=0.0, avg_clip_sec=0.0, cpu_pct=0.0, peak_ram_mb=0.0, sys_ram_pct=0.0)
        NET.update(metadata_nic=None, audio_payload=0, audio_nic=None, segments_nic=None, segment_files=0)
        work = work_dir()
        if not resume_flag:
            DB = np.zeros(0, dtype=np.float32)
            SP = np.zeros(0, dtype=np.float32)
            AUDIO_OFFSET = 0.0
            src_prefix = f"seg_{_seg_source_hash(source)}_" if is_url(source) else ""
            cleanup_segments(keep_prefix=src_prefix)
            wipe_temp(keep_segments=False, keep_prefix=src_prefix)
            _clear_preview_files(work)

        if ai_mode == "gemini" and not api_key:
            raise RuntimeError(
                "Gemini API mode is selected, but no Gemini API key is saved. "
                "Enter and save a key in AI Engine Settings, or switch to Local AI / Auto Mode."
            )

        # 1. Source validation
        set_stage("Source validation", 0, 1, "source", "metadata")
        check_disk_space()
        meta = get_meta(source)
        if S.get("job") != job:
            raise Cancelled()
        S["meta"] = meta
        S["video_id"] = meta.get("video_id", "")
        set_stage("Source validation", 1, 1, "source", "metadata")
        log(f"[{APP}] Source: {meta['title']} ({meta['duration'] / 60:.1f} min, {meta['site']}, id={meta.get('video_id', '-')})")

        # 2. Batch preparation (strict 15-hour activation threshold)
        set_stage("Batch preparation", 0, 1, "batch", "batch_prep")
        sess_state = STORE.init_or_resume(source, meta, resume=resume_flag)
        S["session_id"] = sess_state["session_id"]
        batch_mode = bool(sess_state.get("batch_mode", False))
        if batch_idx is not None:
            b_num = min(max(1, int(batch_idx)), sess_state["total_batches"])
            sess_state["current_batch"] = b_num
        else:
            b_num = int(sess_state["current_batch"])
        sess_state["interrupted_stage"] = "analyzing"
        STORE.save(source, sess_state)
        sync_batches_view(sess_state)

        b_obj = sess_state["batches"][b_num - 1]
        b_start, b_end = float(b_obj["start"]), float(b_obj["end"])
        fetch_start = max(0.0, b_start - (BATCH_OVERLAP_SEC if (batch_mode and b_num > 1) else 0.0))
        AUDIO_OFFSET = fetch_start
        sess_dir = STORE.session_dir(source)
        set_stage("Batch preparation", 1, 1, "batch", "batch_prep")
        if batch_mode:
            log(f"Starting {b_obj['label']} (Batch {b_num} of {sess_state['total_batches']}, target up to {top} clips)...")
        else:
            log(f"Processing single full-video job ({fmt_hms(meta['duration'])}, target up to {top} clips — under 15h threshold)...")

        # 3. Audio analysis
        set_stage("Audio analysis", 0, round(b_end - fetch_start), "sec audio", "audio")
        log("Stage 3/13: Streaming audio & analyzing voice energy, laughter/flux, and pitch shifts...")
        feats, chunks = stream_batch_audio(source, fetch_start, b_end, sess_dir, b_num)
        DB, SP = feats["db"], feats["speech"]

        # 4. Full-batch transcription
        set_stage("Full-batch transcription", 0, max(1, len(chunks)), "chunks", "transcript")
        log("Stage 4/13: Running English speech transcription (faster-whisper INT8, word timestamps)...")
        transcript = transcribe_batch_checkpointed(
            chunks, sess_dir, b_num, model_name=whisper_model, canonical_id=canonical_source_id(source)
        )
        log(f"  Transcribed {len(transcript)} speech segment(s).")

        # 4b. Optional YouTube Live Chat Replay peak detection (strictly isolated & bound to Video ID + Job ID)
        chat_peaks_list: list[dict] = []
        if chat_enabled:
            if is_url(source) and extract_youtube_video_id(source):
                if S.get("job") == job:
                    S["chat_status"] = "loading"
                    S["chat_message"] = "Checking/retrieving YouTube Live Chat Replay..."
                log("Stage 4b/13: Checking YouTube Live Chat Replay for viewer reaction spikes...")
                chat_dl = fetch_live_chat_replay(
                    src=source,
                    canonical_id=canonical_source_id(source),
                    video_id=meta.get("video_id") or extract_youtube_video_id(source) or "",
                    has_live_chat=bool(meta.get("has_live_chat", False)),
                    sess_dir=sess_dir,
                    ytdlp_cmd_fn=ytdlp_cmd,
                    popen_fn=popen,
                    kill_tree_fn=kill_tree,
                    untrack_fn=untrack,
                    check_cancel_fn=check_cancel,
                    log_fn=log,
                )
                check_cancel()
                if S.get("job") != job:
                    raise Cancelled()
                if chat_dl.get("status") == "ok" and chat_dl.get("messages"):
                    chat_an = analyze_chat_peaks(
                        chat_dl["messages"],
                        batch_start=b_start,
                        batch_end=b_end,
                        window_sec=chat_win_sec,
                        sensitivity=chat_sens,
                    )
                    chat_peaks_list = list(chat_an.get("peaks") or [])
                    S["chat_status"] = chat_an.get("status", "low_activity")
                    S["chat_message"] = chat_an.get("status_message", "")
                    S["chat_peaks"] = chat_peaks_list
                    log(f"  {S['chat_message']}")
                else:
                    S["chat_status"] = chat_dl.get("status", "unavailable")
                    S["chat_message"] = chat_dl.get("status_message", "Live Chat Replay unavailable.")
                    S["chat_peaks"] = []
                    log(f"  {S['chat_message']}")
            else:
                S["chat_status"] = "unavailable"
                S["chat_message"] = "Live Chat Replay is only available for YouTube livestream VOD URLs."
                S["chat_peaks"] = []

        # 5 & 7. Contextual semantic analysis + Candidate discovery
        set_stage("Contextual analysis", 0, 1, "windows", "contextual")
        log("Stage 5/13: Analyzing dialogue meaning, humor/surprise/gameplay context, and setup->payoff arcs...")
        seg_cap = min(top + 3, max(top + 1, int(top * 1.4))) if is_url(source) else None
        shortlist = discover_and_rank_candidates(
            feats=feats, audio_offset=fetch_start, transcript=transcript,
            batch_start=b_start, batch_end=b_end, top_k=top, target_len=float(ln),
            min_score=float(min_score), models_dir=MODELS,
            prior_moments=sess_state.get("selected_moments", []),
            progress_cb=lambda _st, d, tot, u: set_stage("Contextual analysis", d, tot, u, "contextual"),
            shortlist_cap=seg_cap,
            cancel_cb=check_cancel,
            chat_peaks=chat_peaks_list,
        )
        set_stage("Candidate discovery", len(shortlist), max(1, len(shortlist)), "candidates", "discovery")
        if not shortlist:
            raise RuntimeError("No entertaining highlight moments met the quality threshold. Try lowering 'Min quality score'.")

        # 9. Retrieve ONLY shortlisted candidate video segments (fast stream-copy, max 2 workers, dedup + cache reuse)
        set_stage("Segment retrieval", 0, len(shortlist), "segments", "segments")
        log(f"Stage 9/13: Retrieving {len(shortlist)} selected video segment(s) (never downloading full source MP4)...")
        stream_fmts = None
        if is_url(source):
            try:
                stream_fmts = resolve_stream_formats(source)
            except Exception as fmt_err:
                log(f"  Stream URL pre-resolve deferred ({fmt_err}); falling back per-segment.")

        # Deduplicate overlapping/identical windows before spawning downloads
        unique_indices: list[int] = []
        dup_of: dict[int, int] = {}
        for idx0, c in enumerate(shortlist):
            matched_parent = None
            for p_idx in unique_indices:
                parent = shortlist[p_idx]
                if c["start"] >= parent["start"] - 0.3 and (c["start"] + c["dur"]) <= (parent["start"] + parent["dur"] + 0.5):
                    matched_parent = p_idx
                    break
            if matched_parent is not None:
                dup_of[idx0] = matched_parent
            else:
                unique_indices.append(idx0)

        free_mb = (psutil.virtual_memory().available / (1024 * 1024)) if psutil else 2048.0
        seg_workers = 1 if (not is_url(source) or len(unique_indices) <= 1 or free_mb < 900.0) else 2
        seg_prog = {i: 0.0 for i in range(len(shortlist))}
        seg_lock = threading.Lock()
        seg_results: dict[int, tuple[str, float, bool]] = {}
        seg_errors: dict[int, str] = {}
        children_of: dict[int, list[int]] = {}
        for ch_i, pa_i in dup_of.items():
            children_of.setdefault(pa_i, []).append(ch_i)

        def _update_seg_prog(idx0: int, pct: float):
            with seg_lock:
                seg_prog[idx0] = max(seg_prog.get(idx0, 0.0), float(pct))
                for ch_i in children_of.get(idx0, []):
                    seg_prog[ch_i] = seg_prog[idx0]
                done_equiv = round(sum(seg_prog.values()) / 100.0, 2)
                set_stage("Segment retrieval", done_equiv, len(shortlist), "segments", "segments")

        def _retrieve_one(idx0: int):
            check_cancel()
            c = shortlist[idx0]
            t_seg0 = time.time()
            cache_hit = is_url(source) and (_valid_cached_segment(os.path.join(work, _seg_cache_name(source, c["start"], c["dur"])), c["dur"]) is not None)
            seg_p, off, is_tmp = fetch_segment(
                source, c["start"], c["dur"], work, f"b{b_num}_{idx0 + 1:02d}",
                stream_fmts=stream_fmts,
                progress_cb=lambda pct, i=idx0: _update_seg_prog(i, pct),
            )
            dt_seg = time.time() - t_seg0
            mb_seg = (os.path.getsize(seg_p) / 1e6) if (is_tmp and os.path.isfile(seg_p)) else 0.0
            with seg_lock:
                seg_results[idx0] = (seg_p, off, is_tmp)
                seg_prog[idx0] = 100.0
                for ch_i in children_of.get(idx0, []):
                    seg_prog[ch_i] = 100.0
                done_equiv = round(sum(seg_prog.values()) / 100.0, 2)
                set_stage("Segment retrieval", done_equiv, len(shortlist), "segments", "segments")
            tag_msg = "reused cached segment" if cache_hit else f"{dt_seg:.1f}s, {mb_seg:.1f}MB"
            log(f"  [{idx0 + 1}/{len(shortlist)}] Segment @ {fmt_hms(c['start'])} ({tag_msg})")

        if seg_workers == 1:
            for idx0 in unique_indices:
                try:
                    _retrieve_one(idx0)
                except Cancelled:
                    raise
                except Exception as seg_err:
                    seg_errors[idx0] = str(seg_err)
                    _update_seg_prog(idx0, 100.0)
                    log(f"  WARNING: Segment #{idx0 + 1} @ {fmt_hms(shortlist[idx0]['start'])} failed ({seg_err}); continuing with remaining segments.")
        else:
            log(f"  Using {seg_workers} parallel retrieval workers (hardware limit: max 2)...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=seg_workers) as pool:
                futs = {pool.submit(_retrieve_one, idx0): idx0 for idx0 in unique_indices}
                for fut in concurrent.futures.as_completed(futs):
                    idx0 = futs[fut]
                    try:
                        fut.result()
                    except Cancelled:
                        kill_all()
                        for other in futs:
                            other.cancel()
                        raise
                    except Exception as seg_err:
                        seg_errors[idx0] = str(seg_err)
                        _update_seg_prog(idx0, 100.0)
                        log(f"  WARNING: Segment #{idx0 + 1} @ {fmt_hms(shortlist[idx0]['start'])} failed ({seg_err}); continuing with remaining segments.")

        fetched = []
        for idx0, c in enumerate(shortlist):
            if idx0 in seg_results:
                seg_p, off, is_tmp = seg_results[idx0]
                c["seg"], c["off"], c["tmp"], c["tag_idx"], c["_cand_idx"] = seg_p, off, is_tmp, len(fetched) + 1, idx0
                fetched.append(c)
            elif idx0 in dup_of and dup_of[idx0] in seg_results:
                p_idx = dup_of[idx0]
                parent = shortlist[p_idx]
                p_seg, p_off, p_tmp = seg_results[p_idx]
                rel_off = p_off + max(0.0, c["start"] - parent["start"])
                c["seg"], c["off"], c["tmp"], c["tag_idx"], c["_cand_idx"] = p_seg, round(rel_off, 3), p_tmp, len(fetched) + 1, idx0
                fetched.append(c)
                log(f"  [{idx0 + 1}/{len(shortlist)}] Segment @ {fmt_hms(c['start'])} deduplicated (reused #{p_idx + 1})")
        if not fetched:
            first_err = next(iter(seg_errors.values()), "No segments could be retrieved.")
            raise RuntimeError(f"All segment retrievals failed: {first_err}")

        # 6. Sampled visual frame analysis + YuNet facecam detection (1:1 crop + safe fallback)
        set_stage("Visual frame analysis", 0, len(fetched), "segments", "facecam")
        log("Stage 6/13: Sampling frames for YuNet facecam detection, gameplay motion, and scene transitions...")
        cam_pool = []
        per_seg_frames = []
        for idx_v, c in enumerate(fetched, 1):
            check_cancel()
            frs = sample_segment_frames(c["seg"], c["off"], c["dur"], n_frames=8)
            per_seg_frames.append(frs)
            if idx_v <= 5:
                cam_pool.extend(frs[::2])
            set_stage("Visual frame analysis", idx_v, len(fetched), "segments", "facecam")

        if cam_pool:
            cv2.imwrite(os.path.join(work, "preview.jpg"), cam_pool[min(2, len(cam_pool) - 1)])
            S["preview"] = True
        cams_det, conf, cam_fb, cam_warn = detect_facecams_yunet(
            cam_pool, MODELS, cancel_cb=check_cancel, max_cams=4, allow_multi=use_multi_cam
        ) if cam_pool else ([], 0.0, True, "No video frames available for facecam detection.")
        cam = cams_det[0] if cams_det else None
        S["cam"], S["cams"], S["cam_conf"], S["cam_fallback"], S["cam_warning"] = cam, cams_det, conf, cam_fb, cam_warn
        if cam_warn:
            log(f"  WARNING: {cam_warn}")
        elif len(cams_det) > 1:
            log(f"  Multiple facecams detected automatically ({len(cams_det)} cams, conf {conf:.2f}).")
        elif cam:
            log(f"  Facecam detected with high confidence ({cam}, conf {conf:.2f}).")

        # Optional Dual AI Engine: Gemini API or Auto Mode (chunked transcripts + compact keyframes ONLY)
        if ai_mode in ("gemini", "auto"):
            if not api_key:
                S["active_ai_engine"] = "Local AI (Auto Fallback: no Gemini key configured)"
                log("Auto Mode: no Gemini API key saved — using Local AI engine.")
            else:
                log(f"Running {g_model} contextual analysis on {len(fetched)} chunk(s) (keyframes + transcript only)...")
                frames_by_idx: dict[int, list[bytes]] = {}
                for c, frs in zip(fetched, per_seg_frames):
                    jpgs = []
                    for kf in (frs[len(frs) // 3], frs[(2 * len(frs)) // 3]) if len(frs) >= 3 else frs[:1]:
                        h, w = kf.shape[:2]
                        if w > 480:
                            nh = max(2, int(round(h * 480.0 / w)))
                            kf = cv2.resize(kf, (480, nh), interpolation=cv2.INTER_AREA)
                        ok, buf = cv2.imencode(".jpg", kf, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                        if ok:
                            jpgs.append(buf.tobytes())
                    frames_by_idx[int(c["_cand_idx"])] = jpgs
                try:
                    c_inputs = [
                        {
                            "_cand_idx": c["_cand_idx"],
                            "start": c["start"],
                            "end": c["end"],
                            "transcript": c["text"],
                            "audio_score": c["audio_pts"],
                            "visual_score": score_visual_frames(frs, cams_det or cam)["visual_pts"],
                        }
                        for c, frs in zip(fetched, per_seg_frames)
                    ]
                    g_scores, g_usage = analyze_candidates_gemini(
                        api_key, g_model, c_inputs, frames_by_idx, GEMINI_CACHE,
                        video_id=canonical_source_id(source),
                    )
                    blend_gemini_scores(fetched, g_scores)
                    S["active_ai_engine"] = f"Gemini API ({g_model})"
                    S["ai_usage"] = g_usage
                    log(f"  Gemini ({g_model}) scored {len(g_scores)} candidate(s) "
                        f"(requests={g_usage['requests']}, cache_hits={g_usage['cache_hits']}, tokens={g_usage['input_tokens']+g_usage['output_tokens']}).")
                except GeminiError as ge:
                    if ai_mode == "auto" and auto_fb:
                        S["active_ai_engine"] = f"Local AI (Auto Fallback: {ge.kind})"
                        log(f"  Auto Mode fallback -> Local AI ({ge.safe_message})")
                    else:
                        raise RuntimeError(f"Gemini API failed: {ge.safe_message}")
                except Exception as ge:
                    if ai_mode == "auto" and auto_fb:
                        S["active_ai_engine"] = "Local AI (Auto Fallback: error)"
                        log("  Auto Mode fallback -> Local AI (unexpected Gemini error).")
                    else:
                        raise RuntimeError("Gemini API failed unexpectedly.")

        # 8. Final multimodal moment ranking
        set_stage("Moment ranking", 0, len(fetched), "moments", "ranking")
        for c, frs in zip(fetched, per_seg_frames):
            vis = score_visual_frames(frs, cams_det or cam)
            c["visual_pts"] = vis["visual_pts"]
            c["sampled_frames"] = vis["sampled_frames"]
            c["score"] = round(min(99.9, c["pre_visual_score"] + c["visual_pts"]), 1)

        fetched.sort(key=lambda x: -x["score"])
        selected = fetched[:top]
        kept_paths = {c["seg"] for c in selected}
        for c in fetched[top:]:
            if c.get("tmp") and c["seg"] not in kept_paths and os.path.exists(c["seg"]):
                try:
                    os.remove(c["seg"])
                except OSError:
                    pass

        selected.sort(key=lambda x: -x["score"])
        plist = []
        for rank_i, c in enumerate(selected, 1):
            snippet = c["text"][:96] + ("..." if len(c["text"]) > 96 else "")
            plist.append({
                "i": rank_i,
                "t": c["t"],
                "center": c["center"],
                "start": c["start"],
                "end": c["end"],
                "dur": c["dur"],
                "score": c["score"],
                "audio_pts": c["audio_pts"],
                "context_pts": c["context_pts"],
                "visual_pts": c["visual_pts"],
                "complete_pts": c["complete_pts"],
                "chat_pts": c.get("chat_pts", 0.0),
                "chat_score": c.get("chat_score", 0.0),
                "chat_peak_t": c.get("chat_peak_t"),
                "chat_reactions": c.get("chat_reactions", []),
                "category": c.get("category", "Highlight"),
                "reason": c.get("reason", ""),
                "origin": c.get("origin", "multimodal"),
                "snippet": snippet,
                "seg": c["seg"],
                "off": c["off"],
                "tmp": c["tmp"],
                "segs": c["segs"],
                "hits": c["hits"],
            })
        S["peaks"] = plist
        S["clips_target"] = len(plist)
        S["metrics"]["analysis_sec"] = round(max(0.05, time.time() - t_an_0), 2)
        set_stage("Moment ranking", len(plist), len(plist), "moments", "ranking")
        log(f"Stage 8/13: Ranked {len(plist)} high-quality moment(s) in {S['metrics']['analysis_sec']:.1f}s [{S['active_ai_engine']}].")

        if auto_make and render_cfg:
            sess_state["interrupted_stage"] = "rendering"
            STORE.save(source, sess_state)
            use_cam = (cams_det if len(cams_det) > 1 else cam) if render_cfg.get("use_cam", True) else None
            if render_cfg.get("manual_cam"):
                use_cam = render_cfg["manual_cam"]
            _execute_render_stage(
                sel_ids={p["i"] for p in plist},
                cam=use_cam,
                captions=render_cfg.get("captions", True),
                credit=render_cfg.get("credit", "") or (meta.get("uploader") or ""),
                model_name=whisper_model,
                logo=render_cfg.get("logo"),
                opts=render_cfg.get("opts"),
                use_len=0.0,
                sess_state=sess_state,
                batch_idx=b_num,
                branding_cfg=render_cfg.get("branding"),
            )
        else:
            sess_state["interrupted_stage"] = "review"
            STORE.save(source, sess_state)
            S["phase"] = "review"
            S["overall_pct"] = 80.0
            S["eta_sec"] = None
            S["state"] = "ready"
    except Cancelled:
        _apply_cancelled_state(
            sess_state,
            source,
            "Operation cancelled. Completed checkpoints & exported clips are preserved in your local app folders.",
        )
    except Exception as e:
        log(f"ERROR: {e}")
        if sess_state is not None and STORE is not None:
            sess_state["interrupted_stage"] = "error"
            sess_state["status"] = "Failed"
            STORE.save(source, sess_state)
        if S.get("job") == job:
            S["eta_sec"] = None
            S["state"] = "error"
    finally:
        mon.stop()
        BUSY.release()


def job_make(sel, cam, captions, credit, model_name, logo, opts, use_len, branding_cfg=None, is_retry=False):
    mon = ResourceMonitor()
    mon.start()
    sess_state = None
    try:
        with STATE_LOCK:
            if not is_retry:
                S.update(
                    state="running", phase="render", stage_num=0, stage_name="Starting",
                    overall_pct=0.0, eta_sec=None, clips=[], failed_clips=[],
                    export_summary={"requested": len(sel), "succeeded": 0, "failed": 0},
                    cancel=False, clips_done=0, cur_clip="", clip_pct=0.0,
                )
            else:
                S.update(state="running", phase="render", cancel=False, cur_clip="", clip_pct=0.0)
        sess_state = STORE.load(S["source"]) if (STORE and S.get("source")) else None
        b_num = int(S.get("batch_num") or 1)
        _execute_render_stage(sel, cam, captions, credit, model_name, logo, opts, use_len, sess_state, b_num,
                              branding_cfg=branding_cfg, is_retry=is_retry)
    except Cancelled:
        _apply_cancelled_state(
            sess_state,
            S.get("source", ""),
            "Render cancelled. Partial file deleted; previously exported clips remain in your outputs folder.",
        )
    except Exception as e:
        log(f"ERROR: {e}")
        if sess_state is not None and STORE is not None and S.get("source"):
            sess_state["status"] = "Failed"
            STORE.save(S["source"], sess_state)
        S["eta_sec"] = None
        S["state"] = "error"
    finally:
        mon.stop()
        BUSY.release()


# ---------------- Web API (Localhost Only) ----------------
def pub_peaks():
    return [
        dict(
            i=p["i"], t=round(p["t"], 1), start=round(p["start"], 1), end=round(p["end"], 1),
            dur=round(p.get("dur", S["len"]), 1), score=round(p["score"], 1), hits=p["hits"],
            category=p.get("category", "Highlight"), reason=p.get("reason", ""), snippet=p.get("snippet", ""),
            audio_pts=p.get("audio_pts", 0), context_pts=p.get("context_pts", 0), visual_pts=p.get("visual_pts", 0),
            chat_pts=p.get("chat_pts", 0), chat_score=p.get("chat_score", 0),
            chat_peak_t=p.get("chat_peak_t"), chat_reactions=p.get("chat_reactions", []),
        )
        for p in S["peaks"]
    ]


@app.before_request
def guard():
    host = (request.host or "").rsplit(":", 1)[0].strip("[]").lower()
    if host not in ("127.0.0.1", "localhost"):
        abort(403)
    if request.method == "POST":
        o = request.headers.get("Origin")
        if o and (urlparse(o).hostname or "") not in ("127.0.0.1", "localhost"):
            abort(403)
    if request.path not in ("/api/upload", "/api/logo/upload") and (request.content_length or 0) > 1_000_000:
        abort(413)


def jerr(msg, code):
    return jsonify(error=msg), code


@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(413)
@app.errorhandler(415)
def http_err(e):
    return jerr(getattr(e, "description", "Error"), getattr(e, "code", 400))


@app.errorhandler(Exception)
def any_err(e):
    code = getattr(e, "code", None)
    if isinstance(code, int):
        return jerr(getattr(e, "description", "Error"), code)
    log(f"INTERNAL ERROR: {e!r}")
    return jerr("Internal error (check console log).", 500)


def body():
    d = request.get_json(silent=True)
    if not isinstance(d, dict):
        raise ValueError("Expected JSON object (Content-Type: application/json).")
    return d


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/api/status")
def status():
    resumable = STORE.list_resumable() if STORE else []
    verified_clips = _verify_disk_clips(S["clips"])
    auto_fb = True
    try:
        if CFG_STORE:
            auto_fb = bool(CFG_STORE.load()["ai"].get("auto_fallback", True))
    except Exception:
        pass
    return jsonify(
        version=APP_VERSION, auto_fallback=auto_fb,
        state=S["state"], phase=S["phase"],
        stage_num=S["stage_num"], stage_name=S["stage_name"],
        overall_pct=S["overall_pct"], eta_sec=S["eta_sec"],
        batch_mode=S["batch_mode"], batch_num=S["batch_num"], total_batches=S["total_batches"],
        batch_range=S["batch_range"], batches=S["batches"], next_batch=S["next_batch"],
        clips_done=S["clips_done"], clips_target=S["clips_target"],
        cur_clip=S["cur_clip"], clip_pct=S["clip_pct"],
        metrics=S["metrics"], resumable=resumable,
        log=S["log"], cam=S["cam"], cams=S["cams"], cam_conf=S["cam_conf"],
        cam_fallback=S["cam_fallback"], cam_warning=S["cam_warning"],
        chat_status=S["chat_status"], chat_message=S["chat_message"], chat_peaks=S["chat_peaks"],
        clips=verified_clips, failed_clips=S["failed_clips"],
        export_summary=S["export_summary"],
        active_ai_engine=S["active_ai_engine"], ai_usage=S["ai_usage"],
        preview=S["preview"], logo_ok=os.path.isfile(LOGO),
        meta=S["meta"], progress=S["progress"], out=OUT, job=S["job"],
        source=S["source"], video_id=S["video_id"],
        net=NET, dyn_ok=DYN_OK, qsv_ok=QSV_OK, ffmpeg=FFMPEG_VER, peaks=pub_peaks(),
    )


def _val_cam_box(box) -> list[float]:
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("cam must be [x,y,w,h].")
    x, y, w, h = [num(v, "cam", 0, 1) for v in box]
    if w < 0.05 or h < 0.05 or x + w > 1.001 or y + h > 1.001:
        raise ValueError("Facecam crop box is outside the video frame or too small.")
    return [x, y, min(w, 1.0 - x), min(h, 1.0 - y)]


def _parse_chat_and_cam_opts(d: dict, fallback_chat: dict | None = None, fallback_multi: bool | None = None):
    cfg_all = CFG_STORE.load() if CFG_STORE else copy.deepcopy(DEFAULT_SETTINGS)
    chat_def = dict(fallback_chat or cfg_all.get("chat") or DEFAULT_SETTINGS["chat"])
    chat_enabled = bool(d.get("chat_enabled", chat_def.get("enabled", False)))
    win_raw = d.get("chat_window_sec", chat_def.get("pre_peak_window_sec", 20))
    win_sec = num(win_raw, "Chat Analysis Window (sec)", 5, 60, True)
    sens = d.get("chat_sensitivity", chat_def.get("sensitivity", "medium"))
    if sens not in ("low", "medium", "high"):
        raise ValueError("Chat sensitivity must be low, medium, or high.")
    multi_def = fallback_multi if fallback_multi is not None else bool(cfg_all.get("layout", {}).get("multi_facecam_auto", True))
    multi_cam_auto = bool(d.get("multi_cam_auto", multi_def))
    return {"enabled": chat_enabled, "pre_peak_window_sec": win_sec, "sensitivity": sens}, multi_cam_auto


def parse_make(d):
    cams_in = d.get("cams")
    cam_single = d.get("cam")
    if isinstance(cams_in, list) and cams_in:
        if len(cams_in) > 4:
            raise ValueError("At most 4 facecam boxes are supported.")
        cam = [_val_cam_box(b) for b in cams_in]
        if len(cam) == 1:
            cam = cam[0]
    elif cam_single is not None:
        cam = _val_cam_box(cam_single)
    else:
        cam = None
    b_in = d.get("branding") if isinstance(d.get("branding"), dict) else {}
    lp = b_in.get("logo_pos", d.get("logo_pos", "tr"))
    if lp not in ("off", "tr", "tl", "br", "bl"):
        raise ValueError("logo_pos: off/tr/tl/br/bl.")
    lw = num(b_in.get("logo_w", d.get("logo_w", 270)), "Logo width", 60, 480, True)
    logo = (lp, lw) if (lp != "off" and b_in.get("branding_mode") != "none") else None
    bcfg = CFG_STORE.load()["branding"] if CFG_STORE else dict(DEFAULT_SETTINGS["branding"])
    if b_in:
        bcfg.update({k: v for k, v in b_in.items() if k in bcfg and v is not None})
    else:
        bcfg["logo_pos"] = lp if lp != "off" else bcfg.get("logo_pos", "tr")
        bcfg["logo_w"] = lw
        if lp == "off":
            bcfg["branding_mode"] = "none"
    return cam, logo, norm_opts(d.get("opts")), bcfg


def _parse_render_cfg(d):
    _, logo, opts, bcfg = parse_make(d)
    captions = bool(d.get("captions", True))
    credit = d.get("credit", "")
    if not isinstance(credit, str) or len(credit) > 100:
        raise ValueError("Streamer name max 100 chars.")
    credit = "".join(c for c in credit if c.isprintable()).strip()
    return {
        "use_cam": bool(d.get("use_cam", True)),
        "manual_cam": None,
        "captions": captions,
        "credit": credit,
        "logo": logo,
        "opts": opts,
        "branding": bcfg,
    }


@app.post("/api/analyze")
def api_analyze():
    try:
        d = body()
        src = check_source(d.get("source", ""))
        top = num(d.get("top", 10), "Max clips", 1, 25, True)
        ln = num(d.get("len", 28), "Clip length", 10, 90, True)
        ms = num(d.get("min_score", 8), "Min score", -50, 100)
        w_model = d.get("model", "tiny.en")
        if w_model not in ("tiny", "tiny.en", "base", "base.en"):
            raise ValueError("Whisper model must be tiny or base.")
        b_idx = d.get("batch_idx")
        if b_idx is not None:
            b_idx = num(b_idx, "Batch number", 1, 100, True)
        auto_make = bool(d.get("auto_make", True))
        resume_flag = bool(d.get("resume", False))
        chat_cfg, multi_cam_auto = _parse_chat_and_cam_opts(d)
        rcfg = _parse_render_cfg(d) if auto_make else None
    except ValueError as e:
        return jerr(str(e), 400)
    if not BUSY.acquire(blocking=False):
        return jerr("Another task is currently running.", 409)
    job = _new_job_id()
    with STATE_LOCK:
        S.update(
            state="running", phase="starting", stage_num=0, stage_name="Starting",
            overall_pct=0.0, eta_sec=None, progress=[0, 0, ""],
            cancel=False, job=job, source=src, video_id=extract_youtube_video_id(src) or "",
        )
        if not resume_flag:
            S.update(
                log=[], peaks=[], clips=[], failed_clips=[], cur_clip="", clip_pct=0.0,
                clips_done=0, clips_target=top,
                cam=None, cams=[], cam_conf=0.0, cam_fallback=False, cam_warning="",
                chat_status="disabled" if not chat_cfg["enabled"] else "idle",
                chat_message="", chat_peaks=[],
                preview=False, next_batch=None, ai_usage={},
                batch_mode=False, batch_num=1, total_batches=1,
                batch_range="00:00:00–00:00:00", batches=[],
                meta=None, session_id="", _last_render_args=None,
                export_summary={"requested": 0, "succeeded": 0, "failed": 0},
            )
    if not resume_flag:
        _clear_preview_files()
        clear_temp_outputs_for_new_session()
    S["last_cfg"] = dict(
        source=src, top=top, ln=ln, ms=ms, model=w_model, auto_make=auto_make, rcfg=rcfg,
        chat_cfg=chat_cfg, multi_cam_auto=multi_cam_auto,
    )
    threading.Thread(
        target=job_analyze,
        args=(src, top, ln, ms, w_model, b_idx, auto_make, rcfg, resume_flag, job),
        kwargs={"chat_cfg": chat_cfg, "multi_cam_auto": multi_cam_auto},
        daemon=True,
    ).start()
    return jsonify(ok=True, job=job)


@app.post("/api/approve_next")
def api_approve_next():
    try:
        d = body()
        if S["state"] not in ("awaiting_approval", "done", "ready") or not S.get("source"):
            return jerr("No completed batch is awaiting approval.", 400)
        cfg = S.get("last_cfg") or {}
        src = S["source"]
        sess = STORE.load(src) if STORE else None
        if not sess:
            return jerr("Batch session record not found.", 404)
        nxt = d.get("batch_idx") or S.get("next_batch") or sess.get("current_batch", 1)
        nxt = num(nxt, "Batch number", 1, sess["total_batches"], True)
        top = num(d.get("top", cfg.get("top", 10)), "Max clips", 1, 25, True)
        ln = num(d.get("len", cfg.get("ln", 28)), "Clip length", 10, 90, True)
        ms = num(d.get("min_score", cfg.get("ms", 8)), "Min score", -50, 100)
        w_model = d.get("model", cfg.get("model", "tiny.en"))
        auto_make = bool(d.get("auto_make", cfg.get("auto_make", True)))
        chat_cfg, multi_cam_auto = _parse_chat_and_cam_opts(
            d, fallback_chat=cfg.get("chat_cfg"), fallback_multi=cfg.get("multi_cam_auto")
        )
        rcfg = _parse_render_cfg(d) if auto_make else cfg.get("rcfg")
    except ValueError as e:
        return jerr(str(e), 400)
    if not BUSY.acquire(blocking=False):
        return jerr("Another task is currently running.", 409)
    job = _new_job_id()
    with STATE_LOCK:
        S.update(
            state="running", phase="starting", stage_num=0, stage_name="Starting",
            overall_pct=0.0, eta_sec=None, progress=[0, 0, ""],
            cancel=False, job=job,
            chat_status="disabled" if not chat_cfg["enabled"] else "idle",
            chat_message="", chat_peaks=[],
        )
    S["last_cfg"] = dict(
        source=src, top=top, ln=ln, ms=ms, model=w_model, auto_make=auto_make, rcfg=rcfg,
        chat_cfg=chat_cfg, multi_cam_auto=multi_cam_auto,
    )
    threading.Thread(
        target=job_analyze,
        args=(src, top, ln, ms, w_model, nxt, auto_make, rcfg, True, job),
        kwargs={"chat_cfg": chat_cfg, "multi_cam_auto": multi_cam_auto},
        daemon=True,
    ).start()
    return jsonify(ok=True, job=job, batch_num=nxt)


@app.post("/api/resume")
def api_resume():
    try:
        d = body()
        raw_src = d.get("source")
        if not isinstance(raw_src, str) or not raw_src.strip():
            raise ValueError("Provide the video URL or file path to resume.")
        src = check_source(raw_src)
        sess = STORE.load(src) if STORE else None
        if not sess:
            return jerr("No saved session found to resume for this source.", 404)
        b_idx = int(sess.get("current_batch", 1))
        top = num(d.get("top", 10), "Max clips", 1, 25, True)
        ln = num(d.get("len", 28), "Clip length", 10, 90, True)
        ms = num(d.get("min_score", 8), "Min score", -50, 100)
        w_model = d.get("model", "tiny.en")
        auto_make = bool(d.get("auto_make", True))
        chat_cfg, multi_cam_auto = _parse_chat_and_cam_opts(d)
        rcfg = _parse_render_cfg(d) if auto_make else None
    except ValueError as e:
        return jerr(str(e), 400)
    if not BUSY.acquire(blocking=False):
        return jerr("Another task is currently running.", 409)
    job = _new_job_id()
    with STATE_LOCK:
        S.update(
            state="running", phase="starting", stage_num=0, stage_name="Starting",
            overall_pct=0.0, eta_sec=None, progress=[0, 0, ""],
            cancel=False, job=job, source=src, video_id=extract_youtube_video_id(src) or "",
            log=[], peaks=[], clips=[], failed_clips=[], cur_clip="", clip_pct=0.0,
            cam=None, cams=[], cam_conf=0.0, cam_fallback=False, cam_warning="",
            chat_status="disabled" if not chat_cfg["enabled"] else "idle",
            chat_message="", chat_peaks=[],
            preview=False, meta=None, next_batch=None, ai_usage={},
        )
    _clear_preview_files()
    S["last_cfg"] = dict(
        source=src, top=top, ln=ln, ms=ms, model=w_model, auto_make=auto_make, rcfg=rcfg,
        chat_cfg=chat_cfg, multi_cam_auto=multi_cam_auto,
    )
    threading.Thread(
        target=job_analyze,
        args=(src, top, ln, ms, w_model, b_idx, auto_make, rcfg, True, job),
        kwargs={"chat_cfg": chat_cfg, "multi_cam_auto": multi_cam_auto},
        daemon=True,
    ).start()
    return jsonify(ok=True, job=job, batch_num=b_idx)


def check_job(d):
    j = d.get("job")
    if j is not None and j != "" and j != S["job"]:
        raise LookupError("Job ID expired (a newer analysis started).")


@app.post("/api/make")
def api_make():
    try:
        d = body()
        if S["state"] not in ("ready", "done", "awaiting_approval", "cancelled") or not S["peaks"]:
            return jerr("Run Generate Shorts / Analyze first.", 400)
        check_job(d)
        req_src = d.get("source")
        if isinstance(req_src, str) and req_src.strip():
            norm_req_src = check_source(req_src)
            if S.get("source") and canonical_source_id(norm_req_src) != canonical_source_id(S["source"]):
                return jerr(
                    "The URL in the input box changed since the last analysis. Click Generate Shorts to analyze the new video.",
                    409,
                )
        cam, logo, opts, bcfg = parse_make(d)
        raw = d.get("sel")
        if not isinstance(raw, list) or not raw:
            raise ValueError("Select at least one moment.")
        valid = {p["i"] for p in S["peaks"]}
        sel = {num(x, "moment id", 0, 10000, True) for x in raw}
        if not sel <= valid:
            raise ValueError("Invalid moment ID.")
        captions = d.get("captions", True)
        if not isinstance(captions, bool):
            raise ValueError("captions must be true/false.")
        model = d.get("model", "tiny.en")
        if model not in ("tiny", "tiny.en", "base", "base.en"):
            raise ValueError("model must be tiny or base.")
        credit = d.get("credit", "")
        if not isinstance(credit, str) or len(credit) > 100:
            raise ValueError("Streamer name max 100 chars.")
        credit = "".join(c for c in credit if c.isprintable()).strip()
        ul = d.get("use_len")
        use_len = 0.0 if ul in (None, "", 0) else num(ul, "Clip length", 8, 90)
    except LookupError as e:
        return jerr(str(e), 404)
    except ValueError as e:
        return jerr(str(e), 400)
    if not BUSY.acquire(blocking=False):
        return jerr("Another task is currently running.", 409)
    with STATE_LOCK:
        S.update(
            state="running", phase="render", stage_num=0, stage_name="Starting",
            overall_pct=0.0, eta_sec=None, clips=[], failed_clips=[],
            export_summary={"requested": len(sel), "succeeded": 0, "failed": 0},
            cancel=False, clips_done=0, cur_clip="", clip_pct=0.0,
        )
    threading.Thread(
        target=job_make, args=(sel, cam, captions, credit, model, logo, opts, use_len, bcfg, False), daemon=True
    ).start()
    return jsonify(ok=True)


@app.post("/api/retry_failed")
def api_retry_failed():
    if not S.get("failed_clips") or not S.get("peaks"):
        return jerr("No failed clips to retry.", 400)
    args_r = S.get("_last_render_args")
    if not args_r:
        return jerr("No previous render parameters available.", 400)
    if not BUSY.acquire(blocking=False):
        return jerr("Another task is currently running.", 409)
    sel = {int(fc["i"]) for fc in S["failed_clips"]}
    with STATE_LOCK:
        S.update(state="running", phase="render", cancel=False, cur_clip="", clip_pct=0.0)
    threading.Thread(
        target=job_make,
        args=(
            sel, args_r["cam"], args_r["captions"], args_r["credit"], args_r["model_name"],
            args_r["logo"], args_r["opts"], args_r["use_len"], args_r.get("branding_cfg"), True,
        ),
        daemon=True,
    ).start()
    return jsonify(ok=True, retrying=sorted(sel))


@app.post("/api/preview")
def api_preview():
    try:
        d = body()
        if S["state"] not in ("ready", "done", "awaiting_approval") or not S["peaks"]:
            return jerr("Analyze a video first to generate live preview frames.", 400)
        check_job(d)
        cam, logo, opts, bcfg = parse_make(d)
        credit = "".join(c for c in str(d.get("credit", ""))[:100] if c.isprintable()).strip()
    except LookupError as e:
        return jerr(str(e), 404)
    except ValueError as e:
        return jerr(str(e), 400)
    if not BUSY.acquire(blocking=False):
        return jerr("Another task is currently running.", 409)
    S["cancel"] = False
    try:
        p = next((q for q in S["peaks"] if os.path.exists(q.get("seg", ""))), None)
        if p is None:
            return jerr("Preview segment cleaned up after export; re-analyze to inspect new frame.", 409)
        render_preview(p, cam, opts, logo, "normal", streamer_name=credit, branding_cfg=bcfg)
        return jsonify(ok=True)
    except Cancelled:
        return jerr("Cancelled.", 409)
    except Exception as e:
        return jerr(f"Preview render failed: {e}", 500)
    finally:
        BUSY.release()


# ---------------- Branding, Custom Logo & AI Settings APIs ----------------
@app.route("/api/settings/branding", methods=["GET", "POST"])
def api_settings_branding():
    if request.method == "GET":
        cfg = CFG_STORE.load()
        return jsonify(branding=cfg["branding"], layout=cfg["layout"])
    try:
        d = body()
        if isinstance(d.get("branding"), dict):
            CFG_STORE.update_section("branding", d["branding"])
        if isinstance(d.get("layout"), dict):
            CFG_STORE.update_section("layout", d["layout"])
        cfg = CFG_STORE.load()
        return jsonify(ok=True, branding=cfg["branding"], layout=cfg["layout"])
    except ValueError as e:
        return jerr(str(e), 400)


@app.post("/api/logo/upload")
def api_logo_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jerr("Choose a PNG, JPG, or WebP logo file.", 400)
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_LOGO_EXT:
        return jerr("Unsupported logo format. Upload PNG (transparent supported), JPG, or WebP.", 400)
    raw = f.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024 or len(raw) < 16:
        return jerr("Logo file must be under 10 MB.", 400)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return jerr("Could not decode uploaded image.", 400)
    os.makedirs(CUSTOM_LOGOS, exist_ok=True)
    base = slug(os.path.splitext(os.path.basename(f.filename))[0])
    fname = f"custom_{base}_{int(time.time())}.png"
    dest = os.path.join(CUSTOM_LOGOS, fname)
    # Save normalized PNG inside D:\ReelvynARC\assets\custom_logos\ (NEVER touches D:\ReelvynARC\logo.png)
    cv2.imwrite(dest, img)
    cfg = CFG_STORE.update_section("branding", {"branding_mode": "custom", "custom_logo_file": fname})
    return jsonify(ok=True, filename=fname, url=f"/api/logo/custom/{fname}", branding=cfg["branding"])


@app.get("/api/logo/custom/<filename>")
def api_logo_custom(filename):
    safe = os.path.basename(filename)
    if not safe or safe != filename:
        abort(404)
    return send_from_directory(os.path.abspath(CUSTOM_LOGOS), safe)


@app.post("/api/logo/reset")
def api_logo_reset():
    cfg = CFG_STORE.reset_branding()
    return jsonify(ok=True, branding=cfg["branding"])


@app.route("/api/settings/chat", methods=["GET", "POST"])
def api_settings_chat():
    if request.method == "GET":
        return jsonify(chat=CFG_STORE.load()["chat"])
    try:
        d = body()
        patch = {}
        if "enabled" in d:
            patch["enabled"] = bool(d["enabled"])
        if "pre_peak_window_sec" in d:
            patch["pre_peak_window_sec"] = num(d["pre_peak_window_sec"], "Chat Analysis Window (sec)", 5, 60, True)
        if "sensitivity" in d:
            if d["sensitivity"] not in ("low", "medium", "high"):
                raise ValueError("Chat sensitivity must be low, medium, or high.")
            patch["sensitivity"] = d["sensitivity"]
        cfg = CFG_STORE.update_section("chat", patch)["chat"]
        return jsonify(ok=True, chat=cfg)
    except ValueError as e:
        return jerr(str(e), 400)


@app.route("/api/settings/ai", methods=["GET", "POST"])
def api_settings_ai():
    if request.method == "GET":
        cfg = CFG_STORE.load()["ai"]
        kst = CFG_STORE.gemini_key_status()
        models, _, _ = list_compatible_models("")
        return jsonify(ai=cfg, key=kst, models=models, usage=S.get("ai_usage") or {})
    try:
        d = body()
        patch = {}
        for k in ("ai_mode", "gemini_model", "auto_fallback"):
            if k in d:
                patch[k] = d[k]
        if d.get("api_key"):
            CFG_STORE.save_gemini_key(str(d["api_key"]).strip())
        cfg = CFG_STORE.update_section("ai", patch)["ai"]
        S["active_ai_engine"] = _ai_engine_label(cfg)
        if S.get("state") == "error":
            S["state"] = "idle"
        return jsonify(ok=True, ai=cfg, key=CFG_STORE.gemini_key_status())
    except ValueError as e:
        return jerr(str(e), 400)


@app.post("/api/ai/test")
def api_ai_test():
    d = request.get_json(silent=True) or {}
    raw_key = str(d.get("api_key", "") or "").strip()
    use_key = raw_key or CFG_STORE.load_gemini_key()
    mdl = str(d.get("gemini_model") or CFG_STORE.load()["ai"].get("gemini_model") or "gemini-4-hydrogen").strip()
    res = test_connection(use_key, mdl)
    return jsonify(res), (200 if res.get("ok") else 400 if res.get("status_code") in (0, 400, 401, 403, 404) else 502)


@app.post("/api/ai/clear_key")
def api_ai_clear_key():
    CFG_STORE.clear_gemini_key()
    cfg = CFG_STORE.load()["ai"]
    S["active_ai_engine"] = _ai_engine_label(cfg)
    if S.get("state") == "error":
        S["state"] = "idle"
    return jsonify(ok=True, key=CFG_STORE.gemini_key_status())


@app.get("/api/ai/models")
def api_ai_models():
    key = CFG_STORE.load_gemini_key()
    models, live_ok, err = list_compatible_models(key)
    return jsonify(models=models, live=live_ok, error=err)


@app.get("/api/preview_<state>.png")
def preview_png(state):
    if state not in ("normal", "reaction"):
        abort(404)
    pth = os.path.join(TEMP, f"preview_{state}.png")
    return send_file(pth) if os.path.isfile(pth) else abort(404)


@app.get("/api/source_preview.jpg")
def source_preview():
    pth = os.path.join(TEMP, "preview.jpg")
    return send_file(pth) if os.path.isfile(pth) else abort(404)


@app.get("/api/logo.png")
def logo_png():
    return send_file(os.path.abspath(LOGO)) if os.path.isfile(LOGO) else abort(404)


@app.get("/api/app_icon.png")
def app_icon_png():
    target = APP_ICON if (APP_ICON and os.path.isfile(APP_ICON)) else LOGO
    return send_file(os.path.abspath(target)) if (target and os.path.isfile(target)) else abort(404)


@app.route("/api/settings/onboarding", methods=["GET", "POST"])
def api_settings_onboarding():
    if not CFG_STORE:
        return jsonify(onboarding={"completed": False, "version": APP_VERSION})
    if request.method == "GET":
        return jsonify(onboarding=CFG_STORE.load()["onboarding"])
    try:
        d = body()
        patch = {}
        if "completed" in d:
            patch["completed"] = bool(d["completed"])
        patch["version"] = APP_VERSION
        cfg = CFG_STORE.update_section("onboarding", patch)
        return jsonify(ok=True, onboarding=cfg["onboarding"])
    except ValueError as e:
        return jerr(str(e), 400)


# ---------------- Managed Temporary Outputs, 30-Min Expiry & Save As Dialog ----------------
def set_save_dialog_handler(fn) -> None:
    global _SAVE_DIALOG_FN
    _SAVE_DIALOG_FN = fn


def _mark_render_active(name: str, active: bool) -> None:
    with _REG_LOCK:
        if active:
            _ACTIVE_RENDERS.add(name)
        else:
            _ACTIVE_RENDERS.discard(name)


def _mark_download_active(names: list[str], active: bool) -> None:
    with _REG_LOCK:
        for n in names:
            if active:
                _ACTIVE_DOWNLOADS.add(n)
            else:
                _ACTIVE_DOWNLOADS.discard(n)


def _reg_path() -> str:
    return os.path.join(OUT, ".reelvyn_outputs.json") if OUT else ""


def _read_reg_unlocked() -> dict:
    p = _reg_path()
    if not p or not os.path.isfile(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_reg_unlocked(data: dict) -> None:
    p = _reg_path()
    if not p:
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{threading.get_ident()}.{time.time_ns()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
    os.replace(tmp, p)


def _safe_out_target(filename: str) -> str | None:
    if not OUT or not filename:
        return None
    base = os.path.basename(filename)
    if base != filename:
        return None
    out_abs = os.path.abspath(OUT)
    cand = os.path.abspath(os.path.join(out_abs, base))
    if os.path.commonpath([out_abs, cand]) != out_abs or cand == out_abs:
        return None
    return cand


def register_output(filename: str, srt_name: str | None = None, ttl_sec: int | None = None) -> None:
    if not OUT or not filename:
        return
    now = time.time()
    ttl = max(10, int(ttl_sec or OUTPUT_TTL_SEC))
    base = os.path.basename(filename)
    if not srt_name:
        cand_srt = os.path.splitext(base)[0] + ".srt"
        if os.path.isfile(os.path.join(OUT, cand_srt)):
            srt_name = cand_srt
    with _REG_LOCK:
        reg = _read_reg_unlocked()
        prev = reg.get(base) if isinstance(reg.get(base), dict) else {}
        reg[base] = {
            "created_at": now,
            "expires_at": now + ttl,
            "downloaded": bool(prev.get("downloaded", False)),
            "saved_paths": list(prev.get("saved_paths") or []),
            "srt": srt_name or prev.get("srt"),
        }
        _write_reg_unlocked(reg)


def mark_output_saved(filenames: list[str], dest_path: str) -> None:
    with _REG_LOCK:
        reg = _read_reg_unlocked()
        now = time.time()
        for fn in filenames:
            base = os.path.basename(fn)
            ent = reg.get(base) if isinstance(reg.get(base), dict) else {
                "created_at": now,
                "expires_at": now + OUTPUT_TTL_SEC,
                "srt": (os.path.splitext(base)[0] + ".srt") if os.path.isfile(os.path.join(OUT, os.path.splitext(base)[0] + ".srt")) else None,
            }
            ent["downloaded"] = True
            sp_list = list(ent.get("saved_paths") or [])
            if dest_path and dest_path not in sp_list:
                sp_list.append(dest_path)
            ent["saved_paths"] = sp_list[-5:]
            reg[base] = ent
        _write_reg_unlocked(reg)


def cleanup_expired_outputs() -> int:
    """Safely deletes expired undownloaded files inside OUT only; never touches active renders,
    active downloads, or user-saved files outside OUT."""
    if not OUT or not os.path.isdir(OUT):
        return 0
    out_abs = os.path.abspath(OUT)
    now = time.time()
    removed_count = 0
    removed_names: set[str] = set()

    with _REG_LOCK:
        reg = _read_reg_unlocked()
        changed = False

        # Adopt untracked MP4 files in OUT with mtime-based expiration
        try:
            disk_files = os.listdir(out_abs)
        except OSError:
            return 0
        for fn in disk_files:
            if fn.lower().endswith(".mp4") and fn not in reg and fn not in _ACTIVE_RENDERS:
                fp = _safe_out_target(fn)
                if fp and os.path.isfile(fp) and os.path.getsize(fp) > 1024:
                    mt = os.path.getmtime(fp)
                    srt_cand = os.path.splitext(fn)[0] + ".srt"
                    reg[fn] = {
                        "created_at": mt,
                        "expires_at": mt + OUTPUT_TTL_SEC,
                        "downloaded": False,
                        "saved_paths": [],
                        "srt": srt_cand if os.path.isfile(os.path.join(out_abs, srt_cand)) else None,
                    }
                    changed = True

        cur_clip_active = str(S.get("cur_clip") or "")
        for fn in list(reg.keys()):
            ent = reg.get(fn)
            if not isinstance(ent, dict):
                reg.pop(fn, None)
                changed = True
                continue
            fp = _safe_out_target(fn)
            if not fp or not os.path.isfile(fp):
                # Clean dangling SRT only if we owned this temp entry
                srt_fn = ent.get("srt")
                if srt_fn and srt_fn not in _ACTIVE_DOWNLOADS:
                    sp = _safe_out_target(srt_fn)
                    if sp and os.path.isfile(sp):
                        try:
                            os.remove(sp)
                        except OSError:
                            pass
                reg.pop(fn, None)
                changed = True
                continue

            if fn in _ACTIVE_RENDERS or fn in _ACTIVE_DOWNLOADS or (cur_clip_active and fn == cur_clip_active):
                continue
            if ent.get("downloaded"):
                continue

            if now >= float(ent.get("expires_at") or 0.0):
                try:
                    os.remove(fp)
                    removed_count += 1
                    removed_names.add(fn)
                except OSError:
                    continue
                srt_fn = ent.get("srt") or (os.path.splitext(fn)[0] + ".srt")
                if srt_fn not in _ACTIVE_DOWNLOADS:
                    sp = _safe_out_target(srt_fn)
                    if sp and os.path.isfile(sp):
                        try:
                            os.remove(sp)
                        except OSError:
                            pass
                reg.pop(fn, None)
                changed = True

        # Clean stale temporary ZIP or summary files older than OUTPUT_TTL_SEC inside OUT
        for fn in disk_files:
            low = fn.lower()
            if (low.endswith(".zip") or low.endswith("_summary.txt")) and fn not in _ACTIVE_DOWNLOADS:
                tp = _safe_out_target(fn)
                if tp and os.path.isfile(tp):
                    try:
                        if now - os.path.getmtime(tp) >= OUTPUT_TTL_SEC:
                            os.remove(tp)
                    except OSError:
                        pass

        # Clean stale preview files in TEMP when idle and older than OUTPUT_TTL_SEC
        if S.get("state") != "running" and TEMP and os.path.isdir(TEMP):
            for pv in ("preview.jpg", "preview_normal.png", "preview_reaction.png"):
                pp = os.path.join(TEMP, pv)
                if os.path.isfile(pp):
                    try:
                        if now - os.path.getmtime(pp) >= OUTPUT_TTL_SEC:
                            os.remove(pp)
                    except OSError:
                        pass

        if changed:
            try:
                _write_reg_unlocked(reg)
            except Exception:
                pass

    if removed_names:
        with STATE_LOCK:
            if S.get("clips"):
                S["clips"] = [c for c in S["clips"] if c not in removed_names]
        log(f"Auto-cleanup: removed {len(removed_names)} expired temporary output(s) (> {OUTPUT_TTL_SEC // 60}m undownloaded).")
    return removed_count


def clear_temp_outputs_for_new_session() -> int:
    """Immediately clears previous temporary session outputs inside OUT when a new job starts.
    Never touches active renders/downloads or user-saved files outside OUT."""
    if not OUT or not os.path.isdir(OUT):
        return 0
    out_abs = os.path.abspath(OUT)
    removed = 0
    with _REG_LOCK:
        reg = _read_reg_unlocked()
        try:
            disk_files = os.listdir(out_abs)
        except OSError:
            disk_files = []
        for fn in disk_files:
            low = fn.lower()
            if not (low.endswith(".mp4") or low.endswith(".srt") or low.endswith(".zip") or low.endswith("_summary.txt")):
                continue
            if fn in _ACTIVE_RENDERS or fn in _ACTIVE_DOWNLOADS:
                continue
            fp = _safe_out_target(fn)
            if fp and os.path.isfile(fp) and os.path.commonpath([out_abs, fp]) == out_abs:
                try:
                    os.remove(fp)
                    removed += 1
                    reg.pop(fn, None)
                except OSError:
                    pass
        for k in list(reg.keys()):
            if k not in _ACTIVE_RENDERS and k not in _ACTIVE_DOWNLOADS:
                reg.pop(k, None)
        try:
            _write_reg_unlocked(reg)
        except Exception:
            pass
    if removed:
        log(f"Cleared {removed} previous temporary output file(s) for new session.")
    return removed


def is_output_expired(filename: str) -> bool:
    cleanup_expired_outputs()
    base = os.path.basename(filename or "")
    fp = _safe_out_target(base)
    if not fp or not os.path.isfile(fp):
        return True
    if base.lower().endswith(".srt"):
        mp4_base = os.path.splitext(base)[0] + ".mp4"
        mp4_fp = _safe_out_target(mp4_base)
        return not (mp4_fp and os.path.isfile(mp4_fp))
    with _REG_LOCK:
        reg = _read_reg_unlocked()
        ent = reg.get(base)
        if not ent:
            return False
        if not ent.get("downloaded") and time.time() >= float(ent.get("expires_at") or 0.0):
            return True
    return False


def _start_cleanup_worker() -> None:
    global _CLEANUP_STARTED
    if _CLEANUP_STARTED:
        return
    _CLEANUP_STARTED = True

    def _loop():
        while True:
            time.sleep(15.0)
            try:
                cleanup_expired_outputs()
            except Exception:
                pass

    threading.Thread(target=_loop, daemon=True).start()


def _default_save_dir() -> str:
    last_dir = ""
    try:
        if CFG_STORE:
            last_dir = CFG_STORE.load().get("storage", {}).get("last_save_dir", "")
    except Exception:
        last_dir = ""
    out_abs = os.path.abspath(OUT).lower() if OUT else ""
    temp_abs = os.path.abspath(TEMP).lower() if TEMP else ""
    exe_abs = os.path.abspath(app_exe_dir()).lower()
    if last_dir and os.path.isdir(last_dir):
        ld_low = os.path.abspath(last_dir).lower()
        if not (ld_low == out_abs or ld_low.startswith(out_abs + os.sep) or ld_low.startswith(temp_abs) or ld_low.startswith(exe_abs)):
            return os.path.abspath(last_dir)
    vids = os.path.join(os.path.expanduser("~"), "Videos")
    return vids if os.path.isdir(vids) else os.path.expanduser("~")


def _win32_save_as_dialog(initial_dir: str, default_name: str, filter_pairs: list[tuple[str, str]], def_ext: str) -> str:
    if not IS_WIN:
        return ""
    import ctypes
    import ctypes.wintypes

    class OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ("lStructSize", ctypes.wintypes.DWORD),
            ("hwndOwner", ctypes.wintypes.HWND),
            ("hInstance", ctypes.wintypes.HINSTANCE),
            ("lpstrFilter", ctypes.wintypes.LPCWSTR),
            ("lpstrCustomFilter", ctypes.wintypes.LPWSTR),
            ("nMaxCustFilter", ctypes.wintypes.DWORD),
            ("nFilterIndex", ctypes.wintypes.DWORD),
            ("lpstrFile", ctypes.wintypes.LPWSTR),
            ("nMaxFile", ctypes.wintypes.DWORD),
            ("lpstrFileTitle", ctypes.wintypes.LPWSTR),
            ("nMaxFileTitle", ctypes.wintypes.DWORD),
            ("lpstrInitialDir", ctypes.wintypes.LPCWSTR),
            ("lpstrTitle", ctypes.wintypes.LPCWSTR),
            ("Flags", ctypes.wintypes.DWORD),
            ("nFileOffset", ctypes.wintypes.WORD),
            ("nFileExtension", ctypes.wintypes.WORD),
            ("lpstrDefExt", ctypes.wintypes.LPCWSTR),
            ("lCustData", ctypes.wintypes.LPARAM),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", ctypes.wintypes.LPCWSTR),
            ("pvReserved", ctypes.c_void_p),
            ("dwReserved", ctypes.wintypes.DWORD),
            ("FlagsEx", ctypes.wintypes.DWORD),
        ]

    user32 = ctypes.windll.user32
    cur_pid = os.getpid()
    hwnd = 0
    _hits = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def _own_cb(h, _lp):
        wpid = ctypes.wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(h, ctypes.byref(wpid))
        if wpid.value == cur_pid:
            tbuf = ctypes.create_unicode_buffer(128)
            user32.GetWindowTextW(h, tbuf, 128)
            if tbuf.value == "Reelvyn ARC":
                _hits.append(h)
                return False
        return True

    user32.EnumWindows(WNDENUMPROC(_own_cb), 0)
    hwnd = _hits[0] if _hits else 0
    buf = ctypes.create_unicode_buffer(default_name, 1024)
    flt = "\0".join(f"{lbl}\0{pat}" for lbl, pat in filter_pairs) + "\0\0"
    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.hwndOwner = hwnd
    ofn.lpstrFilter = flt
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.cast(buf, ctypes.wintypes.LPWSTR)
    ofn.nMaxFile = 1024
    ofn.lpstrInitialDir = initial_dir
    ofn.lpstrTitle = "Save Exported Reelvyn ARC File"
    ofn.Flags = 0x00000002 | 0x00000800 | 0x00000008  # OVERWRITEPROMPT | PATHMUSTEXIST | NOCHANGEDIR
    ofn.lpstrDefExt = def_ext.lstrip(".")
    ole32 = ctypes.windll.ole32
    hr_co = ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED required by Explorer File Dialog on worker threads
    try:
        if ctypes.windll.comdlg32.GetSaveFileNameW(ctypes.byref(ofn)):
            return buf.value
        err_code = ctypes.windll.comdlg32.CommDlgExtendedError()
        if err_code:
            log(f"Save As dialog returned code 0x{err_code:x}")
        return ""
    finally:
        if hr_co in (0, 1):
            ole32.CoUninitialize()


def _prompt_save_path(default_name: str, filter_pairs: list[tuple[str, str]], def_ext: str) -> str:
    init_dir = _default_save_dir()
    if _SAVE_DIALOG_FN is not None:
        return str(_SAVE_DIALOG_FN(init_dir, default_name, filter_pairs, def_ext) or "").strip()
    return _win32_save_as_dialog(init_dir, default_name, filter_pairs, def_ext)


def _remember_save_dir(dest_path: str) -> None:
    try:
        folder = os.path.dirname(os.path.abspath(dest_path))
        if folder and os.path.isdir(folder) and CFG_STORE:
            CFG_STORE.update_section("storage", {"last_save_dir": folder})
    except Exception:
        pass


@app.post("/api/save/file")
def api_save_file():
    cleanup_expired_outputs()
    try:
        d = body()
        fname = os.path.basename(str(d.get("name") or "").strip())
    except ValueError as e:
        return jerr(str(e), 400)
    if not fname or not fname.lower().endswith((".mp4", ".srt")):
        return jerr("Invalid file name.", 400)
    if is_output_expired(fname):
        return jerr("This temporary output has expired and been cleaned up.", 410)
    src_path = _safe_out_target(fname)
    if not src_path or not os.path.isfile(src_path):
        return jerr("Output file not found.", 404)

    ext = os.path.splitext(fname)[1].lower()
    if ext == ".srt":
        pairs = [("SubRip Subtitles (*.srt)", "*.srt"), ("All Files (*.*)", "*.*")]
    else:
        pairs = [("MP4 Video (*.mp4)", "*.mp4"), ("All Files (*.*)", "*.*")]

    _mark_download_active([fname], True)
    try:
        dest = _prompt_save_path(fname, pairs, ext)
        if not dest:
            return jsonify(ok=False, cancelled=True)
        dest_abs = os.path.abspath(dest)
        os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
        tmp_dst = f"{dest_abs}.{os.getpid()}.part"
        shutil.copy2(src_path, tmp_dst)
        os.replace(tmp_dst, dest_abs)

        # Also copy companion SRT cleanly if user is saving MP4 into a folder without it
        srt_saved = False
        if ext == ".mp4":
            srt_name = os.path.splitext(fname)[0] + ".srt"
            srt_src = _safe_out_target(srt_name)
            if srt_src and os.path.isfile(srt_src):
                srt_dest = os.path.splitext(dest_abs)[0] + ".srt"
                try:
                    shutil.copy2(srt_src, srt_dest)
                    srt_saved = True
                except Exception:
                    pass

        mp4_key = os.path.splitext(fname)[0] + ".mp4" if ext == ".srt" else fname
        mark_output_saved([mp4_key], dest_abs)
        _remember_save_dir(dest_abs)
        return jsonify(ok=True, saved_path=dest_abs, folder=os.path.dirname(dest_abs), name=os.path.basename(dest_abs), srt_saved=srt_saved)
    except Exception as e:
        return jerr(f"Could not save file: {e}", 500)
    finally:
        _mark_download_active([fname], False)


@app.post("/api/save/zip")
def api_save_zip():
    cleanup_expired_outputs()
    names = _verify_disk_clips(S["clips"])
    if not names and os.path.isdir(OUT):
        mp4s = [
            f for f in os.listdir(OUT)
            if f.lower().endswith(".mp4") and os.path.isfile(os.path.join(OUT, f)) and os.path.getsize(os.path.join(OUT, f)) > 1000
        ]
        mp4s.sort(key=lambda fn: os.path.getmtime(os.path.join(OUT, fn)), reverse=True)
        names = mp4s[:20]
    if not names:
        return jerr("No active temporary Shorts available to zip.", 404)

    btag = f"_B{S['batch_num']}" if S.get("batch_mode") else ""
    tag = S["job"] or "exported"
    def_zip = f"ReelvynARC_{tag}{btag}_clips.zip"
    pairs = [("ZIP Archive (*.zip)", "*.zip"), ("All Files (*.*)", "*.*")]

    _mark_download_active(names, True)
    try:
        dest = _prompt_save_path(def_zip, pairs, ".zip")
        if not dest:
            return jsonify(ok=False, cancelled=True)
        dest_abs = os.path.abspath(dest)
        os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
        tmp_zip = f"{dest_abs}.{os.getpid()}.part"
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as z:
            for c in names:
                cp = _safe_out_target(c)
                if cp and os.path.isfile(cp):
                    z.write(cp, c)
                    srt_name = os.path.splitext(c)[0] + ".srt"
                    sp = _safe_out_target(srt_name)
                    if sp and os.path.isfile(sp):
                        z.write(sp, srt_name)
        os.replace(tmp_zip, dest_abs)
        mark_output_saved(names, dest_abs)
        _remember_save_dir(dest_abs)
        return jsonify(ok=True, saved_path=dest_abs, folder=os.path.dirname(dest_abs), name=os.path.basename(dest_abs), count=len(names))
    except Exception as e:
        return jerr(f"Could not save ZIP archive: {e}", 500)
    finally:
        _mark_download_active(names, False)


@app.post("/api/cancel")
def api_cancel():
    d = request.get_json(silent=True) or {}
    req_job = str(d.get("job") or "").strip() if isinstance(d, dict) else ""
    with STATE_LOCK:
        if S.get("state") != "running":
            return jsonify(ok=True, ignored=True)
        cur_job = str(S.get("job") or "").strip()
        if req_job and cur_job and req_job != cur_job:
            return jsonify(ok=True, ignored=True)
        S["cancel"] = True
    kill_all()
    return jsonify(ok=True, job=S.get("job"))


@app.get("/api/zip")
def api_zip():
    cleanup_expired_outputs()
    names = _verify_disk_clips(S["clips"])
    if not names and os.path.isdir(OUT):
        mp4s = [
            f for f in os.listdir(OUT)
            if f.lower().endswith(".mp4") and os.path.isfile(os.path.join(OUT, f)) and os.path.getsize(os.path.join(OUT, f)) > 1000
        ]
        mp4s.sort(key=lambda fn: os.path.getmtime(os.path.join(OUT, fn)), reverse=True)
        names = mp4s[:20]
    if not names:
        abort(404)
    btag = f"_B{S['batch_num']}" if S.get("batch_mode") else ""
    tag = S["job"] or "exported"
    zp = os.path.join(OUT, f"ReelvynARC_{tag}{btag}_clips.zip")
    _mark_download_active(names, True)
    try:
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for c in names:
                cp = _safe_out_target(c)
                if cp and os.path.isfile(cp):
                    z.write(cp, c)
        mark_output_saved(names, zp)
        return send_file(zp, as_attachment=True)
    finally:
        _mark_download_active(names, False)


@app.get("/api/outputs")
def api_outputs():
    """Lists active, non-expired temporary MP4 files in OUT with expiration timers & saved status."""
    cleanup_expired_outputs()
    items = []
    out_dir = os.path.abspath(OUT) if OUT else ""
    now = time.time()
    if out_dir and os.path.isdir(out_dir):
        with _REG_LOCK:
            reg = _read_reg_unlocked()
        names = []
        for fn in os.listdir(out_dir):
            if fn.lower().endswith(".mp4"):
                fp = os.path.join(out_dir, fn)
                if os.path.isfile(fp) and os.path.getsize(fp) > 1024:
                    names.append((os.path.getmtime(fp), fn, fp))
        names.sort(key=lambda x: x[0], reverse=True)
        for mtime, fn, fp in names[:60]:
            ent = reg.get(fn) if isinstance(reg.get(fn), dict) else {}
            downloaded = bool(ent.get("downloaded", False))
            exp_at = float(ent.get("expires_at") or (mtime + OUTPUT_TTL_SEC))
            rem_sec = 0 if downloaded else max(0, int(round(exp_at - now)))
            if (not downloaded) and rem_sec <= 0:
                continue
            u = quote(fn)
            base = os.path.splitext(fn)[0]
            saved_paths = list(ent.get("saved_paths") or [])
            items.append({
                "name": fn,
                "size": os.path.getsize(fp),
                "mtime": round(mtime, 1),
                "created_at": round(float(ent.get("created_at") or mtime), 1),
                "expires_at": round(exp_at, 1),
                "remaining_sec": rem_sec,
                "downloaded": downloaded,
                "saved_path": saved_paths[-1] if saved_paths else "",
                "gdrive_url": str(ent.get("gdrive_url") or ""),
                "url": f"/files/{u}",
                "dl_url": f"/files/{u}?dl=1",
                "has_srt": os.path.isfile(os.path.join(out_dir, base + ".srt")),
            })
    last_dir = ""
    try:
        if CFG_STORE:
            last_dir = CFG_STORE.load().get("storage", {}).get("last_save_dir", "")
    except Exception:
        pass
    return jsonify(path=OUT, last_save_dir=last_dir, ttl_sec=OUTPUT_TTL_SEC, total=len(items), items=items)


def _mark_output_gdrive(filename: str, file_id: str, web_url: str, sync_path: str = "") -> None:
    if not OUT or not filename:
        return
    base = os.path.basename(filename)
    with _REG_LOCK:
        reg = _read_reg_unlocked()
        ent = reg.get(base) if isinstance(reg.get(base), dict) else {
            "created_at": time.time(),
            "expires_at": time.time() + OUTPUT_TTL_SEC,
            "downloaded": False,
            "saved_paths": [],
        }
        if file_id:
            ent["gdrive_id"] = str(file_id)
        if web_url:
            ent["gdrive_url"] = str(web_url)
        if sync_path:
            ent["gdrive_sync_path"] = str(sync_path)
            ent["downloaded"] = True
            sp_list = list(ent.get("saved_paths") or [])
            if sync_path not in sp_list:
                sp_list.append(sync_path)
            ent["saved_paths"] = sp_list[-5:]
        reg[base] = ent
        _write_reg_unlocked(reg)


def _win32_pick_folder(title: str = "Select your Google Drive Sync Folder (My Drive)") -> str:
    if not IS_WIN:
        return ""
    import ctypes
    import ctypes.wintypes

    class BROWSEINFOW(ctypes.Structure):
        _fields_ = [
            ("hwndOwner", ctypes.wintypes.HWND),
            ("pidlRoot", ctypes.c_void_p),
            ("pszDisplayName", ctypes.wintypes.LPWSTR),
            ("lpszTitle", ctypes.wintypes.LPCWSTR),
            ("ulFlags", ctypes.wintypes.UINT),
            ("lpfn", ctypes.c_void_p),
            ("lParam", ctypes.wintypes.LPARAM),
            ("iImage", ctypes.c_int),
        ]

    ole32 = ctypes.windll.ole32
    shell32 = ctypes.windll.shell32
    hr = ole32.CoInitializeEx(None, 2)
    try:
        disp = ctypes.create_unicode_buffer(260)
        bi = BROWSEINFOW()
        bi.hwndOwner = 0
        bi.pszDisplayName = ctypes.cast(disp, ctypes.wintypes.LPWSTR)
        bi.lpszTitle = title
        bi.ulFlags = 0x0001 | 0x0040  # BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE
        pidl = shell32.SHBrowseForFolderW(ctypes.byref(bi))
        if not pidl:
            return ""
        try:
            out_buf = ctypes.create_unicode_buffer(1024)
            if shell32.SHGetPathFromIDListW(pidl, out_buf):
                return out_buf.value
            return ""
        finally:
            ole32.CoTaskMemFree(pidl)
    finally:
        if hr in (0, 1):
            ole32.CoUninitialize()


def _resolve_active_gdrive_mode(gd_cfg: dict, auth_st: dict) -> tuple[str, str]:
    """Returns (active_mode, sync_root) among ('oauth'|'sync'|'disabled'|'none')."""
    if not gd_cfg.get("enabled", True):
        return "disabled", ""
    pref = gd_cfg.get("mode", "auto")
    sdir = str(gd_cfg.get("sync_dir") or "").strip()
    detected = detect_local_gdrive_dirs()
    eff_sync = sdir if (sdir and os.path.isdir(sdir)) else (detected[0] if detected else "")
    if pref == "oauth":
        return ("oauth", "") if auth_st.get("connected") else ("none", "")
    if pref == "sync":
        return ("sync", eff_sync) if eff_sync else ("none", "")
    if auth_st.get("connected"):
        return "oauth", ""
    if eff_sync:
        return "sync", eff_sync
    return "none", ""


def _gdrive_upload_worker(
    mode: str, items: list[dict], folder_name: str, folder_id: str, include_srt: bool,
    target_mode: str = "oauth", sync_root: str = "",
) -> None:
    lock_names = [it["name"] for it in items]
    try:
        tok = ""
        dest_id = ""
        def _save_tok(patch: dict):
            if CFG_STORE:
                CFG_STORE.save_gdrive_creds(patch)

        if target_mode == "oauth":
            creds = CFG_STORE.load_gdrive_creds() if CFG_STORE else {}
            tok = ensure_valid_token(creds, save_cb=_save_tok)
            dest_id = ensure_drive_folder(tok, folder_name, folder_id)

        results = []
        total = len(items)
        for idx, it in enumerate(items):
            if GDRIVE_CANCEL.is_set():
                raise CancelledUpload()
            with GDRIVE_LOCK:
                GDRIVE_STATE.update(
                    current_file=it["name"],
                    file_pct=0.0,
                    done_count=idx,
                    total_count=total,
                    overall_pct=round((idx / max(1, total)) * 100.0, 1),
                )

            def _on_pct(pct: float, i0=idx):
                with GDRIVE_LOCK:
                    GDRIVE_STATE["file_pct"] = round(pct, 1)
                    GDRIVE_STATE["overall_pct"] = round(((i0 + pct / 100.0) / max(1, total)) * 100.0, 1)

            if target_mode == "sync":
                res = upload_file_to_sync_folder(
                    file_path=it["path"],
                    dest_root=sync_root,
                    folder_name=folder_name,
                    progress_cb=_on_pct,
                    cancel_event=GDRIVE_CANCEL,
                )
                lpath = res.get("local_path", "")
                _mark_output_gdrive(it["name"], "", "", sync_path=lpath)
                results.append({
                    "name": it["name"],
                    "id": "",
                    "url": "",
                    "local_path": lpath,
                    "kind": it["kind"],
                })
                log(f"  [Google Drive Free Sync] Saved {it['name']} -> {lpath}")
            else:
                creds = CFG_STORE.load_gdrive_creds() if CFG_STORE else {}
                tok = ensure_valid_token(creds, save_cb=_save_tok)
                res = upload_file_resumable(
                    access_token=tok,
                    file_path=it["path"],
                    mime_type=it["mime"],
                    parent_folder_id=dest_id,
                    progress_cb=_on_pct,
                    cancel_event=GDRIVE_CANCEL,
                )
                _mark_output_gdrive(it["name"], res.get("id", ""), res.get("webViewLink", ""))
                results.append({
                    "name": it["name"],
                    "id": res.get("id", ""),
                    "url": res.get("webViewLink", ""),
                    "local_path": "",
                    "kind": it["kind"],
                })
                log(f"  [Google Drive] Uploaded {it['name']} -> {res.get('webViewLink', '')}")

        with GDRIVE_LOCK:
            GDRIVE_STATE.update(
                state="done",
                mode=mode,
                current_file="",
                file_pct=100.0,
                done_count=total,
                total_count=total,
                overall_pct=100.0,
                results=results,
                error="",
            )
    except CancelledUpload:
        with GDRIVE_LOCK:
            GDRIVE_STATE.update(
                state="cancelled",
                current_file="",
                file_pct=0.0,
                error="Google Drive upload cancelled.",
            )
        log("  [Google Drive] Upload cancelled by user.")
    except GDriveError as ge:
        with GDRIVE_LOCK:
            GDRIVE_STATE.update(state="error", current_file="", error=ge.safe_message)
        log(f"  [Google Drive ERROR] {ge.safe_message}")
    except Exception as exc:
        with GDRIVE_LOCK:
            GDRIVE_STATE.update(state="error", current_file="", error=str(exc))
        log(f"  [Google Drive ERROR] {exc}")
    finally:
        _mark_download_active(lock_names, False)
        GDRIVE_CANCEL.clear()
        GDRIVE_BUSY.release()


@app.route("/api/gdrive/settings", methods=["GET", "POST"])
def api_gdrive_settings():
    if request.method == "GET":
        return jsonify(settings=CFG_STORE.load()["gdrive"], auth=CFG_STORE.gdrive_status())
    try:
        d = body()
        patch = {}
        if "enabled" in d:
            patch["enabled"] = bool(d["enabled"])
        if "mode" in d:
            if d["mode"] not in ("auto", "sync", "oauth"):
                raise ValueError("Google Drive mode must be auto, sync, or oauth.")
            patch["mode"] = d["mode"]
        if "sync_dir" in d:
            raw_sd = str(d.get("sync_dir") or "").strip()
            if raw_sd:
                abs_sd = os.path.abspath(raw_sd)
                if not os.path.isdir(abs_sd):
                    raise ValueError(f"Google Drive Sync folder not found: {raw_sd}")
                patch["sync_dir"] = abs_sd
            else:
                patch["sync_dir"] = ""
        if "folder_name" in d:
            patch["folder_name"] = str(d.get("folder_name") or "Reelvyn ARC Shorts").strip()[:80] or "Reelvyn ARC Shorts"
        if "folder_id" in d:
            raw_f = str(d.get("folder_id") or "").strip()
            patch["folder_id"] = extract_folder_id(raw_f) if raw_f else ""
        if "include_srt" in d:
            patch["include_srt"] = bool(d["include_srt"])
        cred_patch = {}
        if d.get("client_json"):
            cid, csec = parse_client_json(str(d["client_json"]))
            cred_patch["client_id"] = cid
            cred_patch["client_secret"] = csec
        else:
            if d.get("client_id") is not None and str(d["client_id"]).strip():
                cred_patch["client_id"] = str(d["client_id"]).strip()
            if d.get("client_secret") is not None and str(d["client_secret"]).strip():
                cred_patch["client_secret"] = str(d["client_secret"]).strip()
        if cred_patch:
            CFG_STORE.save_gdrive_creds(cred_patch)
        cfg = CFG_STORE.update_section("gdrive", patch)["gdrive"] if patch else CFG_STORE.load()["gdrive"]
        return jsonify(ok=True, settings=cfg, auth=CFG_STORE.gdrive_status())
    except ValueError as e:
        return jerr(str(e), 400)


@app.get("/api/gdrive/status")
def api_gdrive_status():
    cfg = CFG_STORE.load()["gdrive"]
    auth = CFG_STORE.gdrive_status()
    active_mode, sync_root = _resolve_active_gdrive_mode(cfg, auth)
    detected = detect_local_gdrive_dirs()
    with GDRIVE_LOCK:
        st_copy = dict(GDRIVE_STATE)
        st_copy["results"] = list(GDRIVE_STATE.get("results") or [])
    return jsonify(
        settings=cfg,
        auth=auth,
        active_mode=active_mode,
        sync_dir=sync_root,
        detected_sync_dirs=detected,
        ready=active_mode in ("oauth", "sync"),
        upload=st_copy,
    )


@app.post("/api/gdrive/connect_free")
def api_gdrive_connect_free():
    try:
        d = body()
    except ValueError:
        d = {}
    raw_sd = str(d.get("sync_dir") or "").strip()
    if d.get("pick_folder"):
        chosen = _win32_pick_folder("Select your Google Drive folder (My Drive / Google Drive)")
        if not chosen:
            return jsonify(ok=False, cancelled=True)
        raw_sd = chosen
    if raw_sd:
        abs_sd = os.path.abspath(raw_sd)
        if not os.path.isdir(abs_sd):
            return jerr(f"Selected folder does not exist: {raw_sd}", 400)
    else:
        detected = detect_local_gdrive_dirs()
        saved_sd = str(CFG_STORE.load()["gdrive"].get("sync_dir") or "").strip()
        if saved_sd and os.path.isdir(saved_sd):
            abs_sd = saved_sd
        elif detected:
            abs_sd = detected[0]
        else:
            return jerr(
                "No Google Drive Desktop 'My Drive' folder auto-detected. "
                "Click 'Choose Drive Folder (Free)' to select your Google Drive folder, "
                "or enter a free Google OAuth Desktop Client ID.",
                400,
            )
    cfg = CFG_STORE.update_section("gdrive", {"enabled": True, "mode": "sync", "sync_dir": abs_sd})["gdrive"]
    log(f"  [Google Drive Free Sync] Connected to {abs_sd}")
    return jsonify(ok=True, active_mode="sync", sync_dir=abs_sd, settings=cfg)


@app.post("/api/gdrive/connect")
def api_gdrive_connect():
    try:
        d = body()
    except ValueError as e:
        return jerr(str(e), 400)
    creds = CFG_STORE.load_gdrive_creds() if CFG_STORE else {}
    cid = str(d.get("client_id") or creds.get("client_id") or "").strip()
    csec = str(d.get("client_secret") or creds.get("client_secret") or "").strip()
    if not cid:
        # Continue with 100% Free Sync Folder if Google Drive Desktop ('My Drive') is mounted
        detected = detect_local_gdrive_dirs()
        saved_sd = str(CFG_STORE.load()["gdrive"].get("sync_dir") or "").strip()
        free_dir = saved_sd if (saved_sd and os.path.isdir(saved_sd)) else (detected[0] if detected else "")
        if free_dir:
            cfg = CFG_STORE.update_section("gdrive", {"enabled": True, "mode": "sync", "sync_dir": free_dir})["gdrive"]
            log(f"  [Google Drive Free Sync] Auto-connected to {free_dir}")
            return jsonify(ok=True, active_mode="sync", sync_dir=free_dir, settings=cfg)
        return jerr(
            "Choose a free Google Drive Desktop folder ('Choose Drive Folder (Free)') "
            "or paste a free Google OAuth Desktop Client ID (or import credentials.json).",
            400,
        )
    CFG_STORE.save_gdrive_creds({"client_id": cid, "client_secret": csec})
    CFG_STORE.update_section("gdrive", {"enabled": True, "mode": "oauth"})
    if not GDRIVE_OAUTH_LOCK.acquire(blocking=False):
        return jerr("Google sign-in is already waiting for browser authorization.", 409)

    open_br = bool(d.get("open_browser", True))
    url_ev = threading.Event()
    holder = {"url": "", "err": ""}
    with GDRIVE_LOCK:
        GDRIVE_STATE.update(oauth_pending=True, oauth_url="", oauth_error="")

    def _on_url(u: str):
        holder["url"] = u
        with GDRIVE_LOCK:
            GDRIVE_STATE["oauth_url"] = u
        url_ev.set()

    def _oauth_bg():
        try:
            tok_info = run_oauth_loopback(cid, csec, timeout_sec=180.0, open_browser=open_br, on_url=_on_url)
            CFG_STORE.save_gdrive_creds({
                "access_token": tok_info["access_token"],
                "refresh_token": tok_info.get("refresh_token", ""),
                "expires_at": tok_info.get("expires_at", 0.0),
            })
            CFG_STORE.update_section("gdrive", {
                "account_email": tok_info.get("account_email", ""),
                "account_name": tok_info.get("account_name", ""),
            })
            with GDRIVE_LOCK:
                GDRIVE_STATE.update(oauth_pending=False, oauth_error="")
            log(f"  [Google Drive] Connected ({tok_info.get('account_email') or 'authorized'}).")
        except Exception as exc:
            msg = getattr(exc, "safe_message", None) or str(exc)
            holder["err"] = msg
            url_ev.set()
            with GDRIVE_LOCK:
                GDRIVE_STATE.update(oauth_pending=False, oauth_error=msg)
        finally:
            GDRIVE_OAUTH_LOCK.release()

    threading.Thread(target=_oauth_bg, daemon=True).start()
    url_ev.wait(timeout=4.0)
    if holder["err"] and not holder["url"]:
        return jerr(holder["err"], 400)
    return jsonify(ok=True, auth_url=holder["url"])


@app.post("/api/gdrive/disconnect")
def api_gdrive_disconnect():
    try:
        d = body()
    except ValueError:
        d = {}
    clear_all = bool(d.get("clear_client", False))
    CFG_STORE.clear_gdrive_tokens(clear_all=clear_all)
    cfg = CFG_STORE.update_section("gdrive", {"account_email": "", "account_name": ""})["gdrive"]
    with GDRIVE_LOCK:
        GDRIVE_STATE.update(oauth_pending=False, oauth_url="", oauth_error="", error="")
    return jsonify(ok=True, settings=cfg, auth=CFG_STORE.gdrive_status())


@app.post("/api/gdrive/upload")
def api_gdrive_upload():
    cleanup_expired_outputs()
    try:
        d = body()
    except ValueError as e:
        return jerr(str(e), 400)

    mode = str(d.get("mode") or "selected").strip().lower()
    if mode not in ("selected", "all"):
        return jerr("Upload mode must be 'selected' or 'all'.", 400)
    gd_cfg = CFG_STORE.load()["gdrive"] if CFG_STORE else dict(DEFAULT_SETTINGS["gdrive"])
    auth_st = CFG_STORE.gdrive_status() if CFG_STORE else {"connected": False}
    target_mode, sync_root = _resolve_active_gdrive_mode(gd_cfg, auth_st)
    if target_mode == "disabled":
        return jerr("Google Drive integration is disabled in Settings.", 400)
    if target_mode == "none":
        return jerr(
            "Google Drive is not connected yet. Open Settings -> Other Advanced Settings -> Google Drive Upload "
            "and click 'Choose Drive Folder (Free)' or connect with a free Google OAuth Desktop Client ID.",
            400,
        )

    include_srt = bool(d.get("include_srt", gd_cfg.get("include_srt", True)))
    folder_name = str(d.get("folder_name") or gd_cfg.get("folder_name") or "Reelvyn ARC Shorts").strip()
    raw_fid = str(d.get("folder_id") if "folder_id" in d else gd_cfg.get("folder_id", "")).strip()
    try:
        folder_id = extract_folder_id(raw_fid) if raw_fid else ""
    except ValueError as e:
        return jerr(str(e), 400)

    mp4_names: list[str] = []
    if mode == "selected":
        raw_files = d.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            return jerr("Select at least one Short to upload to Google Drive.", 400)
        seen = set()
        for rf in raw_files:
            if not isinstance(rf, str) or not rf.strip():
                return jerr("Invalid filename in selection.", 400)
            fn = rf.strip()
            if os.path.basename(fn) != fn or not fn.lower().endswith(".mp4"):
                return jerr(f"Invalid clip filename: {fn}", 400)
            fp = _safe_out_target(fn)
            if not fp or not os.path.isfile(fp) or is_output_expired(fn):
                return jerr(f"Clip is no longer available or expired: {fn}", 410)
            if fn not in seen:
                seen.add(fn)
                mp4_names.append(fn)
    else:
        if not OUT or not os.path.isdir(OUT):
            return jerr("No active Shorts available to upload.", 404)
        cands = []
        for fn in os.listdir(OUT):
            if fn.lower().endswith(".mp4"):
                fp = _safe_out_target(fn)
                if fp and os.path.isfile(fp) and os.path.getsize(fp) > 1024 and not is_output_expired(fn):
                    cands.append((os.path.getmtime(fp), fn))
        cands.sort(key=lambda x: x[0], reverse=True)
        mp4_names = [x[1] for x in cands]
        if not mp4_names:
            return jerr("No active exported Shorts found to upload.", 404)

    queue: list[dict] = []
    for mp4_fn in mp4_names:
        mp4_fp = _safe_out_target(mp4_fn)
        queue.append({"name": mp4_fn, "path": mp4_fp, "mime": "video/mp4", "kind": "mp4"})
        if include_srt:
            srt_fn = os.path.splitext(mp4_fn)[0] + ".srt"
            srt_fp = _safe_out_target(srt_fn)
            if srt_fp and os.path.isfile(srt_fp) and os.path.getsize(srt_fp) > 0:
                queue.append({"name": srt_fn, "path": srt_fp, "mime": "application/x-subrip", "kind": "srt"})

    if not GDRIVE_BUSY.acquire(blocking=False):
        return jerr("A Google Drive upload is already in progress.", 409)

    GDRIVE_CANCEL.clear()
    _mark_download_active([q["name"] for q in queue], True)
    with GDRIVE_LOCK:
        GDRIVE_STATE.update(
            state="running",
            mode=mode,
            current_file=queue[0]["name"],
            file_pct=0.0,
            done_count=0,
            total_count=len(queue),
            overall_pct=0.0,
            results=[],
            error="",
        )
    threading.Thread(
        target=_gdrive_upload_worker,
        args=(mode, queue, folder_name, folder_id, include_srt),
        kwargs={"target_mode": target_mode, "sync_root": sync_root},
        daemon=True,
    ).start()
    return jsonify(ok=True, mode=mode, count=len(queue), files=[q["name"] for q in queue])


@app.post("/api/gdrive/cancel")
def api_gdrive_cancel():
    GDRIVE_CANCEL.set()
    return jsonify(ok=True)


@app.get("/api/history")
def api_history():
    """Returns processed video history records from D:\\ReelvynARC\\cache\\sessions."""
    items = []
    out_dir = os.path.abspath(OUT) if OUT else ""
    running_key = source_key(S["source"]) if (S.get("state") == "running" and S.get("source")) else None
    if STORE and os.path.isdir(STORE.root):
        found = []
        with STORE._lock:
            for name in os.listdir(STORE.root):
                sp = os.path.join(STORE.root, name, "session.json")
                if os.path.isfile(sp):
                    try:
                        with open(sp, "r", encoding="utf-8") as f:
                            st = json.load(f)
                        found.append((os.path.getmtime(sp), name, st))
                    except Exception:
                        pass
        found.sort(key=lambda x: x[0], reverse=True)
        for mtime, key, st in found[:50]:
            comp = st.get("completed_batches") or {}
            partials = st.get("partial_renders") or {}
            tot = int(st.get("total_batches", 1))
            src = str(st.get("source") or "")
            raw_names = []
            seen_names = set()
            for info in comp.values():
                for fn in (info or {}).get("clips", []):
                    bn = os.path.basename(str(fn))
                    if bn and bn not in seen_names:
                        seen_names.add(bn)
                        raw_names.append(bn)
            for bdict in partials.values():
                if isinstance(bdict, dict):
                    for fn in bdict.values():
                        bn = os.path.basename(str(fn))
                        if bn and bn not in seen_names:
                            seen_names.add(bn)
                            raw_names.append(bn)

            exported_files = []
            if out_dir and os.path.isdir(out_dir):
                for bn in raw_names:
                    fp = os.path.join(out_dir, bn)
                    if os.path.isfile(fp) and os.path.getsize(fp) > 1024:
                        u = quote(bn)
                        base = os.path.splitext(bn)[0]
                        exported_files.append({
                            "name": bn,
                            "size": os.path.getsize(fp),
                            "url": f"/files/{u}",
                            "dl_url": f"/files/{u}?dl=1",
                            "has_srt": os.path.isfile(os.path.join(out_dir, base + ".srt")),
                        })

            raw_status = st.get("status")
            if raw_status in ("Completed", "Failed", "Cancelled"):
                status = raw_status
            elif st.get("interrupted_stage") == "error":
                status = "Failed"
            elif len(comp) > 0 or len(raw_names) > 0:
                status = "Completed"
            else:
                status = "Cancelled"

            items.append({
                "session_id": key,
                "source": src,
                "is_youtube": bool(re.search(r"(youtube\.com|youtu\.be)", src, re.I)),
                "title": st.get("title") or "Untitled Video",
                "duration": float(st.get("duration", 0) or 0),
                "completed_batches": len(comp),
                "total_batches": tot,
                "batch_mode": bool(st.get("batch_mode", False) or tot > 1),
                "clips_count": max(len(raw_names), len(exported_files)),
                "exported_files": exported_files,
                "has_exports": bool(exported_files),
                "status": status,
                "is_running": bool(running_key and running_key == key),
                "interrupted_stage": st.get("interrupted_stage"),
                "updated": st.get("updated_at") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)),
            })
    return jsonify(items=items, total=len(items))


@app.delete("/api/history/<session_id>")
def api_history_delete(session_id):
    """Deletes a single history record from cache/sessions without touching outputs or config."""
    if not STORE or not os.path.isdir(STORE.root):
        return jerr("History store unavailable.", 404)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id or ""):
        return jerr("Invalid session ID.", 400)
    if S.get("state") == "running" and S.get("source") and source_key(S["source"]) == session_id:
        return jerr("Cannot delete history for a currently running job.", 409)
    root_abs = os.path.abspath(STORE.root)
    target = os.path.abspath(os.path.join(root_abs, session_id))
    if os.path.commonpath([root_abs, target]) != root_abs or target == root_abs:
        return jerr("Invalid history path.", 400)
    with STORE._lock:
        if not os.path.isdir(target):
            return jerr("History entry not found.", 404)
        try:
            shutil.rmtree(target)
        except Exception as e:
            return jerr(f"Could not delete history entry: {e}", 500)
    return jsonify(ok=True, deleted=session_id)


@app.delete("/api/history")
def api_history_clear():
    """Clears stored history records from cache/sessions without deleting outputs, settings, or running jobs."""
    if not STORE or not os.path.isdir(STORE.root):
        return jsonify(ok=True, deleted_count=0, skipped_running=False)
    active_key = source_key(S["source"]) if (S.get("state") == "running" and S.get("source")) else None
    root_abs = os.path.abspath(STORE.root)
    deleted_count = 0
    skipped_running = False
    with STORE._lock:
        for name in list(os.listdir(root_abs)):
            if active_key and name == active_key:
                skipped_running = True
                continue
            target = os.path.abspath(os.path.join(root_abs, name))
            if os.path.commonpath([root_abs, target]) != root_abs or target == root_abs:
                continue
            if os.path.isdir(target):
                try:
                    shutil.rmtree(target)
                    deleted_count += 1
                except Exception:
                    pass
    return jsonify(ok=True, deleted_count=deleted_count, skipped_running=skipped_running)


_SYS_INFO_LOCK = threading.Lock()
_SYS_INFO_CACHE: dict | None = None


def _detect_system_info() -> dict:
    """Safely detects host hardware and runtime versions without exposing sensitive data."""
    global _SYS_INFO_CACHE
    with _SYS_INFO_LOCK:
        if _SYS_INFO_CACHE is not None:
            return dict(_SYS_INFO_CACHE)

    cpu = ""
    gpus: list[str] = []
    if IS_WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
        try:
            import winreg
            cls_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, cls_key) as root:
                for idx in range(16):
                    try:
                        sub = winreg.EnumKey(root, idx)
                        if not sub.isdigit():
                            continue
                        with winreg.OpenKey(root, sub) as sk:
                            desc = str(winreg.QueryValueEx(sk, "DriverDesc")[0]).strip()
                            if desc and desc not in gpus:
                                gpus.append(desc)
                    except OSError:
                        pass
        except Exception:
            pass
    if not cpu:
        cpu = (platform.processor() or "").strip()

    ram_str = ""
    try:
        usable_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1) if psutil else None
        phys_gb = None
        if IS_WIN:
            try:
                import ctypes
                kb = ctypes.c_uint64(0)
                if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)) and kb.value > 0:
                    phys_gb = round(kb.value / (1024 * 1024))
            except Exception:
                phys_gb = None
        if phys_gb and usable_gb:
            ram_str = f"{phys_gb} GB ({usable_gb:.1f} GB usable)"
        elif usable_gb:
            ram_str = f"{usable_gb:.1f} GB"
        elif phys_gb:
            ram_str = f"{phys_gb} GB"
    except Exception:
        ram_str = ""

    os_str = ""
    try:
        if IS_WIN and hasattr(sys, "getwindowsversion"):
            wv = sys.getwindowsversion()
            win_name = "Windows 11" if wv.build >= 22000 else f"Windows {platform.release()}"
            os_str = f"{win_name} (Build {wv.build})"
        else:
            sys_n = platform.system()
            rel_n = platform.release()
            os_str = f"{sys_n} {rel_n}".strip()
    except Exception:
        os_str = ""

    py_ver = (platform.python_version() or "").strip()

    ff_ver = ""
    try:
        m = re.search(r"ffmpeg version\s+([^\s]+)", FFMPEG_VER or "", re.I)
        if m:
            ff_ver = re.split(r"-www\.", m.group(1), maxsplit=1)[0].strip()
    except Exception:
        ff_ver = ""

    build_num = "Not detected"
    try:
        build_target = sys.executable if is_frozen() else os.path.abspath(__file__)
        build_num = time.strftime("%Y.%m.%d", time.localtime(os.path.getmtime(build_target)))
    except Exception:
        build_num = "Not detected"

    info = {
        "cpu": cpu or "Not detected",
        "ram": ram_str or "Not detected",
        "gpu": ", ".join(gpus) if gpus else "Not detected",
        "os": os_str or "Not detected",
        "python_version": py_ver or "Not detected",
        "ffmpeg_version": ff_ver or "Not detected",
        "build": build_num,
    }
    with _SYS_INFO_LOCK:
        _SYS_INFO_CACHE = dict(info)
    return info


@app.get("/api/about")
def api_about():
    """Returns safe Application, System & Performance, and AI & Privacy metadata."""
    sys_info = _detect_system_info()
    ai_cfg = CFG_STORE.load().get("ai", {}) if CFG_STORE else {}
    kst = CFG_STORE.gemini_key_status() if CFG_STORE else {}
    ai_mode = ai_cfg.get("ai_mode", "local")
    auto_fb = ai_cfg.get("auto_fallback", True)
    gemini_model = ai_cfg.get("gemini_model") or "Not detected"
    key_ok = bool(kst.get("configured"))

    if ai_mode == "local":
        local_status = "Active (faster-whisper + MiniLM-L6-v2)"
    elif auto_fb:
        local_status = "Standby (Auto Fallback Ready)"
    else:
        local_status = "Available (Offline CPU)"

    if ai_mode == "local":
        gemini_status = "Configured (Standby)" if key_ok else "Not configured"
    else:
        gemini_status = f"Enabled ({gemini_model})" if key_ok else "Not configured (API key missing)"

    active_enc = (S.get("metrics") or {}).get("encoder") or (
        "h264_qsv (Intel QuickSync)" if QSV_OK else "libx264 (CPU)"
    )

    ws_mode = (
        "Desktop App (Portable)"
        if (is_frozen() and is_portable_mode())
        else ("Desktop App (Installed)" if is_frozen() else "Local Installation")
    )
    return jsonify(
        application={
            "name": APP,
            "subtitle": "AI Highlight Shorts Studio",
            "version": f"v{APP_VERSION}",
            "build": sys_info["build"],
            "workspace": ws_mode,
        },
        system={
            "cpu": sys_info["cpu"],
            "ram": sys_info["ram"],
            "gpu": sys_info["gpu"],
            "active_encoder": active_enc,
            "hw_accel": "Available (Intel QuickSync)" if QSV_OK else "Not detected (CPU fallback)",
            "dynamic_zoom": "Supported" if DYN_OK else "Not detected",
            "os": sys_info["os"],
            "python_version": sys_info["python_version"],
            "ffmpeg_version": sys_info["ffmpeg_version"],
        },
        ai_privacy={
            "local_ai_status": local_status,
            "gemini_status": gemini_status,
            "auto_fallback": "Enabled" if auto_fb else "Disabled",
            "ai_mode": ai_mode,
            "privacy_note": "Only selected video segments are retrieved; full source video is not downloaded.",
        },
    )


@app.post("/api/open")
def api_open():
    d = request.get_json(silent=True) or {}
    req_dir = str(d.get("path") or "").strip()
    target = ""
    if req_dir and os.path.isdir(req_dir):
        target = os.path.abspath(req_dir)
    else:
        last_d = _default_save_dir()
        target = last_d if os.path.isdir(last_d) else OUT
    try:
        os.startfile(target)
    except Exception:
        pass
    return jsonify(path=target)


@app.post("/api/upload")
def api_upload():
    check_disk_space()
    f = request.files.get("file")
    if not f or not f.filename:
        return jerr("Select a video file to upload.", 400)
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in VIDEO_EXT:
        return jerr("Unsupported file format (use mp4, mkv, mov, webm, avi...).", 400)
    os.makedirs(UPLOADS, exist_ok=True)
    safe_base = slug(os.path.splitext(os.path.basename(f.filename))[0])
    dest = unique(os.path.join(UPLOADS, f"{safe_base}{ext}"))
    try:
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(f.stream, out_f, length=1024 * 1024)
    except Exception as e:
        if os.path.exists(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
        return jerr(f"Upload failed: {e}", 500)
    return jsonify(ok=True, path=dest, name=os.path.basename(f.filename), size=os.path.getsize(dest))


@app.get("/files/<path:p>")
def files(p):
    if not p.lower().endswith((".mp4", ".srt", ".txt")):
        abort(404)
    if p.lower().endswith((".mp4", ".srt")) and is_output_expired(p):
        abort(410)
    return send_from_directory(os.path.abspath(OUT), p, as_attachment=bool(request.args.get("dl")))


# ---------------- Graphite Black + Teal + Cyan Desktop Studio UI ----------------
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reelvyn ARC — Turn Any Video Into Viral Shorts</title>
<link rel="icon" type="image/png" href="/api/app_icon.png">
<style>
:root {
  --bg: #080D14;
  --bg-sec: rgba(11, 18, 32, 0.92);
  --bg-card: rgba(18, 28, 43, 0.88);
  --bg-card-top: rgba(21, 31, 46, 0.92);
  --bg-elev: #151F2E;
  --bg-in: #0A111C;
  --bg-hov: rgba(28, 42, 62, 0.78);
  --cyan: #00B8D9;
  --cyan-bright: #00D4D8;
  --teal: #00C9CE;
  --ink: #F4F7FB;
  --sub: #A7B4C6;
  --mut: #718096;
  --line: rgba(122, 142, 170, 0.14);
  --line-bright: rgba(122, 142, 170, 0.24);
  --ok: #10B981;
  --warn: #F59E0B;
  --err: #EF4444;
  --r-xl: 14px;
  --r-lg: 12px;
  --r-md: 10px;
  --r-sm: 8px;
  --r-pill: 999px;
  --shadow-card: 0 14px 34px -22px rgba(0, 0, 0, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.035);
  --font: "Inter", "Geist", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --mono: "JetBrains Mono", "Geist Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
}

*, *::before, *::after { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  min-height: 100vh;
  background-color: var(--bg);
  background-image:
    radial-gradient(ellipse 60% 45% at 50% -10%, rgba(18, 38, 70, 0.55) 0%, transparent 70%),
    radial-gradient(ellipse 55% 40% at 8% 100%, rgba(0, 184, 217, 0.08) 0%, transparent 70%),
    radial-gradient(ellipse 50% 38% at 96% 100%, rgba(0, 212, 216, 0.05) 0%, transparent 70%),
    linear-gradient(180deg, #080D14 0%, #0B1220 100%);
  background-attachment: fixed;
  color: var(--ink);
  font-family: var(--font);
  font-size: 14.5px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}

[hidden] { display: none !important; }

/* Lower-Left Abstract Curved Ambient Light Ribbons (matches reference atmosphere) */
.ambient-curves {
  position: fixed;
  left: -4%;
  bottom: -6%;
  width: 660px;
  height: 460px;
  pointer-events: none;
  z-index: 0;
  opacity: 0.32;
}

/* Desktop Top Header */
.app-header {
  position: sticky;
  top: 0;
  z-index: 40;
  min-height: 76px;
  background: var(--bg-sec);
  backdrop-filter: blur(16px);
  border-bottom: 1px solid var(--line);
  padding: 10px 26px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px 18px;
  flex-wrap: wrap;
}

.hdr-left {
  display: flex;
  align-items: center;
  gap: 14px;
  min-width: 0;
}

.brand-wrap {
  display: flex;
  align-items: center;
  gap: 15px;
  text-decoration: none;
  color: var(--ink);
  min-width: 0;
}

.brand-logo {
  height: 52px;
  width: 52px;
  border-radius: 12px;
  object-fit: cover;
  display: block;
  flex-shrink: 0;
  box-shadow: 0 6px 18px -6px rgba(0, 184, 217, 0.42);
}

.brand-divider {
  width: 1px;
  height: 36px;
  background: var(--line-bright);
  flex-shrink: 0;
}

.brand-txt {
  display: flex;
  flex-direction: column;
  line-height: 1.22;
}

.brand-row {
  display: flex;
  align-items: center;
  gap: 9px;
}

.brand-name {
  font-size: 18px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: #F8FAFC;
}

.ver-pill {
  font-size: 11.5px;
  font-weight: 600;
  color: #9FF3F0;
  background: rgba(0, 212, 216, 0.10);
  border: 1px solid rgba(0, 212, 216, 0.30);
  border-radius: 7px;
  padding: 2px 8px;
  letter-spacing: 0.02em;
}

.brand-tag {
  font-size: 12.5px;
  color: var(--mut);
  margin-top: 2px;
}

.hdr-right {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  justify-content: flex-end;
}

.stat-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  height: 36px;
  padding: 0 13px;
  border-radius: var(--r-md);
  background: rgba(16, 22, 35, 0.88);
  border: 1px solid var(--line-bright);
  font-size: 13px;
  font-weight: 500;
  color: var(--ink);
  white-space: nowrap;
}

.stat-pill .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--ok);
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.8);
  flex-shrink: 0;
}

.stat-pill.busy .dot {
  background: var(--cyan-bright);
  box-shadow: 0 0 10px rgba(0, 212, 216, 0.9);
  animation: pulse 1.3s ease-in-out infinite;
}

.stat-pill.err .dot {
  background: var(--err);
  box-shadow: 0 0 8px rgba(239, 68, 68, 0.85);
}

.pill-icon-gold { color: #FBBF24; flex-shrink: 0; }

.hdr-icon-btn {
  width: 36px;
  height: 36px;
  padding: 0;
  border-radius: var(--r-md);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: rgba(16, 22, 35, 0.88);
  border: 1px solid var(--line-bright);
  color: var(--sub);
  cursor: pointer;
  transition: 0.15s ease;
}

.hdr-icon-btn:hover {
  color: #fff;
  border-color: rgba(0, 184, 217, 0.45);
  background: var(--bg-hov);
}

.hdr-menu-btn:hover {
  color: var(--cyan-bright);
  border-color: rgba(20, 184, 166, 0.55);
  background: rgba(20, 184, 166, 0.12);
}

@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.84); }
}

/* App Shell: Completely Hidden Overlay Navigation Sidebar + Full-Width Workspace */
.app-shell {
  position: relative;
  z-index: 1;
  display: flex;
  min-height: calc(100vh - 76px);
}

.sidebar {
  position: fixed;
  top: 76px;
  left: 0;
  bottom: 0;
  width: 248px;
  background: linear-gradient(180deg, rgba(11, 18, 32, 0.98) 0%, rgba(8, 13, 20, 0.98) 100%);
  backdrop-filter: blur(18px);
  border-right: 1px solid var(--line-bright);
  padding: 20px 14px 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  z-index: 70;
  overflow-y: auto;
  box-shadow: 22px 0 48px -18px rgba(0, 0, 0, 0.88);
  transform: translateX(-106%);
  visibility: hidden;
  pointer-events: none;
  transition: transform 220ms cubic-bezier(0.4, 0, 0.2, 1), visibility 220ms linear;
}

.app-shell.nav-open .sidebar {
  transform: translateX(0);
  visibility: visible;
  pointer-events: auto;
}

.nav-backdrop {
  display: none;
  position: fixed;
  top: 76px;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(3, 6, 12, 0.62);
  backdrop-filter: blur(2px);
  z-index: 65;
}

.app-shell.nav-open .nav-backdrop {
  display: block;
}

.nav-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.nav-sep {
  height: 1px;
  background: var(--line);
  margin: 10px 8px;
}

.nav-item {
  position: relative;
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  min-height: 44px;
  padding: 10px 14px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--sub);
  border-radius: 11px;
  font-family: var(--font);
  font-size: 14.5px;
  font-weight: 500;
  cursor: pointer;
  text-align: left;
  transition: background 180ms ease, color 180ms ease, border-color 180ms ease;
}

.nav-item > span {
  white-space: nowrap;
  overflow: hidden;
}

.nav-item:hover {
  background: rgba(20, 184, 166, 0.09);
  color: #F8FAFC;
}

.nav-item.active {
  background: linear-gradient(95deg, rgba(20, 184, 166, 0.24) 0%, rgba(0, 212, 216, 0.14) 100%);
  border-color: rgba(0, 212, 216, 0.48);
  color: #FFFFFF;
  font-weight: 600;
  box-shadow: 0 8px 20px -12px rgba(20, 184, 166, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}

.nav-item.active svg {
  color: var(--cyan-bright);
  opacity: 1;
}

.nav-item svg {
  width: 18px;
  height: 18px;
  flex-shrink: 0;
  opacity: 0.9;
}

.sidebar-foot {
  padding: 12px 10px 2px;
  border-top: 1px solid rgba(148, 163, 184, 0.10);
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.sb-ver-line {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--sub);
  white-space: nowrap;
}

.sb-ver-line .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--ok);
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.8);
  flex-shrink: 0;
}

.sb-enc-line {
  font-size: 12px;
  color: var(--mut);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-height: 22px;
}

/* Main Full-Width Studio Workspace */
.workspace {
  flex: 1;
  min-width: 0;
  width: 100%;
  padding: 22px 26px 32px;
}

.view-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 18px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--line);
}

.view-bar h2 {
  margin: 0;
  font-size: 21px;
  font-weight: 700;
  letter-spacing: -0.015em;
}

.workspace[data-view="home"] .view-bar { display: none; }
.workspace:not([data-view="home"]) .home-only { display: none !important; }
.workspace[data-view="home"] .subview-only { display: none !important; }
.workspace[data-view="history"] .subview-only:not(#historyView) { display: none !important; }
.workspace[data-view="help"] .subview-only:not(#helpView) { display: none !important; }
.workspace[data-view="about"] .subview-only:not(#aboutView) { display: none !important; }
.workspace[data-view="outputs"] .subview-only:not(#outputsView) { display: none !important; }
.workspace[data-view="settings"] .subview-only,
.workspace[data-view="library"] .subview-only { display: none !important; }
.workspace:not([data-view="home"]):not([data-view="settings"]) #settingsGroup { display: none !important; }
.workspace:not([data-view="home"]):not([data-view="library"]) #out { display: none !important; }

/* Two-Column Home Desktop Grid */
.studio-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.04fr) minmax(0, 1fr);
  gap: 20px;
  align-items: stretch;
}

.workspace:not([data-view="home"]) .studio-grid {
  display: block;
}

.col-left, .col-right {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}

/* Centered Hero Section */
.hero {
  text-align: center;
  max-width: 920px;
  margin: 0 auto 20px;
  padding: 12px 16px 10px;
}

.hero-row {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 13px;
  flex-wrap: wrap;
}

.hero-play-ico {
  width: 36px;
  height: 36px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: var(--cyan-bright);
  filter: drop-shadow(0 0 12px rgba(0, 212, 216, 0.50));
}

.hero h1 {
  margin: 0;
  font-size: clamp(34px, 2.35vw, 42px);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.15;
  color: #F8FAFC;
}

.hero h1 .accent-cyan {
  background: linear-gradient(90deg, #14B8A6 0%, #00B8D9 55%, #00D4D8 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hero p {
  margin: 10px auto 0;
  max-width: 680px;
  color: var(--sub);
  font-size: 15px;
  line-height: 1.52;
}

/* Glass-Elevated Cards */
.panel {
  background: linear-gradient(180deg, var(--bg-card-top) 0%, var(--bg-card) 100%);
  backdrop-filter: blur(14px);
  border: 1px solid var(--line);
  border-radius: var(--r-xl);
  padding: 18px 20px;
  box-shadow: var(--shadow-card);
  min-width: 0;
}

.sec-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.sec-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.sec-ico {
  width: 22px;
  height: 22px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--cyan);
  flex-shrink: 0;
}

.sec-title {
  margin: 0;
  font-size: 18.5px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: #F8FAFC;
}

.sub-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--sub);
  background: rgba(10, 14, 23, 0.72);
  border: 1px solid var(--line);
  border-radius: var(--r-pill);
  padding: 4px 11px;
  white-space: nowrap;
}

/* URL Input Card */
.url-lbl-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}

.url-title-left {
  display: flex;
  align-items: center;
  gap: 10px;
}

.yt-badge-ico {
  width: 24px;
  height: 18px;
  border-radius: 5px;
  background: #EF4444;
  color: #fff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.url-lbl {
  font-size: 18px;
  font-weight: 700;
  color: #F8FAFC;
  letter-spacing: -0.01em;
}

.url-box {
  display: flex;
  align-items: center;
  gap: 11px;
  height: 52px;
  background: var(--bg-in);
  border: 1.5px solid var(--line-bright);
  border-radius: 12px;
  padding: 0 12px 0 16px;
  transition: border-color 0.16s, box-shadow 0.16s;
}

.url-box:focus-within {
  border-color: var(--cyan);
  box-shadow: 0 0 0 3px rgba(0, 184, 217, 0.18);
}

.url-box svg { color: var(--mut); flex-shrink: 0; }

.url-box input {
  flex: 1;
  min-width: 0;
  border: 0;
  background: transparent;
  color: #F8FAFC;
  font-family: var(--font);
  font-size: 15px;
  outline: none;
  padding: 0;
}

.url-box input::placeholder { color: var(--mut); }

.clear-btn {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  border: 0;
  background: transparent;
  color: var(--mut);
  cursor: pointer;
  font-size: 20px;
  line-height: 1;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.clear-btn:hover { background: rgba(148, 163, 184, 0.14); color: #F8FAFC; }

.url-hints {
  margin-top: 9px;
  font-size: 12.5px;
  color: var(--mut);
  display: flex;
  justify-content: space-between;
  gap: 8px 14px;
  flex-wrap: wrap;
}

/* Primary Action Controls Row (Generate Shorts | Select Clips | Select Time | Cancel) */
.action-bar {
  display: flex;
  align-items: center;
  gap: 12px 14px;
  flex-wrap: wrap;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid rgba(148, 163, 184, 0.10);
}

.ctrl-divider {
  width: 1px;
  height: 36px;
  background: var(--line);
  flex-shrink: 0;
}

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 9px;
  height: 44px;
  padding: 0 18px;
  border-radius: 11px;
  font-family: var(--font);
  font-size: 14.5px;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
  border: 1px solid transparent;
  white-space: nowrap;
  transition: all 0.16s ease;
}

.btn:disabled { opacity: 0.45; cursor: not-allowed; filter: none; box-shadow: none; }

.btn-primary {
  height: 50px;
  padding: 0 24px;
  font-size: 15.5px;
  font-weight: 700;
  border-radius: 12px;
  background: linear-gradient(180deg, #19DDE0 0%, #00B8D9 100%);
  color: #04131A;
  border: 1px solid rgba(0, 212, 216, 0.55);
  box-shadow: 0 8px 22px -12px rgba(0, 184, 217, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.28);
}

.btn-primary:hover:not(:disabled) {
  filter: brightness(1.06);
  transform: translateY(-1px);
  box-shadow: 0 10px 24px -12px rgba(0, 212, 216, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.3);
}

.btn-ghost {
  background: rgba(15, 21, 34, 0.90);
  color: var(--ink);
  border-color: var(--line-bright);
}

.btn-ghost:hover:not(:disabled) {
  background: var(--bg-hov);
  border-color: rgba(0, 184, 217, 0.45);
}

.btn-ok { background: var(--ok); color: #04130D; font-weight: 700; }
.btn-warn { background: var(--warn); color: #191003; font-weight: 700; }
.btn-sm { height: 36px; padding: 0 14px; font-size: 13.5px; border-radius: 9px; }

/* Select Clips & Select Time Integrated Steppers */
.seg-ctrl {
  display: inline-flex;
  align-items: center;
  gap: 10px;
}

.seg-lbl-wrap {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13.5px;
  color: var(--sub);
  font-weight: 500;
  white-space: nowrap;
}

.seg-lbl-wrap svg { color: var(--cyan); flex-shrink: 0; }

.step-group {
  display: inline-flex;
  align-items: center;
  height: 44px;
  padding: 0 6px;
  gap: 8px;
  background: rgba(9, 13, 22, 0.86);
  border: 1px solid var(--line-bright);
  border-radius: 11px;
}

.step-btn {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: rgba(24, 32, 48, 0.9);
  color: var(--ink);
  font-size: 17px;
  line-height: 1;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.step-btn:hover:not(:disabled) {
  border-color: var(--cyan);
  color: var(--cyan);
}

.step-btn:disabled { opacity: 0.35; cursor: not-allowed; }

.seg-val {
  font-size: 15px;
  font-weight: 700;
  min-width: 44px;
  text-align: center;
  font-variant-numeric: tabular-nums;
  color: var(--sub);
}

.seg-val b { color: #FFFFFF; font-size: 16px; }

.compact-sel {
  height: 44px;
  min-width: 104px;
  background-color: rgba(9, 13, 22, 0.86);
  color: #F8FAFC;
  border: 1px solid var(--line-bright);
  border-radius: 11px;
  padding: 9px 12px;
  font-family: var(--font);
  font-size: 14.5px;
  font-weight: 600;
  line-height: 22px;
  outline: none;
  cursor: pointer;
}

.compact-sel:focus { border-color: var(--cyan); }

.inline-alert {
  margin-top: 12px;
  padding: 10px 14px;
  border-radius: var(--r-md);
  background: rgba(245, 158, 11, 0.12);
  border: 1px solid rgba(245, 158, 11, 0.42);
  color: #FCD34D;
  font-size: 13.5px;
  font-weight: 500;
}

/* Three Settings Accordions (No Number Badges) */
#settingsGroup {
  display: flex;
  flex-direction: column;
  gap: 11px;
}

.acc {
  background: linear-gradient(180deg, var(--bg-card-top) 0%, var(--bg-card) 100%);
  backdrop-filter: blur(12px);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);
  overflow: hidden;
  box-shadow: var(--shadow-card);
}

.acc summary {
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  min-height: 54px;
  padding: 13px 18px;
  cursor: pointer;
  font-size: 15.5px;
  font-weight: 600;
  color: #F1F5F9;
  user-select: none;
}

.acc summary::-webkit-details-marker { display: none; }
.acc summary:hover { background: rgba(30, 41, 59, 0.42); }

.acc-title-wrap {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.acc-ico {
  width: 24px;
  height: 24px;
  border-radius: 7px;
  background: rgba(0, 184, 217, 0.12);
  color: var(--cyan);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.acc-ico.purple {
  background: rgba(0, 184, 217, 0.12);
  color: var(--cyan);
}

.acc-ico.teal {
  background: rgba(20, 184, 166, 0.16);
  color: #2DD4BF;
}

.acc summary .chev {
  color: var(--mut);
  transition: transform 0.18s;
  display: inline-flex;
}

.acc[open] summary .chev { transform: rotate(180deg); color: var(--cyan); }

.acc-body {
  padding: 2px 18px 18px;
  border-top: 1px solid var(--line);
}

.subsec-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin-top: 14px;
}

.cust-box {
  background: rgba(8, 12, 21, 0.72);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 14px;
}

.cust-lbl {
  font-size: 12px;
  font-weight: 700;
  color: var(--cyan);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  display: block;
  margin-bottom: 10px;
}

.ctrl-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
}

.ctrl {
  display: flex;
  flex-direction: column;
  gap: 5px;
  font-size: 12.5px;
  color: var(--sub);
}

.ctrl span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

input, select {
  background: var(--bg-in);
  color: var(--ink);
  border: 1px solid var(--line-bright);
  border-radius: var(--r-sm);
  padding: 8px 10px;
  font-family: var(--font);
  font-size: 13.5px;
  outline: none;
}

input:focus, select:focus { border-color: var(--cyan); }

input[type="range"] { padding: 0; height: 22px; accent-color: var(--cyan); border: 0; background: transparent; }
input[type="checkbox"] { width: 16px; height: 16px; accent-color: var(--cyan); }

.row {
  display: flex;
  gap: 10px;
  align-items: center;
  flex-wrap: wrap;
  margin-top: 10px;
}

.logo-prev-box {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 12px;
  background: var(--bg-in);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 10px 12px;
}

.logo-prev-box img { height: 34px; width: auto; max-width: 110px; object-fit: contain; }

.notice {
  margin-top: 12px;
  padding: 11px 14px;
  border-radius: var(--r-md);
  background: rgba(0, 184, 217, 0.08);
  border: 1px solid rgba(0, 184, 217, 0.25);
  color: var(--sub);
  font-size: 13px;
}

/* Ranked Moments & Live 1:1 PIP Preview (Right Column) */
.mode-tag {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--cyan);
  background: rgba(0, 184, 217, 0.12);
  border: 1px solid rgba(0, 184, 217, 0.34);
  border-radius: var(--r-pill);
  padding: 4px 11px;
  white-space: nowrap;
}

.rev-empty {
  background: rgba(8, 12, 21, 0.72);
  border: 1px dashed var(--line-bright);
  border-radius: 12px;
  padding: 36px 18px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
}

.rev-empty svg { color: var(--teal); opacity: 0.85; }
.rev-empty-title { font-size: 15px; font-weight: 600; color: var(--ink); }
.rev-empty-sub { font-size: 13px; color: var(--mut); max-width: 420px; line-height: 1.5; }

.rev-split {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.05fr);
  gap: 16px;
  align-items: start;
}

.peaks-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
  max-height: 310px;
  overflow-y: auto;
  padding-right: 4px;
}

.pk-card {
  background: rgba(8, 12, 21, 0.85);
  border: 1px solid var(--line);
  border-radius: 11px;
  padding: 11px 13px;
  display: flex;
  gap: 10px;
  align-items: flex-start;
  cursor: pointer;
  transition: 0.14s ease;
}

.pk-card:hover { border-color: rgba(0, 184, 217, 0.45); background: rgba(15, 23, 42, 0.92); }
.pk-card:has(input:checked) {
  border-color: rgba(0, 212, 216, 0.55);
  background: rgba(0, 212, 216, 0.06);
  box-shadow: 0 0 0 1px rgba(0, 212, 216, 0.16);
}

.pk-card input { margin-top: 3px; flex-shrink: 0; }

.pk-info { display: flex; flex-direction: column; gap: 3px; min-width: 0; flex: 1; }
.pk-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.pk-time { font-weight: 700; font-size: 13.5px; color: #F8FAFC; }

.pk-score-badge {
  font-size: 11.5px;
  font-weight: 700;
  color: #9FF3F0;
  background: rgba(0, 212, 216, 0.10);
  border: 1px solid rgba(0, 212, 216, 0.30);
  border-radius: 7px;
  padding: 2px 8px;
  white-space: nowrap;
}

.pk-cat { color: var(--cyan); font-size: 12.5px; font-weight: 600; }
.pk-sc { font-size: 11.5px; color: var(--mut); }
.pk-snip { font-size: 12px; color: var(--sub); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.rev-preview-col {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

#pv {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 11px;
  overflow: hidden;
  border: 1px solid var(--line-bright);
  background: #04070D;
}

#pv img { width: 100%; height: 100%; object-fit: cover; display: block; }
#box {
  position: absolute;
  border: 2.5px solid var(--cyan-bright);
  box-shadow: 0 0 0 9999px rgba(0, 0, 0, 0.34);
  pointer-events: none;
}
.cam-extra-box {
  position: absolute;
  border: 2px dashed #FF4D8D;
  background: rgba(255, 77, 141, 0.08);
  pointer-events: none;
}
.cam-extra-lbl {
  position: absolute;
  top: 2px;
  left: 4px;
  font-size: 10px;
  font-weight: 700;
  color: #FF4D8D;
  background: rgba(5, 8, 15, 0.78);
  padding: 1px 4px;
  border-radius: 4px;
}
.chat-peaks-box {
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid rgba(56, 189, 248, 0.28);
  border-radius: 10px;
  padding: 10px 12px;
  margin-bottom: 12px;
  font-size: 12.5px;
}
.chat-pk-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  padding: 4px 0;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
}
.chat-pk-row:first-of-type { border-top: none; }
.chat-rx-tag {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 999px;
  background: rgba(255, 77, 141, 0.14);
  border: 1px solid rgba(255, 77, 141, 0.35);
  color: #fda4af;
  font-size: 11px;
}

.pv2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.pv-frame {
  background: #05080F;
  border: 1px solid var(--line);
  border-radius: 9px;
  padding: 5px;
  text-align: center;
}

.pv-frame img { width: 100%; max-height: 155px; object-fit: contain; border-radius: 6px; display: block; background: #000; }
.pv-frame span { display: block; font-size: 11.5px; color: var(--mut); margin-top: 4px; }

.cam-coords-row {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.cam-coords-row label {
  font-size: 11.5px;
  color: var(--sub);
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.cam-coords-row input { width: 58px; padding: 5px 6px; font-size: 12px; }

/* Processing Card (Right Column) */
.proc-stats-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  padding: 13px 14px;
  border-radius: 12px;
  background: rgba(8, 12, 21, 0.78);
  border: 1px solid var(--line);
}

.pstat {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.pstat-lbl {
  font-size: 12px;
  color: var(--mut);
  font-weight: 500;
  white-space: nowrap;
}

.pstat-val {
  font-size: clamp(13.5px, 1.05vw, 16px);
  font-weight: 700;
  color: #F8FAFC;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.pstat-val.cyan { color: var(--cyan); }

#bar {
  height: 10px;
  background: #070B13;
  border-radius: var(--r-pill);
  overflow: hidden;
  border: 1px solid var(--line);
  margin: 14px 0 12px;
}

#bar > div {
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, #00B8D9 0%, #00D4D8 100%);
  border-radius: var(--r-pill);
  transition: width 0.35s ease;
}

#bar.ind > div { width: 32% !important; animation: ind 1.2s ease-in-out infinite; }
@keyframes ind { 0% { margin-left: -32%; } 100% { margin-left: 100%; } }

.clip-subbar {
  display: none;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  font-size: 12.5px;
  color: var(--sub);
}

.clip-subbar .mini {
  flex: 1;
  height: 6px;
  background: var(--bg-in);
  border-radius: var(--r-pill);
  overflow: hidden;
  border: 1px solid var(--line);
}

.clip-subbar .mini i {
  display: block;
  height: 100%;
  width: 0%;
  background: var(--cyan);
}

/* Circular Pipeline Stage Nodes */
.steps-row {
  display: grid;
  grid-template-columns: repeat(13, minmax(0, 1fr));
  gap: 6px 4px;
  margin: 10px 0 14px;
  align-items: start;
}

.st-chip {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  text-align: center;
  min-width: 0;
}

.st-node {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: 1.5px solid rgba(148, 163, 184, 0.25);
  background: rgba(12, 17, 28, 0.9);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--mut);
  transition: all 0.2s ease;
  position: relative;
}

.st-node::after {
  content: none;
}

.st-node svg {
  display: none;
  width: 13px;
  height: 13px;
}

.st-lbl {
  font-size: 10px;
  line-height: 1.15;
  letter-spacing: -0.02em;
  color: var(--mut);
  white-space: nowrap;
}

.st-chip.ok .st-node {
  border-color: rgba(16, 185, 129, 0.72);
  background: rgba(16, 185, 129, 0.16);
  color: #34D399;
}

.st-chip.ok .st-node::after { display: none; }
.st-chip.ok .st-node svg { display: block; }
.st-chip.ok .st-lbl { color: #CBD5E1; }

.st-chip.act .st-node {
  border-color: var(--cyan-bright);
  background: var(--cyan-bright);
  box-shadow: 0 0 0 4px rgba(0, 212, 216, 0.16);
}

.st-chip.act .st-node::after {
  background: #FFFFFF;
  width: 8px;
  height: 8px;
}

.st-chip.act .st-lbl {
  color: #FFFFFF;
  font-weight: 700;
}

/* 4-Column Hardware Telemetry Bar */
.hw-bar {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  padding: 11px 13px;
  border-radius: 12px;
  background: rgba(8, 12, 21, 0.78);
  border: 1px solid var(--line);
  margin-bottom: 12px;
}

.hw-item {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}

.hw-ico {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  background: rgba(30, 41, 59, 0.65);
  color: var(--sub);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.hw-txt {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.hw-lbl { font-size: 11.5px; color: var(--mut); line-height: 1.2; }
.hw-val {
  font-size: 13px;
  font-weight: 700;
  color: #F8FAFC;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.pipe-meta {
  font-size: 13px;
  color: var(--sub);
  margin-bottom: 10px;
}

/* Console Output */
#logWrap {
  background: rgba(7, 10, 18, 0.85);
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
}

#logWrap summary {
  list-style: none;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 14px;
  font-size: 14px;
  font-weight: 600;
  color: #E2E8F0;
  user-select: none;
}

#logWrap summary::-webkit-details-marker { display: none; }

.log-sum-left {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.log-sum-left span.term {
  color: var(--cyan);
  font-family: var(--mono);
  font-weight: 700;
}

#log {
  margin: 0;
  border-top: 1px solid var(--line);
  background: #050810;
  padding: 11px 14px;
  font-family: var(--mono);
  font-size: 12.5px;
  line-height: 1.55;
  color: #86EFAC;
  height: 136px;
  overflow-y: auto;
  white-space: pre-wrap;
}

/* Banners */
.banner {
  border-radius: var(--r-lg);
  padding: 13px 16px;
  border: 1px solid rgba(0, 184, 217, 0.35);
  background: rgba(15, 23, 42, 0.86);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.banner.warnbox {
  border-color: rgba(245, 158, 11, 0.40);
  background: rgba(245, 158, 11, 0.08);
  color: #FCD34D;
  font-size: 13px;
}

.banner.approve {
  border-color: rgba(20, 184, 166, 0.45);
  background: rgba(20, 184, 166, 0.10);
}

.banner.errbox {
  border-color: rgba(239, 68, 68, 0.45);
  background: rgba(239, 68, 68, 0.08);
}

/* Exported Shorts Card */
.export-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 13px;
  color: var(--sub);
  margin-bottom: 12px;
}

.export-bar b { color: #F8FAFC; }

.clips-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
  gap: 14px;
}

.workspace[data-view="library"] .clips-grid {
  grid-template-columns: repeat(auto-fill, minmax(235px, 1fr));
  gap: 16px;
}

.clip-card {
  background: rgba(8, 12, 21, 0.86);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 9px;
  min-width: 0;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  gap: 8px;
  transition: border-color 0.16s ease, transform 0.16s ease;
}

.clip-card:hover {
  border-color: rgba(0, 184, 217, 0.45);
}

.clip-thumb {
  position: relative;
  width: 100%;
  aspect-ratio: 3 / 4;
  background: #04070D;
  border-radius: 8px;
  overflow: hidden;
}

.workspace[data-view="library"] .clip-thumb {
  aspect-ratio: 9 / 14;
}

.clip-thumb video {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
  background: #04070D;
}

.clip-foot-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-width: 0;
  padding: 2px 2px 0;
}

.clip-txt {
  min-width: 0;
  flex: 1;
}

.clip-name {
  font-size: 13.5px;
  font-weight: 600;
  color: #F1F5F9;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.clip-meta {
  font-size: 12px;
  color: var(--mut);
  margin-top: 2px;
}

.clip-dl-btn {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: rgba(20, 27, 42, 0.92);
  border: 1px solid var(--line-bright);
  color: var(--sub);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  text-decoration: none;
  flex-shrink: 0;
  transition: 0.15s ease;
}

.clip-dl-btn:hover {
  color: #FFFFFF;
  border-color: var(--cyan);
  background: rgba(0, 184, 217, 0.16);
}

.lib-cta-row {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 16px;
}

.lib-cta-row .btn { width: auto; min-width: 210px; height: 46px; padding: 0 22px; font-size: 14.5px; }
.clip-gd-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
  color: var(--sub);
  margin-bottom: 4px;
}
.clip-gd-row label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
}
.gd-prog-box {
  margin-top: 12px;
  padding: 10px 14px;
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.78);
  border: 1px solid rgba(56, 189, 248, 0.30);
  font-size: 12.5px;
}
.gd-bar {
  height: 7px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.18);
  overflow: hidden;
  margin: 7px 0;
}
.gd-bar > i {
  display: block;
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, var(--cyan), #34D399);
  transition: width 0.2s ease;
}
.gd-link {
  color: var(--cyan-bright);
  text-decoration: underline;
  font-weight: 600;
}

/* Batch Pills & History / Info Views */
.batch-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}

.batch-pills { display: flex; gap: 6px; flex-wrap: wrap; }
.b-chip {
  font-size: 12px;
  padding: 4px 10px;
  border-radius: 8px;
  background: var(--bg-in);
  border: 1px solid var(--line);
  color: var(--sub);
  cursor: pointer;
}
.b-chip.done { border-color: rgba(16, 185, 129, 0.45); color: #34D399; }
.b-chip.run { border-color: var(--cyan); color: var(--cyan); }

.hist-list { display: flex; flex-direction: column; gap: 12px; }

.hist-row {
  background: rgba(8, 12, 21, 0.86);
  border: 1px solid var(--line);
  border-radius: 13px;
  padding: 16px 18px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 14px 20px;
  flex-wrap: wrap;
  transition: border-color 0.16s ease, background 0.16s ease;
}

.hist-row:hover {
  border-color: rgba(20, 184, 166, 0.42);
  background: rgba(11, 17, 29, 0.92);
}

.hist-main {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  flex: 1 1 420px;
}

.hist-head-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.hist-title {
  font-weight: 700;
  font-size: 16px;
  color: #F8FAFC;
  line-height: 1.3;
}

.hist-status {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 700;
  padding: 3px 10px;
  border-radius: var(--r-pill);
  border: 1px solid transparent;
  letter-spacing: 0.01em;
}

.hist-status::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}

.hist-status.completed {
  background: rgba(20, 184, 166, 0.14);
  border-color: rgba(20, 184, 166, 0.44);
  color: #2DD4BF;
}

.hist-status.failed {
  background: rgba(239, 68, 68, 0.14);
  border-color: rgba(239, 68, 68, 0.44);
  color: #F87171;
}

.hist-status.cancelled {
  background: rgba(245, 158, 11, 0.14);
  border-color: rgba(245, 158, 11, 0.44);
  color: #FCD34D;
}

.hist-url {
  font-size: 13px;
  font-family: var(--mono);
  color: var(--cyan);
  text-decoration: none;
  word-break: break-all;
}

a.hist-url:hover { text-decoration: underline; }
span.hist-url { color: var(--sub); }

.hist-meta {
  display: flex;
  align-items: center;
  gap: 8px 16px;
  flex-wrap: wrap;
  font-size: 13px;
  color: var(--mut);
}

.hist-meta b { color: var(--ink); font-weight: 600; }

.hist-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  flex-shrink: 0;
}

.btn-teal-ghost {
  background: rgba(20, 184, 166, 0.10);
  color: #5EEAD4;
  border-color: rgba(20, 184, 166, 0.42);
}

.btn-teal-ghost:hover:not(:disabled) {
  background: rgba(20, 184, 166, 0.20);
  border-color: var(--cyan-bright);
  color: #FFFFFF;
}

.btn-danger-ghost {
  background: rgba(239, 68, 68, 0.08);
  color: #FCA5A5;
  border-color: rgba(239, 68, 68, 0.36);
}

.btn-danger-ghost:hover:not(:disabled) {
  background: rgba(239, 68, 68, 0.20);
  border-color: rgba(239, 68, 68, 0.72);
  color: #FFFFFF;
}

.hist-empty {
  background: rgba(8, 12, 21, 0.75);
  border: 1px dashed var(--line-bright);
  border-radius: 14px;
  padding: 44px 20px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
}

.hist-empty svg { color: var(--teal); opacity: 0.75; }
.hist-empty-title { font-size: 16.5px; font-weight: 600; color: var(--ink); }
.hist-empty-sub { font-size: 13.5px; color: var(--mut); max-width: 440px; }

.outputs-filter-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding: 11px 14px;
  margin-bottom: 14px;
  border-radius: 11px;
  background: rgba(20, 184, 166, 0.10);
  border: 1px solid rgba(0, 212, 216, 0.38);
  font-size: 13.5px;
  color: var(--ink);
}

/* Graphite + Teal Confirmation Dialog */
.modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 100;
  background: rgba(3, 6, 12, 0.76);
  backdrop-filter: blur(6px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
}

.modal-card {
  width: 100%;
  max-width: 460px;
  background: linear-gradient(180deg, #131B29 0%, #0B101A 100%);
  border: 1px solid rgba(0, 212, 216, 0.34);
  border-radius: 16px;
  padding: 22px 24px;
  box-shadow: 0 24px 60px -16px rgba(0, 0, 0, 0.92), 0 0 0 1px rgba(255, 255, 255, 0.04);
}

.modal-head {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  margin-bottom: 12px;
}

.modal-ico {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: rgba(239, 68, 68, 0.14);
  border: 1px solid rgba(239, 68, 68, 0.38);
  color: #F87171;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.modal-title {
  margin: 0;
  font-size: 17.5px;
  font-weight: 700;
  color: #F8FAFC;
  line-height: 1.35;
}

.modal-sub {
  margin: 0 0 18px;
  font-size: 13.5px;
  color: var(--sub);
  line-height: 1.55;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
}

.info-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 14px;
}

.info-tile {
  background: rgba(8, 12, 21, 0.78);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 16px;
}

.info-tile h3 { margin: 0 0 8px; font-size: 16px; color: var(--cyan); }
.info-tile p { margin: 0; font-size: 14px; color: var(--sub); line-height: 1.55; }

/* About Page: 3-Section System & AI Summary */
.about-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px;
  align-items: stretch;
}

.about-card {
  background: rgba(10, 17, 28, 0.86);
  border: 1px solid var(--line);
  border-radius: 13px;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
  transition: border-color 0.16s ease;
}

.about-card:hover {
  border-color: rgba(0, 212, 216, 0.36);
}

.about-card-head {
  display: flex;
  align-items: center;
  gap: 10px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--line);
}

.about-card-ico {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: rgba(0, 184, 217, 0.12);
  border: 1px solid rgba(0, 212, 216, 0.28);
  color: var(--cyan-bright);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.about-card-head h3 {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  color: #F4F7FB;
}

.about-kv-list {
  display: flex;
  flex-direction: column;
}

.about-kv {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  padding: 9px 0;
  border-bottom: 1px solid rgba(122, 142, 170, 0.09);
  font-size: 13.5px;
}

.about-kv:last-child { border-bottom: 0; padding-bottom: 0; }
.about-kv:first-child { padding-top: 0; }

.about-k {
  color: var(--sub);
  flex-shrink: 0;
}

.about-v {
  color: var(--ink);
  font-weight: 600;
  text-align: right;
  word-break: break-word;
}

.about-v.mono { font-size: 12.5px; font-weight: 500; }

.about-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 10px;
  border-radius: var(--r-pill);
  font-size: 12px;
  font-weight: 600;
  border: 1px solid transparent;
}

.about-pill.ok {
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.42);
  color: #34D399;
}

.about-pill.teal {
  background: rgba(0, 212, 216, 0.12);
  border-color: rgba(0, 212, 216, 0.36);
  color: #9FF3F0;
}

.about-pill.warn {
  background: rgba(245, 158, 11, 0.14);
  border-color: rgba(245, 158, 11, 0.42);
  color: #FCD34D;
}

.about-pill.mut {
  background: rgba(113, 128, 150, 0.14);
  border-color: rgba(113, 128, 150, 0.34);
  color: var(--sub);
}

.about-privacy-box {
  margin-top: auto;
  padding: 12px 14px;
  border-radius: 10px;
  background: rgba(0, 184, 217, 0.08);
  border: 1px solid rgba(0, 212, 216, 0.26);
  font-size: 13px;
  line-height: 1.5;
  color: var(--sub);
}

.about-privacy-box strong {
  display: block;
  color: var(--cyan-bright);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 4px;
}

@media (max-width: 1240px) {
  .about-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 820px) {
  .about-grid { grid-template-columns: 1fr; }
}

.mut { color: var(--mut); }
.warn { color: var(--warn); font-size: 12.5px; }
.mono { font-family: var(--mono); }


/* ===== v3.0.0 Premium Layer: Console, Stages, Loading, Outputs, Drawer ===== */
.workspace[data-view="home"] #out { margin-top: 20px; }
.console-panel { padding: 0; overflow: hidden; }
.console-panel:has(#logWrap[open]) { flex: 1; display: flex; flex-direction: column; }
.console-panel #logWrap { border: 0; border-radius: 0; background: transparent; }
.console-panel #logWrap[open] { flex: 1; display: flex; flex-direction: column; }
.console-panel #logWrap summary { padding: 14px 20px; font-size: 15px; }
.console-panel #logWrap[open] summary svg { transform: rotate(180deg); }
.console-panel #log { flex: 1; min-height: 220px; max-height: 520px; height: auto; background: #060B12; padding: 12px 20px; font-size: 12.5px; line-height: 1.65; color: #A7F3E4; }
.btn-primary.is-loading svg { display: none; }
.btn-primary.is-loading::before {
  content: "";
  width: 15px;
  height: 15px;
  border-radius: 50%;
  border: 2px solid rgba(4, 19, 26, 0.3);
  border-top-color: #04131A;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.st-num { font-style: normal; font-size: 10px; font-weight: 600; color: var(--mut); font-variant-numeric: tabular-nums; }
.st-chip.ok .st-num { display: none; }
.st-chip.act .st-num { color: #04131A; font-weight: 700; }
.st-chip.fail .st-node { border-color: rgba(239, 68, 68, 0.7); background: rgba(239, 68, 68, 0.16); }
.st-chip.fail .st-num { color: #F87171; }
.st-chip.fail .st-lbl { color: #FCA5A5; }
.out-path-row { font-size: 13px; color: var(--sub); margin-bottom: 12px; }
.out-path-row .mono { color: var(--ink); }
.out-table { display: flex; flex-direction: column; border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
.out-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 86px 150px 140px 54px auto;
  gap: 12px;
  align-items: center;
  padding: 10px 14px;
  border-top: 1px solid var(--line);
  font-size: 13px;
  color: var(--sub);
}
.out-row:first-child { border-top: 0; }
.out-row.head { background: rgba(10, 17, 28, 0.9); font-size: 12px; color: var(--mut); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.out-row:not(.head):hover { background: rgba(0, 212, 216, 0.04); }
.out-name { color: var(--ink); font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.out-acts { display: flex; gap: 6px; justify-content: flex-end; }
.tag-yes { color: #34D399; }
.tag-no { color: var(--mut); }

.clip-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: var(--r-pill);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.01em;
  width: fit-content;
  margin-top: 4px;
}
.clip-badge.temp {
  background: rgba(245, 158, 11, 0.13);
  border: 1px solid rgba(245, 158, 11, 0.35);
  color: #FCD34D;
}
.clip-badge.saved {
  background: rgba(16, 185, 129, 0.14);
  border: 1px solid rgba(16, 185, 129, 0.4);
  color: #34D399;
}
.clip-badge .b-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  flex-shrink: 0;
}
.save-toast {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding: 11px 14px;
  margin-bottom: 12px;
  border-radius: 11px;
  background: rgba(16, 185, 129, 0.11);
  border: 1px solid rgba(16, 185, 129, 0.36);
  color: #D1FAE5;
  font-size: 13px;
}
.save-toast-path {
  font-family: var(--mono);
  font-size: 12px;
  color: #9FF3F0;
  word-break: break-all;
}
.temp-policy-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: var(--r-pill);
  background: rgba(0, 184, 217, 0.1);
  border: 1px solid rgba(0, 212, 216, 0.25);
  color: #9FF3F0;
  font-size: 12px;
  font-weight: 500;
}

/* 7-Step Interactive Tutorial Modal */
.tut-modal-card {
  width: min(580px, 94vw);
  background: linear-gradient(170deg, rgba(16, 25, 40, 0.98) 0%, rgba(10, 16, 28, 0.99) 100%);
  border: 1px solid rgba(0, 212, 216, 0.35);
  border-radius: 18px;
  padding: 24px 26px 22px;
  box-shadow: 0 28px 64px -18px rgba(0, 0, 0, 0.92), 0 0 0 1px rgba(255, 255, 255, 0.04) inset;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.tut-top-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.tut-step-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #9FF3F0;
  background: rgba(0, 212, 216, 0.12);
  border: 1px solid rgba(0, 212, 216, 0.34);
  padding: 4px 11px;
  border-radius: var(--r-pill);
}
.tut-close-x {
  width: 32px;
  height: 32px;
  border-radius: 9px;
  border: 1px solid var(--line);
  background: rgba(255, 255, 255, 0.03);
  color: var(--sub);
  font-size: 18px;
  line-height: 1;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.tut-close-x:hover { color: var(--ink); border-color: var(--line-bright); }
.tut-progress-track {
  width: 100%;
  height: 5px;
  border-radius: var(--r-pill);
  background: rgba(148, 163, 184, 0.14);
  overflow: hidden;
}
.tut-progress-fill {
  height: 100%;
  width: 14%;
  background: linear-gradient(90deg, var(--cyan), var(--cyan-bright));
  border-radius: var(--r-pill);
  transition: width 220ms ease;
}
.tut-dots {
  display: flex;
  align-items: center;
  gap: 7px;
}
.tut-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  border: 0;
  padding: 0;
  background: rgba(148, 163, 184, 0.25);
  cursor: pointer;
  transition: transform 160ms ease, background 160ms ease;
}
.tut-dot.active {
  background: var(--cyan-bright);
  transform: scale(1.28);
  box-shadow: 0 0 10px rgba(0, 212, 216, 0.65);
}
.tut-dot.done { background: rgba(0, 212, 216, 0.55); }
.tut-hero-row {
  display: flex;
  align-items: flex-start;
  gap: 14px;
}
.tut-ico-box {
  width: 48px;
  height: 48px;
  border-radius: 13px;
  background: linear-gradient(145deg, rgba(0, 184, 217, 0.18), rgba(0, 212, 216, 0.06));
  border: 1px solid rgba(0, 212, 216, 0.34);
  color: var(--cyan-bright);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.tut-title {
  margin: 0 0 6px;
  font-size: 20px;
  font-weight: 700;
  color: #F8FAFC;
  letter-spacing: -0.015em;
}
.tut-desc {
  margin: 0;
  font-size: 14px;
  line-height: 1.58;
  color: var(--sub);
}
.tut-tip-box {
  padding: 12px 14px;
  border-radius: 11px;
  background: rgba(10, 17, 28, 0.85);
  border: 1px solid var(--line-bright);
  font-size: 13px;
  line-height: 1.5;
  color: #CBD5E1;
}
.tut-tip-box strong {
  color: var(--cyan-bright);
  font-weight: 600;
}
.tut-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-top: 6px;
  border-top: 1px solid var(--line);
}
.tut-nav-btns {
  display: flex;
  align-items: center;
  gap: 9px;
}

/* 1366x768 & Medium Desktop Refinement */
@media (max-width: 1480px) {
  .app-header { padding: 10px 20px; }
  .brand-logo { height: 46px; width: 46px; border-radius: 10px; }
  .workspace { padding: 18px 20px 26px; }
  .studio-grid { grid-template-columns: minmax(0, 1.06fr) minmax(0, 1fr); gap: 16px; }
  .steps-row { grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 8px 4px; }
  .proc-stats-grid { padding: 11px 12px; }
}

@media (max-width: 1400px) {
  .rev-split { grid-template-columns: 1fr; }
}

@media (max-width: 1120px) {
  .studio-grid { grid-template-columns: 1fr; align-items: start; }
  .console-panel:has(#logWrap[open]) { flex: none; }
  .console-panel #log { height: 175px; min-height: 175px; max-height: none; }
  .rev-split { grid-template-columns: 1fr; }
  .steps-row { grid-template-columns: repeat(7, minmax(0, 1fr)); }
}

@media (max-width: 960px) {
  .app-header { padding: 10px 14px; flex-wrap: nowrap; }
  .hdr-opt { display: none !important; }
  .app-shell { flex-direction: column; }
  .brand-logo { height: 42px; width: 42px; border-radius: 10px; }
  .workspace { padding: 16px; }
  .subsec-grid { grid-template-columns: 1fr; }
  .out-row { grid-template-columns: minmax(0, 1fr) 80px auto; }
  .out-row > .oc-hide { display: none; }
}

@media (max-width: 680px) {
  .brand-tag, .brand-divider { display: none; }
  .proc-stats-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .hw-bar { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .brand-logo { height: 36px; width: 36px; border-radius: 8px; }
  .brand-name { font-size: 15px; }
  .hdr-left, .brand-wrap { gap: 8px; }
  .stat-pill { height: 32px; padding: 0 9px; font-size: 12px; }
  .sub-pill { white-space: normal; max-width: 100%; border-radius: var(--r-md); padding: 6px 10px; line-height: 1.35; }
  .st-lbl { font-size: 9.5px; }
  .clips-grid, .workspace[data-view="library"] .clips-grid { grid-template-columns: 1fr; gap: 12px; }
  .hero h1 { font-size: 28px; }
  .action-bar .ctrl-divider { display: none; }
  .lib-cta-row .btn { width: 100%; min-width: 0; }
}
</style>
</head>
<body>
<!-- Subtle Abstract Curved Lighting Background Layer (Lower-Left Reference Glow) -->
<svg class="ambient-curves" viewBox="0 0 660 460" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="ribbonA" x1="0" y1="450" x2="540" y2="120" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00B8D9" stop-opacity="0.62"/>
      <stop offset="45%" stop-color="#12315A" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="#00B8D9" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="ribbonB" x1="-20" y1="420" x2="460" y2="60" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00B8D9" stop-opacity="0.48"/>
      <stop offset="50%" stop-color="#0E7490" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#06B6D4" stop-opacity="0"/>
    </linearGradient>
    <radialGradient id="orbGlow" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(120 390) rotate(-28) scale(340 220)">
      <stop offset="0%" stop-color="#00B8D9" stop-opacity="0.42"/>
      <stop offset="55%" stop-color="#12315A" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#080D14" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <ellipse cx="140" cy="390" rx="340" ry="220" fill="url(#orbGlow)"/>
  <path d="M-40 445 C75 340, 220 320, 495 455" stroke="url(#ribbonA)" stroke-width="2.4" fill="none"/>
  <path d="M-35 420 C95 290, 260 285, 560 440" stroke="url(#ribbonB)" stroke-width="1.8" fill="none"/>
  <path d="M-30 385 C115 245, 290 250, 610 420" stroke="url(#ribbonA)" stroke-width="1.3" stroke-opacity="0.8" fill="none"/>
  <path d="M-40 465 C90 365, 245 360, 465 465 L-40 465 Z" fill="url(#ribbonA)" fill-opacity="0.34"/>
</svg>

<!-- Desktop Top Header -->
<header class="app-header">
  <div class="hdr-left">
    <button class="hdr-icon-btn hdr-menu-btn" id="bSidebarToggle" type="button" onclick="toggleSidebar()" aria-label="Toggle navigation sidebar" aria-expanded="false" title="Open navigation">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
    </button>
    <a class="brand-wrap" href="#" onclick="switchNav('home');return false;">
      <img id="lg" class="brand-logo" src="/api/app_icon.png" alt="Reelvyn ARC" onerror="this.style.display='none'">
      <span class="brand-divider"></span>
      <div class="brand-txt">
        <div class="brand-row">
          <span class="brand-name">Reelvyn ARC</span>
          <span class="ver-pill" id="verBadge">v1.0.0</span>
        </div>
        <span class="brand-tag">AI Highlight Shorts Studio</span>
      </div>
    </a>
  </div>

  <div class="hdr-right">
    <span class="stat-pill"><i class="dot"></i><span id="stateBadge">Ready</span></span>
    <span class="stat-pill hdr-opt" title="Active AI engine"><i class="dot"></i><span id="aiEnginePill">Local AI</span></span>
    <span class="stat-pill hdr-opt" title="Local AI fallback">
      <svg class="pill-icon-gold" width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
      <span id="fallbackPill">Auto Fallback: On</span>
    </span>
    <button class="btn btn-ghost btn-sm hdr-opt" type="button" onclick="openOutputsDir()">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
      Open Outputs
    </button>
    <button class="hdr-icon-btn" type="button" onclick="switchNav('settings')" title="Settings" aria-label="Settings">
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1 1.51 1H21a2 2 0 1 1 0 4h-.09c-.74 0-1.25.4-1.51 1z"/></svg>
    </button>
  </div>
</header>

<div class="app-shell" id="appShell">
  <div class="nav-backdrop" id="navBackdrop" onclick="closeNavDrawer()"></div>
  <!-- Left Navigation Sidebar -->
  <aside class="sidebar" aria-label="Main Navigation">
    <nav class="nav-list">
      <button type="button" class="nav-item active" data-nav="home" data-tooltip="Workspace" title="Workspace" onclick="switchNav('home')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5.5v-6.5h-5V21H4a1 1 0 0 1-1-1z"/></svg>
        <span>Workspace</span>
      </button>
      <button type="button" class="nav-item" data-nav="history" data-tooltip="History" title="History" onclick="switchNav('history')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>
        <span>History</span>
      </button>
      <button type="button" class="nav-item" data-nav="library" data-tooltip="Library" title="Library" onclick="switchNav('library')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg>
        <span>Library</span>
      </button>
      <button type="button" class="nav-item" data-nav="settings" data-tooltip="Settings" title="Settings" onclick="switchNav('settings')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1 1.51 1H21a2 2 0 1 1 0 4h-.09c-.74 0-1.25.4-1.51 1z"/></svg>
        <span>Settings</span>
      </button>
      <button type="button" class="nav-item" data-nav="outputs" data-tooltip="Outputs" title="Outputs" onclick="switchNav('outputs')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
        <span>Outputs</span>
      </button>

      <div class="nav-sep"></div>

      <button type="button" class="nav-item" data-nav="help" data-tooltip="Help" title="Help" onclick="switchNav('help')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
        <span>Help</span>
      </button>
      <button type="button" class="nav-item" data-nav="about" data-tooltip="About" title="About" onclick="switchNav('about')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
        <span>About</span>
      </button>
    </nav>

    <div class="sidebar-foot" id="sidebarFoot" title="v1.0.0 · Local Engine Ready">
      <span class="sb-ver-line"><span id="sbVerTxt">v1.0.0</span><i class="dot"></i></span>
      <span class="sb-enc-line" id="sbEncoder">Local Engine Ready</span>
    </div>
  </aside>

  <!-- Main Workspace -->
  <main class="workspace" id="mainWorkspace" data-view="home">
    <div class="view-bar" id="viewHeaderBar">
      <h2 id="viewBarTitle">Studio</h2>
      <button class="btn btn-ghost btn-sm" type="button" onclick="switchNav('home')">← Back to Studio</button>
    </div>

    <section class="hero home-only" id="heroTop">
      <div class="hero-row">
        <span class="hero-play-ico" aria-hidden="true">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><polygon points="6 4 20 12 6 20 6 4"/></svg>
        </span>
        <h1>Turn Any Video Into <span class="accent-cyan">Viral Shorts</span></h1>
      </div>
      <p>AI-powered moment detection, smart clipping, and 9:16 Shorts — without downloading the full video.</p>
    </section>

    <div class="studio-grid">
      <!-- LEFT COLUMN: URL & Controls -> Collapsed Settings -> Exported Shorts -->
      <div class="col-left">
        <!-- Resume Interrupted >=15h Batch Session Banner -->
        <div id="resumeBanner" class="banner home-only" style="display:none">
          <div>
            <strong id="resumeTitle" style="font-size:14px">Interrupted multi-batch session available</strong><br>
            <small id="resumeMeta" class="mut"></small>
          </div>
          <button class="btn btn-ghost btn-sm" type="button" onclick="resumeSession()">Resume Interrupted Batch</button>
        </div>

        <!-- YouTube URL Input & Action Bar Card -->
        <section class="panel home-only">
          <div class="url-lbl-row">
            <div class="url-title-left">
              <span class="yt-badge-ico" aria-hidden="true">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="8 5 19 12 8 19 8 5"/></svg>
              </span>
              <label class="url-lbl" for="src">YouTube Video / VOD URL</label>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span id="meta" class="mut mono" style="font-size:12px"></span>
              <span class="sub-pill">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
                Streams audio only and retrieves selected segments only.
              </span>
            </div>
          </div>

          <div class="url-box">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
            <input type="text" id="src" placeholder="Paste YouTube video or VOD URL here...">
            <button type="button" class="clear-btn" id="bClearSrc" onclick="clearSrc()" title="Clear URL" aria-label="Clear URL">×</button>
          </div>

          <div class="url-hints">
            <span id="encInfo">Under 15 hours: processes as one single job. 15+ hours: automatically enables 5-hour sequential batches.</span>
          </div>

          <div class="action-bar">
            <button class="btn btn-primary" id="bA" type="button" onclick="analyze(false)">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg>
              Generate Shorts
            </button>

            <span class="ctrl-divider"></span>

            <div class="seg-ctrl" title="Choose between 1 and 25 clips">
              <span class="seg-lbl-wrap">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="7" y1="4" x2="7" y2="20"/><line x1="17" y1="4" x2="17" y2="20"/></svg>
                Select Clips
              </span>
              <div class="step-group">
                <button type="button" class="step-btn" id="bClipDec" onclick="stepClips(-1)" aria-label="Decrease clip count">−</button>
                <span class="seg-val"><b id="clipCountLbl">0</b> / 25</span>
                <button type="button" class="step-btn" id="bClipInc" onclick="stepClips(1)" aria-label="Increase clip count">+</button>
                <input type="hidden" id="maxClips" value="0">
              </div>
            </div>

            <span class="ctrl-divider"></span>

            <div class="seg-ctrl">
              <label class="seg-lbl-wrap" for="clipLen">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/></svg>
                Select Time
              </label>
              <select id="clipLen" class="compact-sel">
                <option value="15">15 sec</option>
                <option value="20">20 sec</option>
                <option value="25">25 sec</option>
                <option value="30">30 sec</option>
                <option value="35" selected>35 sec</option>
                <option value="45">45 sec</option>
                <option value="60">60 sec</option>
                <option value="75">75 sec</option>
                <option value="90">90 sec</option>
              </select>
            </div>

            <button class="btn btn-ghost btn-sm" id="bC" type="button" onclick="cancel()" disabled style="margin-left:auto">Cancel</button>
          </div>

          <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:6px">
            <span id="env" class="warn"></span>
            <small id="lwarn" class="warn"></small>
          </div>
          <div id="genAlert" class="inline-alert" hidden></div>
        </section>

        <!-- Three Settings Accordions (Collapsed by Default on Home, Open in Settings View, No Number Badges) -->
        <div id="settingsGroup">
          <details class="acc" id="customizePanel">
            <summary>
              <span class="acc-title-wrap">
                <span class="acc-ico purple">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="13.5" cy="6.5" r=".5" fill="currentColor"/><circle cx="17.5" cy="10.5" r=".5" fill="currentColor"/><circle cx="8.5" cy="7.5" r=".5" fill="currentColor"/><circle cx="6.5" cy="12.5" r=".5" fill="currentColor"/><path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.9 0 1.6-.7 1.6-1.6 0-.4-.2-.8-.4-1.1-.3-.3-.4-.7-.4-1.1 0-.9.7-1.6 1.6-1.6H16c3.3 0 6-2.7 6-6 0-5.2-4.5-9.6-10-9.6z"/></svg>
                </span>
                <span>Customize Output Style &amp; Branding</span>
              </span>
              <span class="chev"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg></span>
            </summary>
            <div class="acc-body">
              <div class="subsec-grid">
                <div class="cust-box">
                  <span class="cust-lbl">Video Layout &amp; Facecam Controls</span>
                  <div class="ctrl-grid">
                    <label class="ctrl"><span>Layout Mode</span>
                      <select id="pos" onchange="persistBrandingAndLayout()">
                        <option value="full" selected>Full Frame (Clean Matte — No Crop)</option>
                        <option value="sq">Fill Screen (Crop)</option>
                        <option value="split">Split Screen (38% Cam / 62% Game)</option>
                        <option value="tl">Floating PIP (Top-Left)</option>
                        <option value="tc">Floating PIP (Top-Center)</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>PIP Position</span>
                      <select id="pipPos" onchange="onPipPosChange()">
                        <option value="bl" selected>Bottom-Left (Default)</option>
                        <option value="br">Bottom-Right</option>
                        <option value="tl">Top-Left</option>
                        <option value="tr">Top-Right</option>
                        <option value="custom">Custom X / Y</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>PIP Size: <b id="pipSizeVal">320px</b></span>
                      <input type="range" id="pipSize" min="180" max="480" step="4" value="320" oninput="$('pipSizeVal').textContent=this.value+'px'" onchange="persistBrandingAndLayout()">
                    </label>
                    <label class="ctrl"><span>Border Thickness (px)</span>
                      <input type="number" id="bd" value="5" min="0" max="16" step="1" onchange="persistBrandingAndLayout()">
                    </label>
                    <label class="ctrl"><span>Custom X (-1 Auto)</span>
                      <input type="number" id="pipX" value="-1" min="-1" max="1000" step="2" onchange="persistBrandingAndLayout()">
                    </label>
                    <label class="ctrl"><span>Custom Y (-1 Auto)</span>
                      <input type="number" id="pipY" value="-1" min="-1" max="1800" step="2" onchange="persistBrandingAndLayout()">
                    </label>
                  </div>
                  <div class="row">
                    <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px"><input type="checkbox" id="useCam" checked onchange="drawBox()"> Enable Facecam</label>
                    <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px"><input type="checkbox" id="multiCamAuto" checked onchange="persistBrandingAndLayout()"> Multi-Facecam Auto</label>
                  </div>
                </div>

                <div class="cust-box">
                  <span class="cust-lbl">Captions, Streamer Name &amp; Format</span>
                  <div class="ctrl-grid">
                    <label class="ctrl"><span>Caption Style</span>
                      <select id="capStyle" onchange="persistBrandingAndLayout()">
                        <option value="bold_yellow" selected>Bold Pop Yellow</option>
                        <option value="streamer_pink">Highlight Rose Pop</option>
                        <option value="neon_cyan">Cyan Contrast Pop</option>
                        <option value="clean_white">Clean Minimal White</option>
                        <option value="off">Captions Off</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>Streamer Name Badge</span>
                      <input type="text" id="credit" placeholder="e.g. CaseOh (blank = channel)" onchange="persistBrandingAndLayout()">
                    </label>
                    <label class="ctrl"><span>Resolution</span>
                      <select id="resSel" onchange="persistBrandingAndLayout()">
                        <option value="1080p" selected>1080p Full HD</option>
                        <option value="720p">720p Fast HD</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>Aspect Ratio</span>
                      <select id="aspectSel" onchange="persistBrandingAndLayout()">
                        <option value="9:16" selected>9:16 Shorts (1080×1920)</option>
                        <option value="4:5">4:5 Vertical</option>
                        <option value="1:1">1:1 Square</option>
                        <option value="16:9">16:9 Wide</option>
                      </select>
                    </label>
                  </div>

                  <span class="cust-lbl" style="margin-top:16px">Branding &amp; Custom Logo Watermark</span>
                  <div class="ctrl-grid">
                    <label class="ctrl"><span>Watermark Source</span>
                      <select id="brandMode" onchange="onBrandingChanged()">
                        <option value="reelvyn" selected>Reelvyn ARC Branding</option>
                        <option value="custom">Custom Uploaded Logo</option>
                        <option value="none">No Watermark</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>Position</span>
                      <select id="lpos" onchange="onBrandingChanged()">
                        <option value="tr" selected>Top-Right (Default)</option>
                        <option value="tl">Top-Left</option>
                        <option value="br">Bottom-Right</option>
                        <option value="bl">Bottom-Left</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>Size: <b id="lwVal">270px</b></span>
                      <input type="range" id="lw" min="80" max="420" step="5" value="270" oninput="$('lwVal').textContent=this.value+'px'" onchange="onBrandingChanged()">
                    </label>
                    <label class="ctrl"><span>Opacity: <b id="lopVal">95%</b></span>
                      <input type="range" id="lop" min="0.15" max="1.0" step="0.05" value="0.95" oninput="$('lopVal').textContent=Math.round(this.value*100)+'%'" onchange="onBrandingChanged()">
                    </label>
                    <label class="ctrl"><span>Margin X (px)</span>
                      <input type="number" id="lmx" value="28" min="8" max="120" step="2" onchange="onBrandingChanged()">
                    </label>
                    <label class="ctrl"><span>Margin Y (px)</span>
                      <input type="number" id="lmy" value="28" min="8" max="120" step="2" onchange="onBrandingChanged()">
                    </label>
                  </div>
                  <div class="row">
                    <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px"><input type="checkbox" id="lcontrast" checked onchange="onBrandingChanged()"> Contrast backing pill</label>
                    <input type="file" id="customLogoIn" accept=".png,.jpg,.jpeg,.webp" hidden onchange="uploadCustomLogo(this)">
                    <button class="btn btn-ghost btn-sm" type="button" onclick="$('customLogoIn').click()">Upload Custom Logo</button>
                    <button class="btn btn-ghost btn-sm" type="button" onclick="resetBranding()">Reset Branding Default</button>
                  </div>
                  <div class="logo-prev-box">
                    <img id="wmPreviewImg" src="/api/logo.png" alt="Active Logo Preview">
                    <div>
                      <div id="wmPreviewLabel" style="font-size:13px;font-weight:600">Reelvyn ARC Default (270px · Top-Right)</div>
                      <small id="wmUploadMsg" class="mut">Official logo.png is preserved untouched. Custom logos save in app assets.</small>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </details>

          <details class="acc" id="aiPanel">
            <summary>
              <span class="acc-title-wrap">
                <span class="acc-ico">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>
                </span>
                <span>AI Engine Settings <small class="mut" id="aiSummaryHint" style="font-weight:400;margin-left:8px">(Local AI Active)</small></span>
              </span>
              <span class="chev"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg></span>
            </summary>
            <div class="acc-body">
              <div class="subsec-grid">
                <div class="cust-box">
                  <span class="cust-lbl">AI Mode &amp; Model Selection</span>
                  <div class="ctrl-grid">
                    <label class="ctrl"><span>AI Engine Mode</span>
                      <select id="aiMode" onchange="saveAiSettings(false)">
                        <option value="local" selected>Local AI (CPU · No Key Required)</option>
                        <option value="gemini">Gemini API (Contextual Vision + Text)</option>
                        <option value="auto">Auto Mode (Gemini + Local AI Fallback)</option>
                      </select>
                    </label>
                    <label class="ctrl"><span>Gemini Model (Current Only)</span>
                      <select id="geminiModel" onchange="saveAiSettings(false)">
                        <option value="gemini-4-hydrogen" selected>gemini-4-hydrogen (Balanced Default)</option>
                        <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite (Fastest / Low Cost)</option>
                        <option value="gemini-4-argon">gemini-4-argon (High Reasoning)</option>
                      </select>
                    </label>
                  </div>
                  <div class="row">
                    <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px">
                      <input type="checkbox" id="autoFallback" checked onchange="saveAiSettings(false)"> Auto-fallback to Local AI if Gemini hits quota/error
                    </label>
                  </div>
                </div>

                <div class="cust-box">
                  <span class="cust-lbl">Gemini API Key (Encrypted Locally via Windows DPAPI)</span>
                  <div class="row" style="margin-top:0">
                    <input type="password" id="geminiKeyIn" placeholder="Paste Gemini API key (leave blank if already saved)" style="flex:1;min-width:190px">
                    <button class="btn btn-ghost btn-sm" type="button" id="bShowKey" onclick="toggleKeyVis()">Show</button>
                  </div>
                  <div class="row">
                    <button class="btn btn-ghost btn-sm" type="button" onclick="saveAiSettings(true)">Save API Key</button>
                    <button class="btn btn-ghost btn-sm" type="button" id="bTestAi" onclick="testGemini()">Test API Connection</button>
                    <button class="btn btn-ghost btn-sm" type="button" onclick="clearGeminiKey()">Clear API Key</button>
                  </div>
                  <div id="aiConnStatus" class="mut mono" style="font-size:12px;margin-top:8px">Key: Not configured</div>
                </div>
              </div>
              <div class="notice">
                <strong>Privacy &amp; Cost Notice:</strong> Reelvyn ARC never uploads your full source video to Gemini. When Gemini or Auto Mode runs, only chunked transcript excerpts and 1–2 small keyframes per candidate clip are sent. FFmpeg rendering always runs locally on your PC.
              </div>
            </div>
          </details>

          <details class="acc" id="advPanel">
            <summary>
              <span class="acc-title-wrap">
                <span class="acc-ico teal">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>
                </span>
                <span>Other Advanced Settings</span>
              </span>
              <span class="chev"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg></span>
            </summary>
            <div class="acc-body">
              <div class="ctrl-grid" style="margin-top:12px">
                <label class="ctrl"><span>Min Quality Score</span><input type="number" id="ms" value="8" min="-50" max="100" step="1"></label>
                <label class="ctrl"><span>Speech Model</span>
                  <select id="wm">
                    <option value="tiny.en" selected>tiny.en (Fast Offline English)</option>
                    <option value="base.en">base.en (Higher Accuracy English)</option>
                    <option value="base">base (Multilingual — Hindi/Bangla/English)</option>
                    <option value="tiny">tiny (Fast Multilingual)</option>
                  </select>
                </label>
                <label class="ctrl" id="batchIdxWrap" style="display:none"><span>Batch # (15h+ only)</span><input type="number" id="batchIdx" value="1" min="1" max="20" step="1"></label>
              </div>
              <div class="cust-box" style="margin-top:12px">
                <span class="cust-lbl">YouTube Live Chat-Based Peak Detection (Livestream VODs)</span>
                <div class="row" style="margin-top:0;align-items:center;gap:14px;flex-wrap:wrap">
                  <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px">
                    <input type="checkbox" id="chatEnabled" onchange="saveChatSettings()"> Enable Chat-Based Peak Detection
                  </label>
                  <label class="ctrl" style="min-width:170px"><span>Chat Analysis Window (sec)</span>
                    <input type="number" id="chatWinSec" value="20" min="5" max="60" step="1" onchange="saveChatSettings()">
                  </label>
                  <label class="ctrl" style="min-width:180px"><span>Chat Activity Sensitivity</span>
                    <select id="chatSens" onchange="saveChatSettings()">
                      <option value="low">Low</option>
                      <option value="medium" selected>Medium</option>
                      <option value="high">High</option>
                    </select>
                  </label>
                </div>
              </div>
              <div class="cust-box" style="margin-top:12px">
                <span class="cust-lbl">Google Drive Upload (100% Free · Sync Folder or Free Cloud OAuth 2.0)</span>
                <div class="row" style="margin-top:0;justify-content:space-between;align-items:center;flex-wrap:wrap">
                  <span id="gdAuthBadge" class="mut mono" style="font-size:12px">Checking Google Drive...</span>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
                    <label style="display:inline-flex;align-items:center;gap:5px;font-size:12.5px">
                      <input type="checkbox" id="gdEnabled" checked onchange="saveGdriveSettings(false)"> Enable
                    </label>
                    <button class="btn btn-primary btn-sm" id="bGdPickFolder" type="button" onclick="pickGdriveFolder()">Choose Drive Folder (Free)</button>
                    <input type="file" id="gdJsonIn" accept=".json" hidden onchange="importGdriveJson(this)">
                    <button class="btn btn-ghost btn-sm" type="button" onclick="$('gdJsonIn').click()">Import credentials.json</button>
                    <button class="btn btn-ghost btn-sm" id="bGdConnect" type="button" onclick="connectGdrive()">Connect Google OAuth</button>
                    <button class="btn btn-ghost btn-sm" id="bGdDisconnect" type="button" onclick="disconnectGdrive()" style="display:none">Disconnect</button>
                  </div>
                </div>
                <div class="ctrl-grid" style="margin-top:8px">
                  <label class="ctrl"><span>Connection Mode</span>
                    <select id="gdMode" onchange="saveGdriveSettings(false)">
                      <option value="auto" selected>Auto (Free Sync / Cloud OAuth)</option>
                      <option value="sync">Free Google Drive Sync Folder</option>
                      <option value="oauth">Free Cloud API (OAuth 2.0)</option>
                    </select>
                  </label>
                  <label class="ctrl"><span>Local Sync Folder Path</span>
                    <input type="text" id="gdSyncDir" placeholder="e.g. G:\My Drive (auto-detected if mounted)" onchange="saveGdriveSettings(false)">
                  </label>
                  <label class="ctrl"><span>OAuth Client ID (Cloud API)</span>
                    <input type="text" id="gdClientId" placeholder="Optional unless using Cloud OAuth">
                  </label>
                  <label class="ctrl"><span>OAuth Client Secret (Optional)</span>
                    <input type="password" id="gdClientSecret" placeholder="Optional for Desktop PKCE">
                  </label>
                  <label class="ctrl"><span>Drive Subfolder Name</span>
                    <input type="text" id="gdFolderName" value="Reelvyn ARC Shorts" onchange="saveGdriveSettings(false)">
                  </label>
                  <label class="ctrl"><span>Cloud Folder ID / URL (Optional)</span>
                    <input type="text" id="gdFolderId" placeholder="Blank = auto-create Subfolder" onchange="saveGdriveSettings(false)">
                  </label>
                </div>
                <div class="row" style="margin-top:8px;justify-content:space-between;align-items:center;flex-wrap:wrap">
                  <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px">
                    <input type="checkbox" id="gdIncludeSrt" checked onchange="saveGdriveSettings(false)"> Include matching .srt caption files
                  </label>
                  <button class="btn btn-ghost btn-sm" type="button" onclick="saveGdriveSettings(true)">Save Drive Config</button>
                </div>
              </div>
              <div class="row" style="margin-top:12px;justify-content:space-between">
                <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px">
                  <input type="checkbox" id="autoMake" checked> Automatically export Shorts immediately after ranking
                </label>
                <div class="row" style="margin:0;gap:8px;flex-wrap:wrap">
                  <input type="file" id="localFileIn" accept=".mp4,.webm,.mkv,.mov,.m4v,.avi" hidden onchange="uploadLocalVideo(this)">
                  <button class="btn btn-ghost btn-sm" type="button" onclick="$('localFileIn').click()">Upload Local Video</button>
                  <button class="btn btn-ghost btn-sm" id="bReplayTutSettings" type="button" onclick="openTutorial(true)">Replay Tutorial</button>
                  <span id="localUploadMsg" class="mut"></span>
                </div>
              </div>
            </div>
          </details>
        </div>


        <!-- Ranked Moments & Live 1:1 PIP Preview (Left Column) -->
        <section class="panel home-only" id="rev">
          <div class="sec-head">
            <div class="sec-title-wrap">
              <span class="sec-ico">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/></svg>
              </span>
              <h2 class="sec-title">Ranked Moments &amp; Live 1:1 PIP Preview</h2>
              <span class="mode-tag" id="selCountLbl">0 selected</span>
            </div>
            <div style="display:flex;gap:8px">
              <button class="btn btn-ghost btn-sm" type="button" onclick="setAllPeaks(true)">Select All</button>
              <button class="btn btn-ghost btn-sm" type="button" onclick="setAllPeaks(false)">Clear</button>
            </div>
          </div>

          <div id="revEmpty" class="rev-empty">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/></svg>
            <div class="rev-empty-title">No moments ranked yet</div>
            <div class="rev-empty-sub">Paste a YouTube URL and click Generate Shorts to rank highlights and inspect the live 1:1 PIP frame preview here.</div>
          </div>

          <div id="chatStatusBanner" class="banner" style="display:none;margin-bottom:10px;font-size:12.5px"></div>
          <div id="revBody" hidden>
            <div id="chatPeaksSummary" class="chat-peaks-box" hidden></div>
            <div class="rev-split">
              <div id="peaks" class="peaks-list"></div>

              <div class="rev-preview-col">
                <div id="pv"><img id="img" alt="Source frame"><div id="box"></div><div id="extraCamBoxes"></div></div>
                <div class="cam-coords-row">
                  <label>x <input type="number" step="0.01" id="cx"></label>
                  <label>y <input type="number" step="0.01" id="cy"></label>
                  <label>w <input type="number" step="0.01" id="cw"></label>
                  <label>h <input type="number" step="0.01" id="ch"></label>
                  <label>Len <input type="number" id="ul" value="0" title="Override clip length (0 = adaptive)"></label>
                </div>
                <div class="pv2" style="grid-template-columns:1fr">
                  <div class="pv-frame"><img id="pn" alt="Layout preview"><span>Layout Frame Preview</span></div>
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
                  <button class="btn btn-ghost btn-sm" id="bP" type="button" onclick="prev()">Update Frame Preview</button>
                  <button class="btn btn-primary btn-sm" id="bM" type="button" onclick="make()">Render Selected Shorts</button>
                </div>
              </div>
            </div>

            <div id="camw" class="banner warnbox" style="margin-top:12px;padding:10px 14px;display:none"></div>
          </div>
        </section>
      </div>

      <!-- RIGHT COLUMN: Processing Dashboard + Console Output -->
      <div class="col-right">
        <!-- Processing Dashboard -->
        <section class="panel home-only">
          <div class="batch-strip" id="batchStrip" style="display:none">
            <span class="sec-title" style="font-size:14px">Multi-Batch Progress (15h+ Mode)</span>
            <div id="batchPills" class="batch-pills"></div>
          </div>

          <div class="sec-head" style="margin-bottom:12px">
            <div class="sec-title-wrap">
              <span class="sec-ico">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M2 12h3l2-6 4 12 3-8 2 4h6"/></svg>
              </span>
              <h2 class="sec-title">Processing</h2>
            </div>
            <span class="stat-pill" id="procStatePill" style="height:32px;font-size:12.5px">
              <i class="dot"></i><span id="procStateTxt">Ready</span>
            </span>
          </div>

          <div class="proc-stats-grid">
            <div class="pstat">
              <span class="pstat-lbl">Job Mode</span>
              <span class="pstat-val" id="stBatch">Single Job</span>
            </div>
            <div class="pstat">
              <span class="pstat-lbl">Progress</span>
              <span class="pstat-val cyan" id="stPct">0%</span>
            </div>
            <div class="pstat">
              <span class="pstat-lbl">Stage</span>
              <span class="pstat-val" id="stStage">Idle</span>
            </div>
            <div class="pstat">
              <span class="pstat-lbl">Clips</span>
              <span class="pstat-val" id="stClips">0 / 0</span>
            </div>
            <div class="pstat">
              <span class="pstat-lbl">ETA</span>
              <span class="pstat-val" id="stEta">--</span>
            </div>
          </div>

          <div id="bar"><div></div></div>

          <div class="clip-subbar" id="clipSub">
            <span id="curClipLbl">Rendering clip...</span>
            <div class="mini"><i id="clipBar"></i></div>
            <span id="clipPctLbl">0%</span>
          </div>

          <div class="steps-row" id="pipeSteps">
            <div class="st-chip" data-s="1"><span class="st-node"><i class="st-num">01</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Validate</span></div>
            <div class="st-chip" data-s="2"><span class="st-node"><i class="st-num">02</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Prep</span></div>
            <div class="st-chip" data-s="3"><span class="st-node"><i class="st-num">03</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Audio</span></div>
            <div class="st-chip" data-s="4"><span class="st-node"><i class="st-num">04</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Transcribe</span></div>
            <div class="st-chip" data-s="5"><span class="st-node"><i class="st-num">05</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Context AI</span></div>
            <div class="st-chip" data-s="6"><span class="st-node"><i class="st-num">06</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Visuals</span></div>
            <div class="st-chip" data-s="7"><span class="st-node"><i class="st-num">07</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Discover</span></div>
            <div class="st-chip" data-s="8"><span class="st-node"><i class="st-num">08</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Rank</span></div>
            <div class="st-chip" data-s="9"><span class="st-node"><i class="st-num">09</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Segments</span></div>
            <div class="st-chip" data-s="10"><span class="st-node"><i class="st-num">10</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Captions</span></div>
            <div class="st-chip" data-s="11"><span class="st-node"><i class="st-num">11</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Render</span></div>
            <div class="st-chip" data-s="12"><span class="st-node"><i class="st-num">12</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Export</span></div>
            <div class="st-chip" data-s="13"><span class="st-node"><i class="st-num">13</i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg></span><span class="st-lbl">Done</span></div>
          </div>

          <div class="hw-bar">
            <div class="hw-item">
              <span class="hw-ico">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/></svg>
              </span>
              <div class="hw-txt">
                <span class="hw-lbl">Encoder</span>
                <span class="hw-val" id="statEnc">Ready</span>
              </div>
            </div>
            <div class="hw-item">
              <span class="hw-ico">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><circle cx="12" cy="12" r="9"/><path d="M12 12l4-3"/></svg>
              </span>
              <div class="hw-txt">
                <span class="hw-lbl">CPU</span>
                <span class="hw-val" id="statCpu">0%</span>
              </div>
            </div>
            <div class="hw-item">
              <span class="hw-ico">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><rect x="3" y="7" width="18" height="10" rx="2"/><line x1="7" y1="11" x2="7" y2="13"/><line x1="12" y1="11" x2="12" y2="13"/><line x1="17" y1="11" x2="17" y2="13"/></svg>
              </span>
              <div class="hw-txt">
                <span class="hw-lbl">RAM</span>
                <span class="hw-val" id="statRam">0 MB</span>
              </div>
            </div>
            <div class="hw-item">
              <span class="hw-ico">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M5 12.55a11 11 0 0 1 14.08 0"/><path d="M1.42 9a16 16 0 0 1 21.16 0"/><path d="M8.53 16.11a6 6 0 0 1 6.95 0"/><line x1="12" y1="20" x2="12.01" y2="20"/></svg>
              </span>
              <div class="hw-txt">
                <span class="hw-lbl">Network</span>
                <span class="hw-val" id="statNet">0.0 MB</span>
              </div>
            </div>
          </div>

          <span id="perfMeta" hidden></span>
          <span id="net" hidden></span>
          <span id="stJobLbl" hidden>Stage:</span>

          <div class="pipe-meta">
            <span id="ph">Idle · Paste a YouTube URL, select clips (1–25), and click Generate Shorts.</span>
          </div>
        </section>

        <!-- Console Output -->
        <section class="panel home-only console-panel">
          <details id="logWrap" open>
            <summary>
              <span class="log-sum-left"><span class="term">&gt;_</span> Console Output</span>
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg>
            </summary>
            <div id="log">Ready.</div>
          </details>
        </section>

        <!-- Batch Gate & Facecam Notices -->
        <div id="camWarnBanner" class="banner warnbox home-only" style="display:none"></div>
        <div id="approveBanner" class="banner approve home-only" style="display:none">
          <div>
            <strong id="approveTitle" style="font-size:14.5px;color:var(--teal)">Batch Completed!</strong><br>
            <span id="approveSub" style="font-size:13px;color:var(--ink)">Review your exported Shorts below. Ready for the next 5-hour batch?</span>
          </div>
          <button class="btn btn-ok btn-sm" id="bApprove" type="button" onclick="approveNext()">Approve &amp; Start Next Batch →</button>
        </div>
      </div>
    </div>

    <!-- Exported Shorts — Full-Width Media Library (sibling BELOW both columns) -->
    <section class="panel" id="out">
      <div class="sec-head" style="margin-bottom:8px">
        <div class="sec-title-wrap">
          <span class="sec-ico">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="4" width="20" height="16" rx="2"/><line x1="7" y1="4" x2="7" y2="20"/><line x1="17" y1="4" x2="17" y2="20"/><polygon points="10 9 15 12 10 15 10 9" fill="currentColor" stroke="none"/></svg>
          </span>
          <h2 class="sec-title">Exported Shorts</h2>
          <span class="temp-policy-pill" title="Unsaved clips are stored temporarily for 30 minutes. Download / Save As keeps your files permanently wherever you choose.">Auto-cleanup: 30m unless saved</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px">
          <button class="btn btn-ghost btn-sm" id="libViewAllBtn" type="button" onclick="switchNav('library')" style="display:none">View All →</button>
        </div>
      </div>

      <div class="export-bar" id="exportSummaryBar">
        <span>Requested: <b id="sumReq">0</b> · Exported: <b id="sumExp">0</b> · Failed: <b id="sumFail">0</b></span>
        <span><span id="libTotalLbl">Library: 0 files</span> · <small id="outp" class="mut mono">Temporary storage</small></span>
      </div>

      <div id="saveToastBanner" class="save-toast" hidden>
        <div>
          <strong style="color:#34D399" id="saveToastTitle">Saved permanently</strong>
          <div class="save-toast-path" id="saveToastPath"></div>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <button class="btn btn-ghost btn-sm" id="bOpenSavedFolder" type="button" onclick="openLastSaveDir()">Open Folder</button>
          <button class="btn btn-ghost btn-sm" type="button" onclick="hideSaveToast()">Dismiss</button>
        </div>
      </div>

      <div id="failedBox" class="banner errbox" style="display:none;flex-direction:column;align-items:stretch;margin-bottom:12px">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
          <strong style="color:var(--err)" id="failedTitle">Some clips failed to export</strong>
          <button class="btn btn-warn btn-sm" id="bRetry" type="button" onclick="retryFailed()">Retry Failed Clips</button>
        </div>
        <div id="failedList" class="mono" style="font-size:12px;color:#FCA5A5"></div>
      </div>

      <div id="outFilterBar" class="outputs-filter-bar" hidden>
        <span id="outFilterLbl">Showing exported Shorts</span>
        <button class="btn btn-ghost btn-sm" type="button" onclick="clearHistoryFilter()">Show All Outputs</button>
      </div>

      <div id="clips" class="clips-grid"></div>
      <div id="clipsEmpty" class="mut" style="display:none;padding:14px 0">No active Shorts in temporary storage yet. Exported clips stay here for 30 minutes until you Save As to any folder you choose.</div>

      <div class="lib-cta-row">
        <button type="button" class="btn btn-primary" id="bSaveAllZip" onclick="saveAllZip(this)">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          Download All (ZIP)
        </button>
        <button type="button" class="btn btn-ghost" id="bGdriveSel" onclick="uploadDrive('selected', this)" disabled>
          Upload Selected to Drive
        </button>
        <button type="button" class="btn btn-ghost" id="bGdriveAll" onclick="uploadDrive('all', this)" disabled>
          Batch Upload All to Drive
        </button>
        <button class="btn btn-ghost" type="button" onclick="openOutputsDir()">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
          Open Output Folder
        </button>
      </div>
      <div id="gdriveProgHome" class="gd-prog-box" hidden></div>
    </section>

    <!-- Outputs View (real files on disk: MP4 + SRT) -->
    <section class="panel subview-only" id="outputsView">
      <div class="sec-head">
        <div class="sec-title-wrap">
          <span class="sec-ico">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
          </span>
          <h2 class="sec-title">Temporary Outputs &amp; Save As</h2>
          <span class="mode-tag" id="outFilesBadge">0 files</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <button class="btn btn-ghost btn-sm" type="button" onclick="selectAllDriveFiles(true)">Select All</button>
          <button class="btn btn-ghost btn-sm" type="button" onclick="selectAllDriveFiles(false)">Clear</button>
          <button class="btn btn-ghost btn-sm" type="button" onclick="loadOutputsLibrary(true)">Refresh</button>
          <button class="btn btn-ghost btn-sm" type="button" onclick="openOutputsDir()">Open Output Folder</button>
          <button type="button" class="btn btn-ghost btn-sm" id="bGdriveSelOut" onclick="uploadDrive('selected', this)" disabled>Upload Selected to Drive</button>
          <button type="button" class="btn btn-ghost btn-sm" id="bGdriveAllOut" onclick="uploadDrive('all', this)" disabled>Batch Upload All to Drive</button>
          <button type="button" class="btn btn-primary btn-sm" id="bSaveAllZipOut" onclick="saveAllZip(this)">Download All (ZIP)</button>
        </div>
      </div>
      <div id="gdriveProgOut" class="gd-prog-box" hidden style="margin-top:0;margin-bottom:12px"></div>
      <div class="out-path-row">
        Temporary Storage (auto-deletes unsaved files after 30 min): <span class="mono" id="outPathTxt">Loading...</span>
        <span id="lastSaveDirRow" style="display:none"> · Last saved to: <span class="mono" id="lastSaveDirTxt"></span></span>
      </div>
      <div id="outSaveToastBanner" class="save-toast" hidden>
        <div>
          <strong style="color:#34D399" id="outSaveToastTitle">Saved permanently</strong>
          <div class="save-toast-path" id="outSaveToastPath"></div>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <button class="btn btn-ghost btn-sm" type="button" onclick="openLastSaveDir()">Open Folder</button>
          <button class="btn btn-ghost btn-sm" type="button" onclick="hideSaveToast()">Dismiss</button>
        </div>
      </div>
      <div class="out-table" id="outTable"><div class="out-row"><span class="mut">Loading output files...</span></div></div>
    </section>

    <!-- History View -->
    <section class="panel subview-only" id="historyView">
      <div class="sec-head">
        <div class="sec-title-wrap">
          <span class="sec-ico">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>
          </span>
          <h2 class="sec-title">Video History</h2>
          <span class="mode-tag" id="histCountBadge">0 videos</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <button class="btn btn-ghost btn-sm" type="button" onclick="loadHistory()">Refresh</button>
          <button class="btn btn-danger-ghost btn-sm" id="bClearHistory" type="button" onclick="askClearAllHistory()" disabled>Clear All History</button>
        </div>
      </div>
      <div id="histAlert" class="inline-alert" hidden style="margin-top:0;margin-bottom:12px"></div>
      <div id="historyList" class="hist-list"><div class="mut">Loading session history...</div></div>
    </section>

    <!-- Help View -->
    <section class="panel subview-only" id="helpView">
      <div class="sec-head">
        <div class="sec-title-wrap">
          <h2 class="sec-title">Studio Workflow &amp; Help</h2>
        </div>
        <button class="btn btn-primary btn-sm" id="bStartTutorialHelp" type="button" onclick="openTutorial(true)">Start Interactive Tutorial (7 Steps)</button>
      </div>
      <div class="info-grid">
        <div class="info-tile">
          <h3>1. Paste URL &amp; Select Clips</h3>
          <p>Paste a YouTube VOD URL, set Select Clips (1–25) and duration (default 35s), then click Generate Shorts. Only 16 kHz audio streams during transcription.</p>
        </div>
        <div class="info-tile">
          <h3>2. Segment-Only Retrieval</h3>
          <p>Reelvyn ARC downloads only the shortlisted clip timestamps (seg_*) in parallel (max 2 workers) using stream-copy, never the full VOD.</p>
        </div>
        <div class="info-tile">
          <h3>3. Save As &amp; 30-Minute Cleanup</h3>
          <p>New Shorts land in temporary storage and expire after 30 minutes unless saved. Click Download MP4, SRT, or Download All (ZIP) to choose any drive, folder, and filename via native Save As.</p>
        </div>
        <div class="info-tile">
          <h3>4. 15+ Hour Batch Mode</h3>
          <p>Videos 15 hours or longer automatically split into sequential 5-hour batches with checkpointing and an approval gate between batches.</p>
        </div>
      </div>
    </section>

    <!-- About View -->
    <section class="panel subview-only" id="aboutView">
      <div class="sec-head">
        <div class="sec-title-wrap">
          <span class="sec-ico">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
          </span>
          <h2 class="sec-title">About Reelvyn ARC</h2>
        </div>
        <button class="btn btn-ghost btn-sm" type="button" onclick="loadAboutInfo()">Refresh</button>
      </div>

      <div class="about-grid">
        <!-- 1. Application -->
        <div class="about-card">
          <div class="about-card-head">
            <span class="about-card-ico" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="6 4 20 12 6 20 6 4"/></svg>
            </span>
            <h3>Application</h3>
          </div>
          <div class="about-kv-list" id="aboutAppList">
            <div class="about-kv"><span class="about-k">Product</span><span class="about-v" id="abAppTitle">Reelvyn ARC – AI Highlight Shorts Studio</span></div>
            <div class="about-kv"><span class="about-k">Version</span><span class="about-v mono" id="abAppVersion">v1.0.0</span></div>
            <div class="about-kv"><span class="about-k">Build Number</span><span class="about-v mono" id="abAppBuild">Not detected</span></div>
            <div class="about-kv"><span class="about-k">Workspace</span><span class="about-v" id="abAppWorkspace">Local Installation</span></div>
          </div>
        </div>

        <!-- 2. System & Performance -->
        <div class="about-card">
          <div class="about-card-head">
            <span class="about-card-ico" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="1" y1="9" x2="4" y2="9"/></svg>
            </span>
            <h3>System &amp; Performance</h3>
          </div>
          <div class="about-kv-list" id="aboutSysList">
            <div class="about-kv"><span class="about-k">Processor (CPU)</span><span class="about-v" id="abCpu">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Installed RAM</span><span class="about-v" id="abRam">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Graphics Device</span><span class="about-v" id="abGpu">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Active Video Encoder</span><span class="about-v mono" id="abEncoder">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Hardware Acceleration</span><span class="about-v" id="abHwAccel">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Dynamic Zoom Support</span><span class="about-v" id="abDynZoom">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Operating System</span><span class="about-v" id="abOs">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Python Version</span><span class="about-v mono" id="abPy">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">FFmpeg Version</span><span class="about-v mono" id="abFfmpeg">Detecting...</span></div>
          </div>
        </div>

        <!-- 3. AI & Privacy -->
        <div class="about-card">
          <div class="about-card-head">
            <span class="about-card-ico" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
            </span>
            <h3>AI &amp; Privacy</h3>
          </div>
          <div class="about-kv-list" id="aboutAiList">
            <div class="about-kv"><span class="about-k">Local AI Engine</span><span class="about-v" id="abLocalAi">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Gemini API Status</span><span class="about-v" id="abGemini">Detecting...</span></div>
            <div class="about-kv"><span class="about-k">Auto Fallback</span><span class="about-v" id="abFallback">Detecting...</span></div>
          </div>
          <div class="about-privacy-box">
            <strong>Privacy Guarantee</strong>
            <span id="abPrivacyNote">Only selected video segments are retrieved; full source video is not downloaded.</span>
          </div>
        </div>
      </div>
    </section>
  </main>
</div>

<!-- History Deletion Confirmation Dialog -->
<div id="histConfirmModal" class="modal-backdrop" hidden role="dialog" aria-modal="true" aria-labelledby="histModalTitle" onclick="if(event.target===this)closeHistModal()">
  <div class="modal-card">
    <div class="modal-head">
      <span class="modal-ico" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>
      </span>
      <h3 class="modal-title" id="histModalTitle">Are you sure you want to clear your video history?</h3>
    </div>
    <p class="modal-sub" id="histModalSub">This removes the selected history record(s) from Reelvyn ARC. Exported MP4/SRT files, output folders, settings, and active jobs will NOT be deleted.</p>
    <div class="modal-actions">
      <button class="btn btn-ghost btn-sm" id="bHistModalCancel" type="button" onclick="closeHistModal()">Cancel</button>
      <button class="btn btn-danger-ghost btn-sm" id="bHistModalConfirm" type="button" onclick="confirmHistDelete()">Delete History</button>
    </div>
  </div>
</div>

<!-- First-Launch 7-Step Interactive Onboarding Tutorial Modal -->
<div id="tutModal" class="modal-backdrop" hidden role="dialog" aria-modal="true" aria-labelledby="tutStepTitle" onclick="if(event.target===this)closeTutorial(true)">
  <div class="tut-modal-card">
    <div class="tut-top-row">
      <span class="tut-step-pill" id="tutStepPill">Step 1 of 7</span>
      <div class="tut-dots" id="tutDots"></div>
      <button type="button" class="tut-close-x" id="bTutCloseX" onclick="closeTutorial(true)" aria-label="Skip and close tutorial" title="Skip tutorial">&times;</button>
    </div>
    <div class="tut-progress-track"><div class="tut-progress-fill" id="tutProgressFill"></div></div>
    <div class="tut-hero-row">
      <div class="tut-ico-box" id="tutIconBox" aria-hidden="true"></div>
      <div>
        <h3 class="tut-title" id="tutStepTitle">Welcome to Reelvyn ARC</h3>
        <p class="tut-desc" id="tutStepDesc"></p>
      </div>
    </div>
    <div class="tut-tip-box" id="tutStepTip"></div>
    <div class="tut-foot">
      <button type="button" class="btn btn-ghost btn-sm" id="bTutSkip" onclick="closeTutorial(true)">Skip Tutorial</button>
      <div class="tut-nav-btns">
        <button type="button" class="btn btn-ghost btn-sm" id="bTutBack" onclick="tutNav(-1)">Back</button>
        <button type="button" class="btn btn-primary btn-sm" id="bTutNext" onclick="tutNav(1)">Next</button>
      </div>
    </div>
  </div>
</div>

<script>
let shownJob = '', lastClipsKey = '', lastDiskKey = '', lastFailKey = '', job = '', lastLogText = '', resumableTop = null;
let pollSeq = 0, appliedPollSeq = 0, activeJobId = '', submitInFlight = false;
let detectedCams = [], primaryCamOrig = '';
let customLogoUrl = '', diskOutputs = [];
const $ = id => document.getElementById(id);
const fm = t => {
  const s = Math.max(0, Math.floor(t));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2,'0')}:${String(sec).padStart(2,'0')}` : `${m}:${String(sec).padStart(2,'0')}`;
};
const MB = b => b == null ? '0.0 MB' : (b / 1e6).toFixed(1) + ' MB';
const J = (u, b) => fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b || {}) });

let lastView = 'home', homeAccState = { customizePanel: false, aiPanel: false, advPanel: false };
let lastSaveDir = '', lastSavedFilePath = '', lastOutputsSyncMs = 0;

function setNavOpen(open) {
  const shell = $('appShell');
  const btn = $('bSidebarToggle');
  const sb = document.querySelector('.sidebar');
  const bd = $('navBackdrop');
  const hdr = document.querySelector('.app-header');
  const topPx = hdr ? Math.ceil(hdr.getBoundingClientRect().height) : 76;
  if (sb) sb.style.top = topPx + 'px';
  if (bd) bd.style.top = topPx + 'px';
  if (shell) shell.classList.toggle('nav-open', !!open);
  if (btn) {
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    btn.title = open ? 'Close navigation' : 'Open navigation';
  }
}

function closeNavDrawer() { setNavOpen(false); }
function closeMobileNav() { setNavOpen(false); }

function toggleSidebar() {
  const shell = $('appShell');
  setNavOpen(!(shell && shell.classList.contains('nav-open')));
}

function switchNav(view, keepFilter) {
  const ws = $('mainWorkspace');
  if (!ws) return;
  closeNavDrawer();
  if (!keepFilter && (view === 'home' || view === 'library')) historyFilter = null;
  if (lastView !== 'settings' && view === 'settings') {
    ['customizePanel', 'aiPanel', 'advPanel'].forEach(id => { homeAccState[id] = !!($(id) && $(id).open); });
  }
  if (view === 'settings') {
    ['customizePanel', 'aiPanel', 'advPanel'].forEach(id => { if ($(id)) $(id).open = true; });
  } else if (lastView === 'settings' && view !== 'settings') {
    ['customizePanel', 'aiPanel', 'advPanel'].forEach(id => { if ($(id)) $(id).open = !!homeAccState[id]; });
  }
  lastView = view;
  ws.dataset.view = view;
  document.querySelectorAll('.nav-item').forEach(btn => btn.classList.toggle('active', btn.dataset.nav === view));
  const titles = {
    home: 'Workspace', history: 'Video History', library: 'Exported Shorts Library', settings: 'Settings',
    outputs: 'Output Folder', help: 'Help & Workflow', about: 'About Reelvyn ARC',
  };
  $('viewBarTitle').textContent = titles[view] || 'Studio';
  if (view === 'history') loadHistory();
  if (view === 'about') loadAboutInfo();
  if (view === 'library' || view === 'outputs') loadOutputsLibrary(true);
  else if (view === 'home' && diskOutputs.length) renderClipCards(diskOutputs);
}

function _abSetText(id, val, fallback) {
  const el = $(id);
  if (el) el.textContent = (val != null && String(val).trim()) ? String(val).trim() : (fallback || 'Not detected');
}

function _abSetPill(id, val, cls) {
  const el = $(id);
  if (!el) return;
  const txt = (val != null && String(val).trim()) ? String(val).trim() : 'Not detected';
  el.innerHTML = `<span class="about-pill ${cls || 'mut'}">${escHtml(txt)}</span>`;
}

async function loadAboutInfo() {
  try {
    const r = await fetch('/api/about');
    const d = await r.json();
    const app = d.application || {};
    const sys = d.system || {};
    const aip = d.ai_privacy || {};

    const appName = app.name || 'Reelvyn ARC';
    const appSub = app.subtitle || 'AI Highlight Shorts Studio';
    _abSetText('abAppTitle', `${appName} – ${appSub}`, 'Reelvyn ARC – AI Highlight Shorts Studio');
    _abSetText('abAppVersion', app.version || 'v1.0.0', 'Not detected');
    _abSetText('abAppBuild', app.build, 'Not detected');
    _abSetText('abAppWorkspace', app.workspace || 'Local Installation', 'Local Installation');

    _abSetText('abCpu', sys.cpu);
    _abSetText('abRam', sys.ram);
    _abSetText('abGpu', sys.gpu);
    _abSetText('abEncoder', sys.active_encoder);
    _abSetPill('abHwAccel', sys.hw_accel, /available/i.test(sys.hw_accel || '') ? 'ok' : 'mut');
    _abSetPill('abDynZoom', sys.dynamic_zoom, /supported/i.test(sys.dynamic_zoom || '') ? 'teal' : 'mut');
    _abSetText('abOs', sys.os);
    _abSetText('abPy', sys.python_version);
    _abSetText('abFfmpeg', sys.ffmpeg_version);

    _abSetPill('abLocalAi', aip.local_ai_status, /active/i.test(aip.local_ai_status || '') ? 'ok' : 'teal');
    const gemTxt = aip.gemini_status || 'Not configured';
    const gemCls = /enabled/i.test(gemTxt) ? 'ok' : (/configured/i.test(gemTxt) ? 'teal' : 'mut');
    _abSetPill('abGemini', gemTxt, gemCls);
    _abSetPill('abFallback', aip.auto_fallback, /enabled/i.test(aip.auto_fallback || '') ? 'teal' : 'warn');
    _abSetText('abPrivacyNote', aip.privacy_note, 'Only selected video segments are retrieved; full source video is not downloaded.');
  } catch (e) {
    ['abCpu', 'abRam', 'abGpu', 'abEncoder', 'abHwAccel', 'abDynZoom', 'abOs', 'abPy', 'abFfmpeg', 'abLocalAi', 'abGemini', 'abFallback'].forEach(id => _abSetText(id, 'Not detected'));
  }
}

function clearSrc() {
  $('src').value = '';
  $('src').focus();
}

function stepClips(delta) {
  const cur = parseInt($('maxClips').value || '0', 10) || 0;
  const nxt = Math.max(0, Math.min(25, cur + delta));
  $('maxClips').value = String(nxt);
  $('clipCountLbl').textContent = String(nxt);
  $('bClipDec').disabled = (nxt <= 0);
  $('bClipInc').disabled = (nxt >= 25);
  if (nxt > 0) $('genAlert').hidden = true;
}

function showGenAlert(msg) {
  const el = $('genAlert');
  if (!msg) { el.hidden = true; el.textContent = ''; return; }
  el.textContent = msg;
  el.hidden = false;
}

async function uploadLocalVideo(input) {
  const f = input.files && input.files[0];
  if (!f) return;
  $('localUploadMsg').textContent = 'Uploading...';
  const fd = new FormData();
  fd.append('file', f);
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const j = await r.json();
    if (!r.ok) { $('localUploadMsg').textContent = j.error || 'Upload failed'; return; }
    $('src').value = j.path;
    $('localUploadMsg').textContent = `Loaded: ${j.name} (${MB(j.size)})`;
  } catch (e) {
    $('localUploadMsg').textContent = 'Upload failed.';
  }
}

function onPipPosChange() {
  if ($('pipPos').value !== 'custom') { $('pipX').value = -1; $('pipY').value = -1; }
  persistBrandingAndLayout();
}

function drawBox() {
  const b = $('box');
  const on = $('useCam').checked;
  b.style.display = on ? 'block' : 'none';
  b.style.left = $('cx').value * 100 + '%';
  b.style.top = $('cy').value * 100 + '%';
  b.style.width = $('cw').value * 100 + '%';
  b.style.height = $('ch').value * 100 + '%';
  const ex = $('extraCamBoxes');
  if (ex) {
    const curKey = JSON.stringify([+$('cx').value, +$('cy').value, +$('cw').value, +$('ch').value]);
    if (on && detectedCams.length > 1 && curKey === primaryCamOrig) {
      ex.innerHTML = detectedCams.slice(1).map((c, idx) =>
        `<div class="cam-extra-box" style="left:${c[0]*100}%;top:${c[1]*100}%;width:${c[2]*100}%;height:${c[3]*100}%"><span class="cam-extra-lbl">Cam ${idx+2}</span></div>`
      ).join('');
    } else {
      ex.innerHTML = '';
    }
  }
}
['cx', 'cy', 'cw', 'ch'].forEach(i => $(i).addEventListener('input', drawBox));

function updateSelCount() {
  const n = document.querySelectorAll('.pk:checked').length;
  const tot = document.querySelectorAll('.pk').length;
  if ($('selCountLbl')) $('selCountLbl').textContent = `${n}/${tot} selected`;
}
function setAllPeaks(v) {
  document.querySelectorAll('.pk').forEach(c => c.checked = v);
  updateSelCount();
}

function parsePosInt(id, name, lo, hi) {
  const el = $(id);
  const raw = String(el ? el.value : '').trim();
  if (!raw || !/^\d+$/.test(raw)) throw new Error(name + ': enter a positive whole number (' + lo + ' - ' + hi + ').');
  const n = parseInt(raw, 10);
  if (!Number.isSafeInteger(n) || n < 1 || n < lo || n > hi) throw new Error(name + ': must be between ' + lo + ' and ' + hi + '.');
  return n;
}

function getBrandingCfg() {
  return {
    branding_mode: $('brandMode').value,
    logo_pos: $('lpos').value,
    logo_w: +$('lw').value,
    logo_opacity: +$('lop').value,
    logo_mx: +$('lmx').value,
    logo_my: +$('lmy').value,
    logo_contrast: $('lcontrast').checked
  };
}

function commonOpts() {
  const cs = $('capStyle').value;
  return {
    dyn: false,
    pos: $('pos').value,
    pip_pos: $('pipPos').value,
    pip_size: +$('pipSize').value,
    pip_x: +$('pipX').value,
    pip_y: +$('pipY').value,
    normal_zoom: 1.0,
    react_zoom: 1.0,
    ramp: 0.45,
    border: +$('bd').value,
    res: $('resSel').value,
    aspect: $('aspectSel').value,
    cap_style: cs === 'off' ? 'bold_yellow' : cs
  };
}

function refreshWmPreview(cfgB) {
  const b = cfgB || getBrandingCfg();
  const mode = b.branding_mode;
  const img = $('wmPreviewImg'), lbl = $('wmPreviewLabel');
  if (mode === 'none') {
    img.style.opacity = '0.2';
    lbl.textContent = 'No Watermark (Disabled)';
  } else if (mode === 'custom' && customLogoUrl) {
    img.style.opacity = String(b.logo_opacity);
    img.src = customLogoUrl + '?t=' + Date.now();
    lbl.textContent = `Custom Logo (${b.logo_w}px · ${b.logo_pos.toUpperCase()} · ${Math.round(b.logo_opacity*100)}%)`;
  } else {
    img.style.opacity = String(b.logo_opacity);
    img.src = '/api/logo.png';
    lbl.textContent = `Reelvyn ARC (${b.logo_w}px · ${b.logo_pos.toUpperCase()} · ${Math.round(b.logo_opacity*100)}%)`;
  }
}

async function persistBrandingAndLayout() {
  const branding = getBrandingCfg();
  const layout = {
    pos: $('pos').value, pip_pos: $('pipPos').value, pip_size: +$('pipSize').value,
    pip_x: +$('pipX').value, pip_y: +$('pipY').value, border: +$('bd').value,
    normal_zoom: 1.0, react_zoom: 1.0, ramp: 0.45,
    streamer_name: $('credit').value, caption_style: $('capStyle').value === 'off' ? 'bold_yellow' : $('capStyle').value,
    resolution: $('resSel').value === '720p' ? '720x1280' : '1080x1920',
    multi_facecam_auto: $('multiCamAuto') ? $('multiCamAuto').checked : true
  };
  await J('/api/settings/branding', { branding, layout });
}

async function onBrandingChanged() {
  refreshWmPreview();
  await persistBrandingAndLayout();
}

async function uploadCustomLogo(input) {
  const f = input.files && input.files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  const r = await fetch('/api/logo/upload', { method: 'POST', body: fd });
  const j = await r.json();
  if (!r.ok) { showGenAlert(j.error || 'Logo upload failed'); return; }
  customLogoUrl = j.url;
  $('brandMode').value = 'custom';
  $('wmUploadMsg').textContent = 'Saved cleanly to D:\\ReelvynARC\\assets\\custom_logos\\' + j.filename;
  refreshWmPreview(j.branding);
}

async function resetBranding() {
  const r = await J('/api/logo/reset', {});
  const j = await r.json();
  if (!r.ok) { showGenAlert(j.error || 'Reset failed'); return; }
  applyBrandingToUI(j.branding);
  $('wmUploadMsg').textContent = 'Branding reset to Reelvyn ARC default (270px Top-Right).';
}

function applyBrandingToUI(b) {
  if (!b) return;
  $('brandMode').value = b.branding_mode || 'reelvyn';
  $('lpos').value = b.logo_pos || 'tr';
  $('lw').value = b.logo_w || 270; $('lwVal').textContent = (b.logo_w || 270) + 'px';
  $('lop').value = b.logo_opacity || 0.95; $('lopVal').textContent = Math.round((b.logo_opacity || 0.95) * 100) + '%';
  $('lmx').value = b.logo_mx ?? 28; $('lmy').value = b.logo_my ?? 28;
  $('lcontrast').checked = b.logo_contrast !== false;
  if (b.custom_logo_file) customLogoUrl = '/api/logo/custom/' + encodeURIComponent(b.custom_logo_file);
  refreshWmPreview(b);
}

async function loadSavedSettings() {
  try {
    const rb = await (await fetch('/api/settings/branding')).json();
    applyBrandingToUI(rb.branding);
    const l = rb.layout || {};
    if (l.pos) $('pos').value = l.pos;
    if (l.pip_pos) $('pipPos').value = l.pip_pos;
    if (l.pip_size) { $('pipSize').value = l.pip_size; $('pipSizeVal').textContent = l.pip_size + 'px'; }
    if (l.pip_x != null) $('pipX').value = l.pip_x;
    if (l.pip_y != null) $('pipY').value = l.pip_y;
    if (l.border != null) $('bd').value = l.border;
    if (l.streamer_name != null) $('credit').value = l.streamer_name;
    if (l.caption_style) $('capStyle').value = l.caption_style;
    if (l.multi_facecam_auto != null && $('multiCamAuto')) $('multiCamAuto').checked = !!l.multi_facecam_auto;
  } catch (e) {}
  await loadAiSettings();
  await loadChatSettings();
  await loadGdriveStatus();
}

async function loadChatSettings() {
  try {
    const r = await (await fetch('/api/settings/chat')).json();
    const ch = r.chat || {};
    if ($('chatEnabled')) $('chatEnabled').checked = !!ch.enabled;
    if ($('chatWinSec')) $('chatWinSec').value = ch.pre_peak_window_sec ?? 20;
    if ($('chatSens')) $('chatSens').value = ch.sensitivity || 'medium';
  } catch (e) {}
}

async function saveChatSettings() {
  try {
    const wRaw = parseInt(($('chatWinSec') && $('chatWinSec').value) || '20', 10) || 20;
    const wSec = Math.max(5, Math.min(60, wRaw));
    if ($('chatWinSec')) $('chatWinSec').value = wSec;
    await J('/api/settings/chat', {
      enabled: $('chatEnabled') ? $('chatEnabled').checked : false,
      pre_peak_window_sec: wSec,
      sensitivity: $('chatSens') ? $('chatSens').value : 'medium'
    });
  } catch (e) {}
}

function syncFallbackPill(on) {
  const fp = $('fallbackPill');
  if (fp) fp.textContent = on ? 'Auto Fallback' : 'Fallback: Off';
}

async function loadAiSettings() {
  try {
    const r = await (await fetch('/api/settings/ai')).json();
    const ai = r.ai || {};
    $('aiMode').value = ai.ai_mode || 'local';
    $('autoFallback').checked = ai.auto_fallback !== false;
    syncFallbackPill($('autoFallback').checked);
    const sel = $('geminiModel');
    if (Array.isArray(r.models) && r.models.length) {
      sel.innerHTML = r.models.map(m => `<option value="${m}">${m}</option>`).join('');
    }
    if (ai.gemini_model) sel.value = ai.gemini_model;
    const k = r.key || {};
    $('aiConnStatus').textContent = k.configured ? `Saved Key: ${k.masked} (DPAPI encrypted)` : 'Key: Not configured (Local AI ready)';
    const lbl = $('aiMode').value === 'local' ? 'Local AI' : ($('aiMode').value === 'auto' ? `Auto Mode (${sel.value})` : `Gemini (${sel.value})`);
    $('aiSummaryHint').textContent = `(${lbl})`;
  } catch (e) {}
}

function toggleKeyVis() {
  const inp = $('geminiKeyIn');
  inp.type = (inp.type === 'password') ? 'text' : 'password';
  $('bShowKey').textContent = inp.type === 'password' ? 'Show' : 'Hide';
}

async function saveAiSettings(withKey) {
  const bodyObj = {
    ai_mode: $('aiMode').value,
    gemini_model: $('geminiModel').value,
    auto_fallback: $('autoFallback').checked,
  };
  syncFallbackPill(bodyObj.auto_fallback);
  if (withKey) {
    const k = $('geminiKeyIn').value.trim();
    if (!k) { $('aiConnStatus').textContent = 'Enter a Gemini API key to save.'; return; }
    bodyObj.api_key = k;
  }
  const r = await J('/api/settings/ai', bodyObj);
  const j = await r.json();
  if (!r.ok) { $('aiConnStatus').textContent = j.error || 'Could not save AI settings.'; return; }
  if (withKey) $('geminiKeyIn').value = '';
  const kst = j.key || {};
  $('aiConnStatus').textContent = kst.configured ? `Saved Key: ${kst.masked} (DPAPI encrypted)` : 'Key: Not configured (Local AI ready)';
  const lbl = j.ai.ai_mode === 'local' ? 'Local AI' : (j.ai.ai_mode === 'auto' ? `Auto Mode (${j.ai.gemini_model})` : `Gemini (${j.ai.gemini_model})`);
  $('aiSummaryHint').textContent = `(${lbl})`;
}

async function testGemini() {
  $('bTestAi').disabled = true;
  $('aiConnStatus').textContent = 'Testing Gemini Interactions API connection...';
  try {
    const r = await J('/api/ai/test', { api_key: $('geminiKeyIn').value.trim(), gemini_model: $('geminiModel').value });
    const j = await r.json();
    $('aiConnStatus').textContent = (j.ok ? 'OK · ' : 'Error · ') + (j.message || 'Unknown response') + (j.quota_status ? ` [Quota: ${j.quota_status}]` : '');
    if (Array.isArray(j.models) && j.models.length) {
      const cur = $('geminiModel').value;
      $('geminiModel').innerHTML = j.models.map(m => `<option value="${m}">${m}</option>`).join('');
      if (j.models.includes(cur)) $('geminiModel').value = cur;
    }
  } catch (e) {
    $('aiConnStatus').textContent = 'Connection check failed.';
  }
  $('bTestAi').disabled = false;
}

async function clearGeminiKey() {
  await J('/api/ai/clear_key', {});
  $('geminiKeyIn').value = '';
  $('aiConnStatus').textContent = 'Key: Cleared (not stored)';
}

function payload() {
  const cs = $('capStyle').value;
  const bcfg = getBrandingCfg();
  const singleCam = $('useCam').checked ? [+$('cx').value, +$('cy').value, +$('cw').value, +$('ch').value] : null;
  const useMulti = $('useCam').checked && detectedCams.length > 1 && JSON.stringify(singleCam) === primaryCamOrig;
  return {
    job: job,
    source: $('src') ? $('src').value.trim() : '',
    sel: [...document.querySelectorAll('.pk:checked')].map(x => +x.value),
    cam: singleCam,
    cams: useMulti ? detectedCams : null,
    use_cam: $('useCam').checked,
    multi_cam_auto: $('multiCamAuto') ? $('multiCamAuto').checked : true,
    captions: cs !== 'off',
    model: $('wm').value,
    credit: $('credit').value,
    logo_pos: bcfg.branding_mode === 'none' ? 'off' : bcfg.logo_pos,
    logo_w: bcfg.logo_w,
    branding: bcfg,
    use_len: +$('ul').value,
    opts: commonOpts()
  };
}

function chatReqOpts() {
  const wRaw = parseInt(($('chatWinSec') && $('chatWinSec').value) || '20', 10) || 20;
  return {
    chat_enabled: $('chatEnabled') ? $('chatEnabled').checked : false,
    chat_window_sec: Math.max(5, Math.min(60, wRaw)),
    chat_sensitivity: $('chatSens') ? $('chatSens').value : 'medium',
    multi_cam_auto: $('multiCamAuto') ? $('multiCamAuto').checked : true
  };
}

async function analyze(resumeFlag) {
  if (submitInFlight) return;
  showGenAlert('');
  const rawClips = parseInt($('maxClips').value || '0', 10) || 0;
  if (!resumeFlag && rawClips < 1) {
    showGenAlert('Please select your clips first.');
    if ($('bClipInc')) $('bClipInc').focus();
    return;
  }
  let maxClips, clipLen, batchNum, minScore;
  try {
    maxClips = parsePosInt('maxClips', 'Select Clips', 1, 25);
    clipLen = parsePosInt('clipLen', 'Select Time', 10, 90);
    batchNum = parsePosInt('batchIdx', 'Batch #', 1, 100);
    const msRaw = String($('ms').value ?? '').trim();
    minScore = msRaw === '' ? NaN : Number(msRaw);
    if (!Number.isFinite(minScore)) throw new Error('Min quality score must be a valid number.');
  } catch (err) {
    showGenAlert(err.message);
    return;
  }
  submitInFlight = true;
  appliedPollSeq = pollSeq;
  shownJob = ''; lastFailKey = '';
  if (!resumeFlag) {
    lastClipsKey = ''; lastDiskKey = ''; diskOutputs = [];
    activeJobId = ''; job = ''; detectedCams = []; primaryCamOrig = '';
    if ($('meta')) $('meta').textContent = '';
    if ($('peaks')) $('peaks').innerHTML = '';
    if ($('extraCamBoxes')) $('extraCamBoxes').innerHTML = '';
    if ($('chatPeaksSummary')) { $('chatPeaksSummary').hidden = true; $('chatPeaksSummary').innerHTML = ''; }
    if ($('chatStatusBanner')) { $('chatStatusBanner').style.display = 'none'; $('chatStatusBanner').textContent = ''; }
    if ($('img')) $('img').removeAttribute('src');
    if ($('pn')) $('pn').removeAttribute('src');
    if ($('pr')) $('pr').removeAttribute('src');
    if ($('camWarnBanner')) { $('camWarnBanner').style.display = 'none'; $('camWarnBanner').textContent = ''; }
    if ($('camw')) { $('camw').style.display = 'none'; $('camw').textContent = ''; }
    hideSaveToast();
    renderClipCards([]);
    renderOutputsTable();
  }
  if ($('revBody')) $('revBody').hidden = true;
  if ($('revEmpty')) $('revEmpty').hidden = false;
  const cs = $('capStyle').value;
  const bcfg = getBrandingCfg();
  try {
    const r = await J('/api/analyze', Object.assign({
      source: $('src').value, top: maxClips, len: clipLen, batch_idx: batchNum,
      min_score: minScore, model: $('wm').value, auto_make: $('autoMake').checked,
      resume: !!resumeFlag, use_cam: $('useCam').checked, captions: cs !== 'off',
      credit: $('credit').value, logo_pos: bcfg.branding_mode === 'none' ? 'off' : bcfg.logo_pos,
      logo_w: bcfg.logo_w, branding: bcfg, opts: commonOpts()
    }, chatReqOpts()));
    const j = await r.json();
    if (!r.ok) showGenAlert(j.error || 'Could not start job.');
    else {
      activeJobId = j.job;
      job = j.job;
      appliedPollSeq = pollSeq;
    }
  } catch (e) {
    showGenAlert('Could not start job (connection error).');
  } finally {
    submitInFlight = false;
  }
}

async function approveNext() {
  if (submitInFlight) return;
  showGenAlert('');
  const rawClips = parseInt($('maxClips').value || '0', 10) || 5;
  const maxClips = Math.max(1, Math.min(25, rawClips));
  const clipLen = parsePosInt('clipLen', 'Select Time', 10, 90);
  submitInFlight = true;
  appliedPollSeq = pollSeq;
  shownJob = '';
  const cs = $('capStyle').value;
  const bcfg = getBrandingCfg();
  try {
    const r = await J('/api/approve_next', Object.assign({
      top: maxClips, len: clipLen, min_score: +$('ms').value, model: $('wm').value,
      auto_make: $('autoMake').checked, use_cam: $('useCam').checked, captions: cs !== 'off',
      credit: $('credit').value, branding: bcfg, opts: commonOpts()
    }, chatReqOpts()));
    const j = await r.json();
    if (!r.ok) showGenAlert(j.error || 'Error');
    else { activeJobId = j.job; job = j.job; appliedPollSeq = pollSeq; if (j.batch_num) $('batchIdx').value = j.batch_num; }
  } finally {
    submitInFlight = false;
  }
}

async function resumeSession(overrideSrc) {
  if (submitInFlight) return;
  if (overrideSrc) $('src').value = overrideSrc;
  else if (resumableTop && !$('src').value.trim()) $('src').value = resumableTop.source;
  const rawClips = parseInt($('maxClips').value || '0', 10) || 5;
  const maxClips = Math.max(1, Math.min(25, rawClips));
  const clipLen = parseInt($('clipLen').value || '35', 10) || 35;
  const cs = $('capStyle').value;
  const bcfg = getBrandingCfg();
  switchNav('home');
  submitInFlight = true;
  appliedPollSeq = pollSeq;
  shownJob = '';
  try {
    const r = await J('/api/resume', Object.assign({
      source: $('src').value, top: maxClips, len: clipLen,
      min_score: +$('ms').value || 8, model: $('wm').value, auto_make: $('autoMake').checked,
      use_cam: $('useCam').checked, captions: cs !== 'off', credit: $('credit').value,
      branding: bcfg, opts: commonOpts()
    }, chatReqOpts()));
    const j = await r.json();
    if (!r.ok) showGenAlert(j.error || 'Could not resume session.');
    else { activeJobId = j.job; job = j.job; appliedPollSeq = pollSeq; }
  } finally {
    submitInFlight = false;
  }
}

async function make() {
  lastFailKey = '';
  const r = await J('/api/make', payload());
  if (!r.ok) showGenAlert((await r.json()).error || 'Render error');
}

async function retryFailed() {
  $('bRetry').disabled = true;
  const r = await J('/api/retry_failed', {});
  const j = await r.json();
  if (!r.ok) showGenAlert(j.error || 'Retry failed');
  $('bRetry').disabled = false;
}

async function prev() {
  $('bP').disabled = true;
  const r = await J('/api/preview', payload());
  if (r.ok) {
    const t = Date.now();
    $('pn').src = '/api/preview_normal.png?' + t;
  } else {
    showGenAlert((await r.json()).error || 'Preview failed');
  }
  $('bP').disabled = false;
}
async function cancel() {
  if ($('bC')) { $('bC').disabled = true; $('bC').textContent = 'Cancelling...'; }
  try { await J('/api/cancel', { job }); } catch (e) {}
  setTimeout(poll, 350);
}

function updateStageChips(stageNum, state) {
  document.querySelectorAll('#pipeSteps .st-chip').forEach(el => {
    const n = +el.dataset.s;
    el.classList.remove('act', 'ok', 'fail');
    if (state === 'done' || state === 'awaiting_approval') el.classList.add('ok');
    else if (state === 'ready' && n <= 9) el.classList.add('ok');
    else if (state === 'running') {
      if (n < stageNum) el.classList.add('ok');
      else if (n === stageNum) el.classList.add('act');
    } else if (state === 'error' && stageNum) {
      if (n < stageNum) el.classList.add('ok');
      else if (n === stageNum) el.classList.add('fail');
    }
  });
}

let clipMetaObserver = null;
let historyItems = [], historyFilter = null, pendingHistAction = null;

function escHtml(s) {
  return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function fmtRemaining(sec) {
  const s = Math.max(0, Math.floor(Number(sec || 0)));
  const m = Math.floor(s / 60), r = s % 60;
  return m > 0 ? `${m}m ${String(r).padStart(2, '0')}s left` : `${r}s left`;
}

function hideSaveToast() {
  if ($('saveToastBanner')) $('saveToastBanner').hidden = true;
  if ($('outSaveToastBanner')) $('outSaveToastBanner').hidden = true;
}

function showSaveToast(savedPath, folder, titleText) {
  if (folder) lastSaveDir = folder;
  if (savedPath) lastSavedFilePath = savedPath;
  [ ['saveToastBanner', 'saveToastTitle', 'saveToastPath'],
    ['outSaveToastBanner', 'outSaveToastTitle', 'outSaveToastPath'] ].forEach(([bId, tId, pId]) => {
    if ($(tId)) $(tId).textContent = titleText || 'Saved permanently to your selected location';
    if ($(pId)) $(pId).textContent = savedPath || folder || '';
    if ($(bId)) $(bId).hidden = false;
  });
  if (lastSaveDir && $('lastSaveDirRow') && $('lastSaveDirTxt')) {
    $('lastSaveDirRow').style.display = 'inline';
    $('lastSaveDirTxt').textContent = lastSaveDir;
  }
}

async function openOutputsDir() {
  try {
    await J('/api/open', lastSaveDir ? { dir: lastSaveDir } : {});
  } catch (e) {}
}

async function openLastSaveDir() {
  try {
    await J('/api/open', lastSaveDir ? { dir: lastSaveDir } : {});
  } catch (e) {}
}

async function saveOutputFile(name, btn) {
  if (!name) return;
  const origHtml = btn ? btn.innerHTML : '';
  if (btn) { btn.disabled = true; if (!btn.classList.contains('clip-dl-btn')) btn.textContent = 'Saving...'; }
  try {
    const r = await J('/api/save/file', { name });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok) {
      const msg = j.srt_saved ? 'Saved permanently (+ matching SRT copied)' : 'Saved permanently';
      showSaveToast(j.saved_path, j.folder, msg);
      await loadOutputsLibrary(true);
    } else if (j.cancelled) {
      // User dismissed Save As dialog without saving; preserve current temporary state.
    } else {
      showGenAlert(j.error || 'Could not save file.');
      if (r.status === 410 || r.status === 404) await loadOutputsLibrary(true);
    }
  } catch (e) {
    showGenAlert('Could not open Save As dialog.');
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = origHtml; }
  }
}

async function saveAllZip(btn) {
  const origHtml = btn ? btn.innerHTML : '';
  if (btn) { btn.disabled = true; btn.textContent = 'Choose ZIP Location...'; }
  try {
    const r = await J('/api/save/zip', {});
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok) {
      showSaveToast(j.saved_path, j.folder, `Saved ${j.count || ''} clip(s) as ZIP archive`.trim());
      await loadOutputsLibrary(true);
    } else if (!j.cancelled) {
      showGenAlert(j.error || 'Could not create ZIP archive.');
      if (r.status === 404 || r.status === 410) await loadOutputsLibrary(true);
    }
  } catch (e) {
    showGenAlert('Could not open ZIP Save As dialog.');
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = origHtml; }
  }
}

let selectedDriveFiles = new Set(), gdPollTimer = null;

function syncDriveButtons() {
  const hasAny = (diskOutputs || []).length > 0;
  const selCnt = selectedDriveFiles.size;
  ['bGdriveSel', 'bGdriveSelOut'].forEach(id => {
    if ($(id)) {
      $(id).disabled = selCnt === 0;
      $(id).textContent = selCnt > 0 ? `Upload Selected (${selCnt}) to Drive` : 'Upload Selected to Drive';
    }
  });
  ['bGdriveAll', 'bGdriveAllOut'].forEach(id => {
    if ($(id)) $(id).disabled = !hasAny;
  });
}

function toggleDriveFile(name, checked) {
  if (!name) return;
  if (checked) selectedDriveFiles.add(name);
  else selectedDriveFiles.delete(name);
  document.querySelectorAll('.gd-chk').forEach(el => {
    if (el.dataset.fname === name) el.checked = !!checked;
  });
  syncDriveButtons();
}

function selectAllDriveFiles(flag) {
  selectedDriveFiles.clear();
  if (flag) {
    (diskOutputs || []).forEach(it => { if (it && it.name) selectedDriveFiles.add(it.name); });
  }
  document.querySelectorAll('.gd-chk').forEach(el => { el.checked = selectedDriveFiles.has(el.dataset.fname); });
  syncDriveButtons();
}

function renderGdriveProg(up) {
  const boxes = [$('gdriveProgHome'), $('gdriveProgOut')].filter(Boolean);
  if (!boxes.length) return;
  if (!up || up.state === 'idle') {
    boxes.forEach(b => { b.hidden = true; b.innerHTML = ''; });
    return;
  }
  let html = '';
  if (up.state === 'running') {
    html = `<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">` +
      `<span><b>Google Drive Upload</b> (${up.done_count}/${up.total_count}) · ${escHtml(up.current_file || '')} (${Number(up.file_pct || 0).toFixed(0)}%)</span>` +
      `<button class="btn btn-ghost btn-sm" type="button" onclick="cancelGdriveUpload()">Cancel Upload</button></div>` +
      `<div class="gd-bar"><i style="width:${Number(up.overall_pct || 0).toFixed(1)}%"></i></div>`;
  } else if (up.state === 'done') {
    const links = (up.results || []).slice(0, 6).map(r =>
      r.url
        ? `<a class="gd-link" href="${escHtml(r.url)}" target="_blank" rel="noopener">${escHtml(r.name)}</a>`
        : `<span class="mono" style="font-size:11.5px;color:#E2E8F0">${escHtml(r.name)}</span>`
    ).join(' · ');
    const firstDir = (up.results || []).find(r => r.local_path);
    html = `<div style="color:#34D399;font-weight:600">Google Drive upload complete (${up.done_count} file(s)):</div>` +
      (links ? `<div style="margin-top:4px;word-break:break-all">${links}</div>` : '') +
      (firstDir ? `<div class="mut mono" style="font-size:11px;margin-top:4px">Saved to Sync Folder: ${escHtml(firstDir.local_path)} <button class="btn btn-ghost btn-sm" style="margin-left:8px" type="button" onclick="openSyncDir(this.dataset.p)" data-p="${escHtml(firstDir.local_path)}">Open Folder</button></div>` : '');
  } else if (up.state === 'cancelled') {
    html = `<div style="color:#FBBF24">Google Drive upload cancelled.</div>`;
  } else if (up.state === 'error') {
    html = `<div style="color:var(--err)"><b>Google Drive Error:</b> ${escHtml(up.error || 'Upload failed')}</div>`;
  }
  boxes.forEach(b => { b.hidden = false; b.innerHTML = html; });
}

async function loadGdriveStatus() {
  try {
    const r = await (await fetch('/api/gdrive/status')).json();
    const st = r.settings || {}, au = r.auth || {}, up = r.upload || {};
    const actMode = r.active_mode || 'none', syncDir = r.sync_dir || '';
    if ($('gdEnabled')) $('gdEnabled').checked = st.enabled !== false;
    if ($('gdMode') && !$('gdMode').matches(':focus')) $('gdMode').value = st.mode || 'auto';
    if ($('gdSyncDir') && !$('gdSyncDir').matches(':focus')) $('gdSyncDir').value = st.sync_dir || syncDir || '';
    if ($('gdFolderName') && !$('gdFolderName').matches(':focus')) $('gdFolderName').value = st.folder_name || 'Reelvyn ARC Shorts';
    if ($('gdFolderId') && !$('gdFolderId').matches(':focus')) $('gdFolderId').value = st.folder_id || '';
    if ($('gdIncludeSrt')) $('gdIncludeSrt').checked = st.include_srt !== false;
    if ($('gdAuthBadge')) {
      if (up.oauth_pending) $('gdAuthBadge').textContent = 'Status: Waiting for Google browser sign-in...';
      else if (actMode === 'disabled') $('gdAuthBadge').textContent = 'Status: Disabled';
      else if (actMode === 'oauth') $('gdAuthBadge').textContent = 'Connected (Cloud OAuth): ' + (st.account_email || st.account_name || 'Authorized');
      else if (actMode === 'sync') $('gdAuthBadge').textContent = 'Connected (100% Free Sync Folder): ' + syncDir;
      else if (au.configured) $('gdAuthBadge').textContent = 'OAuth Configured (' + (au.client_id_masked || 'Client') + ') · Click Connect Google OAuth';
      else $('gdAuthBadge').textContent = 'Free & Ready to Connect: Click Choose Drive Folder (Free) or Connect Google OAuth';
    }
    if ($('bGdConnect')) $('bGdConnect').textContent = au.connected ? 'Reconnect OAuth' : 'Connect Google OAuth';
    if ($('bGdDisconnect')) $('bGdDisconnect').style.display = au.connected ? 'inline-flex' : 'none';
    renderGdriveProg(up);
    if ((up.state === 'running' || up.oauth_pending) && !gdPollTimer) {
      gdPollTimer = setInterval(pollGdrive, 900);
    } else if (up.state !== 'running' && !up.oauth_pending && gdPollTimer) {
      clearInterval(gdPollTimer); gdPollTimer = null;
      if (up.state === 'done') loadOutputsLibrary(true);
    }
    if (up.oauth_error && !up.oauth_pending) showGenAlert(up.oauth_error);
  } catch (e) {}
}

function openSyncDir(filePath) {
  if (!filePath) return;
  const folder = String(filePath).replace(/[\\/][^\\/]+$/, '');
  if (folder) J('/api/open', { dir: folder }).catch(() => {});
}

function pollGdrive() { loadGdriveStatus(); }

async function saveGdriveSettings(showMsg) {
  try {
    const bodyObj = {
      enabled: $('gdEnabled') ? $('gdEnabled').checked : true,
      mode: $('gdMode') ? $('gdMode').value : 'auto',
      sync_dir: $('gdSyncDir') ? $('gdSyncDir').value.trim() : '',
      folder_name: $('gdFolderName') ? $('gdFolderName').value : 'Reelvyn ARC Shorts',
      folder_id: $('gdFolderId') ? $('gdFolderId').value : '',
      include_srt: $('gdIncludeSrt') ? $('gdIncludeSrt').checked : true,
    };
    const cid = $('gdClientId') ? $('gdClientId').value.trim() : '';
    const csec = $('gdClientSecret') ? $('gdClientSecret').value.trim() : '';
    if (cid) bodyObj.client_id = cid;
    if (csec) bodyObj.client_secret = csec;
    const r = await J('/api/gdrive/settings', bodyObj);
    const j = await r.json();
    if (!r.ok) { showGenAlert(j.error || 'Could not save Google Drive settings.'); return; }
    if (cid && $('gdClientId')) $('gdClientId').value = '';
    if (csec && $('gdClientSecret')) $('gdClientSecret').value = '';
    await loadGdriveStatus();
    if (showMsg && $('gdAuthBadge')) $('gdAuthBadge').textContent += ' · Saved';
  } catch (e) {}
}

async function pickGdriveFolder() {
  showGenAlert('');
  const typedDir = $('gdSyncDir') ? $('gdSyncDir').value.trim() : '';
  const r = await J('/api/gdrive/connect_free', typedDir ? { sync_dir: typedDir, pick_folder: true } : { pick_folder: true });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { showGenAlert(j.error || 'Could not set Google Drive folder.'); return; }
  await loadGdriveStatus();
}

async function importGdriveJson(input) {
  const f = input.files && input.files[0];
  if (!f) return;
  try {
    const txt = await f.text();
    const r = await J('/api/gdrive/settings', { client_json: txt });
    const j = await r.json();
    if (!r.ok) showGenAlert(j.error || 'Invalid credentials JSON.');
    else await loadGdriveStatus();
  } catch (e) {
    showGenAlert('Could not read credentials.json.');
  }
  input.value = '';
}

async function connectGdrive() {
  showGenAlert('');
  await saveGdriveSettings(false);
  const r = await J('/api/gdrive/connect', {
    client_id: $('gdClientId') ? $('gdClientId').value.trim() : '',
    client_secret: $('gdClientSecret') ? $('gdClientSecret').value.trim() : '',
  });
  const j = await r.json();
  if (!r.ok) { showGenAlert(j.error || 'Could not start Google Drive sign-in.'); return; }
  await loadGdriveStatus();
}

async function disconnectGdrive() {
  await J('/api/gdrive/disconnect', {});
  await loadGdriveStatus();
}

async function uploadDrive(mode, btn) {
  showGenAlert('');
  const files = mode === 'selected' ? [...selectedDriveFiles] : [];
  const include_srt = $('gdIncludeSrt') ? $('gdIncludeSrt').checked : true;
  if (mode === 'selected' && !files.length) {
    showGenAlert('Select at least one Short first to upload to Google Drive.');
    return;
  }
  const orig = btn ? btn.textContent : '';
  if (btn) btn.disabled = true;
  try {
    const r = await J('/api/gdrive/upload', { mode, files, include_srt });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      showGenAlert(j.error || 'Could not start Google Drive upload.');
      return;
    }
    await loadGdriveStatus();
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = orig; }
    syncDriveButtons();
  }
}

async function cancelGdriveUpload() {
  try { await J('/api/gdrive/cancel', {}); } catch (e) {}
  await loadGdriveStatus();
}

function renderClipCards(items) {
  $('out').hidden = false;
  const nowSec = Date.now() / 1000;
  let sourceList = (items || []).filter(it => it && (it.downloaded || (Number(it.expires_at || 0) > nowSec)));
  const fbar = $('outFilterBar');
  if (lastView === 'library' && historyFilter) {
    const namesSet = historyFilter.names || new Set();
    sourceList = sourceList.filter(it => namesSet.has(it.name));
    if (fbar) {
      fbar.hidden = false;
      $('outFilterLbl').textContent = `Showing active Shorts (${sourceList.length}) for: ${historyFilter.title}`;
    }
  } else if (fbar) {
    fbar.hidden = true;
  }

  const hasClips = sourceList.length > 0;
  if ($('bSaveAllZip')) $('bSaveAllZip').disabled = !hasClips;
  if ($('bSaveAllZipOut')) $('bSaveAllZipOut').disabled = !hasClips;
  const activeNames = new Set(sourceList.map(it => it.name));
  selectedDriveFiles = new Set([...selectedDriveFiles].filter(n => activeNames.has(n)));
  syncDriveButtons();
  $('libTotalLbl').textContent = `Library: ${sourceList.length} active file${sourceList.length === 1 ? '' : 's'}`;
  if (clipMetaObserver) { clipMetaObserver.disconnect(); clipMetaObserver = null; }
  if (!hasClips) {
    $('clips').innerHTML = '';
    $('clipsEmpty').style.display = 'block';
    if ($('libViewAllBtn')) $('libViewAllBtn').style.display = 'none';
    return;
  }
  $('clipsEmpty').style.display = 'none';
  const isHome = lastView === 'home';
  const visible = isHome ? sourceList.slice(0, 6) : sourceList;
  if ($('libViewAllBtn')) {
    $('libViewAllBtn').style.display = (isHome && sourceList.length > 6) ? 'inline-flex' : 'none';
    $('libViewAllBtn').textContent = `View All (${sourceList.length}) →`;
  }
  $('clips').innerHTML = visible.map((it, idx) => {
    const cid = 'cmeta_' + idx;
    const rawName = String(it.name || '');
    const safeName = escHtml(rawName);
    const encName = encodeURIComponent(rawName);
    const sz = it.size != null ? MB(it.size) : 'MP4';
    const pre = idx < 4 ? 'metadata' : 'none';
    const remSec = it.downloaded ? 0 : Math.max(0, Math.round((Number(it.expires_at || 0) - nowSec)));
    const statusBadge = it.downloaded
      ? `<span class="clip-badge saved" title="${escHtml(it.saved_path || 'Saved by user')}"><i class="b-dot"></i>Saved Permanently</span>`
      : `<span class="clip-badge temp" data-exp-at="${Number(it.expires_at || 0)}" title="Auto-deletes after 30 minutes unless saved"><i class="b-dot"></i>Temporary · ${fmtRemaining(remSec)}</span>`;
    const chkAttr = selectedDriveFiles.has(rawName) ? ' checked' : '';
    const gdLink = it.gdrive_url ? `<a class="gd-link" href="${escHtml(it.gdrive_url)}" target="_blank" rel="noopener">Drive</a>` : '';
    return `<div class="clip-card">` +
      `<div class="clip-gd-row"><label><input type="checkbox" class="gd-chk" data-fname="${safeName}"${chkAttr} onchange="toggleDriveFile(this.dataset.fname, this.checked)"> Select for Drive</label>${gdLink}</div>` +
      `<div class="clip-thumb"><video src="${it.url}" controls preload="${pre}" onloadedmetadata="onClipMeta(this,'${cid}')"></video></div>` +
      `<div class="clip-foot-row">` +
        `<div class="clip-txt">` +
          `<div class="clip-name" title="${safeName}">${safeName}</div>` +
          `<div class="clip-meta"><span id="${cid}">MP4 · --</span> · ${sz}</div>` +
          statusBadge +
        `</div>` +
        `<button type="button" class="clip-dl-btn" data-clip-name="${safeName}" onclick="saveOutputFile(decodeURIComponent('${encName}'), this)" title="Save As (choose destination folder)" aria-label="Save ${safeName} As">` +
          `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>` +
        `</button>` +
      `</div>` +
      `</div>`;
  }).join('');
  if ('IntersectionObserver' in window) {
    clipMetaObserver = new IntersectionObserver(entries => {
      entries.forEach(en => {
        if (en.isIntersecting) {
          const v = en.target;
          if (v.preload === 'none') v.preload = 'metadata';
          clipMetaObserver.unobserve(v);
        }
      });
    }, { rootMargin: '250px' });
    document.querySelectorAll('#clips video[preload="none"]').forEach(v => clipMetaObserver.observe(v));
  }
}

function onClipMeta(vid, cid) {
  const el = $(cid);
  if (!el || !vid) return;
  const res = (vid.videoWidth && vid.videoHeight) ? `${vid.videoWidth}×${vid.videoHeight}` : 'MP4';
  const dur = (Number.isFinite(vid.duration) && vid.duration > 0) ? fm(vid.duration) : '--';
  el.textContent = `${res} · ${dur}`;
}

function renderOutputsTable(pathTxt) {
  const box = $('outTable');
  if (!box) return;
  if (pathTxt && $('outPathTxt')) $('outPathTxt').textContent = pathTxt;
  const nowSec = Date.now() / 1000;
  const items = (diskOutputs || []).filter(it => it && (it.downloaded || (Number(it.expires_at || 0) > nowSec)));
  if ($('outFilesBadge')) $('outFilesBadge').textContent = `${items.length} MP4 file${items.length === 1 ? '' : 's'}`;
  if (!items.length) {
    box.innerHTML = '<div class="out-row"><span class="mut">No active temporary Shorts available. Exported clips remain here for 30 minutes unless saved.</span></div>';
    return;
  }
  const head = '<div class="out-row head"><span>File</span><span>Size</span><span class="oc-hide">Created</span><span>Retention</span><span class="oc-hide">SRT</span><span style="text-align:right">Actions</span></div>';
  box.innerHTML = head + items.map(it => {
    const rawName = String(it.name || '');
    const nm = escHtml(rawName);
    const encName = encodeURIComponent(rawName);
    const base = rawName.replace(/\.mp4$/i, '');
    const encSrt = encodeURIComponent(base + '.srt');
    const when = it.mtime ? new Date(it.mtime * 1000).toLocaleString() : '--';
    const remSec = it.downloaded ? 0 : Math.max(0, Math.round((Number(it.expires_at || 0) - nowSec)));
    const retHtml = it.downloaded
      ? `<span class="clip-badge saved" style="margin:0" title="${escHtml(it.saved_path || 'Saved permanently')}"><i class="b-dot"></i>Saved</span>`
      : `<span class="clip-badge temp" style="margin:0" data-exp-at="${Number(it.expires_at || 0)}"><i class="b-dot"></i>${fmtRemaining(remSec)}</span>`;
    const srt = it.has_srt
      ? `<button type="button" class="btn btn-ghost btn-sm" onclick="saveOutputFile(decodeURIComponent('${encSrt}'), this)">SRT</button>`
      : '';
    const gdChk = selectedDriveFiles.has(rawName) ? ' checked' : '';
    const gdBtn = it.gdrive_url ? `<a class="gd-link" style="margin-right:6px" href="${escHtml(it.gdrive_url)}" target="_blank" rel="noopener">Drive</a>` : '';
    return `<div class="out-row">` +
      `<span class="out-name" title="${nm}"><label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer"><input type="checkbox" class="gd-chk" data-fname="${nm}"${gdChk} onchange="toggleDriveFile(this.dataset.fname, this.checked)"> <span>${nm}</span></label></span>` +
      `<span>${MB(it.size)}</span>` +
      `<span class="oc-hide">${escHtml(when)}</span>` +
      `<span>${retHtml}</span>` +
      `<span class="oc-hide ${it.has_srt ? 'tag-yes' : 'tag-no'}">${it.has_srt ? 'Yes' : 'No'}</span>` +
      `<span class="out-acts">${gdBtn}<button type="button" class="btn btn-ghost btn-sm" onclick="saveOutputFile(decodeURIComponent('${encName}'), this)">Save As MP4</button>${srt}</span>` +
      `</div>`;
  }).join('');
  syncDriveButtons();
}

async function loadOutputsLibrary(force) {
  try {
    const res = await (await fetch('/api/outputs')).json();
    lastOutputsSyncMs = Date.now();
    diskOutputs = res.items || [];
    if (res.last_save_dir) {
      lastSaveDir = res.last_save_dir;
      if ($('lastSaveDirRow') && $('lastSaveDirTxt')) {
        $('lastSaveDirRow').style.display = 'inline';
        $('lastSaveDirTxt').textContent = res.last_save_dir;
      }
    }
    if (res.path) $('outp').textContent = res.path;
    const dk = diskOutputs.map(x => `${x.name}:${x.size}:${x.downloaded ? 1 : 0}`).join('|');
    if (force || dk !== lastDiskKey) {
      lastDiskKey = dk;
      renderClipCards(diskOutputs);
    }
    renderOutputsTable(res.path);
  } catch (e) {}
}

async function loadHistory() {
  const box = $('historyList');
  if (!box) return;
  if ($('histAlert')) $('histAlert').hidden = true;
  try {
    const r = await (await fetch('/api/history')).json();
    const items = r.items || [];
    historyItems = items;
    if ($('histCountBadge')) $('histCountBadge').textContent = `${items.length} video${items.length === 1 ? '' : 's'}`;
    if ($('bClearHistory')) $('bClearHistory').disabled = !items.length;
    if (!items.length) {
      box.innerHTML = `<div class="hist-empty">` +
        `<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>` +
        `<div class="hist-empty-title">No video history yet.</div>` +
        `<div class="hist-empty-sub">Processed YouTube videos and highlight jobs will appear here automatically. Your permanently saved MP4 and SRT files remain untouched wherever you saved them.</div>` +
        `</div>`;
      return;
    }
    box.innerHTML = items.map((it, idx) => {
      const title = escHtml(it.title || 'Untitled Video');
      const srcRaw = String(it.source || '');
      const srcEsc = escHtml(srcRaw);
      const isHttp = /^https?:\/\//i.test(srcRaw);
      const urlHtml = isHttp
        ? `<a class="hist-url" href="${srcEsc}" target="_blank" rel="noopener noreferrer">${srcEsc}</a>`
        : `<span class="hist-url">${srcEsc || 'Local video'}</span>`;
      const status = it.status || 'Completed';
      const stCls = status.toLowerCase() === 'failed' ? 'failed' : (status.toLowerCase() === 'cancelled' ? 'cancelled' : 'completed');
      const clipsCnt = Number(it.clips_count || 0);
      const expCnt = Array.isArray(it.exported_files) ? it.exported_files.length : 0;
      const durTxt = it.duration ? fm(it.duration) : '--';
      const batchTxt = it.batch_mode ? ` · Batch ${it.completed_batches}/${it.total_batches}` : '';
      const srcEnc = encodeURIComponent(srcRaw);
      const sidEnc = encodeURIComponent(it.session_id || '');
      return `<div class="hist-row" data-session-id="${escHtml(it.session_id || '')}">` +
        `<div class="hist-main">` +
          `<div class="hist-head-row">` +
            `<span class="hist-title">${title}</span>` +
            `<span class="hist-status ${stCls}">${escHtml(status)}</span>` +
          `</div>` +
          urlHtml +
          `<div class="hist-meta">` +
            `<span>Processed: <b>${escHtml(it.updated || '--')}</b></span>` +
            `<span>Clips generated: <b>${clipsCnt}</b></span>` +
            `<span>Duration: <b>${durTxt}</b>${batchTxt}</span>` +
          `</div>` +
        `</div>` +
        `<div class="hist-actions">` +
          (it.has_exports ? `<button class="btn btn-teal-ghost btn-sm" type="button" onclick="viewHistoryResults(${idx})">View Results (${expCnt})</button>` : '') +
          `<button class="btn btn-ghost btn-sm" type="button" onclick="loadFromHistory(decodeURIComponent('${srcEnc}'))">Load URL</button>` +
          `<button class="btn btn-danger-ghost btn-sm" type="button" ${it.is_running ? 'disabled title="Cannot delete a currently running job"' : ''} onclick="askDeleteHistory(decodeURIComponent('${sidEnc}'), ${idx})">Delete</button>` +
        `</div>` +
        `</div>`;
    }).join('');
  } catch (e) {
    box.innerHTML = '<div class="warn">Could not load session history.</div>';
  }
}

function viewHistoryResults(idx) {
  const it = historyItems[idx];
  if (!it || !Array.isArray(it.exported_files) || !it.exported_files.length) return;
  historyFilter = {
    title: it.title || 'Selected Video',
    names: new Set(it.exported_files.map(f => f.name)),
    files: it.exported_files,
  };
  switchNav('library', true);
}

function clearHistoryFilter() {
  historyFilter = null;
  renderClipCards(diskOutputs);
}

function openHistModal(action, titleText, subText, confirmText) {
  pendingHistAction = action;
  if ($('histModalTitle')) $('histModalTitle').textContent = titleText;
  if ($('histModalSub')) $('histModalSub').textContent = subText;
  if ($('bHistModalConfirm')) {
    $('bHistModalConfirm').textContent = confirmText || 'Delete';
    $('bHistModalConfirm').disabled = false;
  }
  if ($('histConfirmModal')) $('histConfirmModal').hidden = false;
  if ($('bHistModalCancel')) $('bHistModalCancel').focus();
}

function closeHistModal() {
  pendingHistAction = null;
  if ($('histConfirmModal')) $('histConfirmModal').hidden = true;
}

function askDeleteHistory(sessionId, idx) {
  const it = historyItems[idx] || {};
  const label = it.title ? `"${it.title}"` : 'this history record';
  openHistModal(
    { mode: 'one', sessionId },
    'Are you sure you want to clear your video history?',
    `Remove ${label} from your video history? Exported MP4/SRT files, output folders, settings, and active jobs will NOT be deleted.`,
    'Delete Entry'
  );
}

function askClearAllHistory() {
  if (!historyItems.length) return;
  openHistModal(
    { mode: 'all' },
    'Are you sure you want to clear your video history?',
    `Clear all ${historyItems.length} video history record(s)? Exported MP4/SRT files, output folders, settings, and any currently running job will NOT be deleted.`,
    'Clear All History'
  );
}

async function confirmHistDelete() {
  const act = pendingHistAction;
  if (!act) return closeHistModal();
  if ($('bHistModalConfirm')) $('bHistModalConfirm').disabled = true;
  try {
    const url = act.mode === 'one'
      ? '/api/history/' + encodeURIComponent(act.sessionId)
      : '/api/history';
    const r = await fetch(url, { method: 'DELETE' });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      closeHistModal();
      if ($('histAlert')) { $('histAlert').textContent = j.error || 'Could not delete history.'; $('histAlert').hidden = false; }
      return;
    }
    closeHistModal();
    await loadHistory();
  } catch (e) {
    closeHistModal();
    if ($('histAlert')) { $('histAlert').textContent = 'Could not delete history.'; $('histAlert').hidden = false; }
  }
}

document.addEventListener('keydown', ev => {
  if (ev.key === 'Escape') {
    if ($('tutModal') && !$('tutModal').hidden) closeTutorial(true);
    else if ($('histConfirmModal') && !$('histConfirmModal').hidden) closeHistModal();
    else if ($('appShell') && $('appShell').classList.contains('nav-open')) closeNavDrawer();
  }
});

function loadFromHistory(srcUrl) {
  $('src').value = srcUrl || '';
  switchNav('home');
}

async function poll() {
  const mySeq = ++pollSeq;
  let s;
  try { s = await (await fetch('/api/status?t=' + Date.now(), { cache: 'no-store' })).json(); } catch (e) { return; }
  if (mySeq < appliedPollSeq) return;
  appliedPollSeq = mySeq;
  activeJobId = s.job || '';
  if (s.job) job = s.job;

  if (s.version) {
    if ($('verBadge')) $('verBadge').textContent = 'v' + s.version;
    if ($('sbVerTxt')) $('sbVerTxt').textContent = 'v' + s.version;
  }
  if (s.auto_fallback != null) syncFallbackPill(!!s.auto_fallback);

  const logText = (s.log || []).join('\n') || 'Ready.';
  if (logText !== lastLogText) {
    lastLogText = logText;
    $('log').textContent = logText;
    $('log').scrollTop = 1e9;
  }

  const run = s.state === 'running';
  const bm = !!s.batch_mode;
  $('bA').disabled = run;
  $('bA').classList.toggle('is-loading', run);
  if ($('bM')) $('bM').disabled = run;
  $('bC').disabled = !run;
  if (!run) $('bC').textContent = 'Cancel';
  if ($('bApprove')) $('bApprove').disabled = run;

  $('aiEnginePill').textContent = s.active_ai_engine || 'Local AI';

  const statusText = run
    ? ((bm ? `Batch ${s.batch_num}/${s.total_batches} · ` : '') + s.stage_name)
    : (s.state === 'awaiting_approval' && bm ? `Batch ${s.batch_num} Ready · Awaiting Approval`
       : s.state === 'done' ? 'Completed' : s.state === 'ready' ? 'Moments Ranked' : s.state === 'cancelled' ? 'Cancelled' : s.state === 'error' ? 'Error' : 'Ready');

  [ $('stateBadge').parentElement, $('procStatePill') ].forEach(sp => {
    if (!sp) return;
    sp.classList.remove('err', 'busy');
    if (s.state === 'error') sp.classList.add('err');
    else if (run || s.state === 'awaiting_approval') sp.classList.add('busy');
  });
  $('stateBadge').textContent = statusText;
  if ($('procStateTxt')) $('procStateTxt').textContent = statusText;

  $('stBatch').textContent = bm ? `Batch ${s.batch_num}/${s.total_batches}` : 'Single Job';
  $('batchIdxWrap').style.display = bm ? 'flex' : 'none';
  $('batchStrip').style.display = bm ? 'flex' : 'none';

  const pct = (s.state === 'done' || s.state === 'awaiting_approval') ? 100 : (s.overall_pct || 0);
  $('stPct').textContent = pct.toFixed(0) + '%';
  $('stStage').textContent = s.stage_num ? `${s.stage_num}/13 ${s.stage_name}` : (s.state === 'cancelled' ? 'Cancelled' : 'Idle');
  $('stClips').textContent = `${s.clips_done || 0} / ${s.clips_target || 0}`;

  const m = s.metrics || {};
  if (run && s.eta_sec != null) $('stEta').textContent = '~' + fm(s.eta_sec);
  else if (m.render_sec > 0 || m.analysis_sec > 0) $('stEta').textContent = `${m.analysis_sec + m.render_sec}s`;
  else $('stEta').textContent = '--';

  $('bar').className = (run && (!s.progress || !s.progress[1]) && pct < 2) ? 'ind' : '';
  $('bar').firstChild.style.width = pct + '%';

  if (run && s.cur_clip) {
    $('clipSub').style.display = 'flex';
    $('curClipLbl').textContent = 'Rendering: ' + s.cur_clip;
    $('clipBar').style.width = (s.clip_pct || 0) + '%';
    $('clipPctLbl').textContent = (s.clip_pct || 0).toFixed(0) + '%';
  } else {
    $('clipSub').style.display = 'none';
  }

  updateStageChips(s.stage_num || 0, s.state);

  if (bm && s.batches && s.batches.length) {
    $('batchPills').innerHTML = s.batches.map(b =>
      `<span class="b-chip ${b.status === 'completed' ? 'done' : b.index === s.batch_num && run ? 'run' : ''}" onclick="$('batchIdx').value=${b.index}">${b.label}${b.clips_count ? ' · ' + b.clips_count + ' clips' : ''}</span>`
    ).join('');
  } else {
    $('batchPills').innerHTML = '';
  }

  if (!run && s.state === 'idle' && s.resumable && s.resumable.length) {
    resumableTop = s.resumable[0];
    $('resumeBanner').style.display = 'flex';
    $('resumeTitle').textContent = `Resume multi-batch session: ${resumableTop.title}`;
    $('resumeMeta').textContent = `Completed ${resumableTop.completed_batches}/${resumableTop.total_batches} batches · Next: Batch ${resumableTop.next_batch}`;
  } else {
    $('resumeBanner').style.display = 'none';
  }

  if (bm && s.state === 'awaiting_approval' && s.next_batch) {
    $('approveBanner').style.display = 'flex';
    const nb = (s.batches || []).find(x => x.index === s.next_batch);
    $('approveTitle').textContent = `Batch ${s.batch_num} of ${s.total_batches} Completed (${s.clips.length} Shorts exported)!`;
    $('approveSub').textContent = `Paused for review. Ready to start ${nb ? nb.label : 'Batch ' + s.next_batch}.`;
    $('bApprove').textContent = `Approve & Start Batch ${s.next_batch} →`;
  } else {
    $('approveBanner').style.display = 'none';
  }

  if (s.cam_warning) {
    $('camWarnBanner').style.display = 'flex';
    $('camWarnBanner').textContent = 'Facecam Notice: ' + s.cam_warning;
  } else {
    $('camWarnBanner').style.display = 'none';
  }

  const pr = s.progress || [0, 0, ''];
  const errLine = (s.state === 'error' && Array.isArray(s.log)) ? ([...s.log].reverse().find(l => /^ERROR:/i.test(l)) || '') : '';
  $('ph').textContent = run
    ? (`Stage ${s.stage_num}/13 (${s.stage_name})` + (pr[1] > 0 ? ` — ${pr[0]}/${pr[1]} ${pr[2]}` : ''))
    : (s.state === 'error' ? (errLine || 'Error occurred — check Console Output below.')
       : (s.state === 'cancelled'
          ? (s.clips && s.clips.length
             ? 'Cancelled · Previously exported Shorts remain in the Media Library.'
             : 'Cancelled · Ready to start a new generation.')
          : (bm && s.state === 'awaiting_approval' ? `Batch ${s.batch_num} complete — awaiting approval for Batch ${s.next_batch}.`
             : s.state === 'ready' ? 'Moments ranked — review below and click Render Selected Shorts.'
             : s.state === 'done' ? 'Finished! Exported Shorts are ready in the Media Library.'
             : 'Idle · Paste a YouTube URL, select clips (1–25), and click Generate Shorts.')));

  const encTxt = m.encoder || 'Local CPU';
  const shortEnc = encTxt.replace(/\s*\([^)]*\)/, '').trim() || encTxt;
  const n = s.net || {};
  $('sbEncoder').textContent = encTxt;
  if ($('sidebarFoot')) $('sidebarFoot').title = `v${s.version || '1.0.0'} · ${encTxt}`;
  if ($('aboutEngineInfo')) $('aboutEngineInfo').textContent = `Encoder: ${encTxt} | Dynamic Zoom: ${s.dyn_ok ? 'Yes' : 'No'} | QuickSync: ${s.qsv_ok ? 'Yes' : 'No'}`;
  if ($('abEncoder')) $('abEncoder').textContent = encTxt || 'Not detected';
  if ($('statEnc')) $('statEnc').textContent = shortEnc;
  if ($('statCpu')) $('statCpu').textContent = (m.cpu_pct != null ? m.cpu_pct : 0) + '%';
  if ($('statRam')) $('statRam').textContent = (m.peak_ram_mb != null ? m.peak_ram_mb : 0) + ' MB';
  const totalNet = (n.audio_payload || 0) + (n.segment_files || 0);
  if ($('statNet')) $('statNet').textContent = totalNet > 0 ? MB(totalNet) : '0.0 MB';

  $('meta').textContent = s.meta ? `${s.meta.title} · ${(s.meta.duration / 60).toFixed(1)} min` : '';
  $('env').textContent = s.dyn_ok ? '' : 'Dynamic zoom unavailable in this FFmpeg build.';
  $('lwarn').textContent = s.logo_ok ? '' : 'Official logo.png missing';

  if ($('chatStatusBanner')) {
    if (s.chat_message && s.chat_status && s.chat_status !== 'idle' && s.chat_status !== 'disabled') {
      $('chatStatusBanner').style.display = 'flex';
      $('chatStatusBanner').textContent = s.chat_message;
    } else {
      $('chatStatusBanner').style.display = 'none';
      $('chatStatusBanner').textContent = '';
    }
  }

  if (s.peaks && s.peaks.length && shownJob !== s.job + '_' + s.batch_num) {
    shownJob = s.job + '_' + s.batch_num;
    job = s.job;
    $('rev').hidden = false;
    if ($('revEmpty')) $('revEmpty').hidden = true;
    if ($('revBody')) $('revBody').hidden = false;
    if (s.preview) $('img').src = '/api/source_preview.jpg?' + Date.now();
    detectedCams = Array.isArray(s.cams) ? s.cams : [];
    const c = s.cam || [0.015, 0.68, 0.25, 0.30];
    primaryCamOrig = JSON.stringify(c.map(v => +v));
    $('useCam').checked = !!s.cam;
    [$('cx').value, $('cy').value, $('cw').value, $('ch').value] = c;
    if (s.cam_warning) {
      $('camw').style.display = 'flex';
      $('camw').textContent = 'Facecam Notice: ' + s.cam_warning;
    } else {
      $('camw').style.display = 'none';
    }
    if ($('dyn')) { $('dyn').checked = false; $('dyn').disabled = true; }
    $('ul').value = 0;
    drawBox();
    if ($('chatPeaksSummary')) {
      const cpeaks = Array.isArray(s.chat_peaks) ? s.chat_peaks : [];
      if (cpeaks.length) {
        $('chatPeaksSummary').hidden = false;
        $('chatPeaksSummary').innerHTML =
          `<div style="font-weight:600;color:var(--cyan);margin-bottom:4px">Detected Live Chat Peaks (${cpeaks.length})</div>` +
          cpeaks.slice(0, 8).map(cp =>
            `<div class="chat-pk-row"><span class="mono" style="font-weight:600">${fm(cp.t)}</span>` +
            `<span class="pk-score-badge">Chat Score ${cp.chat_score}</span>` +
            `<span class="mut">(${fm(cp.window_start)}–${fm(cp.window_end)}, ${cp.msg_count_win} msgs)</span>` +
            (cp.reactions || []).map(rx => `<span class="chat-rx-tag">${escHtml(rx)}</span>`).join('') +
            `</div>`
          ).join('');
      } else {
        $('chatPeaksSummary').hidden = true;
        $('chatPeaksSummary').innerHTML = '';
      }
    }
    $('peaks').innerHTML = s.peaks.map(p =>
      `<label class="pk-card"><input type="checkbox" class="pk" value="${p.i}" checked onchange="updateSelCount()">` +
      `<span class="pk-info"><span class="pk-top"><span class="pk-time">#${p.i} · ${fm(p.start)}–${fm(p.end)} (${p.dur}s)</span><span class="pk-score-badge">Score ${p.score}</span></span>` +
      `<span class="pk-cat">${p.category}` + (p.reason ? ` · ${escHtml(p.reason)}` : '') + `</span>` +
      `<span class="pk-sc">Context ${p.context_pts} · Audio ${p.audio_pts} · Visual ${p.visual_pts}` + (p.chat_score ? ` · Chat ${p.chat_score}` : '') + `</span>` +
      (p.chat_reactions && p.chat_reactions.length ? `<span class="pk-sc">` + p.chat_reactions.map(rx => `<span class="chat-rx-tag">${escHtml(rx)}</span>`).join(' ') + `</span>` : '') +
      (p.snippet ? `<span class="pk-snip">"${p.snippet.replace(/</g,'&lt;')}"</span>` : '') +
      `</span></label>`
    ).join('');
    updateSelCount();
    if (s.state === 'ready' || s.state === 'done') prev();
  } else if (!s.peaks || !s.peaks.length) {
    shownJob = '';
    detectedCams = [];
    primaryCamOrig = '';
    if ($('revBody')) $('revBody').hidden = true;
    if ($('revEmpty')) $('revEmpty').hidden = false;
    if ($('peaks')) $('peaks').innerHTML = '';
    if ($('extraCamBoxes')) $('extraCamBoxes').innerHTML = '';
    if ($('chatPeaksSummary')) { $('chatPeaksSummary').hidden = true; $('chatPeaksSummary').innerHTML = ''; }
    if (!s.preview && $('img')) $('img').removeAttribute('src');
  }

  const es = s.export_summary || { requested: 0, succeeded: 0, failed: 0 };
  if (s.out) $('outp').textContent = s.out;
  $('sumReq').textContent = String(es.requested || 0);
  $('sumExp').textContent = String(es.succeeded || 0);
  $('sumFail').textContent = String(es.failed || 0);

  const cKey = (s.clips || []).join('|');
  if (cKey && cKey !== lastClipsKey) {
    lastClipsKey = cKey;
    loadOutputsLibrary(true);
  }

  // Update live 30-minute expiration countdown badges & remove expired temporary clips immediately
  const nowSec = Date.now() / 1000;
  let needExpSync = false;
  document.querySelectorAll('[data-exp-at]').forEach(el => {
    const expAt = Number(el.getAttribute('data-exp-at') || 0);
    if (!expAt) return;
    const rem = Math.max(0, Math.round(expAt - nowSec));
    if (rem <= 0) needExpSync = true;
    else {
      const prefix = el.closest('.out-row') ? '' : 'Temporary · ';
      el.innerHTML = `<i class="b-dot"></i>${prefix}${fmtRemaining(rem)}`;
    }
  });
  if (needExpSync || (diskOutputs.length > 0 && (Date.now() - lastOutputsSyncMs) > 15000)) {
    loadOutputsLibrary(needExpSync);
  }

  const fKey = JSON.stringify(s.failed_clips || []);
  if (fKey !== lastFailKey) {
    lastFailKey = fKey;
    const fcs = s.failed_clips || [];
    if (fcs.length) {
      $('failedBox').style.display = 'flex';
      $('failedTitle').textContent = `${fcs.length} clip(s) failed to export`;
      $('failedList').innerHTML = fcs.map(fc => `<div>Clip #${fc.i} (${fm(fc.start)}–${fm(fc.end)}): ${fc.error}</div>`).join('');
    } else {
      $('failedBox').style.display = 'none';
    }
  }
}

/* First-Launch 7-Step Interactive Tutorial Controller */
const TUT_STEPS = [
  {
    title: 'Welcome to Reelvyn ARC',
    desc: 'Reelvyn ARC v1.0.0 is your standalone AI Highlight Shorts Studio. Discover viral moments, add captions, preserve gameplay facecams, and render vertical 1080×1920 Shorts right from this desktop window.',
    tip: '<strong>Brand & Watermark:</strong> Your desktop interface uses the new <b>RA</b> app icon while your exported videos cleanly keep the dedicated Reelvyn watermark.',
    svg: '<polygon points="10 8 16 12 10 16 10 8" fill="currentColor" stroke="none"/><rect x="3" y="3" width="18" height="18" rx="4" stroke-width="1.8"/>'
  },
  {
    title: 'Add a YouTube URL or Local Video',
    desc: 'Paste any YouTube video or stream link at the top of Workspace, choose how many Shorts to extract (1–25), and set target clip duration (default 35s) before clicking Generate Shorts.',
    tip: '<strong>Local Footage Supported:</strong> You can also import MP4, MKV, or MOV recordings inside <b>Other Advanced Settings → Upload Local Video</b>.',
    svg: '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>'
  },
  {
    title: 'Customize Output Style, Captions & Logo',
    desc: 'Tune portrait framing, animated captions, 1:1 PIP facecam positioning, dynamic zoom, and custom credit or watermark placement before rendering starts.',
    tip: '<strong>Original Streamer Facecam:</strong> Full Gameplay mode preserves wide gameplay and detects streamer facecams cleanly without awkward side crops.',
    svg: '<circle cx="12" cy="12" r="3"/><path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83"/>'
  },
  {
    title: 'Privacy-First Local AI & Auto Fallback',
    desc: 'Only 16 kHz audio is streamed for offline Whisper transcription and MiniLM highlight ranking—full source videos are never downloaded. Only selected timestamps are retrieved.',
    tip: '<strong>Gemini Optional Boost:</strong> Add a Gemini API key in <b>AI Engine Settings</b> for smarter semantic ranking, with automatic Local AI fallback.',
    svg: '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
  },
  {
    title: 'Ranked Moments & Live 1:1 PIP Preview',
    desc: 'Inspect top-ranked highlight moments with AI score breakdowns (Context, Audio, Visual) and preview how your vertical 9:16 composition looks before exporting.',
    tip: '<strong>Selective Export:</strong> Uncheck any candidate clip card in Ranked Moments to skip exporting it, or click <b>Render Selected Shorts</b> anytime.',
    svg: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 14l2-2 4 4"/><circle cx="8.5" cy="8.5" r="1.5"/>'
  },
  {
    title: 'Native Save As & 30-Minute Auto-Cleanup',
    desc: 'Newly exported Shorts are staged in temporary storage and automatically deleted after 30 minutes unless you download them. Clicking MP4, SRT, or Download All (ZIP) opens the native Windows Save As dialog.',
    tip: '<strong>Complete Folder Freedom:</strong> Save clips onto any drive, folder, or custom filename. Saved clips switch to <b>Saved Permanently</b> and are never touched by cleanup.',
    svg: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>'
  },
  {
    title: 'Clean Drawer Navigation & Replay Anytime',
    desc: 'Click the top-left ☰ menu button whenever you need History, Exported Shorts Library, Temporary Outputs, Settings, Help, or System About details—leaving full screen space for your workspace.',
    tip: '<strong>Replay Anytime:</strong> You can reopen this 7-step guide later from <b>Help & Workflow</b> or <b>Other Advanced Settings → Replay Tutorial</b>.',
    svg: '<line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/>'
  }
];

let tutIdx = 0;

function renderTutStep() {
  const st = TUT_STEPS[tutIdx] || TUT_STEPS[0];
  const total = TUT_STEPS.length;
  if ($('tutStepPill')) $('tutStepPill').textContent = `Step ${tutIdx + 1} of ${total}`;
  if ($('tutProgressFill')) $('tutProgressFill').style.width = `${Math.round(((tutIdx + 1) / total) * 100)}%`;
  if ($('tutIconBox')) $('tutIconBox').innerHTML = `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${st.svg}</svg>`;
  if ($('tutStepTitle')) $('tutStepTitle').textContent = st.title;
  if ($('tutStepDesc')) $('tutStepDesc').textContent = st.desc;
  if ($('tutStepTip')) $('tutStepTip').innerHTML = st.tip;
  if ($('tutDots')) {
    $('tutDots').innerHTML = TUT_STEPS.map((_, i) =>
      `<button type="button" class="tut-dot ${i === tutIdx ? 'active' : (i < tutIdx ? 'done' : '')}" aria-label="Step ${i + 1}" onclick="tutJump(${i})"></button>`
    ).join('');
  }
  if ($('bTutBack')) $('bTutBack').disabled = tutIdx === 0;
  if ($('bTutNext')) $('bTutNext').textContent = tutIdx >= total - 1 ? 'Get Started' : 'Next';
}

function openTutorial(resetToStart) {
  if (resetToStart !== false) tutIdx = 0;
  closeNavDrawer();
  renderTutStep();
  if ($('tutModal')) $('tutModal').hidden = false;
}

function tutJump(idx) {
  tutIdx = Math.max(0, Math.min(TUT_STEPS.length - 1, Number(idx || 0)));
  renderTutStep();
}

function tutNav(delta) {
  const next = tutIdx + Number(delta || 0);
  if (next >= TUT_STEPS.length) {
    closeTutorial(true);
    return;
  }
  tutIdx = Math.max(0, next);
  renderTutStep();
}

async function closeTutorial(markDone) {
  if ($('tutModal')) $('tutModal').hidden = true;
  if (markDone) {
    try { await J('/api/settings/onboarding', { completed: true }); } catch (e) {}
  }
}

async function checkOnboarding() {
  try {
    const r = await (await fetch('/api/settings/onboarding')).json();
    const ob = (r && r.onboarding) ? r.onboarding : (r || {});
    if (!ob.completed) setTimeout(() => openTutorial(true), 280);
  } catch (e) {}
}

try { localStorage.removeItem('reelvyn_sidebar_collapsed'); } catch (e) {}
try { sessionStorage.removeItem('reelvyn_sidebar_session_state'); } catch (e) {}
setNavOpen(false);
stepClips(0);
loadSavedSettings();
loadOutputsLibrary(true);
loadAboutInfo();
checkOnboarding();
drawBox();
setInterval(poll, 1000);
poll();
</script>
</body>
</html>"""


def _seed_bundled_models(models_dir: str) -> None:
    """Copies pre-bundled offline AI models (YuNet, MiniLM, Whisper tiny.en) into user MODELS dir on first launch."""
    for root_cand in (os.path.join(app_resource_dir(), "models_seed"), os.path.join(app_exe_dir(), "models_seed")):
        if not os.path.isdir(root_cand):
            continue
        for sub in ("yunet", "minilm", "whisper-tiny.en"):
            src = os.path.join(root_cand, sub)
            dst = os.path.join(models_dir, sub)
            if os.path.isdir(src) and not os.path.isdir(dst):
                try:
                    shutil.copytree(src, dst)
                except Exception:
                    pass


def setup_dirs(out_arg: str = ""):
    global BASE, OUT, TEMP, MODELS, LOGS, CACHE, UPLOADS, ASSETS, CUSTOM_LOGOS, CONFIG_DIR, GEMINI_CACHE, MASKS_DIR, STORE, CFG_STORE
    env_home = os.environ.get("REELVYN_HOME", "").strip()
    if env_home:
        BASE = os.path.abspath(env_home)
        default_out = os.path.join(BASE, "temp_outputs")
    elif is_frozen():
        if is_portable_mode():
            exe_d = app_exe_dir()
            BASE = os.path.join(exe_d, "data")
            default_out = os.path.join(exe_d, "data", "temp_outputs")
        else:
            local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
            BASE = os.path.join(local_app, "ReelvynARC")
            default_out = os.path.join(BASE, "temp_outputs")
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        BASE = here if os.path.splitdrive(here)[0].upper() == "D:" else (
            "D:\\ReelvynARC" if os.path.isdir("D:\\") else os.path.join(os.path.expanduser("~"), "ReelvynARC")
        )
        default_out = os.path.join(BASE, "temp_outputs")

    OUT = os.path.abspath(out_arg) if out_arg else (
        os.path.abspath(os.environ["REELVYN_OUT"]) if os.environ.get("REELVYN_OUT", "").strip() else default_out
    )
    TEMP, MODELS = os.path.join(BASE, "temp"), os.path.join(BASE, "models")
    LOGS, CACHE = os.path.join(BASE, "logs"), os.path.join(BASE, "cache")
    UPLOADS = os.path.join(CACHE, "uploads")
    ASSETS = os.path.join(BASE, "assets")
    CUSTOM_LOGOS = os.path.join(ASSETS, "custom_logos")
    CONFIG_DIR = os.path.join(BASE, "config")
    GEMINI_CACHE = os.path.join(CACHE, "gemini")
    MASKS_DIR = os.path.join(CACHE, "masks")
    for p in (BASE, OUT, TEMP, MODELS, LOGS, CACHE, UPLOADS, ASSETS, CUSTOM_LOGOS, CONFIG_DIR, GEMINI_CACHE, MASKS_DIR):
        os.makedirs(p, exist_ok=True)
    _seed_bundled_models(MODELS)
    os.environ["HF_HOME"] = MODELS
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TEMP"] = TEMP
    os.environ["TMP"] = TEMP
    os.environ["XDG_CACHE_HOME"] = CACHE
    STORE = BatchSessionStore(CACHE)
    CFG_STORE = ConfigStore(CONFIG_DIR)
    ai_cfg = CFG_STORE.load()["ai"]
    S["active_ai_engine"] = (
        f"Gemini API ({ai_cfg.get('gemini_model')})" if ai_cfg.get("ai_mode") == "gemini"
        else ("Auto Mode (Gemini + Local Fallback)" if ai_cfg.get("ai_mode") == "auto"
              else "Local AI (faster-whisper + MiniLM-L6-v2)")
    )
    wipe_temp(keep_segments=False)
    cleanup_expired_outputs()
    _start_cleanup_worker()


def init_backend(out_arg: str = "", logo_arg: str = "", allow_any_url: bool = False):
    """Initializes directories, bundled FFmpeg/logo paths, and encoder self-test for desktop or CLI."""
    global LOGO, APP_ICON, ALLOW_ANY_URL
    ALLOW_ANY_URL = bool(allow_any_url)
    cv2.setNumThreads(2)
    ensure_bundled_ffmpeg_on_path()
    setup_dirs(out_arg)
    exe_d = app_exe_dir()
    res_d = app_resource_dir()
    # Watermark logo asset (full Reelvyn ARC branding, preserved untouched)
    cands = [
        logo_arg,
        os.path.join(res_d, "logo.png"),
        os.path.join(exe_d, "logo.png"),
        os.path.join(BASE, "logo.png"),
        "logo.png",
    ]
    LOGO = next((c for c in cands if c and os.path.isfile(c)), os.path.join(res_d, "logo.png"))
    # Separate Desktop RA App Icon asset (header + window + shortcut branding)
    icon_cands = [
        os.path.join(res_d, "assets", "app_icon.png"),
        os.path.join(exe_d, "assets", "app_icon.png"),
        os.path.join(res_d, "app_icon.png"),
        os.path.join(BASE, "assets", "app_icon.png"),
        LOGO,
    ]
    APP_ICON = next((c for c in icon_cands if c and os.path.isfile(c)), LOGO)
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found. Install FFmpeg or place {tool}.exe inside {os.path.join(exe_d, 'bin')}.")
    ffmpeg_selftest()
    return LOGO


def shutdown_backend():
    """Stops active jobs, kills child FFmpeg/yt-dlp trees, and cleans temp scratch on window close."""
    try:
        S["cancel"] = True
        kill_all()
        wipe_temp(keep_segments=False)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--logo", default="")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--allow-any-url", action="store_true", help="dev/testing only")
    a = ap.parse_args()
    try:
        init_backend(out_arg=a.out, logo_arg=a.logo, allow_any_url=a.allow_any_url)
    except RuntimeError as e:
        sys.exit(str(e))
    url = f"http://127.0.0.1:{a.port}"
    print(
        f"\n{APP}: {url}\nOutputs: {OUT}\nTemp: {TEMP}\nModels: {MODELS}\nCache: {CACHE}\nLogs: {LOGS}\n"
        f"FFmpeg: {FFMPEG_VER} | dynamic zoom: {'yes' if DYN_OK else 'NO'} | QuickSync (h264_qsv): {'yes' if QSV_OK else 'no'}\n"
        f"Network meter: {'on' if psutil else 'off'}\n"
        f"Logo: {os.path.abspath(LOGO)} ({'OK' if os.path.isfile(LOGO) else 'MISSING'})\n"
    )
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
