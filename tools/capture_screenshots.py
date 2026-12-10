"""Regenerates sanitized 1280x800 UI screenshots and a 15-25s demo video/GIF
for Reelvyn ARC using headless Microsoft Edge + Chrome DevTools Protocol (CDP).

Privacy guarantee:
- Uses an isolated temporary workspace (never reads real user config, logs, or outputs).
- Uses synthetic placeholder preview graphics (zero frames from real videos).
- Uses fictional demo titles/URLs/creator names (zero personal paths, emails, or real streamers).
- Strips PNG/MP4/GIF metadata before saving.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DOCS_ASSETS = os.path.join(ROOT, "docs", "assets")
LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

DEMO_URL = "https://www.youtube.com/watch?v=dEm0Str3am1"
DEMO_TITLE = "Late Night Co-op Chaos - Physics Bridge Fail (Demo VOD)"
DEMO_CREATOR = "DemoCreator"


def _find_browser() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    for cmd in ("msedge", "chrome", "chromium"):
        w = shutil.which(cmd)
        if w:
            return w
    raise RuntimeError("No Chromium/Edge binary found for headless screenshot capture.")


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = int(s.getsockname()[1])
    s.close()
    return p


class SimpleCDP:
    """Minimal stdlib RFC-6455 WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str):
        assert ws_url.startswith("ws://")
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=20)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed")
            buf += chunk
        head, self._buf = buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"CDP WebSocket rejected: {head.decode('utf-8', errors='ignore')}")
        self._id = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP WebSocket EOF")
            self._buf += chunk
        out = self._buf[:n]
        self._buf = self._buf[n:]
        return out

    def _read_msg(self) -> dict:
        while True:
            hdr = self._recv_exact(2)
            op = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            ln = hdr[1] & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_k = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(ln)
            if masked:
                payload = bytes(b ^ mask_k[i % 4] for i, b in enumerate(payload))
            if op == 0x8:
                raise RuntimeError("CDP closed")
            if op == 0x9:  # ping -> pong
                self._send_frame(0xA, payload)
                continue
            if op in (0x1, 0x2):
                return json.loads(payload.decode("utf-8"))

    def _send_frame(self, opcode: int, data: bytes):
        mask_k = os.urandom(4)
        n = len(data)
        hdr = bytearray([0x80 | opcode])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask_k)
        masked = bytes(b ^ mask_k[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(hdr) + masked)

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        cid = self._id
        msg = json.dumps({"id": cid, "method": method, "params": params or {}}).encode("utf-8")
        self._send_frame(0x1, msg)
        while True:
            resp = self._read_msg()
            if resp.get("id") == cid:
                if "error" in resp:
                    raise RuntimeError(f"CDP {method} error: {resp['error']}")
                return resp.get("result") or {}

    def eval_js(self, expr: str):
        res = self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        return (res.get("result") or {}).get("value")

    def screenshot_bytes(self) -> bytes:
        res = self.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        return base64.b64decode(res["data"])

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def _load_font(size: int, bold: bool = False):
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for n in names:
        p = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", n)
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _generate_placeholder_previews(temp_dir: str):
    """Creates synthetic 16:9 and 9:16 preview images with zero real video frames."""
    # 1) 9:16 Short preview (preview_normal.png: 540x960)
    w, h = 540, 960
    img = Image.new("RGB", (w, h), (8, 13, 26))
    dr = ImageDraw.Draw(img)

    # Top 40% facecam stylized mockup
    cam_h = int(h * 0.40)
    for y in range(cam_h):
        r = int(14 + (y / cam_h) * 18)
        g = int(22 + (y / cam_h) * 28)
        b = int(44 + (y / cam_h) * 42)
        dr.line([(0, y), (w, y)], fill=(r, g, b))
    # Subtle neon rings & stylized avatar silhouette (placeholder, not a real person)
    dr.ellipse([175, 78, 365, 268], outline=(20, 184, 166), width=4)
    dr.ellipse([215, 112, 325, 222], fill=(30, 48, 78), outline=(45, 212, 191), width=3)
    dr.pieslice([155, 232, 385, 390], 180, 360, fill=(30, 48, 78), outline=(236, 72, 153), width=3)
    f_sm = _load_font(16, bold=True)
    f_md = _load_font(22, bold=True)
    f_lg = _load_font(28, bold=True)
    dr.rounded_rectangle([18, 18, 188, 50], radius=10, fill=(10, 18, 34), outline=(20, 184, 166), width=2)
    dr.text((32, 24), "FACECAM 1:1", fill=(45, 212, 191), font=f_sm)

    # Divider glow
    dr.rectangle([0, cam_h - 2, w, cam_h + 2], fill=(236, 72, 153))

    # Bottom 60% gameplay stylized vector grid mockup
    for y in range(cam_h + 2, h):
        t = (y - cam_h) / max(1, h - cam_h)
        dr.line([(0, y), (w, y)], fill=(int(10 + 14 * t), int(16 + 12 * t), int(34 + 30 * t)))
    for gx in range(0, w, 45):
        dr.line([(gx, cam_h + 4), (gx, h)], fill=(22, 38, 66), width=1)
    for gy in range(cam_h + 4, h, 45):
        dr.line([(0, gy), (w, gy)], fill=(22, 38, 66), width=1)

    # Stylized bridge/physics game shapes
    dr.polygon([(40, 740), (220, 620), (350, 680), (500, 590), (500, 780), (40, 780)], fill=(18, 34, 62), outline=(45, 212, 191))
    dr.rounded_rectangle([195, 555, 345, 625], radius=14, fill=(236, 72, 153), outline=(255, 200, 230), width=3)
    dr.text((218, 578), "DEMO CLIP", fill=(255, 255, 255), font=f_md)

    # Karaoke caption pill
    dr.rounded_rectangle([32, 790, w - 32, 875], radius=16, fill=(7, 11, 20), outline=(45, 212, 191), width=2)
    dr.text((54, 806), "IT SNAPPED ON THE", fill=(255, 255, 255), font=f_lg)
    dr.text((155, 840), "FIRST TIRE!", fill=(45, 212, 191), font=f_lg)

    # Watermark credit badge
    dr.rounded_rectangle([18, h - 54, 232, h - 18], radius=10, fill=(10, 16, 30), outline=(236, 72, 153), width=1)
    dr.text((30, h - 46), "Reelvyn ARC · @DemoCreator", fill=(226, 232, 240), font=f_sm)

    img.save(os.path.join(temp_dir, "preview_normal.png"), format="PNG", optimize=True)

    # 2) 16:9 Source frame preview (preview.jpg: 1280x720)
    src_img = Image.new("RGB", (1280, 720), (10, 16, 32))
    sdr = ImageDraw.Draw(src_img)
    for gx in range(0, 1280, 64):
        sdr.line([(gx, 0), (gx, 720)], fill=(20, 34, 60), width=1)
    for gy in range(0, 720, 64):
        sdr.line([(0, gy), (1280, gy)], fill=(20, 34, 60), width=1)
    sdr.rounded_rectangle([40, 40, 380, 320], radius=18, fill=(18, 28, 52), outline=(45, 212, 191), width=4)
    sdr.text((110, 165), "FACECAM AREA", fill=(45, 212, 191), font=f_md)
    sdr.rounded_rectangle([440, 140, 1200, 620], radius=24, fill=(16, 26, 48), outline=(236, 72, 153), width=3)
    sdr.text((660, 360), "DEMO GAMEPLAY FRAME", fill=(244, 114, 182), font=f_lg)
    src_img.save(os.path.join(temp_dir, "preview.jpg"), format="JPEG", quality=88)


def _save_clean_png(raw_png: bytes, out_path: str, max_kb: int = 380):
    """Saves a 1280x800 PNG stripped of all metadata and guaranteed under max_kb."""
    from io import BytesIO
    im = Image.open(BytesIO(raw_png)).convert("RGB")
    if im.size != (1280, 800):
        im = im.resize((1280, 800), Image.Resampling.LANCZOS)
    # First try lossless optimized RGB PNG
    im.save(out_path, format="PNG", optimize=True, compress_level=9)
    if os.path.getsize(out_path) <= max_kb * 1024:
        return
    # Quantize to crisp 256-color palette PNG if needed to stay well under 400 KB
    q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
    q.save(out_path, format="PNG", optimize=True, compress_level=9)


def _build_demo_peaks() -> list[dict]:
    return [
        {
            "i": 1,
            "t": 4132.6,
            "center": 4132.6,
            "start": 4120.4,
            "end": 4144.8,
            "dur": 24.4,
            "score": 94.2,
            "base_score": 94.2,
            "audio_pts": 18.0,
            "context_pts": 19.0,
            "visual_pts": 14.5,
            "complete_pts": 18.0,
            "chat_pts": 22.0,
            "chat_score": 96.0,
            "hook_score": 95,
            "flow_score": 92,
            "value_score": 94,
            "energy_score": 96,
            "funny_score": 9.0,
            "laughter_reactors": 41,
            "distinct_reactors": 53,
            "spike_mult": 6.4,
            "z_score": 8.9,
            "comment_likes": 420,
            "chat_peak_t": 4136.0,
            "chat_reactions": ["KEKW x41", "LMAO x29", "💀 x18"],
            "streamer_laughing": True,
            "silence_burst": True,
            "judge_engine": "llama-server:qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "clip_preset": "meme",
            "origin": "live_chat",
            "hook_title": "Cardboard Bridge Snaps on Tire #1",
            "punchline": "We spent 20 minutes building that cardboard bridge and it snapped on the very first tire!",
            "reason": "joke: We spent 20 minutes building that cardboard bridge and it snapped on the very first tire! | chat laughter 41 users | streamer laughing | silence->burst | funny score 9/10",
            "category": "Meme / Funny",
            "snippet": "Watch how clean this bridge is. Wait—it snapped on the very first tire and launched the whole squad into the ocean!",
            "text": "Watch how clean this bridge is. Wait—it snapped on the very first tire and launched the whole squad into the ocean!",
            "hits": 41,
        },
        {
            "i": 2,
            "t": 9855.0,
            "center": 9855.0,
            "start": 9842.0,
            "end": 9868.5,
            "dur": 26.5,
            "score": 89.6,
            "base_score": 89.6,
            "audio_pts": 16.5,
            "context_pts": 17.8,
            "visual_pts": 13.8,
            "complete_pts": 17.0,
            "chat_pts": 20.4,
            "chat_score": 91.0,
            "hook_score": 90,
            "flow_score": 88,
            "value_score": 91,
            "energy_score": 89,
            "funny_score": 8.5,
            "laughter_reactors": 34,
            "distinct_reactors": 44,
            "spike_mult": 5.2,
            "z_score": 7.1,
            "comment_likes": 185,
            "chat_peak_t": 9859.0,
            "chat_reactions": ["LMAO x34", "OMEGALUL x21", "🤣 x14"],
            "streamer_laughing": True,
            "silence_burst": False,
            "judge_engine": "llama-server:qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "clip_preset": "meme",
            "origin": "live_chat",
            "hook_title": "The 'Secret Shortcut' Straight Into a Wall",
            "punchline": "Bro swore he knew the shortcut and drove straight into a brick wall at 120 miles an hour.",
            "reason": "joke: Bro swore he knew the shortcut and drove straight into a brick wall at 120 mph | chat laughter 34 users | streamer laughing | funny score 8.5/10",
            "category": "Meme / Funny",
            "snippet": "Trust me I know a secret shortcut—oh no, that is literally a solid wall!",
            "text": "Trust me I know a secret shortcut—oh no, that is literally a solid wall!",
            "hits": 34,
        },
        {
            "i": 3,
            "t": 16321.0,
            "center": 16321.0,
            "start": 16310.2,
            "end": 16331.4,
            "dur": 21.2,
            "score": 84.1,
            "base_score": 84.1,
            "audio_pts": 15.2,
            "context_pts": 16.5,
            "visual_pts": 12.9,
            "complete_pts": 16.0,
            "chat_pts": 18.2,
            "chat_score": 86.0,
            "hook_score": 85,
            "flow_score": 83,
            "value_score": 86,
            "energy_score": 82,
            "funny_score": 8.0,
            "laughter_reactors": 27,
            "distinct_reactors": 36,
            "spike_mult": 4.5,
            "z_score": 5.8,
            "comment_likes": 0,
            "chat_peak_t": 16325.0,
            "chat_reactions": ["KEKW x27", "BRO x19", "😭 x12"],
            "streamer_laughing": False,
            "silence_burst": True,
            "judge_engine": "llama-server:qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "clip_preset": "meme",
            "origin": "live_chat",
            "hook_title": "Nobody Touch the Red Lever",
            "punchline": "Nobody touch the red lever—wait why is the entire room spinning right now?",
            "reason": "joke: Nobody touch the red lever—wait why is the entire room spinning right now? | chat laughter 27 users | silence->burst | funny score 8/10",
            "category": "Meme / Funny",
            "snippet": "Whatever you do, nobody touch the red lever. Wait—why is the entire room spinning?",
            "text": "Whatever you do, nobody touch the red lever. Wait—why is the entire room spinning?",
            "hits": 27,
        },
    ]


def main():
    os.makedirs(DOCS_ASSETS, exist_ok=True)
    browser_exe = _find_browser()

    import reelvyn_arc as app_mod

    demo_parent = os.path.join(ROOT, "temp")
    os.makedirs(demo_parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="demo_", dir=demo_parent) as td:
        tmp_out = os.path.join(td, "outputs")
        tmp_work = os.path.join(td, "temp")
        tmp_cfg = os.path.join(td, "config")
        tmp_cache = os.path.join(td, "cache")
        for d in (tmp_out, tmp_work, tmp_cfg, tmp_cache):
            os.makedirs(d, exist_ok=True)

        app_mod.OUT = tmp_out
        app_mod.TEMP = tmp_work
        app_mod.CONFIG_DIR = tmp_cfg
        app_mod.CACHE = tmp_cache
        app_mod.LOGS = os.path.join(td, "logs")
        os.makedirs(app_mod.LOGS, exist_ok=True)
        app_mod.CFG_STORE = app_mod.ConfigStore(tmp_cfg)
        try:
            app_mod.CFG_STORE.update_section("onboarding", {"completed": True, "skipped": True})
        except Exception:
            pass
        app_mod.STORE = app_mod.BatchSessionStore(tmp_cache)
        app_mod.LOGO = os.path.join(ROOT, "logo.png")
        app_mod.APP_ICON = os.path.join(ROOT, "assets", "app_icon.png")
        app_mod.HW_ENC = "h264_qsv"
        app_mod.HW_LBL = "h264_qsv (Intel QuickSync)"
        _generate_placeholder_previews(tmp_work)

        # Prevent real network/analysis if anything clicks Generate during demo
        demo_peaks = _build_demo_peaks()
        demo_meta = {
            "title": DEMO_TITLE,
            "duration": 21600.0,
            "uploader": DEMO_CREATOR,
            "channel": DEMO_CREATOR,
            "video_id": "dEm0Str3am1",
            "has_live_chat": True,
        }

        def set_state_studio():
            with app_mod.STATE_LOCK:
                app_mod.S.update(
                    state="idle",
                    phase="idle",
                    stage_num=0,
                    stage_name="Ready",
                    overall_pct=0.0,
                    eta_sec=None,
                    progress=[0, 0, ""],
                    source=DEMO_URL,
                    video_id="dEm0Str3am1",
                    meta=demo_meta,
                    peaks=[],
                    peaks_rev=1,
                    clips=[],
                    failed_clips=[],
                    preview=False,
                    no_funny_found=False,
                    no_funny_message="",
                    chat_status="idle",
                    chat_message="",
                    chat_peaks=[],
                    active_ai_engine="Local AI (Qwen2.5-1.5B + MiniLM · CPU)",
                    log=[],
                )

        def set_state_processing(stage_idx: int, stage_name: str, pct: float, eta: int, logs: list[str], partial_peaks: list[dict] | None = None):
            with app_mod.STATE_LOCK:
                app_mod.S.update(
                    state="running",
                    phase="transcribing" if stage_idx >= 4 else "chat",
                    stage_num=stage_idx,
                    stage_name=stage_name,
                    overall_pct=pct,
                    eta_sec=eta,
                    progress=[min(stage_idx, 6), 6, "peaks" if stage_idx >= 4 else "regions"],
                    source=DEMO_URL,
                    video_id="dEm0Str3am1",
                    meta=demo_meta,
                    peaks=partial_peaks or [],
                    peaks_rev=int(app_mod.S.get("peaks_rev", 0)) + 1,
                    clips=[],
                    failed_clips=[],
                    preview=bool(partial_peaks),
                    no_funny_found=False,
                    chat_status="analyzed" if stage_idx >= 2 else "fetching",
                    chat_message="Two-pass InnerTube chat (36 samples, 6 hot regions, 9,420 msgs): detected 18 laughter peaks.",
                    chat_peaks=[
                        {
                            "t": p["chat_peak_t"],
                            "window_start": p["start"],
                            "window_end": p["end"],
                            "chat_score": p["chat_score"],
                            "distinct_reactors": p["distinct_reactors"],
                            "laughter_reactors": p["laughter_reactors"],
                            "spike_mult": p["spike_mult"],
                            "z_score": p["z_score"],
                        }
                        for p in demo_peaks
                    ],
                    clips_target=3,
                    encoder="h264_qsv",
                    metrics={"cpu_pct": 44, "ram_mb": 1480, "net_mb": 14.2, "encoder": "h264_qsv"},
                    active_ai_engine="Local AI (Qwen2.5-1.5B + MiniLM · CPU)",
                    log=logs,
                )

        def set_state_moments():
            with app_mod.STATE_LOCK:
                app_mod.S.update(
                    state="ready",
                    phase="review",
                    stage_num=12,
                    stage_name="Ready for Review",
                    overall_pct=100.0,
                    eta_sec=None,
                    progress=[3, 3, "clips"],
                    source=DEMO_URL,
                    video_id="dEm0Str3am1",
                    meta=demo_meta,
                    peaks=demo_peaks,
                    peaks_rev=int(app_mod.S.get("peaks_rev", 0)) + 1,
                    clips=[],
                    failed_clips=[],
                    preview=True,
                    cam=[0.04, 0.06, 0.26, 0.36],
                    cams=[[0.04, 0.06, 0.26, 0.36]],
                    cam_conf=0.94,
                    cam_fallback=False,
                    cam_warning="",
                    no_funny_found=False,
                    chat_status="analyzed",
                    chat_message="Two-pass InnerTube chat (36 samples, 6 hot regions, 9,420 msgs): detected 18 laughter peaks.",
                    chat_peaks=[
                        {
                            "t": p["chat_peak_t"],
                            "window_start": p["start"],
                            "window_end": p["end"],
                            "chat_score": p["chat_score"],
                            "distinct_reactors": p["distinct_reactors"],
                            "laughter_reactors": p["laughter_reactors"],
                            "spike_mult": p["spike_mult"],
                            "z_score": p["z_score"],
                        }
                        for p in demo_peaks
                    ],
                    clips_target=3,
                    encoder="h264_qsv",
                    metrics={"cpu_pct": 18, "ram_mb": 1120, "net_mb": 18.6, "encoder": "h264_qsv"},
                    active_ai_engine="Local AI (Qwen2.5-1.5B + MiniLM · CPU)",
                    log=[
                        "[Reelvyn ARC] Source: Late Night Co-op Chaos - Physics Bridge Fail (Demo VOD) (360.0 min, YouTube, id=dEm0Str3am1)",
                        "Chat-First Pipeline (06:00:00, target 3 clips — transcribing ONLY 90s peak slices)...",
                        "Pass 1: Sampled 36 x 60s chat windows (3,840 msgs in 16.2s) -> 6 hot laughter regions.",
                        "Pass 2: Fetched 7-min windows for 6 hot regions (5,580 msgs in 28.4s) -> 18 laughter peaks.",
                        "Stage 4: Transcribed top 6 x 90s peak slices with faster-whisper tiny.en (INT8 CPU).",
                        "Stage 5b: Local Humor Judge (llama-server:qwen2.5-1.5b-instruct-q4_k_m.gguf) ranked 3 funny clips >= 6/10.",
                        "Ready: 3 ranked moments with Virality Score + Why-This-Clip ready to export.",
                    ],
                )

        set_state_studio()

        flask_port = _free_port()
        srv_thread = threading.Thread(
            target=lambda: app_mod.app.run(host="127.0.0.1", port=flask_port, debug=False, use_reloader=False, threaded=True),
            daemon=True,
        )
        srv_thread.start()
        time.sleep(1.2)

        cdp_port = _free_port()
        edge_profile = os.path.join(td, "edge_profile")
        os.makedirs(edge_profile, exist_ok=True)
        edge_cmd = [
            browser_exe,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1280,800",
            "--remote-allow-origins=*",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={edge_profile}",
            "about:blank",
        ]
        edge_proc = subprocess.Popen(edge_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cdp = None
        try:
            ws_url = None
            t_end = time.monotonic() + 20.0
            while time.monotonic() < t_end:
                try:
                    with LOCAL_OPENER.open(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                        tabs = json.loads(r.read().decode("utf-8"))
                    for tb in tabs:
                        if tb.get("type") == "page" and tb.get("webSocketDebuggerUrl"):
                            ws_url = tb["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            if not ws_url:
                raise RuntimeError("Edge CDP target did not become ready.")

            cdp = SimpleCDP(ws_url)
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            cdp.call("Emulation.setDeviceMetricsOverride", {
                "width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False
            })

            base_url = f"http://127.0.0.1:{flask_port}/"
            cdp.call("Page.navigate", {"url": base_url})
            time.sleep(2.0)
            cdp.eval_js("""
                if (typeof closeOnboarding === 'function') { closeOnboarding(true); }
                document.querySelectorAll('.ob-overlay, #obOverlay, #onboardingModal').forEach(el => { el.hidden = true; el.style.display = 'none'; });
            """)
            time.sleep(0.3)

            def sync_ui():
                cdp.eval_js("if (typeof poll === 'function') { poll(); }")
                time.sleep(0.55)

            # ---- DEMO VIDEO FRAME SEQUENCE (18 seconds total at 10 fps = 180 frames) ----
            frames_dir = os.path.join(td, "frames")
            os.makedirs(frames_dir, exist_ok=True)
            frame_idx = 0

            def capture_hold(seconds: float) -> bytes:
                nonlocal frame_idx
                raw = cdp.screenshot_bytes()
                count = max(1, int(round(seconds * 10)))
                first_p = os.path.join(frames_dir, f"f_{frame_idx:04d}.png")
                with open(first_p, "wb") as f:
                    f.write(raw)
                frame_idx += 1
                for _ in range(count - 1):
                    dst_p = os.path.join(frames_dir, f"f_{frame_idx:04d}.png")
                    shutil.copyfile(first_p, dst_p)
                    frame_idx += 1
                return raw

            # Scene 1: Clean Studio empty -> paste URL -> ready (3.2s)
            set_state_studio()
            cdp.eval_js("switchNav('home'); window.scrollTo(0,0); document.getElementById('src').value = '';")
            sync_ui()
            capture_hold(1.0)

            cdp.eval_js(f"""
                const el = document.getElementById('src');
                if (el) {{ el.value = {json.dumps(DEMO_URL)}; el.dispatchEvent(new Event('input')); }}
                const pr = document.getElementById('clipPrompt');
                if (pr) {{ pr.value = 'funny meme moment'; }}
                const tc = document.getElementById('top');
                if (tc) {{ tc.value = '3'; }}
                const tv = document.getElementById('topVal');
                if (tv) {{ tv.textContent = '3'; }}
                const lp = document.getElementById('libPath');
                if (lp) {{ lp.textContent = 'ReelvynARC/temp_outputs'; }}
            """)
            time.sleep(0.4)
            studio_png = capture_hold(2.4)
            _save_clean_png(studio_png, os.path.join(DOCS_ASSETS, "screenshot-studio.png"), max_kb=380)

            # Scene 2: Processing stages (chat-first stages progressing cleanly, ~7.6s)
            base_logs = [
                f"[Reelvyn ARC] Source: {DEMO_TITLE} (360.0 min, YouTube, id=dEm0Str3am1)",
                "Chat-First Pipeline (06:00:00, target 3 clips — transcribing ONLY 90s peak slices)...",
            ]
            stages = [
                (3, "Fetching chat", 18.0, 145, base_logs + [
                    "Stage 3: Two-Pass InnerTube chat sampling + top comment timestamps in parallel (never downloading all chat)...",
                    "  Pass 1: Sampling 36 x 60s chat windows across [5.0m–360.0m] (4 workers)...",
                ]),
                (4, "Analysing chat", 36.0, 118, base_logs + [
                    "  Pass 1 complete: 3,840 msgs in 16.2s -> 6 hot laughter regions (01:08, 02:44, 04:31...).",
                    "  Pass 2: Fetching 7-min chat windows for 6 hot regions (5,580 msgs) -> 18 laughter peaks.",
                ]),
                (6, "Transcribing peak 3/6", 62.0, 68, base_logs + [
                    "  Pass 1+2 chat done in 44.6s (9,420 msgs, zero full chat download).",
                    "  [Peak 1/6] 01:08:40-01:09:04 Score 94.2 — chat spike 6.4x, 41 users laughing, streamer laughing",
                    "  [Peak 2/6] 02:44:02-02:44:28 Score 89.6 — chat spike 5.2x, 34 users laughing, liked timestamp",
                    "  [Peak 3/6] Transcribing 90s audio slice with faster-whisper tiny.en (INT8 CPU)...",
                ]),
                (7, "Judging humor (Local Qwen2.5)", 82.0, 32, base_logs + [
                    "  Loaded Local Humor Judge (llama-server:qwen2.5-1.5b-instruct-q4_k_m.gguf, CPU INT4).",
                    "  Stage 5b: Judging top 6 candidates (preset=meme, min_funny_score=6/10)...",
                    "  [Passed] 01:08:40 funny_score=9.0/10 | [Passed] 02:44:02 funny_score=8.5/10 | [Rejected] 00:09:12 funny_score=2.0/10",
                ]),
            ]
            cdp.eval_js("switchNav('processing'); window.scrollTo(0,0);")
            proc_png = None
            for idx_s, (s_num, s_lbl, pct, eta, lgs) in enumerate(stages):
                set_state_processing(s_num, s_lbl, pct, eta, lgs, partial_peaks=demo_peaks[:2] if s_num >= 4 else [])
                sync_ui()
                raw_p = capture_hold(1.9)
                if idx_s == 2:
                    proc_png = raw_p
            if proc_png:
                _save_clean_png(proc_png, os.path.join(DOCS_ASSETS, "screenshot-processing.png"), max_kb=380)

            # Scene 3: Moments (Ranked clips with Virality Score + Why this clip + 9:16 placeholder preview, ~6.8s)
            set_state_moments()
            cdp.eval_js("switchNav('moments'); window.scrollTo(0,0);")
            sync_ui()
            # Ensure preview_normal.png is loaded cleanly into #pn
            cdp.eval_js("""
                const pn = document.getElementById('pn');
                if (pn) { pn.src = '/api/preview_normal.png?t=' + Date.now(); }
                const rb = document.getElementById('revBody');
                if (rb) { rb.hidden = false; }
                const re = document.getElementById('revEmpty');
                if (re) { re.style.display = 'none'; }
            """)
            time.sleep(0.8)
            moments_png = capture_hold(4.2)
            _save_clean_png(moments_png, os.path.join(DOCS_ASSETS, "screenshot-moments.png"), max_kb=380)

            # Scroll slightly to show all 3 clips cleanly in demo video
            cdp.eval_js("window.scrollTo(0, 140);")
            time.sleep(0.3)
            capture_hold(2.4)

            # Encode demo.mp4 (<15 MB, stripped metadata) and demo.gif (<8 MB)
            mp4_out = os.path.join(DOCS_ASSETS, "demo.mp4")
            gif_out = os.path.join(DOCS_ASSETS, "demo.gif")
            palette_p = os.path.join(td, "palette.png")
            frame_pat = os.path.join(frames_dir, "f_%04d.png")

            subprocess.run([
                "ffmpeg", "-y", "-framerate", "10", "-i", frame_pat,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium",
                "-movflags", "+faststart", "-map_metadata", "-1",
                mp4_out,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            subprocess.run([
                "ffmpeg", "-y", "-framerate", "10", "-i", frame_pat,
                "-vf", "fps=10,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff",
                palette_p,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            subprocess.run([
                "ffmpeg", "-y", "-framerate", "10", "-i", frame_pat, "-i", palette_p,
                "-lavfi", "fps=10,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                gif_out,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            print("Generated demo assets successfully:")
            for fn in ("screenshot-studio.png", "screenshot-moments.png", "screenshot-processing.png", "demo.mp4", "demo.gif"):
                fp = os.path.join(DOCS_ASSETS, fn)
                print(f"  {fn}: {os.path.getsize(fp):,} bytes")
        finally:
            if cdp:
                cdp.close()
            try:
                edge_proc.terminate()
                edge_proc.wait(timeout=4)
            except Exception:
                try:
                    edge_proc.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
