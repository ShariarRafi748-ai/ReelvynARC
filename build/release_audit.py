"""Final Release-Readiness Audit for Reelvyn ARC v1.1.0 (Installed + Portable + Live YouTube E2E)."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

import psutil

RELEASE_DIR = r"D:\ReelvynARC\release"
INSTALLER_EXE = os.path.join(RELEASE_DIR, "ReelvynARC-Setup-1.1.0-win64.exe")
PORTABLE_ZIP = os.path.join(RELEASE_DIR, "ReelvynARC-1.1.0-Portable-win64.zip")

LOCAL_APP = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
ROAMING_APP = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
USER_PROFILE = os.environ.get("USERPROFILE") or os.path.expanduser("~")

DEFAULT_INSTALL_DIR = os.path.join(LOCAL_APP, "Programs", "Reelvyn ARC")
DEFAULT_USER_DATA = os.path.join(LOCAL_APP, "ReelvynARC")
DEFAULT_OUT_DIR = os.path.join(USER_PROFILE, "Videos", "Reelvyn ARC")

PORTABLE_AUDIT_DIR = os.path.join(tempfile.gettempdir(), "ReelvynPortableAudit")
REPORT_PATH = os.path.join(
    os.path.expanduser("~"),
    ".gemini", "antigravity", "brain", "c7984663-17f6-4b3d-895f-9b306c049a79",
    "scratch", "release_audit_report.json",
)

YT_MAIN_URL = "https://www.youtube.com/watch?v=R6MlUcmOul8"   # Blender Foundation: Tears of Steel (CC BY 3.0)
YT_CANCEL_URL = "https://www.youtube.com/watch?v=eRsGyueVLvQ" # Blender Foundation: Sintel (CC BY 3.0)

FORBIDDEN_DEV_SUBSTRS = (
    r"d:\reelvynarc",
    r"\.venv",
    r"\programs\python",
    r"\winget\packages\gyan.ffmpeg",
)

CHECKS: list[dict] = []
REPORT: dict = {"artifacts": {}, "youtube_metrics": {}, "exported_files": [], "checks": CHECKS}


def record(section: str, name: str, status: str, detail: str) -> None:
    entry = {"section": section, "check": name, "status": status, "detail": detail}
    CHECKS.append(entry)
    print(f"[{status}] [{section}] {name}: {detail}", flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stripped_env() -> dict[str, str]:
    env = {}
    for k in (
        "SystemRoot", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE", "OS", "PATHEXT", "COMPUTERNAME",
        "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "APPDATA", "TEMP", "TMP",
    ):
        if os.environ.get(k):
            env[k] = os.environ[k]
    sr = env.get("SystemRoot", r"C:\Windows")
    env["PATH"] = os.pathsep.join([
        os.path.join(sr, "System32"),
        sr,
        os.path.join(sr, "System32", "Wbem"),
        os.path.join(sr, "System32", "WindowsPowerShell", "v1.0"),
    ])
    env["HF_HUB_OFFLINE"] = "1"
    return env


def find_visible_windows_for_pids(pids: set[int], title_sub: str = "Reelvyn ARC") -> list[tuple[int, str, int]]:
    found = []
    user32 = ctypes.windll.user32
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def _cb(hwnd, _lp):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = ctypes.wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value not in pids:
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value or ""
        if title_sub.lower() in title.lower():
            found.append((int(hwnd), title, int(pid.value)))
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return found


def find_procs_under(folder_prefix: str) -> list[psutil.Process]:
    norm = os.path.abspath(folder_prefix).lower()
    out = []
    for p in psutil.process_iter(["pid", "name", "exe"]):
        try:
            exe = (p.info.get("exe") or "").lower()
            if exe and exe.startswith(norm):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def http_req(url: str, method: str = "GET", body: dict | None = None, timeout: float = 10.0) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 10.0) -> tuple[int, dict]:
    code, raw = http_req(url, method=method, body=body, timeout=timeout)
    return code, json.loads(raw.decode("utf-8"))


def close_window_and_wait(hwnd: int, exe_folder: str, runtime_json: str, timeout: float = 12.0):
    t0 = time.time()
    ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)
    while time.time() - t0 < timeout:
        if not find_procs_under(exe_folder) and not os.path.isfile(runtime_json):
            return True, round(time.time() - t0, 2), []
        time.sleep(0.3)
    left = []
    for p in find_procs_under(exe_folder):
        left.append(f"{p.name()}({p.pid})")
        try:
            p.kill()
        except Exception:
            pass
    return False, round(time.time() - t0, 2), left


def sample_tree_rss_mb(root_pid: int, exe_folder: str) -> float:
    seen = set()
    rss = 0
    for p in find_procs_under(exe_folder):
        seen.add(p.pid)
        try:
            rss += p.memory_info().rss
        except Exception:
            pass
    try:
        rp = psutil.Process(root_pid)
        if rp.pid not in seen:
            seen.add(rp.pid)
            rss += rp.memory_info().rss
        for ch in rp.children(recursive=True):
            if ch.pid not in seen:
                seen.add(ch.pid)
                try:
                    rss += ch.memory_info().rss
                except Exception:
                    pass
    except Exception:
        pass
    return round(rss / (1024 * 1024), 1)


def get_pe_metadata(exe_path: str) -> dict:
    cmd = [
        "powershell", "-NoProfile", "-Command",
        f"(Get-Item '{exe_path}').VersionInfo | Select-Object CompanyName,ProductName,FileVersion,ProductVersion | ConvertTo-Json",
    ]
    return json.loads(subprocess.check_output(cmd, text=True, timeout=15))


def main() -> int:
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    # Ensure no stray ReelvynARC.exe processes are running before install
    for p in psutil.process_iter(["pid", "name"]):
        try:
            if (p.info.get("name") or "").lower() == "reelvynarc.exe":
                p.kill()
        except Exception:
            pass

    # 1. Release Artifacts & Checksums
    for label, path in (("installer", INSTALLER_EXE), ("portable_zip", PORTABLE_ZIP)):
        if os.path.isfile(path):
            REPORT["artifacts"][label] = {
                "path": path,
                "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
                "sha256": sha256_file(path),
            }
    ok_art = len(REPORT["artifacts"]) == 2
    record("Artifacts", "Release Deliverables & Checksums", "PASS" if ok_art else "FAIL", json.dumps(REPORT["artifacts"]))
    if not ok_art:
        return 1

    # 2. Install real release installer to default location (%LOCALAPPDATA%\Programs\Reelvyn ARC)
    t_inst0 = time.time()
    inst_p = subprocess.run([
        INSTALLER_EXE,
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CURRENTUSER",
        "/MERGETASKS=desktopicon",
    ], timeout=180)
    inst_exe = os.path.join(DEFAULT_INSTALL_DIR, "ReelvynARC.exe")
    inst_ffmpeg = os.path.join(DEFAULT_INSTALL_DIR, "bin", "ffmpeg.exe")
    inst_ffprobe = os.path.join(DEFAULT_INSTALL_DIR, "bin", "ffprobe.exe")
    inst_ico = os.path.join(DEFAULT_INSTALL_DIR, "reelvyn.ico")
    inst_uninst = os.path.join(DEFAULT_INSTALL_DIR, "unins000.exe")
    start_lnk = os.path.join(ROAMING_APP, "Microsoft", "Windows", "Start Menu", "Programs", "Reelvyn ARC", "Reelvyn ARC.lnk")
    def _shell_folder(csidl: int) -> str:
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(0, csidl, 0, 0, buf) == 0:
            return buf.value
        return ""

    desk_cands = [
        os.path.join(d, "Reelvyn ARC.lnk")
        for d in (_shell_folder(0x0010), _shell_folder(0x0019), os.path.join(USER_PROFILE, "Desktop"))
        if d
    ]
    desk_lnk = next((d for d in desk_cands if os.path.isfile(d)), "")
    pe = get_pe_metadata(inst_exe) if os.path.isfile(inst_exe) else {}
    ok_inst = (
        inst_p.returncode == 0
        and all(os.path.isfile(x) for x in (inst_exe, inst_ffmpeg, inst_ffprobe, inst_ico, inst_uninst, start_lnk))
        and bool(desk_lnk)
        and pe.get("CompanyName") == "Reelvyn ARC"
        and str(pe.get("FileVersion", "")).startswith("1.1.0")
    )
    record(
        "Installed App",
        "Install on PC & Shortcuts/Metadata",
        "PASS" if ok_inst else "FAIL",
        f"rc={inst_p.returncode} ({time.time()-t_inst0:.1f}s), dir={DEFAULT_INSTALL_DIR}, start_lnk={os.path.isfile(start_lnk)}, desk_lnk={desk_lnk}, pe={pe}",
    )
    if not ok_inst:
        return 1

    # 3. Launch Installed App under Stripped OS-Only PATH + HF_HUB_OFFLINE=1
    env = stripped_env()
    yt_sub = subprocess.run([inst_exe, "--run-ytdlp", "--version"], env=env, capture_output=True, text=True, timeout=30)
    record(
        "Installed App",
        "Bundled yt-dlp Subprocess (Stripped PATH)",
        "PASS" if yt_sub.returncode == 0 else "FAIL",
        f"rc={yt_sub.returncode}, ver={(yt_sub.stdout or '').strip()}",
    )

    runtime_json = os.path.join(DEFAULT_USER_DATA, "logs", "desktop_runtime.json")
    if os.path.isfile(runtime_json):
        os.remove(runtime_json)

    t_launch0 = time.time()
    subprocess.Popen([inst_exe], cwd=DEFAULT_INSTALL_DIR, env=env)
    wins, rt, st = [], None, None
    while time.time() - t_launch0 < 50.0:
        pids = {p.pid for p in find_procs_under(DEFAULT_INSTALL_DIR)}
        if pids:
            wins = find_visible_windows_for_pids(pids, "Reelvyn ARC")
        if os.path.isfile(runtime_json):
            try:
                with open(runtime_json, "r", encoding="utf-8") as f:
                    rt = json.load(f)
                c, j = http_json(rt["url"].rstrip("/") + "/api/status", timeout=3.0)
                if c == 200 and j.get("version"):
                    st = j
                    if wins:
                        break
            except Exception:
                pass
        time.sleep(0.4)

    startup_sec = round(time.time() - t_launch0, 2)
    ok_launch = bool(wins and rt and st)
    record(
        "Installed App",
        "Launch & Native Window (Stripped PATH)",
        "PASS" if ok_launch else "FAIL",
        f"startup={startup_sec}s, hwnd={wins}, url={rt.get('url') if rt else None}, qsv={st.get('qsv_ok') if st else None}, ver={st.get('version') if st else None}",
    )
    if not ok_launch:
        for p in find_procs_under(DEFAULT_INSTALL_DIR):
            p.kill()
        return 1

    main_hwnd, _, main_pid = wins[0]
    base_url = rt["url"].rstrip("/")

    # Forensic DLL Audit + Bundled Offline Models + Zero Dev UI Paths
    leaked_dlls = []
    try:
        for m in psutil.Process(main_pid).memory_maps():
            mp = m.path.lower()
            if any(bad in mp for bad in FORBIDDEN_DEV_SUBSTRS):
                leaked_dlls.append(m.path)
    except Exception as exc:
        leaked_dlls.append(str(exc))

    _, about = http_json(base_url + "/api/about")
    _, root_html = http_req(base_url + "/")
    html_str = root_html.decode("utf-8", "replace")
    dev_str_in_html = "d:\\reelvynarc" in html_str.lower()
    models_dir = os.path.join(DEFAULT_USER_DATA, "models")
    models_ok = (
        os.path.isfile(os.path.join(models_dir, "yunet", "face_detection_yunet_2023mar.onnx"))
        and os.path.isdir(os.path.join(models_dir, "minilm"))
        and os.path.isfile(os.path.join(models_dir, "whisper-tiny.en", "model.bin"))
    )
    ffmpeg_ok = bool(shutil.which("ffmpeg", path=os.path.join(DEFAULT_INSTALL_DIR, "bin")))
    record(
        "Installed App",
        "Bundled Deps, FFmpeg, Offline AI & Zero Dev Leakage",
        "PASS" if (not leaked_dlls and not dev_str_in_html and models_ok and ffmpeg_ok) else "FAIL",
        f"leaked_dev_dlls={leaked_dlls}, dev_str_in_html={dev_str_in_html}, models_ok={models_ok}, ffmpeg_ok={ffmpeg_ok}, workspace={about.get('application',{}).get('workspace')}",
    )

    # 4. Settings Persistence Test
    _, orig_b = http_json(base_url + "/api/settings/branding")
    old_pos = orig_b["branding"]["logo_pos"]
    old_w = orig_b["branding"]["logo_w"]
    http_json(base_url + "/api/settings/branding", "POST", {"branding": {"logo_pos": "tl", "logo_w": 240}})
    _, mod_b = http_json(base_url + "/api/settings/branding")
    cfg_path = os.path.join(DEFAULT_USER_DATA, "config", "settings.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        disk_cfg = json.load(f)
    http_json(base_url + "/api/settings/branding", "POST", {"branding": {"logo_pos": old_pos, "logo_w": old_w}})
    settings_ok = (
        mod_b["branding"]["logo_pos"] == "tl"
        and mod_b["branding"]["logo_w"] == 240
        and disk_cfg["branding"]["logo_pos"] == "tl"
        and disk_cfg["branding"]["logo_w"] == 240
    )
    record("Installed App", "Settings API & Disk Persistence", "PASS" if settings_ok else "FAIL", f"settings.json={cfg_path}")

    # 5. Live Authorized YouTube URL End-to-End Workflow + CPU/RAM/Stage Timing
    psutil.cpu_percent(interval=None)
    t_yt0 = time.time()
    rc_yt, res_yt = http_json(base_url + "/api/analyze", "POST", {
        "source": YT_MAIN_URL,
        "top": 2,
        "len": 28,
        "min_score": 5,
        "model": "tiny.en",
        "auto_make": True,
        "captions": True,
        "use_cam": True,
        "credit": "Blender Foundation",
        "logo_pos": "tr",
        "opts": {"pos": "full", "aspect": "9:16", "res": "1080p"},
    })
    stage_timings: dict[str, dict] = {}
    cpu_samples: list[float] = []
    ram_samples: list[float] = []
    sys_ram_samples: list[float] = []
    last_stage_key = None
    jst: dict = {}

    while time.time() - t_yt0 < 600.0:
        now = time.time()
        _, jst = http_json(base_url + "/api/status", timeout=5.0)
        cpu = psutil.cpu_percent(interval=None)
        if cpu >= 0:
            cpu_samples.append(cpu)
        ram_mb = sample_tree_rss_mb(main_pid, DEFAULT_INSTALL_DIR)
        ram_samples.append(ram_mb)
        sys_ram_samples.append(psutil.virtual_memory().percent)

        snum = jst.get("stage_num") or 0
        sname = jst.get("stage_name") or "Idle"
        skey = f"{snum:02d}_{sname}"
        if skey != last_stage_key and snum > 0:
            if last_stage_key and last_stage_key in stage_timings:
                stage_timings[last_stage_key]["end"] = round(now - t_yt0, 2)
                stage_timings[last_stage_key]["dur"] = round(
                    stage_timings[last_stage_key]["end"] - stage_timings[last_stage_key]["start"], 2
                )
            stage_timings.setdefault(skey, {"start": round(now - t_yt0, 2), "end": round(now - t_yt0, 2), "dur": 0.0})
            last_stage_key = skey
        elif skey in stage_timings:
            stage_timings[skey]["end"] = round(now - t_yt0, 2)
            stage_timings[skey]["dur"] = round(stage_timings[skey]["end"] - stage_timings[skey]["start"], 2)

        if jst.get("state") in ("done", "error", "cancelled"):
            break
        time.sleep(0.5)

    total_yt_sec = round(time.time() - t_yt0, 2)
    yt_logs = jst.get("log") or []
    offline_whisper = any("bundled offline" in str(x).lower() for x in yt_logs)
    clips = jst.get("clips") or []
    temp_dir = os.path.join(DEFAULT_USER_DATA, "temp")
    temp_leftovers = [f for f in os.listdir(temp_dir) if f.startswith("seg_") or f.endswith(".ass")] if os.path.isdir(temp_dir) else []

    yt_metrics = {
        "url": YT_MAIN_URL,
        "title": (jst.get("meta") or {}).get("title"),
        "source_duration_sec": (jst.get("meta") or {}).get("duration"),
        "total_sec": total_yt_sec,
        "analysis_sec": (jst.get("metrics") or {}).get("analysis_sec"),
        "render_sec": (jst.get("metrics") or {}).get("render_sec"),
        "avg_clip_sec": (jst.get("metrics") or {}).get("avg_clip_sec"),
        "encoder": (jst.get("metrics") or {}).get("encoder"),
        "avg_cpu_pct": round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else 0.0,
        "peak_cpu_pct": round(max(cpu_samples), 1) if cpu_samples else 0.0,
        "avg_tree_ram_mb": round(sum(ram_samples) / len(ram_samples), 1) if ram_samples else 0.0,
        "peak_tree_ram_mb": round(max(ram_samples), 1) if ram_samples else 0.0,
        "peak_sys_ram_pct": round(max(sys_ram_samples), 1) if sys_ram_samples else 0.0,
        "network": jst.get("net") or {},
        "stage_timings": stage_timings,
        "offline_whisper_used": offline_whisper,
        "temp_seg_leftovers": temp_leftovers,
        "export_summary": jst.get("export_summary"),
    }
    REPORT["youtube_metrics"] = yt_metrics

    # Inspect exported MP4 + SRT quality via bundled ffprobe & ffmpeg full decode
    all_files_ok = bool(clips)
    for cname in clips:
        mp4_p = os.path.join(DEFAULT_OUT_DIR, cname)
        srt_p = mp4_p[:-4] + ".srt"
        if not os.path.isfile(mp4_p):
            all_files_ok = False
            continue
        pr = subprocess.check_output([
            inst_ffprobe, "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,start_time,duration:format=duration,size",
            "-of", "json", mp4_p,
        ], env=env, text=True, timeout=25)
        pj = json.loads(pr)
        v = next((s for s in pj.get("streams", []) if s.get("codec_type") == "video"), {})
        a = next((s for s in pj.get("streams", []) if s.get("codec_type") == "audio"), {})
        dec = subprocess.run([inst_ffmpeg, "-v", "error", "-i", mp4_p, "-f", "null", "-"], env=env, capture_output=True, text=True, timeout=60)
        srt_ok = False
        srt_cues = 0
        if os.path.isfile(srt_p):
            with open(srt_p, "r", encoding="utf-8") as sf:
                stxt = sf.read()
            srt_cues = len(re.findall(r"\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}", stxt))
            srt_ok = srt_cues > 0
        finfo = {
            "mp4": cname,
            "path": mp4_p,
            "size_mb": round(os.path.getsize(mp4_p) / (1024 * 1024), 2),
            "resolution": f"{v.get('width')}x{v.get('height')}",
            "vcodec": v.get("codec_name"),
            "acodec": a.get("codec_name"),
            "duration_sec": round(float(pj.get("format", {}).get("duration") or 0), 2),
            "decode_errors": dec.stderr.strip(),
            "srt_exists": os.path.isfile(srt_p),
            "srt_cues": srt_cues,
        }
        REPORT["exported_files"].append(finfo)
        if not (v.get("width") == 1080 and v.get("height") == 1920 and dec.returncode == 0 and not dec.stderr.strip() and srt_ok):
            all_files_ok = False

    yt_ok = (
        jst.get("state") == "done"
        and (jst.get("export_summary") or {}).get("failed", 1) == 0
        and all_files_ok
        and offline_whisper
        and not temp_leftovers
    )
    record(
        "YouTube E2E",
        "Authorized YouTube Analysis, Whisper, QSV Render & MP4/SRT Quality",
        "PASS" if yt_ok else "FAIL",
        f"state={jst.get('state')}, clips={len(clips)}, total={total_yt_sec}s, avg_cpu={yt_metrics['avg_cpu_pct']}%, "
        f"peak_cpu={yt_metrics['peak_cpu_pct']}%, peak_ram={yt_metrics['peak_tree_ram_mb']}MB, "
        f"audio_nic={round((yt_metrics['network'].get('audio_nic') or 0)/1e6,2)}MB, seg_files={round((yt_metrics['network'].get('segment_files') or 0)/1e6,2)}MB",
    )

    # 6. Outputs API, Direct Download, ZIP Export & Open Output Folder
    _, outs = http_json(base_url + "/api/outputs")
    out_names = {x["name"] for x in outs.get("items", [])}
    dl_ok = False
    zip_ok = False
    if clips:
        first = clips[0]
        dl_code, dl_bytes = http_req(base_url + f"/files/{first}?dl=1", timeout=15.0)
        dl_ok = dl_code == 200 and len(dl_bytes) == os.path.getsize(os.path.join(DEFAULT_OUT_DIR, first))
        z_code, z_bytes = http_req(base_url + "/api/zip", timeout=20.0)
        if z_code == 200:
            with zipfile.ZipFile(io.BytesIO(z_bytes), "r") as zf:
                zip_ok = all(c in zf.namelist() for c in clips)
    open_code, open_res = http_json(base_url + "/api/open", "POST", {})
    ok_exports_api = all(c in out_names for c in clips) and dl_ok and zip_ok and open_code == 200 and open_res.get("path") == DEFAULT_OUT_DIR
    record(
        "Installed App",
        "Output Folder, MP4 Download & ZIP Export",
        "PASS" if ok_exports_api else "FAIL",
        f"listed={all(c in out_names for c in clips)}, dl_ok={dl_ok}, zip_ok={zip_ok}, open_path={open_res.get('path')}",
    )

    # 7. Mid-Run Cancellation Test
    http_json(base_url + "/api/analyze", "POST", {
        "source": YT_CANCEL_URL,
        "top": 1,
        "len": 25,
        "min_score": 5,
        "model": "tiny.en",
        "auto_make": False,
    })
    started_running = False
    t_c0 = time.time()
    while time.time() - t_c0 < 35.0:
        _, cst = http_json(base_url + "/api/status", timeout=5.0)
        if cst.get("state") == "running" and cst.get("stage_num") == 3:
            started_running = True
            break
        if cst.get("state") in ("error", "done"):
            break
        time.sleep(0.3)
    http_json(base_url + "/api/cancel", "POST", {})
    cancel_state = ""
    t_w0 = time.time()
    while time.time() - t_w0 < 15.0:
        _, cst2 = http_json(base_url + "/api/status", timeout=5.0)
        cancel_state = cst2.get("state") or ""
        if cancel_state == "cancelled":
            break
        time.sleep(0.3)
    child_procs = [p.name() for p in psutil.Process(main_pid).children(recursive=True) if "ffmpeg" in p.name().lower() or "reelvyn" in p.name().lower()]
    record(
        "Installed App",
        "Job Cancellation & Child Process Cleanup",
        "PASS" if (started_running and cancel_state == "cancelled" and not child_procs) else "FAIL",
        f"started_running={started_running}, final_state={cancel_state}, leftover_children={child_procs}",
    )

    # 8. History & Clear History (Preserves Exported MP4/SRT & Settings)
    _, h1 = http_json(base_url + "/api/history")
    items = h1.get("items") or []
    cancelled_item = next((x for x in items if x.get("status") == "Cancelled"), None)
    completed_item = next((x for x in items if x.get("status") == "Completed" and x.get("has_exports")), None)
    del_single_ok = False
    if cancelled_item:
        c_code, _ = http_json(base_url + f"/api/history/{cancelled_item['session_id']}", "DELETE")
        _, h2 = http_json(base_url + "/api/history")
        del_single_ok = c_code == 200 and not any(x["session_id"] == cancelled_item["session_id"] for x in h2.get("items", []))
    clr_code, _ = http_json(base_url + "/api/history", "DELETE")
    _, h3 = http_json(base_url + "/api/history")
    files_still_there = all(os.path.isfile(os.path.join(DEFAULT_OUT_DIR, c)) for c in clips) and os.path.isfile(cfg_path)
    hist_ok = bool(completed_item and del_single_ok and clr_code == 200 and h3.get("total") == 0 and files_still_there)
    record(
        "Installed App",
        "History Listing, Delete & Clear All (Preserves Exports/Settings)",
        "PASS" if hist_ok else "FAIL",
        f"completed_found={bool(completed_item)}, single_del={del_single_ok}, after_clear_total={h3.get('total')}, files_preserved={files_still_there}",
    )

    # 9. Clean Shutdown of Installed Desktop App
    closed_ok, close_sec, leftovers = close_window_and_wait(main_hwnd, DEFAULT_INSTALL_DIR, runtime_json, timeout=12.0)
    record("Installed App", "Clean Window Close & Zero Orphans", "PASS" if closed_ok else "FAIL", f"close={close_sec}s, leftovers={leftovers}")

    # 10. Separate Portable ZIP Audit
    shutil.rmtree(PORTABLE_AUDIT_DIR, ignore_errors=True)
    shutil.unpack_archive(PORTABLE_ZIP, PORTABLE_AUDIT_DIR)
    p_dir = os.path.join(PORTABLE_AUDIT_DIR, "ReelvynARC-Portable")
    p_exe = os.path.join(p_dir, "ReelvynARC.exe")
    p_rt_json = os.path.join(p_dir, "data", "logs", "desktop_runtime.json")

    p_yt = subprocess.run([p_exe, "--run-ytdlp", "--version"], env=env, capture_output=True, text=True, timeout=30)
    subprocess.Popen([p_exe], cwd=p_dir, env=env)
    t_p0 = time.time()
    p_wins, p_rt, p_st = [], None, None
    while time.time() - t_p0 < 50.0:
        pids = {p.pid for p in find_procs_under(p_dir)}
        if pids:
            p_wins = find_visible_windows_for_pids(pids, "Reelvyn ARC")
        if os.path.isfile(p_rt_json):
            try:
                with open(p_rt_json, "r", encoding="utf-8") as f:
                    p_rt = json.load(f)
                c, j = http_json(p_rt["url"].rstrip("/") + "/api/status", timeout=3.0)
                if c == 200 and j.get("version"):
                    p_st = j
                    if p_wins:
                        break
            except Exception:
                pass
        time.sleep(0.4)

    p_leaked = []
    if p_wins:
        try:
            for m in psutil.Process(p_wins[0][2]).memory_maps():
                mp = m.path.lower()
                if any(bad in mp for bad in FORBIDDEN_DEV_SUBSTRS):
                    p_leaked.append(m.path)
        except Exception as exc:
            p_leaked.append(str(exc))

    ok_port = False
    if p_wins and p_rt and p_st:
        _, p_about = http_json(p_rt["url"].rstrip("/") + "/api/about")
        p_closed, p_csec, p_left = close_window_and_wait(p_wins[0][0], p_dir, p_rt_json, timeout=12.0)
        ok_port = (
            p_yt.returncode == 0
            and p_about.get("application", {}).get("workspace") == "Desktop App (Portable)"
            and p_dir.lower() in p_rt.get("base_dir", "").lower()
            and p_dir.lower() in p_rt.get("out_dir", "").lower()
            and p_st.get("qsv_ok") is True
            and not p_leaked
            and p_closed
        )
        detail_p = (
            f"ytdlp={p_yt.stdout.strip()}, workspace={p_about.get('application',{}).get('workspace')}, "
            f"qsv={p_st.get('qsv_ok')}, leaked_dlls={p_leaked}, close={p_csec}s, leftovers={p_left}"
        )
    else:
        detail_p = f"wins={p_wins}, rt={p_rt}"
        for p in find_procs_under(p_dir):
            p.kill()
    record("Portable ZIP", "Extract, Stripped-PATH Launch, Isolation & Clean Close", "PASS" if ok_port else "FAIL", detail_p)
    shutil.rmtree(PORTABLE_AUDIT_DIR, ignore_errors=True)

    # Save structured report
    overall = "PASS" if all(c["status"] == "PASS" for c in CHECKS) else "FAIL"
    REPORT["overall"] = overall
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(REPORT, f, indent=2)
    print(f"\nRELEASE_AUDIT_OVERALL={overall} -> {REPORT_PATH}", flush=True)
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
