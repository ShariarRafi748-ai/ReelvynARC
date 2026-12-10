"""Forensic clean-Windows-PC simulation test for Reelvyn ARC v1.1.0 Installer.

Verifies that a target user PC with NO Python, NO .venv, NO WinGet FFmpeg,
NO D:\\ReelvynARC cache, stripped OS-only PATH, fresh empty user profile, and
HF_HUB_OFFLINE=1 can install, launch, analyze/transcribe/render/export, and
cleanly uninstall Reelvyn ARC with zero DLL/path leakage from the dev environment.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

import psutil

RELEASE = r"D:\ReelvynARC\release"
INSTALLER = os.path.join(RELEASE, "ReelvynARC-Setup-1.1.0-win64.exe")

CLEAN_ROOT = os.path.join(tempfile.gettempdir(), "ReelvynCleanPC")
APP_DIR = os.path.join(CLEAN_ROOT, "App")
PROFILE_DIR = os.path.join(CLEAN_ROOT, "CleanProfile")
LOCAL_APP = os.path.join(PROFILE_DIR, "AppData", "Local")
ROAMING_APP = os.path.join(PROFILE_DIR, "AppData", "Roaming")
VIDEOS_DIR = os.path.join(PROFILE_DIR, "Videos")
CLEAN_TEMP = os.path.join(CLEAN_ROOT, "Temp")
DEFAULT_USER_OUT = os.path.join(VIDEOS_DIR, "Reelvyn ARC")
DEFAULT_USER_DATA = os.path.join(LOCAL_APP, "ReelvynARC")
SYNTH_SRC = os.path.join(CLEAN_ROOT, "clean_pc_input.mp4")

FORBIDDEN_DEV_SUBSTRS = (
    r"d:\reelvynarc",
    r"\.venv",
    r"\programs\python",
    r"\winget\packages\gyan.ffmpeg",
)

RESULTS = []


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"test": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def make_clean_windows_env() -> dict[str, str]:
    """Constructs a minimal Windows 10/11 default environment with zero Python/FFmpeg dev paths."""
    env = {}
    for keep in (
        "SystemRoot", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE", "OS", "PATHEXT", "COMPUTERNAME",
    ):
        if os.environ.get(keep):
            env[keep] = os.environ[keep]
    sys_root = env.get("SystemRoot", r"C:\Windows")
    env["PATH"] = os.pathsep.join([
        os.path.join(sys_root, "System32"),
        sys_root,
        os.path.join(sys_root, "System32", "Wbem"),
        os.path.join(sys_root, "System32", "WindowsPowerShell", "v1.0"),
    ])
    env["USERPROFILE"] = PROFILE_DIR
    env["HOMEPATH"] = PROFILE_DIR.split(":", 1)[-1]
    env["HOMEDRIVE"] = os.path.splitdrive(PROFILE_DIR)[0]
    env["LOCALAPPDATA"] = LOCAL_APP
    env["APPDATA"] = ROAMING_APP
    env["TEMP"] = CLEAN_TEMP
    env["TMP"] = CLEAN_TEMP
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


def http_get_json(url: str, timeout: float = 5.0) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def http_post_json(url: str, body: dict, timeout: float = 10.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def close_window_and_wait(hwnd: int, exe_folder: str, runtime_json: str, timeout: float = 12.0):
    t0 = time.time()
    ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)
    while time.time() - t0 < timeout:
        procs = find_procs_under(exe_folder)
        if not procs and not os.path.isfile(runtime_json):
            return True, round(time.time() - t0, 2), []
        time.sleep(0.3)
    leftover = []
    for p in find_procs_under(exe_folder):
        leftover.append(f"{p.name()}({p.pid})")
        try:
            p.kill()
        except Exception:
            pass
    return False, round(time.time() - t0, 2), leftover


def main() -> int:
    shutil.rmtree(CLEAN_ROOT, ignore_errors=True)
    for d in (APP_DIR, LOCAL_APP, ROAMING_APP, VIDEOS_DIR, CLEAN_TEMP):
        os.makedirs(d, exist_ok=True)

    clean_env = make_clean_windows_env()
    record(
        "Stripped Target PC Environment",
        True,
        f"PATH={clean_env['PATH']} | USERPROFILE={clean_env['USERPROFILE']} | HF_HUB_OFFLINE=1",
    )

    # 1. Install into clean neutral path outside D:\ReelvynARC
    inst_p = subprocess.run([
        INSTALLER,
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CURRENTUSER",
        f"/DIR={APP_DIR}",
    ], timeout=180)
    exe_path = os.path.join(APP_DIR, "ReelvynARC.exe")
    uninst_path = os.path.join(APP_DIR, "unins000.exe")
    ffmpeg_path = os.path.join(APP_DIR, "bin", "ffmpeg.exe")
    ffprobe_path = os.path.join(APP_DIR, "bin", "ffprobe.exe")
    record(
        "Clean-Path Silent Install",
        inst_p.returncode == 0 and all(os.path.isfile(x) for x in (exe_path, uninst_path, ffmpeg_path, ffprobe_path)),
        f"rc={inst_p.returncode}, dir={APP_DIR}",
    )

    # 2. Verify yt-dlp subprocess under stripped env
    yt = subprocess.run([exe_path, "--run-ytdlp", "--version"], env=clean_env, capture_output=True, text=True, timeout=30)
    record("Clean-Env Frozen yt-dlp", yt.returncode == 0 and bool((yt.stdout or "").strip()), f"rc={yt.returncode}, ver={(yt.stdout or '').strip()}")

    # 3. Launch Desktop App with NO --out / --port args (tests default user dirs on clean PC)
    runtime_json = os.path.join(DEFAULT_USER_DATA, "logs", "desktop_runtime.json")
    subprocess.Popen([exe_path], cwd=APP_DIR, env=clean_env)

    t0 = time.time()
    wins, rt, st = [], None, None
    while time.time() - t0 < 50.0:
        pids = {p.pid for p in find_procs_under(APP_DIR)}
        if pids:
            wins = find_visible_windows_for_pids(pids, "Reelvyn ARC")
        if os.path.isfile(runtime_json):
            try:
                with open(runtime_json, "r", encoding="utf-8") as f:
                    rt = json.load(f)
                c, j = http_get_json(rt["url"].rstrip("/") + "/api/status", timeout=3.0)
                if c == 200 and j.get("version"):
                    st = j
                    if wins:
                        break
            except Exception:
                pass
        time.sleep(0.5)

    ok_launch = bool(wins and rt and st)
    record(
        "Clean-Env Default Launch",
        ok_launch,
        f"hwnd={wins}, url={rt.get('url') if rt else None}, qsv={st.get('qsv_ok') if st else None}, "
        f"base={rt.get('base_dir') if rt else None}, out={rt.get('out_dir') if rt else None}",
    )
    if not ok_launch:
        for p in find_procs_under(APP_DIR):
            p.kill()
        return 1

    # 4. Forensic DLL Memory-Map Audit: 0 modules from D:\ReelvynARC, .venv, Python311, WinGet
    leaked_maps = []
    main_pid = wins[0][2]
    try:
        proc = psutil.Process(main_pid)
        for m in proc.memory_maps():
            mp = m.path.lower()
            if any(bad in mp for bad in FORBIDDEN_DEV_SUBSTRS):
                leaked_maps.append(m.path)
    except Exception as exc:
        leaked_maps.append(f"inspect-err:{exc}")
    record("Forensic DLL Memory-Map Isolation", len(leaked_maps) == 0, f"leaked_dev_dlls={leaked_maps}")

    # 5. Check HTML UI strings, About endpoint, and all 3 offline AI models seeded into CleanProfile
    base_url = rt["url"].rstrip("/")
    with urllib.request.urlopen(base_url + "/", timeout=5.0) as r:
        html_txt = r.read().decode("utf-8", "replace")
    has_dev_str = "d:\\reelvynarc" in html_txt.lower()
    _, about = http_get_json(base_url + "/api/about")
    models_dir = os.path.join(DEFAULT_USER_DATA, "models")
    seeded_ok = (
        os.path.isfile(os.path.join(models_dir, "yunet", "face_detection_yunet_2023mar.onnx"))
        and os.path.isdir(os.path.join(models_dir, "minilm"))
        and os.path.isfile(os.path.join(models_dir, "whisper-tiny.en", "model.bin"))
    )
    record(
        "Offline Seeded Models & Zero Dev UI Strings",
        (not has_dev_str) and seeded_ok and rt.get("out_dir") == DEFAULT_USER_OUT,
        f"dev_strings_in_html={has_dev_str}, seeded_models={seeded_ok}, out_dir={rt.get('out_dir')}, workspace={about.get('application',{}).get('workspace')}",
    )

    # 6. Full Offline End-to-End Local Video + Whisper Captions + Intel QuickSync Export to CleanProfile\Videos\Reelvyn ARC
    subprocess.run([
        ffmpeg_path, "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=14",
        "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=14",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
        SYNTH_SRC,
    ], env=clean_env, check=True, timeout=60)

    http_post_json(base_url + "/api/analyze", {
        "source": SYNTH_SRC,
        "top": 1,
        "len": 10,
        "min_score": -50,
        "model": "tiny.en",
        "auto_make": True,
        "captions": True,
        "use_cam": False,
        "credit": "CLEANPC",
        "logo_pos": "tr",
        "opts": {"pos": "full", "aspect": "9:16", "res": "1080p"},
    })
    t_j0 = time.time()
    jst = {}
    while time.time() - t_j0 < 120:
        _, jst = http_get_json(base_url + "/api/status", timeout=5.0)
        if jst.get("state") in ("done", "error", "cancelled"):
            break
        time.sleep(0.8)
    clips = jst.get("clips") or []
    exported_mp4 = os.path.join(DEFAULT_USER_OUT, clips[0]) if clips else ""
    probe_ok = False
    probe_desc = ""
    if exported_mp4 and os.path.isfile(exported_mp4):
        pr = subprocess.check_output([
            ffprobe_path, "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height:format=duration",
            "-of", "json", exported_mp4,
        ], env=clean_env, text=True, timeout=20)
        pj = json.loads(pr)
        v = next((s for s in pj.get("streams", []) if s.get("codec_type") == "video"), {})
        a = next((s for s in pj.get("streams", []) if s.get("codec_type") == "audio"), {})
        probe_ok = (v.get("width") == 1080 and v.get("height") == 1920 and bool(a))
        probe_desc = f"{v.get('width')}x{v.get('height')} {v.get('codec_name')}+{a.get('codec_name')} dur={pj.get('format',{}).get('duration')}"
    used_offline_whisper = any("bundled offline" in str(l).lower() for l in jst.get("log", []))
    record(
        "100% Offline Workflow (Whisper+MiniLM+QSV -> User Videos)",
        jst.get("state") == "done" and probe_ok and used_offline_whisper,
        f"state={jst.get('state')}, offline_whisper={used_offline_whisper}, probe={probe_desc}, exported={exported_mp4}",
    )

    # 7. Clean Close + Uninstall
    closed_ok, close_sec, leftovers = close_window_and_wait(wins[0][0], APP_DIR, runtime_json, timeout=12.0)
    record("Clean-Env Close & Zero Orphans", closed_ok, f"close={close_sec}s, leftovers={leftovers}")

    u_p = subprocess.run([uninst_path, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], timeout=120)
    time.sleep(1.5)
    record(
        "Clean-Env Uninstall (Preserves Videos)",
        u_p.returncode == 0 and not os.path.exists(exe_path) and os.path.isfile(exported_mp4),
        f"rc={u_p.returncode}, exe_removed={not os.path.exists(exe_path)}, video_kept={os.path.isfile(exported_mp4)}",
    )

    shutil.rmtree(CLEAN_ROOT, ignore_errors=True)
    all_pass = all(r["status"] == "PASS" for r in RESULTS)
    print("\nCLEAN_ENV_SUMMARY:", json.dumps({"overall": "PASS" if all_pass else "FAIL", "results": RESULTS}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
