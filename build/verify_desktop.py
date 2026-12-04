"""End-to-end Windows Desktop verification for Reelvyn ARC v1.0.0 (Installer, App, Uninstaller, Portable)."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

import psutil

ROOT = r"D:\ReelvynARC"
RELEASE = os.path.join(ROOT, "release")
INSTALLER = os.path.join(RELEASE, "ReelvynARC-Setup-1.0.0-win64.exe")
PORTABLE_ZIP = os.path.join(RELEASE, "ReelvynARC-1.0.0-Portable-win64.zip")

TEST_INSTALL = os.path.join(RELEASE, "_test_install")
TEST_OUT = os.path.join(RELEASE, "_test_out")
TEST_PORTABLE = os.path.join(RELEASE, "_test_portable")
TEST_SYNTH = os.path.join(RELEASE, "_test_synth.mp4")

LOCAL_APP_DATA = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
USER_DATA_DIR = os.path.join(LOCAL_APP_DATA, "ReelvynARC")

RESULTS = []


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"test": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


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
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value or ""
        if title_sub.lower() in title.lower():
            found.append((int(hwnd), title, int(pid.value)))
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return found


def find_procs_under(folder_prefix: str) -> list[psutil.Process]:
    norm_pref = os.path.abspath(folder_prefix).lower()
    out = []
    for p in psutil.process_iter(["pid", "name", "exe"]):
        try:
            exe = (p.info.get("exe") or "").lower()
            if exe and exe.startswith(norm_pref):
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


def wait_for_app_ready(exe_folder: str, runtime_json: str, timeout: float = 45.0):
    t0 = time.time()
    wins = []
    rt = None
    status = None
    while time.time() - t0 < timeout:
        procs = find_procs_under(exe_folder)
        pids = {p.pid for p in procs}
        if pids:
            wins = find_visible_windows_for_pids(pids, "Reelvyn ARC")
        if os.path.isfile(runtime_json):
            try:
                with open(runtime_json, "r", encoding="utf-8") as f:
                    rt = json.load(f)
                code, st = http_get_json(rt["url"].rstrip("/") + "/api/status", timeout=3.0)
                if code == 200 and st.get("version"):
                    status = st
                    if wins:
                        return wins, rt, status
            except Exception:
                pass
        time.sleep(0.5)
    return wins, rt, status


def close_window_and_wait(hwnd: int, exe_folder: str, runtime_json: str, timeout: float = 12.0) -> tuple[bool, float, list[str]]:
    t0 = time.time()
    ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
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


def get_pe_metadata(exe_path: str) -> dict:
    cmd = [
        "powershell", "-NoProfile", "-Command",
        f"(Get-Item '{exe_path}').VersionInfo | Select-Object CompanyName,ProductName,FileVersion,ProductVersion | ConvertTo-Json",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=15)
    return json.loads(out)


def main() -> int:
    # Cleanup any stale test dirs
    for d in (TEST_INSTALL, TEST_OUT, TEST_PORTABLE):
        shutil.rmtree(d, ignore_errors=True)
    if os.path.isfile(TEST_SYNTH):
        os.remove(TEST_SYNTH)
    os.makedirs(TEST_OUT, exist_ok=True)

    # 1. Build artifacts check
    ok_artifacts = os.path.isfile(INSTALLER) and os.path.isfile(PORTABLE_ZIP)
    inst_mb = round(os.path.getsize(INSTALLER) / (1024 * 1024), 2) if os.path.isfile(INSTALLER) else 0
    port_mb = round(os.path.getsize(PORTABLE_ZIP) / (1024 * 1024), 2) if os.path.isfile(PORTABLE_ZIP) else 0
    record("Release Artifacts", ok_artifacts, f"Setup={inst_mb} MB, PortableZIP={port_mb} MB")
    if not ok_artifacts:
        return 1

    # 2. Silent Installer Test
    t_inst0 = time.time()
    inst_proc = subprocess.run([
        INSTALLER,
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CURRENTUSER",
        f"/DIR={TEST_INSTALL}",
    ], timeout=180)
    installed_exe = os.path.join(TEST_INSTALL, "ReelvynARC.exe")
    bundled_ffmpeg = os.path.join(TEST_INSTALL, "bin", "ffmpeg.exe")
    bundled_ffprobe = os.path.join(TEST_INSTALL, "bin", "ffprobe.exe")
    uninstaller = os.path.join(TEST_INSTALL, "unins000.exe")
    ok_inst = (
        inst_proc.returncode == 0
        and os.path.isfile(installed_exe)
        and os.path.isfile(bundled_ffmpeg)
        and os.path.isfile(bundled_ffprobe)
        and os.path.isfile(uninstaller)
    )
    record("Windows Installer (.exe)", ok_inst, f"rc={inst_proc.returncode} in {time.time()-t_inst0:.1f}s -> {TEST_INSTALL}")
    if not ok_inst:
        return 1

    # 3. EXE Metadata + Icon Check
    pe = get_pe_metadata(installed_exe)
    ok_pe = (
        pe.get("CompanyName") == "Reelvyn ARC"
        and pe.get("ProductName") == "Reelvyn ARC"
        and str(pe.get("FileVersion", "")).startswith("1.0.0")
        and os.path.isfile(os.path.join(TEST_INSTALL, "reelvyn.ico"))
    )
    record("EXE Metadata & Icon", ok_pe, json.dumps(pe))

    # 4. Frozen yt-dlp Subprocess Dispatch Check
    yt_p = subprocess.run([installed_exe, "--run-ytdlp", "--version"], capture_output=True, text=True, timeout=30)
    yt_ver = (yt_p.stdout or "").strip()
    record("Frozen yt-dlp Dispatch", yt_p.returncode == 0 and len(yt_ver) >= 6, f"rc={yt_p.returncode}, yt-dlp={yt_ver}")

    # 5. Installed Desktop App Launch + Window + Backend Check
    inst_runtime = os.path.join(USER_DATA_DIR, "logs", "desktop_runtime.json")
    if os.path.isfile(inst_runtime):
        os.remove(inst_runtime)
    subprocess.Popen([installed_exe, "--out", TEST_OUT], cwd=TEST_INSTALL)
    wins, rt, st = wait_for_app_ready(TEST_INSTALL, inst_runtime, timeout=50.0)
    ok_launch = bool(wins and rt and st)
    record(
        "Installed Desktop Window & Backend",
        ok_launch,
        f"hwnds={wins}, url={rt.get('url') if rt else None}, ver={st.get('version') if st else None}, "
        f"qsv={st.get('qsv_ok') if st else None}, logo={st.get('logo_ok') if st else None}",
    )

    if ok_launch:
        base_url = rt["url"].rstrip("/")
        _, about = http_get_json(base_url + "/api/about")
        with urllib.request.urlopen(base_url + "/", timeout=5.0) as r:
            html_len = len(r.read())
        with urllib.request.urlopen(base_url + "/api/logo.png", timeout=5.0) as r:
            logo_len = len(r.read())
        ok_about = (
            about.get("application", {}).get("workspace") == "Desktop App (Installed)"
            and about.get("application", {}).get("version") == "v1.0.0"
            and USER_DATA_DIR.lower() in rt.get("base_dir", "").lower()
            and html_len > 50000
            and logo_len > 10000
        )
        record(
            "UI, About & User Data Dirs",
            ok_about,
            f"workspace={about.get('application', {}).get('workspace')}, base_dir={rt.get('base_dir')}, html={html_len}B, logo={logo_len}B",
        )

        # 6. Full End-to-End Local Video Workflow inside Packaged Desktop EXE (Analysis + QSV Render + Export + ZIP)
        subprocess.run([
            bundled_ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=14",
            "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=14",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            TEST_SYNTH,
        ], check=True, timeout=60)
        rc_a, res_a = http_post_json(base_url + "/api/analyze", {
            "source": TEST_SYNTH,
            "top": 1,
            "len": 10,
            "min_score": -50,
            "model": "tiny.en",
            "auto_make": True,
            "captions": False,
            "use_cam": False,
            "credit": "TEST",
            "logo_pos": "tr",
            "opts": {"pos": "full", "aspect": "9:16", "res": "1080p"},
        })
        t_job0 = time.time()
        job_st = {}
        while time.time() - t_job0 < 120:
            _, job_st = http_get_json(base_url + "/api/status", timeout=5.0)
            if job_st.get("state") in ("done", "error", "cancelled"):
                break
            time.sleep(0.8)
        clips = job_st.get("clips") or []
        clip_path = os.path.join(TEST_OUT, clips[0]) if clips else ""
        probe_ok = False
        probe_info = ""
        if clip_path and os.path.isfile(clip_path):
            pr = subprocess.check_output([
                bundled_ffprobe, "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,width,height:format=duration",
                "-of", "json", clip_path,
            ], text=True, timeout=20)
            pj = json.loads(pr)
            vstr = next((s for s in pj.get("streams", []) if s.get("codec_type") == "video"), {})
            astr = next((s for s in pj.get("streams", []) if s.get("codec_type") == "audio"), {})
            probe_ok = (vstr.get("width") == 1080 and vstr.get("height") == 1920 and bool(astr))
            probe_info = f"{vstr.get('width')}x{vstr.get('height')} {vstr.get('codec_name')}+{astr.get('codec_name')} dur={pj.get('format',{}).get('duration')}"
        zip_ok = False
        if probe_ok:
            with urllib.request.urlopen(base_url + "/api/zip", timeout=15.0) as rz:
                zbytes = rz.read()
            with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                zip_ok = clips[0] in zf.namelist()
        record(
            "Packaged Pipeline + QSV Export + ZIP",
            job_st.get("state") == "done" and probe_ok and zip_ok,
            f"state={job_st.get('state')}, enc={job_st.get('metrics',{}).get('encoder')}, clip={clips}, probe={probe_info}, zip_ok={zip_ok}",
        )

        # 7. Clean Close / Zero Orphan Processes Check
        clean_ok, close_sec, leftovers = close_window_and_wait(wins[0][0], TEST_INSTALL, inst_runtime, timeout=12.0)
        record("Clean Close & No Orphans (Installed)", clean_ok, f"closed in {close_sec}s, leftovers={leftovers}")
    else:
        for p in find_procs_under(TEST_INSTALL):
            p.kill()

    # 8. Uninstaller Verification (preserves user videos!)
    u_proc = subprocess.run([
        uninstaller, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"
    ], timeout=120)
    time.sleep(1.5)
    outputs_preserved = os.path.isdir(TEST_OUT) and any(fn.endswith(".mp4") for fn in os.listdir(TEST_OUT))
    ok_uninst = (u_proc.returncode == 0 and not os.path.exists(installed_exe) and outputs_preserved)
    record("Clean Uninstall (Preserves Exports)", ok_uninst, f"rc={u_proc.returncode}, exe_removed={not os.path.exists(installed_exe)}, exports_kept={outputs_preserved}")

    # 9. Portable Build Extraction & Launch Test
    shutil.unpack_archive(PORTABLE_ZIP, TEST_PORTABLE)
    port_dir = os.path.join(TEST_PORTABLE, "ReelvynARC-Portable")
    port_exe = os.path.join(port_dir, "ReelvynARC.exe")
    port_flag = os.path.join(port_dir, "portable.flag")
    port_runtime = os.path.join(port_dir, "data", "logs", "desktop_runtime.json")
    subprocess.Popen([port_exe], cwd=port_dir)
    p_wins, p_rt, p_st = wait_for_app_ready(port_dir, port_runtime, timeout=50.0)
    ok_port = False
    p_detail = f"flag={os.path.isfile(port_flag)}, wins={p_wins}, rt={p_rt}"
    if p_wins and p_rt and p_st:
        _, p_about = http_get_json(p_rt["url"].rstrip("/") + "/api/about")
        ok_port = (
            os.path.isfile(port_flag)
            and p_about.get("application", {}).get("workspace") == "Desktop App (Portable)"
            and port_dir.lower() in p_rt.get("base_dir", "").lower()
            and port_dir.lower() in p_rt.get("out_dir", "").lower()
        )
        p_detail = f"workspace={p_about.get('application',{}).get('workspace')}, base={p_rt.get('base_dir')}, out={p_rt.get('out_dir')}, qsv={p_st.get('qsv_ok')}"
        p_clean, p_sec, p_left = close_window_and_wait(p_wins[0][0], port_dir, port_runtime, timeout=12.0)
        record("Portable Build Mode & Clean Close", ok_port and p_clean, f"{p_detail}, close={p_sec}s, leftovers={p_left}")
    else:
        record("Portable Build Mode & Clean Close", False, p_detail)
        for p in find_procs_under(port_dir):
            p.kill()

    # 10. Clean up temporary verification directories
    for d in (TEST_INSTALL, TEST_OUT, TEST_PORTABLE):
        shutil.rmtree(d, ignore_errors=True)
    if os.path.isfile(TEST_SYNTH):
        os.remove(TEST_SYNTH)
    # Remove test session entry for synthetic video from %LOCALAPPDATA%\ReelvynARC\cache\sessions if present
    sess_dir = os.path.join(USER_DATA_DIR, "cache", "sessions")
    if os.path.isdir(sess_dir):
        for name in os.listdir(sess_dir):
            sp = os.path.join(sess_dir, name, "session.json")
            if os.path.isfile(sp):
                try:
                    with open(sp, "r", encoding="utf-8") as f:
                        js = json.load(f)
                    if TEST_SYNTH.lower() in str(js.get("source", "")).lower():
                        shutil.rmtree(os.path.join(sess_dir, name), ignore_errors=True)
                except Exception:
                    pass

    all_pass = all(r["status"] == "PASS" for r in RESULTS)
    print("\nSUMMARY:", json.dumps({"overall": "PASS" if all_pass else "FAIL", "results": RESULTS}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
