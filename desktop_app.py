"""Reelvyn ARC v1.1.0 — Native Windows Desktop Launcher (PyWebView + Edge WebView2).

Hosts the local Flask backend inside a single native Windows window with:
- Fast subprocess dispatch (`--run-ytdlp`) for frozen EXE without spawning duplicate windows
- Windows single-instance mutex + AppUserModelID taskbar integration
- Instant Graphite Black + Teal loading splash while QuickSync/FFmpeg self-test completes
- Dark Win11 title bar + crisp custom icon
- Clean window-close teardown (stops jobs, kills child ffmpeg/yt-dlp trees, closes HTTP server)
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import html
import json
import math
import multiprocessing
import os
import sys
import threading
import time
import webbrowser

for _st_name in ("stdout", "stderr"):
    _st = getattr(sys, _st_name, None)
    if _st is not None and hasattr(_st, "reconfigure"):
        try:
            _st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _handle_frozen_ytdlp_subprocess() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--run-ytdlp":
        import yt_dlp
        code = 0
        try:
            yt_dlp.main(sys.argv[2:])
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        except Exception as exc:
            if sys.stderr is not None:
                try:
                    sys.stderr.write(f"yt-dlp error: {exc}\n")
                except Exception:
                    pass
            code = 1
        sys.exit(code)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _handle_frozen_ytdlp_subprocess()


import webview
from werkzeug.serving import make_server

import reelvyn_arc as arc

IS_WIN = os.name == "nt"
MUTEX_NAME = "Local\\ReelvynARC_Desktop_SingleInstance"
APP_USER_MODEL_ID = "ReelvynARC.Desktop.1.1.0"
WINDOW_TITLE = "Reelvyn ARC"
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 800
MIN_WINDOW_WIDTH = 960
MIN_WINDOW_HEIGHT = 600
WINDOW_STATE_FILENAME = "window_state.json"
SPLASH_BG_COLOR = "#05030d"
SPLASH_MIN_MS = 6200


def _set_app_user_model_id() -> None:
    if not IS_WIN:
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass


def _acquire_single_instance_mutex(allow_multi: bool = False):
    if not IS_WIN or allow_multi:
        return None, False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    already_exists = kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
    return handle, already_exists


def _is_webview2_installed() -> bool:
    if not IS_WIN:
        return True
    try:
        import winreg
        subkey = r"EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
        checks = [
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\{subkey}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\{subkey}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\{subkey}"),
        ]
        for hive, path in checks:
            try:
                with winreg.OpenKey(hive, path) as k:
                    pv, _ = winreg.QueryValueEx(k, "pv")
                    if str(pv or "").strip():
                        return True
            except OSError:
                pass
    except Exception:
        pass
    return False


def _run_browser_fallback(args, runtime_json: str, mutex_handle) -> None:
    msg = (
        "Microsoft Edge WebView2 Runtime is not installed on this PC.\n\n"
        "Run the Reelvyn ARC Installer (ReelvynARC-Setup-1.1.0-win64.exe) to install WebView2 automatically, "
        "or click Yes to open Reelvyn ARC in your default browser for this session."
    )
    ans = ctypes.windll.user32.MessageBoxW(None, msg, WINDOW_TITLE, 0x04 | 0x40)  # MB_YESNO | MB_ICONINFORMATION
    if ans != 6:  # IDYES
        return
    try:
        arc.init_backend(out_arg=args.out, logo_arg=args.logo, allow_any_url=args.allow_any_url)
        srv = make_server("127.0.0.1", int(args.port), arc.app, threaded=True)
        url = f"http://127.0.0.1:{int(srv.server_port)}/"
        _write_runtime_info(runtime_json, {
            "pid": os.getpid(),
            "port": int(srv.server_port),
            "url": url,
            "version": arc.APP_VERSION,
            "mode": "browser-fallback",
            "base_dir": arc.BASE,
            "out_dir": arc.OUT,
        })
        webbrowser.open(url)
        srv.serve_forever()
    finally:
        _remove_file_quiet(runtime_json)
        arc.shutdown_backend()
        if IS_WIN and mutex_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(mutex_handle)
            except Exception:
                pass


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.wintypes.LONG),
        ("top", ctypes.wintypes.LONG),
        ("right", ctypes.wintypes.LONG),
        ("bottom", ctypes.wintypes.LONG),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.wintypes.DWORD),
    ]


def _win32_user32():
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.FindWindowW.argtypes = [ctypes.wintypes.LPCWSTR, ctypes.wintypes.LPCWSTR]
    u32.FindWindowW.restype = ctypes.wintypes.HWND
    u32.GetWindowRect.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(_RECT)]
    u32.GetWindowRect.restype = ctypes.wintypes.BOOL
    u32.IsZoomed.argtypes = [ctypes.wintypes.HWND]
    u32.IsZoomed.restype = ctypes.wintypes.BOOL
    u32.IsIconic.argtypes = [ctypes.wintypes.HWND]
    u32.IsIconic.restype = ctypes.wintypes.BOOL
    u32.GetMonitorInfoW.argtypes = [ctypes.wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    u32.GetMonitorInfoW.restype = ctypes.wintypes.BOOL
    u32.SystemParametersInfoW.argtypes = [ctypes.wintypes.UINT, ctypes.wintypes.UINT, ctypes.c_void_p, ctypes.wintypes.UINT]
    u32.SystemParametersInfoW.restype = ctypes.wintypes.BOOL
    return u32


def _enable_dpi_awareness() -> None:
    if not IS_WIN:
        return
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetProcessDpiAwarenessContext.restype = ctypes.wintypes.BOOL
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        if u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.HRESULT
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        if shcore.SetProcessDpiAwareness(2) == 0:
            return
    except Exception:
        pass
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.SetProcessDPIAware.argtypes = []
        u32.SetProcessDPIAware.restype = ctypes.wintypes.BOOL
        u32.SetProcessDPIAware()
    except Exception:
        pass


def _get_monitor_dpi_scale(hmonitor) -> float:
    if not IS_WIN:
        return 1.0
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.GetDpiForMonitor.argtypes = [
            ctypes.wintypes.HMONITOR,
            ctypes.c_int,
            ctypes.POINTER(ctypes.wintypes.UINT),
            ctypes.POINTER(ctypes.wintypes.UINT),
        ]
        shcore.GetDpiForMonitor.restype = ctypes.HRESULT
        dx = ctypes.wintypes.UINT(0)
        dy = ctypes.wintypes.UINT(0)
        if shcore.GetDpiForMonitor(hmonitor, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and dx.value > 0:
            return float(dx.value) / 96.0
    except Exception:
        pass
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetDpiForSystem.argtypes = []
        u32.GetDpiForSystem.restype = ctypes.wintypes.UINT
        dpi = u32.GetDpiForSystem()
        if dpi > 0:
            return float(dpi) / 96.0
    except Exception:
        pass
    return 1.0


def _get_primary_dpi_scale(work_areas: list[dict] | None = None) -> float:
    areas = work_areas if work_areas is not None else _get_monitor_work_areas()
    for a in areas:
        if a.get("primary") and a.get("scale", 0) > 0:
            return float(a["scale"])
    if areas and areas[0].get("scale", 0) > 0:
        return float(areas[0]["scale"])
    return 1.0


def _get_window_dpi_scale(hwnd: int) -> float:
    if not IS_WIN or not hwnd:
        return 1.0
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetDpiForWindow.argtypes = [ctypes.wintypes.HWND]
        u32.GetDpiForWindow.restype = ctypes.wintypes.UINT
        dpi = u32.GetDpiForWindow(ctypes.wintypes.HWND(hwnd))
        if dpi > 0:
            return float(dpi) / 96.0
    except Exception:
        pass
    return _get_primary_dpi_scale()


def _get_monitor_work_areas() -> list[dict]:
    if IS_WIN:
        raw_monitors: list[dict] = []
        try:
            u32 = _win32_user32()
            MonitorEnumProc = ctypes.WINFUNCTYPE(
                ctypes.wintypes.BOOL,
                ctypes.wintypes.HMONITOR,
                ctypes.wintypes.HDC,
                ctypes.POINTER(_RECT),
                ctypes.wintypes.LPARAM,
            )
            u32.EnumDisplayMonitors.argtypes = [
                ctypes.wintypes.HDC,
                ctypes.POINTER(_RECT),
                MonitorEnumProc,
                ctypes.wintypes.LPARAM,
            ]
            u32.EnumDisplayMonitors.restype = ctypes.wintypes.BOOL

            def _enum_cb(hmon, _hdc, _lprc, _lparam):
                mi = _MONITORINFO()
                mi.cbSize = ctypes.sizeof(_MONITORINFO)
                if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                    raw_monitors.append({
                        "phys_left": int(mi.rcWork.left),
                        "phys_top": int(mi.rcWork.top),
                        "phys_right": int(mi.rcWork.right),
                        "phys_bottom": int(mi.rcWork.bottom),
                        "scale": _get_monitor_dpi_scale(hmon),
                        "primary": bool(mi.dwFlags & 1),
                    })
                return True

            u32.EnumDisplayMonitors(None, None, MonitorEnumProc(_enum_cb), 0)
        except Exception:
            raw_monitors = []

        if not raw_monitors:
            try:
                u32 = _win32_user32()
                rc = _RECT()
                if u32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rc), 0):  # SPI_GETWORKAREA
                    raw_monitors.append({
                        "phys_left": int(rc.left),
                        "phys_top": int(rc.top),
                        "phys_right": int(rc.right),
                        "phys_bottom": int(rc.bottom),
                        "scale": 1.0,
                        "primary": True,
                    })
            except Exception:
                pass

        if raw_monitors:
            primary_scale = next(
                (m["scale"] for m in raw_monitors if m["primary"] and m["scale"] > 0),
                raw_monitors[0]["scale"] if raw_monitors[0]["scale"] > 0 else 1.0,
            )
            areas = []
            for m in raw_monitors:
                left = int(round(m["phys_left"] / primary_scale))
                top = int(round(m["phys_top"] / primary_scale))
                right = int(round(m["phys_right"] / primary_scale))
                bottom = int(round(m["phys_bottom"] / primary_scale))
                areas.append({
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "width": max(1, right - left),
                    "height": max(1, bottom - top),
                    "scale": float(m["scale"]),
                    "primary": bool(m["primary"]),
                })
            return areas

    return [{
        "left": 0,
        "top": 0,
        "right": 1920,
        "bottom": 1080,
        "width": 1920,
        "height": 1080,
        "scale": 1.0,
        "primary": True,
    }]


def _is_finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _resolve_window_geometry(saved_state: dict | None, work_areas: list[dict]) -> dict:
    areas = work_areas or [{
        "left": 0,
        "top": 0,
        "right": 1920,
        "bottom": 1080,
        "width": 1920,
        "height": 1080,
        "scale": 1.0,
        "primary": True,
    }]
    primary = next((a for a in areas if a.get("primary")), areas[0])

    def _effective_min(area: dict) -> tuple[int, int]:
        return (
            min(MIN_WINDOW_WIDTH, max(1, int(area["width"]))),
            min(MIN_WINDOW_HEIGHT, max(1, int(area["height"]))),
        )

    def _centered_default(area: dict) -> dict:
        min_w, min_h = _effective_min(area)
        w = max(min_w, min(DEFAULT_WINDOW_WIDTH, int(area["width"])))
        h = max(min_h, min(DEFAULT_WINDOW_HEIGHT, int(area["height"])))
        x = int(area["left"]) + (int(area["width"]) - w) // 2
        y = int(area["top"]) + (int(area["height"]) - h) // 2
        return {
            "width": w,
            "height": h,
            "x": x,
            "y": y,
            "min_width": min_w,
            "min_height": min_h,
            "restored": False,
        }

    if not isinstance(saved_state, dict):
        return _centered_default(primary)

    req_keys = ("width", "height", "x", "y")
    if not all(_is_finite_number(saved_state.get(k)) for k in req_keys):
        return _centered_default(primary)

    sw = int(round(float(saved_state["width"])))
    sh = int(round(float(saved_state["height"])))
    sx = int(round(float(saved_state["x"])))
    sy = int(round(float(saved_state["y"])))
    if sw <= 0 or sh <= 0:
        return _centered_default(primary)

    best_area = None
    best_overlap = 0
    for area in areas:
        ix = max(0, min(sx + sw, int(area["right"])) - max(sx, int(area["left"])))
        iy = max(0, min(sy + sh, int(area["bottom"])) - max(sy, int(area["top"])))
        if ix >= 64 and iy >= 40:
            overlap = ix * iy
            if overlap > best_overlap:
                best_overlap = overlap
                best_area = area

    if best_area is None:
        min_w, min_h = _effective_min(primary)
        if 100 <= sw <= 16384 and 100 <= sh <= 16384:
            w = max(min_w, min(sw, int(primary["width"])))
            h = max(min_h, min(sh, int(primary["height"])))
        else:
            w = max(min_w, min(DEFAULT_WINDOW_WIDTH, int(primary["width"])))
            h = max(min_h, min(DEFAULT_WINDOW_HEIGHT, int(primary["height"])))
        x = int(primary["left"]) + (int(primary["width"]) - w) // 2
        y = int(primary["top"]) + (int(primary["height"]) - h) // 2
        return {
            "width": w,
            "height": h,
            "x": x,
            "y": y,
            "min_width": min_w,
            "min_height": min_h,
            "restored": False,
        }

    min_w, min_h = _effective_min(best_area)
    w = max(min_w, min(sw, int(best_area["width"])))
    h = max(min_h, min(sh, int(best_area["height"])))
    x = max(int(best_area["left"]), min(sx, int(best_area["right"]) - w))
    y = max(int(best_area["top"]), min(sy, int(best_area["bottom"]) - h))
    return {
        "width": w,
        "height": h,
        "x": x,
        "y": y,
        "min_width": min_w,
        "min_height": min_h,
        "restored": True,
    }


def _load_window_state(path: str) -> dict | None:
    try:
        if not path or not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_window_state(path: str, bounds: dict | None) -> None:
    if not path or not isinstance(bounds, dict):
        return
    if not all(_is_finite_number(bounds.get(k)) for k in ("x", "y", "width", "height")):
        return
    w = int(round(float(bounds["width"])))
    h = int(round(float(bounds["height"])))
    if w <= 0 or h <= 0:
        return
    payload = {
        "x": int(round(float(bounds["x"]))),
        "y": int(round(float(bounds["y"]))),
        "width": w,
        "height": h,
    }
    _write_runtime_info(path, payload)


def _get_window_hwnd(window=None) -> int:
    if not IS_WIN:
        return 0
    if window is not None:
        try:
            native = getattr(window, "native", None)
            if native is not None:
                hwnd = int(native.Handle.ToInt32())
                if hwnd:
                    return hwnd
        except Exception:
            pass
    try:
        u32 = _win32_user32()
        return int(u32.FindWindowW(None, WINDOW_TITLE) or 0)
    except Exception:
        return 0


def _capture_normal_bounds(window, allow_restore_bounds: bool = False) -> dict | None:
    if not IS_WIN or window is None:
        return None
    try:
        hwnd = _get_window_hwnd(window)
        if not hwnd:
            return None
        u32 = _win32_user32()
        is_zoomed = bool(u32.IsZoomed(hwnd))
        is_iconic = bool(u32.IsIconic(hwnd))
        native = getattr(window, "native", None)
        win_state = str(getattr(native, "WindowState", "Normal")) if native is not None else "Normal"
        primary_scale = _get_primary_dpi_scale()

        if not is_zoomed and not is_iconic and win_state == "Normal":
            rc = _RECT()
            if not u32.GetWindowRect(hwnd, ctypes.byref(rc)):
                return None
            phys_w = int(rc.right - rc.left)
            phys_h = int(rc.bottom - rc.top)
            if phys_w <= 0 or phys_h <= 0:
                return None
            scale = _get_window_dpi_scale(hwnd)
            return {
                "x": int(round(rc.left / primary_scale)),
                "y": int(round(rc.top / primary_scale)),
                "width": int(round(phys_w / scale)),
                "height": int(round(phys_h / scale)),
            }

        if allow_restore_bounds and native is not None:
            rb = getattr(native, "RestoreBounds", None)
            if rb is not None and int(rb.Width) > 0 and int(rb.Height) > 0:
                scale = _get_window_dpi_scale(hwnd)
                return {
                    "x": int(round(int(rb.X) / primary_scale)),
                    "y": int(round(int(rb.Y) / primary_scale)),
                    "width": int(round(int(rb.Width) / scale)),
                    "height": int(round(int(rb.Height) / scale)),
                }
    except Exception:
        pass
    return None


def _focus_existing_window() -> bool:
    if not IS_WIN:
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, WINDOW_TITLE)
        if hwnd:
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            return True
    except Exception:
        pass
    return False


def _pid_has_visible_window(pid: int) -> bool:
    if not IS_WIN or pid <= 0:
        return False
    found = False
    try:
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

        def _cb(hwnd, _lp):
            nonlocal found
            if not user32.IsWindowVisible(hwnd):
                return True
            proc_id = ctypes.wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
            if int(proc_id.value) == pid:
                found = True
                return False
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:
        pass
    return found


def _pid_alive(pid: int) -> bool:
    if not IS_WIN or pid <= 0:
        return False
    try:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.wintypes.DWORD(0)
            if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return int(code.value) == 259  # STILL_ACTIVE
            return True
        finally:
            k32.CloseHandle(h)
    except Exception:
        return False


def _kill_pid(pid: int) -> bool:
    if not IS_WIN or pid <= 0 or pid == os.getpid():
        return False
    try:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x0001 | 0x100000, False, int(pid))  # TERMINATE | SYNCHRONIZE
        if h:
            try:
                ok = bool(k32.TerminateProcess(h, 1))
                if ok:
                    k32.WaitForSingleObject(h, 2000)
                return ok
            finally:
                k32.CloseHandle(h)
    except Exception:
        pass
    return False


def _try_reclaim_orphan_instance(runtime_json: str) -> bool:
    """Wait briefly for a starting instance; if mutex is held by a ghost headless PID
    with no visible window (e.g. background preview lock), terminate it so app opens."""
    for _ in range(3):
        if _focus_existing_window():
            return False
        time.sleep(0.5)
    if _focus_existing_window():
        return False
    killed_any = False
    try:
        if runtime_json and os.path.isfile(runtime_json):
            with open(runtime_json, "r", encoding="utf-8") as rf:
                rt = json.load(rf)
            pid = int((rt or {}).get("pid") or 0)
            if pid > 0 and pid != os.getpid() and _pid_alive(pid) and not _pid_has_visible_window(pid):
                killed_any = _kill_pid(pid)
    except Exception:
        pass
    if not killed_any and IS_WIN:
        try:
            import subprocess
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "Get-Process -Name 'ReelvynARC' -ErrorAction SilentlyContinue | ForEach-Object { \"$($_.Id),$($_.MainWindowHandle)\" }"],
                text=True, timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            for line in out.splitlines():
                parts = line.strip().split(",")
                if len(parts) == 2 and parts[0].isdigit():
                    pid, hwnd_v = int(parts[0]), int(parts[1]) if parts[1].lstrip("-").isdigit() else 0
                    if pid != os.getpid() and hwnd_v == 0 and not _pid_has_visible_window(pid):
                        if _kill_pid(pid):
                            killed_any = True
        except Exception:
            pass
    if killed_any:
        time.sleep(0.35)
    return killed_any


def _resolve_ico_path() -> str:
    cands = [
        os.path.join(arc.app_resource_dir(), "reelvyn.ico"),
        os.path.join(arc.app_exe_dir(), "reelvyn.ico"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "reelvyn.ico"),
    ]
    return next((c for c in cands if c and os.path.isfile(c)), "")


def _resolve_splash_path() -> str:
    """Locate bundled startup_splash.html across resource, executable, and source dirs."""
    cands = [
        os.path.join(arc.app_resource_dir(), "assets", "startup_splash.html"),
        os.path.join(arc.app_exe_dir(), "assets", "startup_splash.html"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "startup_splash.html"),
    ]
    return next((c for c in cands if c and os.path.isfile(c)), "")


def _build_hosted_splash_html(raw_html: str) -> bytes:
    """Wrap exact original splash HTML with local backend readiness coordination."""
    manual_preamble = (
        "<script>window.__SPLASH_MANUAL__=true;"
        "window.__SPLASH_T0__=performance.now();</script>\n<script>"
    )
    coord_script = (
        "<script>\n"
        "(function(){\n"
        "  var SPLASH_MIN_MS = " + str(SPLASH_MIN_MS) + ";\n"
        "  var t0 = typeof window.__SPLASH_T0__ === 'number' ? window.__SPLASH_T0__ : performance.now();\n"
        "  var backendReady = false;\n"
        "  var finishScheduled = false;\n"
        "  var navigated = false;\n"
        "  function goWorkspace(){\n"
        "    if (navigated) return;\n"
        "    navigated = true;\n"
        "    window.location.replace('/');\n"
        "  }\n"
        "  function goError(){\n"
        "    if (navigated) return;\n"
        "    navigated = true;\n"
        "    window.location.replace('/__startup_error__');\n"
        "  }\n"
        "  window.splashBridge = { done: goWorkspace };\n"
        "  function maybeFinish(){\n"
        "    if (!backendReady || finishScheduled || navigated) return;\n"
        "    finishScheduled = true;\n"
        "    var rem = Math.max(0, SPLASH_MIN_MS - (performance.now() - t0));\n"
        "    setTimeout(function(){\n"
        "      if (typeof window.finishSplash === 'function') {\n"
        "        window.finishSplash();\n"
        "      } else {\n"
        "        goWorkspace();\n"
        "      }\n"
        "    }, rem);\n"
        "  }\n"
        "  function poll(){\n"
        "    if (navigated || finishScheduled) return;\n"
        "    fetch('/__startup_ready__', { cache: 'no-store' })\n"
        "      .then(function(r){ return r.json(); })\n"
        "      .then(function(d){\n"
        "        if (d && d.error) { goError(); return; }\n"
        "        if (d && d.ready) { backendReady = true; maybeFinish(); return; }\n"
        "        setTimeout(poll, 150);\n"
        "      })\n"
        "      .catch(function(){ setTimeout(poll, 200); });\n"
        "  }\n"
        "  poll();\n"
        "})();\n"
        "</script>\n</body>"
    )
    if "<script>" in raw_html:
        hosted = raw_html.replace("<script>", manual_preamble, 1)
    else:
        hosted = manual_preamble.replace("\n<script>", "") + raw_html
    if "</body>" in hosted:
        parts = hosted.rsplit("</body>", 1)
        hosted = coord_script.join(parts)
    else:
        hosted = hosted + coord_script.replace("</body>", "")
    return hosted.encode("utf-8")


def _apply_win32_window_polish(hwnd: int | None = None) -> None:
    if not IS_WIN:
        return
    try:
        user32 = ctypes.windll.user32
        target_hwnd = int(hwnd) if hwnd else user32.FindWindowW(None, WINDOW_TITLE)
        if not target_hwnd:
            return
        # Windows 10/11 immersive dark title bar
        try:
            dwm = ctypes.windll.dwmapi
            val = ctypes.c_int(1)
            for attr in (20, 19):
                dwm.DwmSetWindowAttribute(target_hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
        except Exception:
            pass
        ico = _resolve_ico_path()
        if ico:
            LR_LOADFROMFILE = 0x0010
            IMAGE_ICON = 1
            WM_SETICON = 0x0080
            for icon_type, size in ((1, 32), (0, 16)):
                hicon = user32.LoadImageW(None, ico, IMAGE_ICON, size, size, LR_LOADFROMFILE)
                if hicon:
                    user32.SendMessageW(target_hwnd, WM_SETICON, icon_type, hicon)
    except Exception:
        pass


def _splash_html(status_text: str = "Starting local AI & hardware encoder...", error_text: str = "") -> str:
    err_block = ""
    if error_text:
        err_block = (
            f'<div class="err">{html.escape(error_text)}</div>'
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Reelvyn ARC</title>
<style>
  html, body {{
    margin: 0; height: 100%; background: #080D14; color: #F4F7FB;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    display: flex; align-items: center; justify-content: center;
    user-select: none; overflow: hidden;
  }}
  .box {{
    text-align: center; padding: 36px 42px; border-radius: 16px;
    background: linear-gradient(160deg, rgba(18,28,43,0.92), rgba(11,18,32,0.95));
    border: 1px solid rgba(0, 212, 216, 0.22);
    box-shadow: 0 24px 60px -20px rgba(0, 0, 0, 0.85);
    min-width: 340px; max-width: 540px;
  }}
  .title {{
    font-size: 24px; font-weight: 700; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #F4F7FB 0%, #00D4D8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .sub {{ font-size: 13px; color: #A7B4C6; margin-top: 6px; }}
  .spin {{
    width: 34px; height: 34px; margin: 24px auto 14px;
    border: 3px solid rgba(0, 212, 216, 0.18);
    border-top-color: #00D4D8; border-radius: 50%;
    animation: sp 0.85s linear infinite;
  }}
  .st {{ font-size: 13px; color: #718096; }}
  .err {{
    margin-top: 16px; padding: 12px 14px; border-radius: 10px;
    background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.45);
    color: #FCA5A5; font-size: 13px; text-align: left; user-select: text;
    word-break: break-word;
  }}
  @keyframes sp {{ to {{ transform: rotate(360deg); }} }}
</style>
</head>
<body>
  <div class="box">
    <div class="title">Reelvyn ARC <span style="font-size:12px;opacity:.85">v{arc.APP_VERSION}</span></div>
    <div class="sub">AI Highlight Shorts Studio</div>
    {"" if error_text else '<div class="spin"></div>'}
    <div class="st">{html.escape(status_text)}</div>
    {err_block}
  </div>
</body>
</html>"""


def _write_runtime_info(path: str, data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        pass


def _remove_file_quiet(path: str) -> None:
    try:
        if path and os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def _run_desktop_app() -> None:
    ap = argparse.ArgumentParser(description="Reelvyn ARC Windows Desktop Application")
    ap.add_argument("--out", default="")
    ap.add_argument("--port", type=int, default=0, help="0 = auto-select free localhost port")
    ap.add_argument("--logo", default="")
    ap.add_argument("--allow-any-url", action="store_true", help="dev/testing only")
    ap.add_argument("--allow-multi", action="store_true", help="allow multiple desktop windows")
    args, _ = ap.parse_known_args()

    _set_app_user_model_id()
    _enable_dpi_awareness()
    arc.ensure_bundled_ffmpeg_on_path()
    arc.setup_dirs(args.out)
    runtime_json = os.path.join(arc.LOGS, "desktop_runtime.json")

    mutex_handle, already_running = _acquire_single_instance_mutex(allow_multi=args.allow_multi)
    if already_running:
        if _try_reclaim_orphan_instance(runtime_json):
            if IS_WIN and mutex_handle:
                try:
                    ctypes.windll.kernel32.CloseHandle(mutex_handle)
                except Exception:
                    pass
            mutex_handle, already_running = _acquire_single_instance_mutex(allow_multi=args.allow_multi)
        if already_running:
            _focus_existing_window()
            if IS_WIN and mutex_handle:
                try:
                    ctypes.windll.kernel32.CloseHandle(mutex_handle)
                except Exception:
                    pass
            sys.exit(0)

    wv_profile = os.path.join(arc.CACHE, "webview2")
    os.makedirs(wv_profile, exist_ok=True)

    if not _is_webview2_installed():
        _run_browser_fallback(args, runtime_json, mutex_handle)
        sys.exit(0)

    window_state_path = os.path.join(arc.CONFIG_DIR, WINDOW_STATE_FILENAME)
    work_areas = _get_monitor_work_areas()
    saved_state = _load_window_state(window_state_path)
    geom = _resolve_window_geometry(saved_state, work_areas)

    state = {
        "server": None,
        "server_thread": None,
        "closing": False,
        "url": "",
        "backend_ready": False,
        "startup_error": "",
        "last_bounds": {
            "x": geom["x"],
            "y": geom["y"],
            "width": geom["width"],
            "height": geom["height"],
        },
        "state_saved": False,
    }

    splash_path = _resolve_splash_path()
    splash_bytes = b""
    if splash_path:
        try:
            with open(splash_path, "r", encoding="utf-8") as sf:
                splash_bytes = _build_hosted_splash_html(sf.read())
        except Exception:
            splash_bytes = b""
    if not splash_bytes:
        fallback_script = (
            "<script>(function poll(){fetch('/__startup_ready__',{cache:'no-store'})"
            ".then(function(r){return r.json();})"
            ".then(function(d){if(d&&d.error){window.location.replace('/__startup_error__');}"
            "else if(d&&d.ready){window.location.replace('/');}"
            "else{setTimeout(poll,150);}})"
            ".catch(function(){setTimeout(poll,200);});})();</script></body>"
        )
        splash_bytes = _splash_html().replace("</body>", fallback_script).encode("utf-8")

    def _wsgi_app(environ, start_response):
        path = environ.get("PATH_INFO") or "/"
        if path == "/__startup_splash__":
            start_response(
                "200 OK",
                [
                    ("Content-Type", "text/html; charset=utf-8"),
                    ("Content-Length", str(len(splash_bytes))),
                    ("Cache-Control", "no-store"),
                ],
            )
            return [splash_bytes]
        if path == "/__startup_ready__":
            payload = json.dumps({
                "ready": bool(state["backend_ready"]),
                "error": str(state["startup_error"] or ""),
            }).encode("utf-8")
            start_response(
                "200 OK",
                [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(payload))),
                    ("Cache-Control", "no-store"),
                ],
            )
            return [payload]
        if path == "/__startup_error__":
            err_msg = str(state["startup_error"] or "Unknown startup error")
            err_bytes = _splash_html("Startup failed — see error below.", err_msg).encode("utf-8")
            start_response(
                "200 OK",
                [
                    ("Content-Type", "text/html; charset=utf-8"),
                    ("Content-Length", str(len(err_bytes))),
                    ("Cache-Control", "no-store"),
                ],
            )
            return [err_bytes]
        if not state["backend_ready"]:
            if path == "/favicon.ico":
                start_response("204 No Content", [("Content-Length", "0")])
                return [b""]
            if path.startswith("/api/"):
                payload = json.dumps({
                    "ready": False,
                    "error": str(state["startup_error"] or ""),
                }).encode("utf-8")
                start_response(
                    "503 Service Unavailable",
                    [
                        ("Content-Type", "application/json; charset=utf-8"),
                        ("Content-Length", str(len(payload))),
                        ("Cache-Control", "no-store"),
                    ],
                )
                return [payload]
            start_response(
                "302 Found",
                [
                    ("Location", "/__startup_splash__"),
                    ("Content-Length", "0"),
                    ("Cache-Control", "no-store"),
                ],
            )
            return [b""]
        return arc.app(environ, start_response)

    srv = make_server("127.0.0.1", int(args.port), _wsgi_app, threaded=True)
    actual_port = int(srv.server_port)
    url = f"http://127.0.0.1:{actual_port}/"
    splash_url = f"http://127.0.0.1:{actual_port}/__startup_splash__"
    state["server"] = srv
    state["url"] = url
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    state["server_thread"] = srv_thread
    srv_thread.start()

    window = webview.create_window(
        title=WINDOW_TITLE,
        url=splash_url,
        width=geom["width"],
        height=geom["height"],
        x=geom["x"],
        y=geom["y"],
        min_size=(geom["min_width"], geom["min_height"]),
        resizable=True,
        maximized=False,
        minimized=False,
        fullscreen=False,
        background_color=SPLASH_BG_COLOR,
        text_select=True,
    )

    def _update_tracked_bounds():
        bounds = _capture_normal_bounds(window, allow_restore_bounds=False)
        if bounds is not None:
            state["last_bounds"] = bounds

    def _on_shown():
        _apply_win32_window_polish(_get_window_hwnd(window))
        _update_tracked_bounds()

    def _on_moved(*_args):
        _update_tracked_bounds()

    def _on_resized(*_args):
        _update_tracked_bounds()

    def _bootstrap_backend():
        try:
            arc.init_backend(out_arg=args.out, logo_arg=args.logo, allow_any_url=args.allow_any_url)
            if state["closing"]:
                return

            ws_mode = "portable" if (arc.is_frozen() and arc.is_portable_mode()) else ("installed" if arc.is_frozen() else "source")
            state["backend_ready"] = True
            _write_runtime_info(runtime_json, {
                "pid": os.getpid(),
                "port": actual_port,
                "url": url,
                "version": arc.APP_VERSION,
                "mode": ws_mode,
                "base_dir": arc.BASE,
                "out_dir": arc.OUT,
                "qsv_ok": bool(arc.QSV_OK),
                "dyn_ok": bool(arc.DYN_OK),
                "logo": os.path.abspath(arc.LOGO),
                "ffmpeg": arc.FFMPEG_VER,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        except Exception as exc:
            state["startup_error"] = str(exc)

    def _on_closing():
        state["closing"] = True
        try:
            final_bounds = _capture_normal_bounds(window, allow_restore_bounds=True) or state.get("last_bounds")
            _save_window_state(window_state_path, final_bounds)
            state["state_saved"] = True
        except Exception:
            pass
        try:
            arc.S["cancel"] = True
            arc.kill_all()
        except Exception:
            pass

    window.events.shown += _on_shown
    window.events.moved += _on_moved
    window.events.resized += _on_resized
    window.events.closing += _on_closing
    threading.Thread(target=_bootstrap_backend, daemon=True).start()

    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.start(
            gui="edgechromium",
            storage_path=wv_profile,
            private_mode=False,
            debug=False,
        )
    finally:
        state["closing"] = True
        if not state["state_saved"] and state.get("last_bounds"):
            try:
                _save_window_state(window_state_path, state["last_bounds"])
            except Exception:
                pass
        _remove_file_quiet(runtime_json)
        arc.shutdown_backend()
        srv = state.get("server")
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if IS_WIN and mutex_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(mutex_handle)
            except Exception:
                pass
        # Guard against lingering non-daemon threads in C libraries keeping process alive after UI closes
        threading.Timer(2.0, lambda: os._exit(0)).start()


def main() -> None:
    try:
        _run_desktop_app()
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback
        tb = traceback.format_exc()
        try:
            log_dir = arc.LOGS or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "ReelvynARC", "logs")
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "desktop_crash.log"), "a", encoding="utf-8") as cf:
                cf.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Fatal startup error:\n{tb}\n")
        except Exception:
            pass
        if IS_WIN:
            try:
                ctypes.windll.user32.MessageBoxW(
                    None,
                    f"Reelvyn ARC could not start:\n{exc}\n\nDetails saved to logs\\desktop_crash.log.",
                    WINDOW_TITLE,
                    0x10,
                )
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
