"""Reelvyn ARC — 100% Free GitHub Releases Auto-Updater (stdlib only).

Checks `https://api.github.com/repos/<owner>/<repo>/releases/latest` for a newer version,
downloads the Windows installer (`ReelvynARC-Setup-*.exe`) or Portable archive in the background
with progress tracking, and launches a silent in-place update + automatic app relaunch when
the user clicks "Restart to Update ->".
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from urllib.parse import urlparse


REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
USER_AGENT = "ReelvynARC-Updater/1.1"


def normalize_repo(raw: str) -> str:
    """Accepts 'owner/repo' or 'https://github.com/owner/repo(.git)' and returns 'owner/repo' or ''."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if s.lower().startswith(("http://", "https://")):
        try:
            p = urlparse(s)
            parts = [x for x in (p.path or "").split("/") if x]
            if len(parts) >= 2:
                s = f"{parts[0]}/{parts[1]}"
        except Exception:
            return ""
    if s.endswith(".git"):
        s = s[:-4]
    s = s.strip("/")
    return s if REPO_RE.match(s) else ""


def parse_version(v: str) -> tuple[int, ...]:
    """Parses semver-like tag ('v1.2.3', '1.0.0') into a comparable int tuple."""
    s = str(v or "").strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", s)[:4]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def is_newer_version(latest: str, current: str) -> bool:
    return parse_version(latest) > parse_version(current)


def _opener_for_url(url: str) -> urllib.request.OpenerDirector:
    host = (urlparse(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def check_github_release(
    github_repo: str,
    current_version: str,
    api_base: str = "https://api.github.com",
    timeout: float = 12.0,
) -> dict:
    """Queries GitHub Releases latest endpoint and returns structured update metadata."""
    repo = normalize_repo(github_repo)
    if not repo:
        return {
            "ok": False,
            "status": "unconfigured",
            "update_available": False,
            "current_version": current_version,
            "message": "Set your GitHub repository (owner/repo) in Settings to enable auto-updates.",
        }

    url = f"{api_base.rstrip('/')}/repos/{repo}/releases/latest"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    try:
        opener = _opener_for_url(url)
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {
                "ok": False,
                "status": "error",
                "update_available": False,
                "current_version": current_version,
                "message": f"No published GitHub Release found for '{repo}' (HTTP 404).",
            }
        return {
            "ok": False,
            "status": "error",
            "update_available": False,
            "current_version": current_version,
            "message": f"GitHub release check failed (HTTP {exc.code}).",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "error",
            "update_available": False,
            "current_version": current_version,
            "message": f"Could not reach GitHub: {exc}",
        }

    tag = str(data.get("tag_name") or data.get("name") or "").strip()
    latest_ver = tag.lstrip("vV") or current_version
    release_url = str(data.get("html_url") or f"https://github.com/{repo}/releases/latest")
    release_notes = str(data.get("body") or "").strip()[:1200]

    installer_asset = None
    portable_asset = None
    for asset in (data.get("assets") or []):
        name = str(asset.get("name") or "")
        dl = str(asset.get("browser_download_url") or "")
        low = name.lower()
        if not dl:
            continue
        if low.endswith(".exe") and ("setup" in low or "installer" in low or "reelvyn" in low):
            if installer_asset is None or "setup" in low:
                installer_asset = asset
        elif low.endswith(".zip") and ("portable" in low or "reelvyn" in low):
            if portable_asset is None or "portable" in low:
                portable_asset = asset

    newer = is_newer_version(latest_ver, current_version)
    return {
        "ok": True,
        "status": "available" if newer else "up_to_date",
        "update_available": newer,
        "current_version": current_version,
        "latest_version": latest_ver,
        "tag_name": tag or f"v{latest_ver}",
        "release_url": release_url,
        "release_notes": release_notes,
        "installer_url": str(installer_asset.get("browser_download_url") or "") if installer_asset else "",
        "installer_name": str(installer_asset.get("name") or "") if installer_asset else "",
        "installer_size": int(installer_asset.get("size") or 0) if installer_asset else 0,
        "portable_url": str(portable_asset.get("browser_download_url") or "") if portable_asset else "",
        "portable_name": str(portable_asset.get("name") or "") if portable_asset else "",
        "portable_size": int(portable_asset.get("size") or 0) if portable_asset else 0,
        "message": (
            f"New version v{latest_ver} is available."
            if newer
            else f"You are up to date (v{current_version})."
        ),
    }


def download_update_asset(
    url: str,
    dest_path: str,
    progress_cb=None,
    cancel_event=None,
    timeout: float = 30.0,
) -> str:
    """Streams an update installer (.exe) or portable archive (.zip) atomically with progress."""
    if not url:
        raise ValueError("Empty update download URL.")
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    part_path = dest_path + ".part"
    if os.path.isfile(part_path):
        try:
            os.remove(part_path)
        except OSError:
            pass

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    opener = _opener_for_url(url)
    downloaded = 0
    total = 0
    try:
        last_net_err = None
        for att in range(2):
            downloaded = 0
            try:
                with opener.open(req, timeout=timeout) as resp:
                    total = int(resp.headers.get("Content-Length") or 0)
                    with open(part_path, "wb") as out:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise RuntimeError("Update download cancelled.")
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            downloaded += len(chunk)
                            if progress_cb:
                                pct = (100.0 * downloaded / total) if total > 0 else 0.0
                                progress_cb(round(min(99.9, pct), 1), downloaded, total)
                last_net_err = None
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_net_err = exc
                if att == 1:
                    raise
        if last_net_err is not None:
            raise last_net_err
        if downloaded < 64:
            raise RuntimeError("Downloaded update file is unexpectedly empty.")
        if total > 0 and downloaded < total:
            raise RuntimeError(f"Update download was truncated ({downloaded} < {total} bytes).")
        # Sanity-check binary signature (MZ for .exe, PK for .zip)
        with open(part_path, "rb") as vf:
            hdr = vf.read(2)
        low_dest = dest_path.lower()
        if low_dest.endswith(".exe") and hdr != b"MZ":
            raise RuntimeError("Downloaded installer is not a valid Windows executable.")
        if low_dest.endswith(".zip") and hdr != b"PK":
            raise RuntimeError("Downloaded portable archive is not a valid ZIP file.")

        os.replace(part_path, dest_path)
        if progress_cb:
            progress_cb(100.0, downloaded, downloaded)
        return dest_path
    except BaseException:
        if os.path.isfile(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        raise


def launch_installer_and_restart(installer_path: str, app_exe: str = "") -> None:
    """Spawns a detached Windows helper that waits for Reelvyn ARC to close, runs the Inno Setup
    installer silently in-place, and relaunches ReelvynARC.exe automatically."""
    if os.name != "nt":
        raise RuntimeError("Silent installer restart is supported on Windows only.")
    inst = os.path.abspath(installer_path)
    if not os.path.isfile(inst):
        raise FileNotFoundError(f"Downloaded installer not found: {inst}")

    relaunch = os.path.abspath(app_exe) if (app_exe and os.path.isfile(app_exe)) else ""
    ps_path = os.path.join(tempfile.gettempdir(), f"reelvyn_apply_update_{os.getpid()}.ps1")
    lines = [
        f"Wait-Process -Id {os.getpid()} -Timeout 20 -ErrorAction SilentlyContinue",
        "Start-Sleep -Milliseconds 600",
        f"$inst = '{inst.replace(chr(39), chr(39)*2)}'",
        "$p = Start-Process -FilePath $inst -ArgumentList '/SP-','/SILENT','/CLOSEAPPLICATIONS','/NORESTART' -PassThru -Wait",
    ]
    if relaunch:
        lines.append(f"$exe = '{relaunch.replace(chr(39), chr(39)*2)}'")
        lines.append("if (Test-Path $exe) { Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) }")
    lines.append(f"Remove-Item -Force -ErrorAction SilentlyContinue '{ps_path.replace(chr(39), chr(39)*2)}'")

    with open(ps_path, "w", encoding="utf-8") as f:
        f.write("\r\n".join(lines) + "\r\n")

    flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", ps_path],
        creationflags=flags,
        close_fds=True,
    )
