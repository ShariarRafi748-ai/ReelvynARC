"""Isolated Google Drive OAuth 2.0 (PKCE Desktop) & Resumable Upload v3 client (stdlib only)."""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import re
import secrets
import shutil
import string
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"


class GDriveError(Exception):
    """Sanitized Google Drive error (never leaks OAuth secrets or bearer tokens)."""

    def __init__(self, kind: str, status_code: int, safe_message: str):
        super().__init__(safe_message)
        self.kind = kind
        self.status_code = status_code
        self.safe_message = safe_message


class CancelledUpload(Exception):
    pass


def _open_url(req: urllib.request.Request, timeout: float = 45.0):
    host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _scrub(text: str, *secrets_to_hide: str) -> str:
    msg = str(text or "")
    for s in secrets_to_hide:
        if s:
            msg = msg.replace(str(s), "[REDACTED]")
    msg = re.sub(r"ya29\.[0-9A-Za-z\-_.]+", "[REDACTED]", msg)
    return msg


def extract_folder_id(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    m = re.search(r"/folders/([A-Za-z0-9_-]{8,})", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{8,128}", s):
        return s
    raise ValueError("Invalid Google Drive Folder ID or URL.")


def parse_client_json(raw_text: str) -> tuple[str, str]:
    try:
        obj = json.loads(str(raw_text or "").strip())
    except Exception as exc:
        raise ValueError(f"Invalid Google OAuth JSON file: {exc}")
    if not isinstance(obj, dict):
        raise ValueError("OAuth JSON must be an object.")
    sec = obj.get("installed") or obj.get("web") or obj
    if not isinstance(sec, dict):
        raise ValueError("OAuth JSON missing 'installed' or 'web' credentials block.")
    cid = str(sec.get("client_id") or "").strip()
    csec = str(sec.get("client_secret") or "").strip()
    if not cid:
        raise ValueError("OAuth JSON missing client_id.")
    return cid, csec


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict | None = None,
    body_bytes: bytes | None = None,
    timeout: float = 30.0,
    secrets_list: tuple[str, ...] = (),
) -> tuple[int, dict, dict]:
    hdrs = {"User-Agent": "ReelvynARC/1.1.0"}
    if headers:
        hdrs.update(headers)
    attempts = 3 if method in ("GET", "POST") else 1
    last_err = None
    for att in range(attempts):
        req = urllib.request.Request(url, data=body_bytes, headers=hdrs, method=method)
        try:
            with _open_url(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
                try:
                    parsed = json.loads(raw) if raw.strip() else {}
                except ValueError:
                    raise GDriveError("api", int(getattr(resp, "status", 502)), f"Unexpected non-JSON response from Drive API: {_scrub(raw[-180:], *secrets_list)}")
                return resp.status, parsed, dict(resp.headers.items())
        except urllib.error.HTTPError as he:
            raw = he.read().decode("utf-8", errors="ignore")
            try:
                err_j = json.loads(raw)
            except Exception:
                err_j = {}
            msg = (
                (err_j.get("error") or {}).get("message")
                if isinstance(err_j.get("error"), dict)
                else err_j.get("error_description") or err_j.get("error") or raw[-220:]
            )
            msg = _scrub(msg or f"HTTP {he.code}", *secrets_list)
            if he.code in (429, 500, 502, 503, 504) and att < attempts - 1:
                time.sleep(0.8 * (att + 1))
                continue
            kind = "auth" if he.code in (401, 403) else ("quota" if he.code == 429 else "api")
            raise GDriveError(kind, int(he.code), f"Google Drive error ({he.code}): {msg}")
        except urllib.error.URLError as ue:
            last_err = _scrub(str(ue.reason), *secrets_list)
            if att < attempts - 1:
                time.sleep(0.8 * (att + 1))
                continue
            raise GDriveError("network", 0, f"Network error talking to Google Drive: {last_err}")
        except TimeoutError:
            if att < attempts - 1:
                time.sleep(0.8 * (att + 1))
                continue
            raise GDriveError("network", 0, "Request to Google Drive timed out.")
    raise GDriveError("network", 0, str(last_err or "Google Drive request failed."))


def fetch_user_info(access_token: str) -> dict:
    try:
        _, j, _ = _http_json(
            f"{DRIVE_API_BASE}/about?fields=user(displayName,emailAddress)",
            method="GET",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15.0,
            secrets_list=(access_token,),
        )
        u = j.get("user") or {}
        return {
            "account_name": str(u.get("displayName") or "").strip(),
            "account_email": str(u.get("emailAddress") or "").strip(),
        }
    except Exception:
        return {"account_name": "", "account_email": ""}


def exchange_auth_code(client_id: str, client_secret: str, code: str, redirect_uri: str, code_verifier: str) -> dict:
    params = {
        "client_id": client_id,
        "code": code,
        "code_verifier": code_verifier,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
    }
    if client_secret:
        params["client_secret"] = client_secret
    data = urllib.parse.urlencode(params).encode("utf-8")
    _, j, _ = _http_json(
        TOKEN_URL,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body_bytes=data,
        timeout=25.0,
        secrets_list=(client_secret,),
    )
    tok = str(j.get("access_token") or "").strip()
    if not tok:
        raise GDriveError("auth", 400, "OAuth token exchange returned no access_token.")
    exp = time.time() + float(j.get("expires_in") or 3600)
    info = fetch_user_info(tok)
    return {
        "access_token": tok,
        "refresh_token": str(j.get("refresh_token") or "").strip(),
        "expires_at": exp,
        "token_type": str(j.get("token_type") or "Bearer"),
        "account_email": info["account_email"],
        "account_name": info["account_name"],
    }


def refresh_access_token(client_id: str, client_secret: str, refresh_token: str) -> dict:
    if not client_id or not refresh_token:
        raise GDriveError("auth", 401, "Missing Google Drive refresh token — reconnect your account.")
    params = {
        "client_id": client_id,
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }
    if client_secret:
        params["client_secret"] = client_secret
    data = urllib.parse.urlencode(params).encode("utf-8")
    _, j, _ = _http_json(
        TOKEN_URL,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body_bytes=data,
        timeout=25.0,
        secrets_list=(client_secret, refresh_token),
    )
    tok = str(j.get("access_token") or "").strip()
    if not tok:
        raise GDriveError("auth", 401, "Google token refresh returned no access_token — reconnect Drive.")
    exp = time.time() + float(j.get("expires_in") or 3600)
    return {
        "access_token": tok,
        "refresh_token": str(j.get("refresh_token") or refresh_token).strip(),
        "expires_at": exp,
    }


def ensure_valid_token(creds: dict, save_cb=None) -> str:
    tok = str(creds.get("access_token") or "").strip()
    ref = str(creds.get("refresh_token") or "").strip()
    cid = str(creds.get("client_id") or "").strip()
    csec = str(creds.get("client_secret") or "").strip()
    exp = float(creds.get("expires_at") or 0.0)
    if tok and (exp == 0.0 or time.time() < exp - 90.0):
        return tok
    if not ref:
        if tok:
            return tok
        raise GDriveError("auth", 401, "Google Drive is not connected.")
    refreshed = refresh_access_token(cid, csec, ref)
    if save_cb:
        save_cb(refreshed)
    return refreshed["access_token"]


def run_oauth_loopback(
    client_id: str,
    client_secret: str = "",
    timeout_sec: float = 180.0,
    open_browser: bool = True,
    on_url=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Runs OAuth 2.0 Desktop PKCE authorization via a temporary localhost callback server."""
    if not client_id:
        raise GDriveError("auth", 400, "Save your Google OAuth Client ID first.")

    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(24)

    result = {"code": None, "error": None}
    done_ev = threading.Event()

    class _CbHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path not in ("/", "/callback"):
                self.send_response(404)
                self.end_headers()
                return
            qs = urllib.parse.parse_qs(parsed.query)
            err = (qs.get("error") or [None])[0]
            st_got = (qs.get("state") or [None])[0]
            code = (qs.get("code") or [None])[0]
            if st_got != state:
                result["error"] = "OAuth state mismatch."
                html = "<h2>Authorization rejected (state mismatch).</h2><p>Return to Reelvyn ARC and try again.</p>"
            elif err:
                result["error"] = f"Google sign-in declined ({err})."
                html = f"<h2>Sign-in cancelled ({err}).</h2><p>You may close this window and return to Reelvyn ARC.</p>"
            elif code:
                result["code"] = code
                html = "<h2>Google Drive Connected to Reelvyn ARC</h2><p>You can close this browser tab and return to the app.</p>"
            else:
                result["error"] = "Missing authorization code."
                html = "<h2>Missing authorization code.</h2>"
            body_b = f"<!doctype html><html><body style='font-family:Segoe UI,sans-serif;background:#0b1120;color:#e2e8f0;padding:40px;text-align:center'>{html}</body></html>".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body_b)))
            self.end_headers()
            self.wfile.write(body_b)
            done_ev.set()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CbHandler)
    srv.timeout = 0.5
    redirect_uri = f"http://127.0.0.1:{srv.server_port}/callback"
    q = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": DRIVE_SCOPE,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    })
    auth_url = f"{AUTH_URL}?{q}"
    if on_url:
        on_url(auth_url)

    def _serve():
        t_start = time.time()
        while not done_ev.is_set():
            if cancel_event and cancel_event.is_set():
                result["error"] = "Sign-in cancelled."
                done_ev.set()
                break
            if time.time() - t_start > timeout_sec:
                result["error"] = "Timed out waiting for Google sign-in."
                done_ev.set()
                break
            srv.handle_request()

    thr = threading.Thread(target=_serve, daemon=True)
    thr.start()
    try:
        if open_browser:
            webbrowser.open(auth_url)
        done_ev.wait(timeout=timeout_sec + 2.0)
    finally:
        try:
            srv.server_close()
        except Exception:
            pass
        thr.join(timeout=2.0)

    if result["error"]:
        raise GDriveError("auth", 400, result["error"])
    if not result["code"]:
        raise GDriveError("auth", 408, "No OAuth authorization code received.")
    return exchange_auth_code(client_id, client_secret, result["code"], redirect_uri, verifier)


def ensure_drive_folder(access_token: str, folder_name: str, folder_id: str = "") -> str:
    hdrs = {"Authorization": f"Bearer {access_token}"}
    fid = extract_folder_id(folder_id) if folder_id else ""
    if fid:
        _, j, _ = _http_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(fid)}?fields=id,name,mimeType,trashed",
            method="GET",
            headers=hdrs,
            timeout=20.0,
            secrets_list=(access_token,),
        )
        if j.get("trashed"):
            raise GDriveError("folder", 404, "Specified Google Drive folder is in the trash.")
        return str(j["id"])

    fname = str(folder_name or "Reelvyn ARC Shorts").strip() or "Reelvyn ARC Shorts"
    esc_name = fname.replace("\\", "\\\\").replace("'", "\\'")
    q = f"mimeType='application/vnd.google-apps.folder' and name='{esc_name}' and trashed=false"
    _, j_list, _ = _http_json(
        f"{DRIVE_API_BASE}/files?q={urllib.parse.quote(q)}&fields=files(id,name)&pageSize=5",
        method="GET",
        headers=hdrs,
        timeout=20.0,
        secrets_list=(access_token,),
    )
    files = j_list.get("files") or []
    if files and files[0].get("id"):
        return str(files[0]["id"])

    meta = {"name": fname, "mimeType": "application/vnd.google-apps.folder"}
    _, j_cr, _ = _http_json(
        f"{DRIVE_API_BASE}/files?fields=id,name",
        method="POST",
        headers={**hdrs, "Content-Type": "application/json; charset=utf-8"},
        body_bytes=json.dumps(meta).encode("utf-8"),
        timeout=20.0,
        secrets_list=(access_token,),
    )
    if not j_cr.get("id"):
        raise GDriveError("folder", 500, "Could not create Google Drive destination folder.")
    return str(j_cr["id"])


def upload_file_resumable(
    access_token: str,
    file_path: str,
    mime_type: str,
    parent_folder_id: str = "",
    chunk_size: int = 4 * 1024 * 1024,
    progress_cb=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Streams a file to Google Drive via v3 resumable upload protocol with chunk progress & cancel support."""
    if not os.path.isfile(file_path):
        raise GDriveError("file", 404, f"File missing on disk: {os.path.basename(file_path)}")
    total_bytes = os.path.getsize(file_path)
    fname = os.path.basename(file_path)
    meta = {"name": fname}
    if parent_folder_id:
        meta["parents"] = [parent_folder_id]

    if cancel_event and cancel_event.is_set():
        raise CancelledUpload()

    init_url = f"{DRIVE_UPLOAD_BASE}/files?uploadType=resumable&fields=id,name,webViewLink,size"
    init_hdrs = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=utf-8",
        "X-Upload-Content-Type": mime_type,
        "X-Upload-Content-Length": str(total_bytes),
    }
    _, init_j, resp_hdrs = _http_json(
        init_url,
        method="POST",
        headers=init_hdrs,
        body_bytes=json.dumps(meta).encode("utf-8"),
        timeout=30.0,
        secrets_list=(access_token,),
    )
    loc = None
    for k, v in resp_hdrs.items():
        if k.lower() == "location":
            loc = v
            break
    if not loc:
        if init_j.get("id"):
            if progress_cb:
                progress_cb(100.0)
            return init_j
        raise GDriveError("upload", 500, "Google Drive resumable upload session returned no Location URI.")

    if total_bytes == 0:
        req = urllib.request.Request(loc, data=b"", headers={"Content-Length": "0", "Content-Type": mime_type}, method="PUT")
        with _open_url(req, timeout=30.0) as r:
            raw0 = r.read().decode("utf-8", errors="ignore")
            try:
                res = json.loads(raw0) if raw0.strip() else {}
            except ValueError:
                raise GDriveError("upload", 502, f"Unexpected non-JSON upload response: {_scrub(raw0[-160:], access_token)}")
        if progress_cb:
            progress_cb(100.0)
        return res

    csize = max(256 * 1024, int(chunk_size))
    offset = 0
    uploaded_obj = None
    with open(file_path, "rb") as f:
        while offset < total_bytes:
            if cancel_event and cancel_event.is_set():
                raise CancelledUpload()
            f.seek(offset)
            chunk = f.read(min(csize, total_bytes - offset))
            if not chunk:
                break
            end_byte = offset + len(chunk) - 1
            hdrs = {
                "Content-Length": str(len(chunk)),
                "Content-Type": mime_type,
                "Content-Range": f"bytes {offset}-{end_byte}/{total_bytes}",
            }
            for att in range(3):
                if cancel_event and cancel_event.is_set():
                    raise CancelledUpload()
                req = urllib.request.Request(loc, data=chunk, headers=hdrs, method="PUT")
                try:
                    with _open_url(req, timeout=120.0) as resp:
                        raw = resp.read().decode("utf-8", errors="ignore")
                        try:
                            uploaded_obj = json.loads(raw) if raw.strip() else {"id": fname, "name": fname}
                        except ValueError:
                            uploaded_obj = {"id": fname, "name": fname}
                        offset = end_byte + 1
                        break
                except urllib.error.HTTPError as he:
                    if he.code == 308:
                        offset = end_byte + 1
                        break
                    if he.code in (429, 500, 502, 503, 504) and att < 2:
                        time.sleep(0.8 * (att + 1))
                        continue
                    msg = _scrub(he.read().decode("utf-8", errors="ignore")[-200:], access_token)
                    raise GDriveError("upload", int(he.code), f"Upload chunk failed ({he.code}): {msg}")
                except urllib.error.URLError as ue:
                    if att < 2:
                        time.sleep(0.8 * (att + 1))
                        continue
                    raise GDriveError("network", 0, f"Upload interrupted: {ue.reason}")
            if progress_cb:
                progress_cb(min(99.5 if offset < total_bytes else 100.0, (offset / total_bytes) * 100.0))

    if not uploaded_obj or not uploaded_obj.get("id"):
        raise GDriveError("upload", 500, "Upload completed without file metadata from Google Drive.")
    if progress_cb:
        progress_cb(100.0)
    return {
        "id": str(uploaded_obj.get("id")),
        "name": str(uploaded_obj.get("name") or fname),
        "webViewLink": str(uploaded_obj.get("webViewLink") or f"https://drive.google.com/file/d/{uploaded_obj['id']}/view"),
        "size": uploaded_obj.get("size", total_bytes),
    }


def detect_local_gdrive_dirs() -> list[str]:
    """Detects mounted Windows Google Drive desktop sync folders ('My Drive' / 'Google Drive')."""
    cands: list[str] = []
    home = os.path.expanduser("~")
    for sub in ("My Drive", os.path.join("Google Drive", "My Drive"), "Google Drive"):
        cands.append(os.path.join(home, sub))
    if os.name == "nt":
        for drive_ch in string.ascii_uppercase[3:]:  # D..Z
            root = f"{drive_ch}:\\"
            if os.path.isdir(root):
                cands.append(os.path.join(root, "My Drive"))
                cands.append(os.path.join(root, "Google Drive", "My Drive"))
    out: list[str] = []
    seen = set()
    for p in cands:
        try:
            ap = os.path.abspath(p)
            low = ap.lower()
            if low in seen or not os.path.isdir(ap):
                continue
            seen.add(low)
            out.append(ap)
        except OSError:
            pass
    return out


def upload_file_to_sync_folder(
    file_path: str,
    dest_root: str,
    folder_name: str = "Reelvyn ARC Shorts",
    chunk_size: int = 2 * 1024 * 1024,
    progress_cb=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Free zero-setup Google Drive sync upload: atomically copies rendered files into the mounted
    Google Drive desktop sync folder with chunked progress and cancellation cleanup."""
    if not os.path.isfile(file_path):
        raise GDriveError("file", 404, f"File missing on disk: {os.path.basename(file_path)}")
    root_abs = os.path.abspath(str(dest_root or "").strip())
    if not root_abs or not os.path.isdir(root_abs):
        raise GDriveError("folder", 404, f"Google Drive sync folder does not exist: {dest_root}")
    if cancel_event and cancel_event.is_set():
        raise CancelledUpload()

    safe_sub = re.sub(r'[<>:"/\\|?*]+', "_", str(folder_name or "Reelvyn ARC Shorts").strip()).strip(" .") or "Reelvyn ARC Shorts"
    target_dir = os.path.abspath(os.path.join(root_abs, safe_sub))
    if os.path.commonpath([root_abs, target_dir]) != root_abs:
        target_dir = root_abs
    os.makedirs(target_dir, exist_ok=True)

    fname = os.path.basename(file_path)
    dst_path = os.path.join(target_dir, fname)
    tmp_path = f"{dst_path}.{threading.get_ident()}.{int(time.time() * 1000)}.tmp"
    total_bytes = os.path.getsize(file_path)
    csize = max(256 * 1024, int(chunk_size))
    copied = 0
    try:
        with open(file_path, "rb") as src_f, open(tmp_path, "wb") as dst_f:
            if total_bytes == 0:
                if progress_cb:
                    progress_cb(100.0)
            else:
                while True:
                    if cancel_event and cancel_event.is_set():
                        raise CancelledUpload()
                    buf = src_f.read(csize)
                    if not buf:
                        break
                    dst_f.write(buf)
                    copied += len(buf)
                    if progress_cb:
                        progress_cb(min(99.5 if copied < total_bytes else 100.0, (copied / total_bytes) * 100.0))
                dst_f.flush()
        os.replace(tmp_path, dst_path)
    except BaseException:
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    if progress_cb:
        progress_cb(100.0)
    return {
        "id": "",
        "name": fname,
        "local_path": dst_path,
        "webViewLink": "",
        "size": total_bytes,
    }
