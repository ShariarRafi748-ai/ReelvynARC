"""Persistent configuration & Windows DPAPI API key storage for Reelvyn ARC."""
from __future__ import annotations

import base64
import copy
import ctypes
import ctypes.wintypes
import json
import os
import threading
import time

IS_WIN = os.name == "nt"
_LOCK = threading.Lock()

DEFAULT_SETTINGS = {
    "branding": {
        "branding_mode": "reelvyn",  # "reelvyn" | "custom" | "none"
        "custom_logo_file": "",
        "logo_pos": "tr",            # "tr" | "tl" | "br" | "bl"
        "logo_w": 270,               # ~1.5x previous 180px default (80..420)
        "logo_opacity": 0.95,        # 0.15..1.0
        "logo_mx": 28,               # 8..120
        "logo_my": 28,               # 8..120
        "logo_contrast": False,      # pure transparent PNG by default (no dark backdrop pill)
    },
    "ai": {
        "ai_mode": "local",                  # "local" | "gemini" | "auto"
        "gemini_model": "gemini-4-hydrogen", # current recommended balanced model
        "auto_fallback": True,               # Auto Mode falls back to Local AI on error/quota
    },
    "layout": {
        "pos": "full",             # "full" (Full Gameplay No Crop default) | "sq" | "split" | "tl" | "tc"
        "pip_pos": "bl",           # "bl" | "br" | "tl" | "tr" | "custom"
        "pip_size": 320,           # 180..480 px
        "pip_x": -1,               # -1 = auto by pip_pos
        "pip_y": -1,               # -1 = auto by pip_pos
        "border": 5,               # 0..16 px
        "normal_zoom": 1.00,       # fixed static 1.00 (reaction zoom removed)
        "react_zoom": 1.00,        # fixed static 1.00 (reaction zoom removed)
        "ramp": 0.45,              # legacy field kept for settings compatibility
        "streamer_name": "",
        "caption_style": "bold_yellow",
        "resolution": "1080x1920",
        "multi_facecam_auto": True,
    },
    "chat": {
        "enabled": True,
        "pre_peak_window_sec": 20,
        "sensitivity": "medium",
        "_chat_first_v1_migrated": True,
    },
    "humor": {
        "clip_preset": "meme",        # "meme" (DEFAULT) | "highlights" | "clutch"
        "llm_judge_enabled": True,    # Local Qwen2.5-1.5B-Instruct Q4 (auto-fallback to MiniLM)
        "min_funny_score": 6,         # Reject < 6/10 in Meme / Funny preset
        "include_low_score": False,   # Do NOT export < 6/10 clips unless explicitly checked
        "analyse_from": "",           # Optional start offset (e.g. "01:00:00" or "3600")
        "analyse_to": "",             # Optional end offset (e.g. "04:00:00" or "14400")
    },
    "gdrive": {
        "enabled": True,
        "mode": "auto",               # "auto" | "sync" | "oauth"
        "sync_dir": "",
        "folder_name": "Reelvyn ARC Shorts",
        "folder_id": "",
        "include_srt": True,
        "account_email": "",
        "account_name": "",
    },
    "storage": {
        "last_save_dir": "",
    },
    "updates": {
        "auto_check": True,
        "auto_download": True,
        "github_repo": "ShariarRafi748-ai/ReelvynARC",
    },
    "onboarding": {
        "completed": False,
        "version": "1.1.0",
    },
}

_DEPRECATED_MODEL_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0")


def _atomic_write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{threading.get_ident()}.{time.time_ns()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            time.sleep(0.05 * (attempt + 1))


def _atomic_write_json(path: str, obj: dict) -> None:
    raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(path, raw)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    if not isinstance(override, dict):
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _sanitize_model(name: str) -> str:
    m = str(name or "").strip()
    if m.startswith("models/"):
        m = m[len("models/"):]
    low = m.lower()
    if not m or any(low.startswith(p) for p in _DEPRECATED_MODEL_PREFIXES):
        return DEFAULT_SETTINGS["ai"]["gemini_model"]
    return m


def _clamp_settings(cfg: dict) -> dict:
    out = _deep_merge(DEFAULT_SETTINGS, cfg)
    b = out["branding"]
    if b.get("branding_mode") not in ("reelvyn", "custom", "none"):
        b["branding_mode"] = "reelvyn"
    b["custom_logo_file"] = os.path.basename(str(b.get("custom_logo_file", "") or "")).strip()
    if b.get("logo_pos") not in ("tr", "tl", "br", "bl"):
        b["logo_pos"] = "tr"
    b["logo_w"] = int(max(80, min(420, int(b.get("logo_w", 270)))))
    b["logo_opacity"] = round(max(0.15, min(1.0, float(b.get("logo_opacity", 0.95)))), 2)
    b["logo_mx"] = int(max(8, min(120, int(b.get("logo_mx", 28)))))
    b["logo_my"] = int(max(8, min(120, int(b.get("logo_my", 28)))))
    b["logo_contrast"] = bool(b.get("logo_contrast", False))

    ai = out["ai"]
    if ai.get("ai_mode") not in ("local", "gemini", "auto"):
        ai["ai_mode"] = "local"
    ai["gemini_model"] = _sanitize_model(ai.get("gemini_model", ""))
    ai["auto_fallback"] = bool(ai.get("auto_fallback", True))

    lay = out["layout"]
    if lay.get("pos") not in ("full", "sq", "split", "tl", "tc"):
        lay["pos"] = "full"
    if lay.get("pip_pos") not in ("bl", "br", "tl", "tr", "custom"):
        lay["pip_pos"] = "bl"
    lay["pip_size"] = int(max(180, min(480, int(lay.get("pip_size", 320)))))
    lay["pip_x"] = int(lay.get("pip_x", -1))
    lay["pip_y"] = int(lay.get("pip_y", -1))
    lay["border"] = int(max(0, min(16, int(lay.get("border", 5)))))
    lay["normal_zoom"] = round(max(1.0, min(1.6, float(lay.get("normal_zoom", 1.0)))), 2)
    lay["react_zoom"] = round(max(lay["normal_zoom"], min(1.8, float(lay.get("react_zoom", 1.30)))), 2)
    lay["ramp"] = round(max(0.15, min(1.5, float(lay.get("ramp", 0.45)))), 2)
    lay["streamer_name"] = str(lay.get("streamer_name", "") or "")[:40]
    if lay.get("caption_style") not in ("bold_yellow", "neon_cyan", "clean_white", "streamer_pink"):
        lay["caption_style"] = "bold_yellow"
    if lay.get("resolution") not in ("1080x1920", "720x1280", "1080x1350", "1080x1080"):
        lay["resolution"] = "1080x1920"
    lay["multi_facecam_auto"] = bool(lay.get("multi_facecam_auto", True))

    chat = out["chat"]
    chat["enabled"] = bool(chat.get("enabled", True))
    chat["_chat_first_v1_migrated"] = bool(chat.get("_chat_first_v1_migrated", True))
    try:
        win_s = int(chat.get("pre_peak_window_sec", 20))
    except (TypeError, ValueError):
        win_s = 20
    chat["pre_peak_window_sec"] = max(5, min(60, win_s))
    if chat.get("sensitivity") not in ("low", "medium", "high"):
        chat["sensitivity"] = "medium"

    hum = out["humor"]
    if hum.get("clip_preset") not in ("meme", "highlights", "clutch"):
        hum["clip_preset"] = "meme"
    hum["llm_judge_enabled"] = bool(hum.get("llm_judge_enabled", True))
    try:
        mf = int(hum.get("min_funny_score", 6))
    except (TypeError, ValueError):
        mf = 6
    hum["min_funny_score"] = max(1, min(10, mf))
    hum["include_low_score"] = bool(hum.get("include_low_score", False))
    hum["analyse_from"] = str(hum.get("analyse_from", "") or "").strip()[:24]
    hum["analyse_to"] = str(hum.get("analyse_to", "") or "").strip()[:24]

    gd = out["gdrive"]
    gd["enabled"] = bool(gd.get("enabled", True))
    if gd.get("mode") not in ("auto", "sync", "oauth"):
        gd["mode"] = "auto"
    sdir = str(gd.get("sync_dir", "") or "").strip()
    gd["sync_dir"] = os.path.abspath(sdir) if sdir else ""
    gd["folder_name"] = str(gd.get("folder_name", "Reelvyn ARC Shorts") or "Reelvyn ARC Shorts").strip()[:80]
    gd["folder_id"] = str(gd.get("folder_id", "") or "").strip()[:160]
    gd["include_srt"] = bool(gd.get("include_srt", True))
    gd["account_email"] = str(gd.get("account_email", "") or "").strip()[:160]
    gd["account_name"] = str(gd.get("account_name", "") or "").strip()[:120]

    st = out["storage"]
    lsd = str(st.get("last_save_dir", "") or "").strip()
    st["last_save_dir"] = os.path.abspath(lsd) if lsd else ""

    upd = out["updates"]
    upd["auto_check"] = bool(upd.get("auto_check", True))
    upd["auto_download"] = bool(upd.get("auto_download", True))
    upd_repo = str(upd.get("github_repo", "") or "").strip()[:160]
    upd["github_repo"] = upd_repo or "ShariarRafi748-ai/ReelvynARC"

    ob = out["onboarding"]
    ob["completed"] = bool(ob.get("completed", False))
    ob["version"] = str(ob.get("version", "1.1.0") or "1.1.0")[:20]
    return out


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", ctypes.wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi_protect(raw: bytes) -> bytes:
    if not IS_WIN:
        return b"B64:" + base64.b64encode(raw)
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    out_blob = _DATA_BLOB()
    # CRYPTPROTECT_UI_FORBIDDEN = 0x1
    if not crypt32.CryptProtectData(ctypes.byref(in_blob), "ReelvynARC", None, None, None, 0x1, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(enc: bytes) -> bytes:
    if enc.startswith(b"B64:") and not IS_WIN:
        return base64.b64decode(enc[4:])
    if not IS_WIN:
        return b""
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(enc, len(enc))
    in_blob = _DATA_BLOB(len(enc), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    out_blob = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0x1, ctypes.byref(out_blob)):
        return b""
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


class ConfigStore:
    """Thread-safe persistent settings and DPAPI-encrypted API key vault."""

    def __init__(self, config_dir: str):
        self.config_dir = config_dir
        self.settings_path = os.path.join(config_dir, "settings.json")
        self.secret_path = os.path.join(config_dir, "secret.bin")
        self.gdrive_secret_path = os.path.join(config_dir, "gdrive_secret.bin")
        os.makedirs(self.config_dir, exist_ok=True)

    def load(self) -> dict:
        with _LOCK:
            if not os.path.isfile(self.settings_path):
                cfg = _clamp_settings({})
                _atomic_write_json(self.settings_path, cfg)
                return cfg
            try:
                with open(self.settings_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            except Exception:
                raw = {}
            cfg = _clamp_settings(raw)
            b_raw = raw.get("branding") if isinstance(raw, dict) else {}
            c_raw = raw.get("chat") if isinstance(raw, dict) else {}
            migrated = False
            if not isinstance(b_raw, dict) or not b_raw.get("_transparent_v2_migrated"):
                cfg["branding"]["logo_contrast"] = False
                cfg["branding"]["_transparent_v2_migrated"] = True
                migrated = True
            if not isinstance(c_raw, dict) or not c_raw.get("_chat_first_v1_migrated"):
                cfg["chat"]["enabled"] = True
                cfg["chat"]["_chat_first_v1_migrated"] = True
                migrated = True
            if migrated:
                try:
                    _atomic_write_json(self.settings_path, cfg)
                except Exception:
                    pass
            return cfg

    def save(self, cfg: dict) -> dict:
        with _LOCK:
            clean = _clamp_settings(cfg)
            _atomic_write_json(self.settings_path, clean)
            return clean

    def update_section(self, section: str, patch: dict) -> dict:
        with _LOCK:
            if os.path.isfile(self.settings_path):
                try:
                    with open(self.settings_path, "r", encoding="utf-8") as f:
                        cur = json.load(f)
                except Exception:
                    cur = {}
            else:
                cur = {}
            merged = _deep_merge(DEFAULT_SETTINGS, cur)
            if isinstance(patch, dict):
                merged[section] = _deep_merge(merged.get(section, {}), patch)
            clean = _clamp_settings(merged)
            _atomic_write_json(self.settings_path, clean)
            return clean

    def reset_branding(self) -> dict:
        return self.update_section("branding", copy.deepcopy(DEFAULT_SETTINGS["branding"]))

    def save_gemini_key(self, api_key: str) -> None:
        key = str(api_key or "").strip()
        if not key:
            raise ValueError("API key cannot be empty")
        enc = _dpapi_protect(key.encode("utf-8"))
        with _LOCK:
            _atomic_write_bytes(self.secret_path, enc)

    def load_gemini_key(self) -> str:
        with _LOCK:
            if not os.path.isfile(self.secret_path):
                return ""
            try:
                with open(self.secret_path, "rb") as f:
                    enc = f.read()
                if not enc:
                    return ""
                return _dpapi_unprotect(enc).decode("utf-8", "ignore").strip()
            except Exception:
                return ""

    def clear_gemini_key(self) -> None:
        with _LOCK:
            if os.path.isfile(self.secret_path):
                try:
                    os.remove(self.secret_path)
                except OSError:
                    pass

    def gemini_key_status(self) -> dict:
        key = self.load_gemini_key()
        if not key:
            return {"configured": False, "masked": ""}
        tail = key[-4:] if len(key) >= 4 else key
        return {"configured": True, "masked": f"••••{tail}"}

    def load_gdrive_creds(self) -> dict:
        with _LOCK:
            if not os.path.isfile(self.gdrive_secret_path):
                return {}
            try:
                with open(self.gdrive_secret_path, "rb") as f:
                    enc = f.read()
                if not enc:
                    return {}
                raw = _dpapi_unprotect(enc).decode("utf-8", "ignore").strip()
                obj = json.loads(raw) if raw else {}
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}

    def save_gdrive_creds(self, patch: dict) -> dict:
        with _LOCK:
            cur = {}
            if os.path.isfile(self.gdrive_secret_path):
                try:
                    with open(self.gdrive_secret_path, "rb") as f:
                        enc = f.read()
                    raw = _dpapi_unprotect(enc).decode("utf-8", "ignore").strip() if enc else ""
                    if raw:
                        obj = json.loads(raw)
                        if isinstance(obj, dict):
                            cur = obj
                except Exception:
                    cur = {}
            for k in ("client_id", "client_secret", "access_token", "refresh_token", "expires_at"):
                if k in patch and patch[k] is not None:
                    cur[k] = patch[k]
            enc_out = _dpapi_protect(json.dumps(cur).encode("utf-8"))
            _atomic_write_bytes(self.gdrive_secret_path, enc_out)
            return cur

    def clear_gdrive_tokens(self, clear_all: bool = False) -> None:
        with _LOCK:
            if clear_all:
                if os.path.isfile(self.gdrive_secret_path):
                    try:
                        os.remove(self.gdrive_secret_path)
                    except OSError:
                        pass
                return
        cur = self.load_gdrive_creds()
        for k in ("access_token", "refresh_token", "expires_at"):
            cur.pop(k, None)
        if cur.get("client_id") or cur.get("client_secret"):
            enc_out = _dpapi_protect(json.dumps(cur).encode("utf-8"))
            with _LOCK:
                _atomic_write_bytes(self.gdrive_secret_path, enc_out)
        else:
            with _LOCK:
                if os.path.isfile(self.gdrive_secret_path):
                    try:
                        os.remove(self.gdrive_secret_path)
                    except OSError:
                        pass

    def gdrive_status(self) -> dict:
        creds = self.load_gdrive_creds()
        cid = str(creds.get("client_id") or "").strip()
        tok = str(creds.get("access_token") or "").strip()
        ref = str(creds.get("refresh_token") or "").strip()
        masked = f"••••{cid[-8:]}" if len(cid) > 8 else ("configured" if cid else "")
        return {
            "configured": bool(cid),
            "connected": bool(cid and (tok or ref)),
            "client_id_masked": masked,
        }

    def save_updates(self, patch: dict) -> dict:
        clean_patch = {}
        if "auto_check" in patch:
            clean_patch["auto_check"] = bool(patch["auto_check"])
        if "auto_download" in patch:
            clean_patch["auto_download"] = bool(patch["auto_download"])
        if "github_repo" in patch and patch["github_repo"] is not None:
            clean_patch["github_repo"] = str(patch["github_repo"]).strip()[:160]
        cfg = self.update_section("updates", clean_patch)
        return copy.deepcopy(cfg.get("updates", DEFAULT_SETTINGS["updates"]))
