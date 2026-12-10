"""Official Gemini Interactions REST API client (stdlib only, zero extra packages)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
API_REVISION = "2026-05-20"

# Current recommended models per Gemini Interactions API docs (never includes deprecated 2.5/2.0/1.5).
RECOMMENDED_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

_EXCLUDED_SUBSTRINGS = (
    "gemini-2.5",
    "gemini-2.0",
    "gemini-1.5",
    "gemini-1.0",
    "bison",
    "gecko",
    "aqa",
    "embedding",
    "imagen",
    "veo",
    "tts",
    "live",
    "omni",
    "genie",
    "robotics",
    "computer-use",
)


class GeminiError(Exception):
    """Sanitized error raised for Gemini API failures (never contains the API key)."""

    def __init__(self, kind: str, status_code: int, safe_message: str):
        super().__init__(safe_message)
        self.kind = kind            # "auth" | "quota" | "model" | "network" | "bad_request" | "parse"
        self.status_code = status_code
        self.safe_message = safe_message


def _scrub_secret(text: str, api_key: str) -> str:
    msg = str(text or "")
    if api_key:
        msg = msg.replace(api_key, "[REDACTED]")
    msg = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "[REDACTED]", msg)
    return msg


def _is_compatible_model(model_name: str) -> bool:
    low = model_name.lower().strip()
    if not low.startswith("gemini-"):
        return False
    return not any(bad in low for bad in _EXCLUDED_SUBSTRINGS)


def _request_json(url: str, api_key: str, method: str = "GET", body: dict | None = None, timeout: float = 25.0):
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
        "Api-Revision": API_REVISION,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, (json.loads(raw) if raw.strip() else {}), resp_headers
    except urllib.error.HTTPError as e:
        raw_err = ""
        try:
            raw_err = e.read().decode("utf-8", "replace")
        except Exception:
            pass
        detail = ""
        try:
            err_json = json.loads(raw_err)
            detail = err_json.get("error", {}).get("message") or raw_err
        except Exception:
            detail = raw_err or str(e.reason)
        detail = _scrub_secret(detail, api_key)[:260]
        code = int(e.code)
        if code in (401, 403):
            raise GeminiError("auth", code, f"Authentication failed ({code}): {detail or 'Invalid or unauthorized API key.'}")
        if code == 429:
            raise GeminiError("quota", code, f"Quota or rate limit exceeded (429): {detail or 'Free-tier limit reached.'}")
        if code == 404:
            raise GeminiError("model", code, f"Model or endpoint not found (404): {detail}")
        if 400 <= code < 500:
            raise GeminiError("bad_request", code, f"Request rejected ({code}): {detail}")
        raise GeminiError("network", code, f"Gemini service error ({code}): {detail}")
    except urllib.error.URLError as e:
        raise GeminiError("network", 0, f"Network error connecting to Gemini API: {_scrub_secret(str(e.reason), api_key)[:200]}")
    except TimeoutError:
        raise GeminiError("network", 0, "Gemini API request timed out.")
    except Exception as e:
        raise GeminiError("network", 0, f"Gemini client error: {_scrub_secret(str(e), api_key)[:200]}")


def list_compatible_models(api_key: str = "") -> tuple[list[str], bool, str | None]:
    """Return (models_list, live_fetched, error_or_none). Excludes deprecated 2.5/2.0/1.5."""
    if not api_key or not api_key.strip():
        return list(RECOMMENDED_MODELS), False, None
    try:
        _, data, _ = _request_json(f"{BASE_URL}/models", api_key.strip(), method="GET", timeout=12.0)
        found = []
        for entry in data.get("models", []):
            name = str(entry.get("name", ""))
            if name.startswith("models/"):
                name = name[len("models/"):]
            methods = [str(m).lower() for m in entry.get("supportedGenerationMethods", [])]
            if _is_compatible_model(name) and (not methods or "generatecontent" in methods or "interactions" in methods):
                found.append(name)
        merged = []
        for m in RECOMMENDED_MODELS + sorted(found):
            if m not in merged and _is_compatible_model(m):
                merged.append(m)
        return merged or list(RECOMMENDED_MODELS), True, None
    except GeminiError as e:
        return list(RECOMMENDED_MODELS), False, e.safe_message


def _extract_response_text(resp: dict) -> str:
    if isinstance(resp.get("output_text"), str) and resp["output_text"].strip():
        return resp["output_text"].strip()
    parts = []
    for step in resp.get("steps", []) or []:
        if isinstance(step, dict):
            content = step.get("content") or step.get("outputs") or []
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
            if isinstance(step.get("text"), str):
                parts.append(step["text"])
    if not parts:
        for out in resp.get("outputs", []) or []:
            if isinstance(out, dict) and isinstance(out.get("text"), str):
                parts.append(out["text"])
    return "\n".join(parts).strip()


def test_connection(api_key: str, model: str = "gemini-4-hydrogen") -> dict:
    """Verify API key and selected model using a lightweight Gemini Interactions check."""
    key = str(api_key or "").strip()
    mdl = str(model or "gemini-4-hydrogen").strip()
    if not key:
        return {
            "ok": False,
            "status_code": 0,
            "model": mdl,
            "message": "Enter a Gemini API key first.",
            "quota_status": "unknown",
            "usage": {},
            "models": list(RECOMMENDED_MODELS),
        }
    models, live_ok, list_err = list_compatible_models(key)
    if list_err and "Authentication failed" in list_err:
        return {
            "ok": False,
            "status_code": 401,
            "model": mdl,
            "message": list_err,
            "quota_status": "auth_error",
            "usage": {},
            "models": models,
        }
    body = {
        "model": mdl,
        "input": "Reply with exactly: OK",
        "store": False,
        "generation_config": {"max_output_tokens": 16, "temperature": 0.0},
    }
    try:
        code, resp, hdrs = _request_json(f"{BASE_URL}/interactions", key, method="POST", body=body, timeout=20.0)
        usage = resp.get("usage") or {}
        reply = _extract_response_text(resp) or "OK"
        return {
            "ok": True,
            "status_code": code,
            "model": mdl,
            "message": f"Connected to {mdl} ({reply[:24]})",
            "quota_status": "healthy" if hdrs.get("x-ratelimit-remaining") is None else f"remaining: {hdrs.get('x-ratelimit-remaining')}",
            "usage": usage,
            "models": models,
            "live_models": live_ok,
        }
    except GeminiError as e:
        quota_hint = "rate_limited" if e.kind == "quota" else ("auth_error" if e.kind == "auth" else e.kind)
        return {
            "ok": False,
            "status_code": e.status_code,
            "model": mdl,
            "message": e.safe_message,
            "quota_status": quota_hint,
            "usage": {},
            "models": models,
        }


def analyze_candidates_gemini(
    api_key: str,
    model: str,
    candidates: list[dict],
    frames_by_idx: dict[int, list[bytes]],
    cache_dir: str,
    batch_size: int = 4,
    progress_cb=None,
    video_id: str = "",
) -> tuple[dict[int, dict], dict]:
    """
    Evaluate candidate stream moments using Gemini Interactions API.
    Sends ONLY chunked transcripts (with original timestamps) and up to 2 compact JPEG keyframes per clip.
    Never uploads full source video. Caches chunk responses on disk to prevent duplicate calls.
    """
    key = str(api_key or "").strip()
    if not key:
        raise GeminiError("auth", 401, "No Gemini API key configured.")
    os.makedirs(cache_dir, exist_ok=True)

    scores: dict[int, dict] = {}
    usage_tot = {"requests": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0}
    total_chunks = max(1, (len(candidates) + batch_size - 1) // batch_size)

    schema = {
        "type": "object",
        "properties": {
            "moments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "idx": {"type": "integer"},
                        "hook_title": {"type": "string"},
                        "hook_score": {"type": "number"},
                        "flow_score": {"type": "number"},
                        "value_score": {"type": "number"},
                        "coherence_score": {"type": "number"},
                        "entertainment_score": {"type": "number"},
                        "setup_payoff": {"type": "number"},
                        "category": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": [
                        "idx", "hook_title", "hook_score", "flow_score",
                        "value_score", "coherence_score", "entertainment_score",
                        "category", "reason",
                    ],
                },
            }
        },
        "required": ["moments"],
    }

    for chunk_no in range(total_chunks):
        chunk = candidates[chunk_no * batch_size : (chunk_no + 1) * batch_size]
        if progress_cb:
            progress_cb(chunk_no + 1, total_chunks)

        lines = [
            "You are an Opus Clip-caliber short-form video curator turning long videos into high-retention YouTube Shorts / Reels.",
            "Evaluate each numbered candidate across four Opus Clip pillars (0..25 each):",
            "1) hook_score (0..25): Do the FIRST 1-3 SECONDS immediately stop a scroller with intrigue, tension, comedy, or a bold premise?",
            "2) flow_score (0..25): Smooth, complete beginning-to-end pacing without abrupt dead air or mid-thought cuts.",
            "3) value_score (0..25): Genuine humor, surprise, emotional resonance, insight, or thrilling payoff worth rewatching.",
            "4) coherence_score (0..25): Completely SELF-CONTAINED and MEANINGFUL to a first-time viewer with ZERO prior context.",
            "Also provide hook_title (punchy 3-8 word viral headline capturing the hook), entertainment_score (0..40 overall), setup_payoff (0..10), category, and reason (concise 1-sentence breakdown).",
            "RUTHLESSLY PENALIZE fragmented/out-of-context movie cuts, unrelated scene jumps, mid-sentence fragments, boring filler chatter, or loud noise without narrative meaning: give them coherence_score <= 5, entertainment_score <= 8, setup_payoff <= 2.",
            "Respond strictly in JSON matching the schema. Keep timestamps and clip idx unchanged.",
            "",
        ]
        input_items = []
        hasher = hashlib.sha1()
        hasher.update(b"v2_opus_hook")
        hasher.update(model.encode("utf-8"))
        hasher.update(f"vid:{video_id}".encode("utf-8"))

        img_parts = []
        for idx_in_list, c in enumerate(chunk):
            cid = int(c.get("_cand_idx", chunk_no * batch_size + idx_in_list))
            ts0 = float(c.get("start", 0.0))
            ts1 = float(c.get("end", 0.0))
            tx = str(c.get("transcript", "") or "").strip()[:700]
            aud = float(c.get("audio_score", 0.0))
            vis = float(c.get("visual_score", 0.0))
            desc = (
                f"CLIP idx={cid} [{ts0:.1f}s - {ts1:.1f}s] (audio={aud:.1f}/25, visual={vis:.1f}/20):\n"
                f"Transcript: {tx or '[minimal speech / reaction moment]'}\n"
            )
            lines.append(desc)
            hasher.update(desc.encode("utf-8"))
            for jpeg_bytes in (frames_by_idx.get(cid) or [])[:2]:
                hasher.update(jpeg_bytes)
                img_parts.append((cid, base64.b64encode(jpeg_bytes).decode("ascii")))

        prompt_text = "\n".join(lines)
        cache_key = hasher.hexdigest()
        cache_path = os.path.join(cache_dir, f"{cache_key}.json")

        parsed = None
        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                usage_tot["cache_hits"] += 1
            except Exception:
                parsed = None

        if parsed is None:
            input_items.append({"type": "text", "text": prompt_text})
            for cid, b64 in img_parts:
                input_items.append({"type": "text", "text": f"Keyframe from CLIP idx={cid}:"})
                input_items.append({"type": "image", "data": b64, "mime_type": "image/jpeg"})

            body = {
                "model": model,
                "input": input_items,
                "store": False,
                "generation_config": {"temperature": 0.2, "max_output_tokens": 1100},
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
            }
            _, resp, _ = _request_json(f"{BASE_URL}/interactions", key, method="POST", body=body, timeout=45.0)
            usage_tot["requests"] += 1
            u = resp.get("usage") or {}
            usage_tot["input_tokens"] += int(u.get("total_input_tokens") or u.get("input_tokens") or 0)
            usage_tot["output_tokens"] += int(u.get("total_output_tokens") or u.get("output_tokens") or 0)

            txt = _extract_response_text(resp)
            if not txt:
                raise GeminiError("parse", 200, "Gemini returned an empty response.")
            try:
                parsed = json.loads(txt)
            except Exception:
                m = re.search(r"\{.*\}", txt, re.S)
                if not m:
                    raise GeminiError("parse", 200, "Gemini response was not valid JSON.")
                parsed = json.loads(m.group(0))

            try:
                tmp = f"{cache_path}.{time.time_ns()}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(parsed, f, ensure_ascii=False)
                os.replace(tmp, cache_path)
            except Exception:
                pass

        for item in (parsed.get("moments") or []):
            try:
                cid = int(item["idx"])
                sc = max(0.0, min(40.0, float(item.get("entertainment_score", 0.0))))
                sp = max(0.0, min(10.0, float(item.get("setup_payoff", 5.0))))
                hk = max(0.0, min(25.0, float(item.get("hook_score", sc * 0.625))))
                fl = max(0.0, min(25.0, float(item.get("flow_score", sc * 0.625))))
                vl = max(0.0, min(25.0, float(item.get("value_score", sc * 0.625))))
                ch = max(0.0, min(25.0, float(item.get("coherence_score", sc * 0.625))))
                ht = str(item.get("hook_title", "") or "").strip()[:72]
                cat = str(item.get("category", "") or "").strip()[:32]
                rsn = str(item.get("reason", "") or "").strip()[:160]
                scores[cid] = {
                    "gemini_score": round(sc, 2),
                    "setup_payoff": round(sp, 2),
                    "hook_score": round(hk, 2),
                    "flow_score": round(fl, 2),
                    "value_score": round(vl, 2),
                    "coherence_score": round(ch, 2),
                    "hook_title": ht,
                    "category": cat,
                    "reason": rsn,
                }
            except Exception:
                continue

    return scores, usage_tot
