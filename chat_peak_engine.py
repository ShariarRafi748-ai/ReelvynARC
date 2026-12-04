"""Isolated YouTube Live Chat Replay retrieval and pre-peak excitement analysis for Reelvyn ARC."""
from __future__ import annotations

import collections
import json
import math
import os
import re
import subprocess
import time
import uuid

import numpy as np

UNICODE_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
CHAT_HYPE_RE = re.compile(
    r"\b(no way|omg|oh my god|what|wtf|bro|clip it|clip|w|l|gg|clutch|insane|crazy|goat|pog|poggers|"
    r"ayo|wait|sheesh|fire|yo|holy|dead|rip|lets go|let's go|massive|cinema|peak|nah|aint no way|ain't no way)\b",
    re.I,
)
CHAT_LAUGH_RE = re.compile(r"\b(lmao+|lmfao+|lol+|kekw|lul+|haha+|ahahaha+|rofl|omfg)\b", re.I)
ELONG_RE = re.compile(r"(.)\1{2,}", re.I)

SENSITIVITY_PRESETS = {
    "low": {"ratio_thresh": 2.8, "z_thresh": 3.5, "min_win_msgs": 11, "min_batch_msgs": 18, "scale": 0.90},
    "medium": {"ratio_thresh": 2.1, "z_thresh": 2.6, "min_win_msgs": 7, "min_batch_msgs": 12, "scale": 1.00},
    "high": {"ratio_thresh": 1.65, "z_thresh": 1.9, "min_win_msgs": 4, "min_batch_msgs": 8, "scale": 1.12},
}


def _rolling_median_1d(arr: np.ndarray, half_win: int) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return arr
    w = min(n, max(3, 2 * half_win + 1))
    if w % 2 == 0:
        w -= 1
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    step = 4 if n > 1200 else 1
    views = np.lib.stride_tricks.sliding_window_view(padded, w)[::step]
    meds = np.median(views, axis=-1)
    if step == 1:
        return meds.astype(np.float32)
    idx_sub = np.arange(0, n, step)
    return np.interp(np.arange(n), idx_sub, meds).astype(np.float32)


def _extract_renderer_msg(renderer: dict, is_paid: bool = False) -> tuple[str, int, bool]:
    parts: list[str] = []
    emoji_cnt = 0
    msg_obj = renderer.get("message") or renderer.get("headerSubtext") or {}
    for run in (msg_obj.get("runs") or []):
        if not isinstance(run, dict):
            continue
        if "text" in run:
            t = str(run.get("text") or "")
            if t:
                parts.append(t)
                emoji_cnt += len(UNICODE_EMOJI_RE.findall(t))
        elif "emoji" in run:
            em = run.get("emoji") or {}
            scs = em.get("shortcuts") or []
            tok = str(scs[0] if scs else (em.get("emojiId") or "")).strip()
            if tok:
                parts.append(f" {tok} ")
            emoji_cnt += 1
    text = re.sub(r"\s+", " ", "".join(parts)).strip()[:180]
    if is_paid and not text:
        amt = str((renderer.get("purchaseAmountText") or {}).get("simpleText") or "").strip()
        if amt:
            text = amt
    return text, emoji_cnt, is_paid


def _parse_live_chat_ndjson(ndjson_path: str, check_cancel_fn=None) -> list[dict]:
    """Stream-parses yt-dlp .live_chat.json NDJSON into compact sorted timestamped records."""
    messages: list[dict] = []
    with open(ndjson_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_no, raw_line in enumerate(f, 1):
            if check_cancel_fn and (line_no % 2000 == 0):
                check_cancel_fn()
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            rcia = obj.get("replayChatItemAction")
            if not isinstance(rcia, dict):
                continue
            off_raw = rcia.get("videoOffsetTimeMsec")
            if off_raw is None:
                continue
            try:
                t_sec = float(off_raw) / 1000.0
            except (TypeError, ValueError):
                continue
            if t_sec < 0.0:
                continue
            for act in (rcia.get("actions") or []):
                if not isinstance(act, dict):
                    continue
                add = act.get("addChatItemAction")
                if not isinstance(add, dict):
                    continue
                item = add.get("item")
                if not isinstance(item, dict):
                    continue
                if "liveChatTextMessageRenderer" in item:
                    txt, em_cnt, paid = _extract_renderer_msg(item["liveChatTextMessageRenderer"], is_paid=False)
                elif "liveChatPaidMessageRenderer" in item:
                    txt, em_cnt, paid = _extract_renderer_msg(item["liveChatPaidMessageRenderer"], is_paid=True)
                elif "liveChatPaidStickerRenderer" in item:
                    em_cnt, paid, txt = 1, True, "[Super Sticker]"
                elif "liveChatMembershipItemRenderer" in item:
                    txt, em_cnt, paid = _extract_renderer_msg(item["liveChatMembershipItemRenderer"], is_paid=False)
                else:
                    continue
                if not txt and em_cnt == 0 and not paid:
                    continue
                messages.append({
                    "t": round(t_sec, 2),
                    "text": txt,
                    "emojis": int(em_cnt),
                    "paid": bool(paid),
                })
    messages.sort(key=lambda m: m["t"])
    return messages


def fetch_live_chat_replay(
    src: str,
    canonical_id: str,
    video_id: str,
    has_live_chat: bool,
    sess_dir: str,
    ytdlp_cmd_fn,
    popen_fn,
    kill_tree_fn,
    untrack_fn,
    check_cancel_fn,
    log_fn=None,
    timeout_sec: float = 180.0,
) -> dict:
    """Retrieves and parses timestamped YouTube Live Chat Replay into `<sess_dir>/chat_replay.json`
    strictly bound to `canonical_id` and `video_id`. Never fabricates data."""
    os.makedirs(sess_dir, exist_ok=True)
    cache_path = os.path.join(sess_dir, "chat_replay.json")
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                isinstance(cached, dict)
                and cached.get("canonical_id") == canonical_id
                and cached.get("video_id") == video_id
                and isinstance(cached.get("messages"), list)
            ):
                if cached.get("status") == "ok" and cached.get("messages"):
                    if log_fn:
                        log_fn(f"  Resumed cached Live Chat Replay ({len(cached['messages'])} timestamped messages).")
                    return cached
                if not has_live_chat and cached.get("status") == "unavailable":
                    return cached
        except Exception:
            pass

    if not has_live_chat:
        msg = "Live Chat Replay is disabled or unavailable for this video — using audio and video analysis."
        res = {
            "canonical_id": canonical_id,
            "video_id": video_id,
            "status": "unavailable",
            "status_message": msg,
            "message_count": 0,
            "messages": [],
        }
        return res

    dl_tag = f"chatdl_{video_id}_{uuid.uuid4().hex[:8]}"
    out_tmpl = os.path.join(sess_dir, f"{dl_tag}.%(ext)s")
    cmd = [
        *ytdlp_cmd_fn(),
        "-q",
        "--no-playlist",
        "--skip-download",
        "--write-subs",
        "--sub-langs",
        "live_chat",
        "-o",
        out_tmpl,
        src,
    ]

    proc = None
    stderr_txt = ""
    try:
        proc = popen_fn(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t0 = time.time()
        while True:
            try:
                _, err_b = proc.communicate(timeout=0.35)
                stderr_txt = (err_b or b"").decode("utf-8", errors="ignore").strip()
                break
            except subprocess.TimeoutExpired:
                check_cancel_fn()
                if time.time() - t0 > timeout_sec:
                    kill_tree_fn(proc)
                    return {
                        "canonical_id": canonical_id,
                        "video_id": video_id,
                        "status": "unavailable",
                        "status_message": "Live Chat Replay retrieval timed out — continuing with audio and video analysis.",
                        "message_count": 0,
                        "messages": [],
                    }
        check_cancel_fn()

        chat_file = None
        for fn in os.listdir(sess_dir):
            if fn.startswith(dl_tag) and fn.endswith(".live_chat.json"):
                chat_file = os.path.join(sess_dir, fn)
                break

        if not chat_file or not os.path.isfile(chat_file) or os.path.getsize(chat_file) < 4:
            detail = f" ({stderr_txt[-120:]})" if (proc.returncode and stderr_txt) else ""
            return {
                "canonical_id": canonical_id,
                "video_id": video_id,
                "status": "unavailable",
                "status_message": f"Live Chat Replay unavailable or empty{detail} — continuing with audio and video analysis.",
                "message_count": 0,
                "messages": [],
            }

        messages = _parse_live_chat_ndjson(chat_file, check_cancel_fn=check_cancel_fn)
        check_cancel_fn()
        if not messages:
            return {
                "canonical_id": canonical_id,
                "video_id": video_id,
                "status": "low_activity",
                "status_message": "Live Chat Replay contained 0 timestamped viewer messages — continuing with audio and video analysis.",
                "message_count": 0,
                "messages": [],
            }

        res = {
            "canonical_id": canonical_id,
            "video_id": video_id,
            "status": "ok",
            "status_message": f"Retrieved {len(messages)} timestamped Live Chat Replay messages.",
            "message_count": len(messages),
            "messages": messages,
        }
        tmp_p = f"{cache_path}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            with open(tmp_p, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False)
            os.replace(tmp_p, cache_path)
        except Exception:
            if os.path.isfile(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
        if log_fn:
            log_fn(f"  Retrieved {len(messages)} timestamped Live Chat Replay messages (id={video_id}).")
        return res
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        return {
            "canonical_id": canonical_id,
            "video_id": video_id,
            "status": "unavailable",
            "status_message": f"Could not retrieve Live Chat Replay ({exc}) — continuing with audio and video analysis.",
            "message_count": 0,
            "messages": [],
        }
    finally:
        if proc is not None:
            kill_tree_fn(proc)
            untrack_fn(proc)
        for fn in os.listdir(sess_dir) if os.path.isdir(sess_dir) else []:
            if fn.startswith(dl_tag):
                try:
                    os.remove(os.path.join(sess_dir, fn))
                except OSError:
                    pass


def _extract_representative_reactions(win_msgs: list[dict], top_k: int = 4) -> tuple[list[str], float]:
    """Computes reaction/repetition richness score (0..30) and extracts top real representative reactions."""
    if not win_msgs:
        return [], 0.0
    phrase_counts: collections.Counter[str] = collections.Counter()
    display_map: dict[str, str] = {}
    hype_hits = 0
    laugh_hits = 0
    caps_hits = 0
    elong_hits = 0
    emoji_total = 0
    paid_total = 0

    for m in win_msgs:
        txt = str(m.get("text") or "").strip()
        em = int(m.get("emojis") or 0)
        emoji_total += em
        if m.get("paid"):
            paid_total += 1
        if not txt:
            continue
        if CHAT_HYPE_RE.search(txt):
            hype_hits += 1
        if CHAT_LAUGH_RE.search(txt):
            laugh_hits += 1
        if ELONG_RE.search(txt) or "?" in txt and "!" in txt:
            elong_hits += 1
        alpha = [c for c in txt if c.isalpha()]
        if len(alpha) >= 3 and sum(c.isupper() for c in alpha) / len(alpha) >= 0.72:
            caps_hits += 1

        # Normalize short messages or salient repeated hype tokens for representative grouping
        clean_full = re.sub(r"[^A-Za-z0-9!?'\s\U0001F300-\U0001FAFF\u2600-\u27BF]+", " ", txt).strip()
        toks = clean_full.split()
        if 1 <= len(toks) <= 4 and clean_full:
            norm_k = clean_full.lower()[:32]
            phrase_counts[norm_k] += 1
            display_map.setdefault(norm_k, clean_full[:36])
        else:
            for mt in CHAT_HYPE_RE.findall(txt):
                nk = mt.lower()
                phrase_counts[nk] += 1
                display_map.setdefault(nk, mt.upper() if len(mt) <= 4 else mt.title())
            for mt in CHAT_LAUGH_RE.findall(txt):
                nk = mt.lower()[:8]
                phrase_counts[nk] += 1
                display_map.setdefault(nk, mt.upper() if len(mt) <= 5 else mt)
            for uem in UNICODE_EMOJI_RE.findall(txt):
                phrase_counts[uem] += 1
                display_map.setdefault(uem, uem)

    top_reps: list[str] = []
    for nk, cnt in phrase_counts.most_common(12):
        lbl = display_map.get(nk, nk)
        if cnt >= 2 or not top_reps:
            top_reps.append(f"{lbl} x{cnt}" if cnt >= 2 else lbl)
        if len(top_reps) >= top_k:
            break

    if not top_reps:
        for m in win_msgs:
            t = str(m.get("text") or "").strip()
            if t and t[:36] not in top_reps:
                top_reps.append(t[:36])
            if len(top_reps) >= top_k:
                break

    n = max(1, len(win_msgs))
    max_rep = phrase_counts.most_common(1)[0][1] if phrase_counts else 0
    rep_ratio = max_rep / n
    excite_pts = (
        min(10.0, ((hype_hits + laugh_hits) / n) * 18.0)
        + min(7.0, rep_ratio * 14.0 + (max_rep >= 3) * 2.0)
        + min(6.0, ((caps_hits + elong_hits) / n) * 14.0)
        + min(5.0, (emoji_total / n) * 6.0)
        + min(4.0, paid_total * 2.0)
    )
    return top_reps, round(excite_pts, 2)


def analyze_chat_peaks(
    messages: list[dict],
    batch_start: float,
    batch_end: float,
    window_sec: int = 20,
    sensitivity: str = "medium",
    max_peaks: int = 24,
) -> dict:
    """Detects sudden Live Chat spikes inside [batch_start, batch_end] and scores each peak's
    PRE-PEAK analysis window [t_peak - window_sec, t_peak]."""
    win_len = max(5, min(60, int(window_sec or 20)))
    sens_k = sensitivity if sensitivity in SENSITIVITY_PRESETS else "medium"
    cfg = SENSITIVITY_PRESETS[sens_k]

    in_batch = [
        m for m in (messages or [])
        if batch_start <= float(m.get("t", -1.0)) <= batch_end
    ]
    n_msgs = len(in_batch)
    dur_s = max(1.0, float(batch_end) - float(batch_start))
    if n_msgs < cfg["min_batch_msgs"] or dur_s < 6.0:
        return {
            "status": "low_activity",
            "status_message": (
                f"Live Chat Replay retrieved ({n_msgs} messages in range), but chat activity is too low "
                "for spike detection — using audio and video analysis."
            ),
            "message_count": n_msgs,
            "window_sec": win_len,
            "sensitivity": sens_k,
            "peaks": [],
        }

    n_sec = max(2, int(math.ceil(dur_s)))
    counts = np.zeros(n_sec, dtype=np.float32)
    for m in in_batch:
        idx = int(float(m["t"]) - batch_start)
        if 0 <= idx < n_sec:
            counts[idx] += 1.0

    # Smoothed 5s instant rate (msgs/sec) & cumulative pre-peak counts
    rate_5s = np.convolve(counts, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    half_win = min(max(10, n_sec // 5), 90)
    base_rate = _rolling_median_1d(rate_5s, half_win)
    mad = _rolling_median_1d(np.abs(rate_5s - base_rate), half_win)
    robust_sigma = np.maximum(0.05, 1.4826 * mad)

    csum = np.concatenate(([0.0], np.cumsum(counts)))
    cand_idxs = []
    min_rate_floor = max(0.35, cfg["min_win_msgs"] / max(6.0, float(win_len)))
    for i in range(n_sec):
        lo_i = max(0, i - win_len)
        win_cnt = float(csum[min(n_sec, i + 1)] - csum[lo_i])
        if win_cnt < cfg["min_win_msgs"]:
            continue
        r = float(rate_5s[i])
        b = float(base_rate[i])
        sig = float(robust_sigma[i])
        thresh = max(min_rate_floor, b * cfg["ratio_thresh"], b + cfg["z_thresh"] * sig)
        if r >= thresh:
            z_val = (r - b) / sig
            score_raw = (r - b) * 6.5 + (r / max(0.12, b)) * 3.0 + z_val * 2.2
            cand_idxs.append((score_raw, i, win_cnt, r, b, z_val))

    if not cand_idxs:
        return {
            "status": "low_activity",
            "status_message": (
                f"Live Chat Replay analyzed ({n_msgs} messages, {win_len}s pre-peak window, {sens_k} sensitivity): "
                "no clear audience spike detected — using audio and video analysis."
            ),
            "message_count": n_msgs,
            "window_sec": win_len,
            "sensitivity": sens_k,
            "peaks": [],
        }

    # Non-maximum suppression spaced at least max(20, win_len) seconds apart
    cand_idxs.sort(reverse=True)
    min_gap_sec = max(20.0, float(win_len))
    chosen = []
    for item in cand_idxs:
        t_pk = batch_start + item[1]
        if all(abs(t_pk - (batch_start + c[1])) >= min_gap_sec for c in chosen):
            chosen.append(item)
        if len(chosen) >= max_peaks:
            break

    # Pre-peak analysis: inspect [t_peak - window_sec, t_peak] (+ small 4s chat lag tail) for each spike
    ts_arr = np.array([float(m["t"]) for m in in_batch], dtype=np.float64)
    peaks: list[dict] = []
    for _, idx, win_cnt, pk_rate, b_rate, z_val in chosen:
        t_pk = round(batch_start + float(idx), 2)
        win_s = round(max(batch_start, t_pk - float(win_len)), 2)
        eval_e = round(min(batch_end, t_pk + 4.0), 2)
        j0 = int(np.searchsorted(ts_arr, win_s, side="left"))
        j1 = int(np.searchsorted(ts_arr, eval_e, side="right"))
        win_msgs = in_batch[j0:j1]
        if len(win_msgs) < cfg["min_win_msgs"]:
            continue

        # Pre-peak acceleration inside [t_pk - win_len, t_pk]
        half_mid = win_s + (t_pk - win_s) * 0.5
        early_n = sum(1 for m in win_msgs if m["t"] < half_mid)
        late_n = sum(1 for m in win_msgs if half_mid <= m["t"] <= t_pk + 0.5)
        accel_pts = min(14.0, max(0.0, ((late_n - early_n) / max(1.0, early_n + late_n)) * 18.0 + 4.0))

        reps, excite_pts = _extract_representative_reactions(win_msgs, top_k=4)
        surge_ratio = pk_rate / max(0.12, b_rate)
        vel_pts = min(38.0, surge_ratio * 7.5 + min(18.0, len(win_msgs) * 0.55) + min(12.0, z_val * 2.2))

        raw_chat_100 = (vel_pts + excite_pts + accel_pts) * cfg["scale"]
        chat_score = round(min(99.9, max(10.0, raw_chat_100)), 1)
        chat_pts = round(min(22.0, chat_score * 0.22), 2)

        peaks.append({
            "t": t_pk,
            "window_start": win_s,
            "window_end": t_pk,
            "chat_score": chat_score,
            "chat_pts": chat_pts,
            "msg_count_win": len(win_msgs),
            "msg_rate": round(float(pk_rate), 2),
            "baseline_rate": round(float(b_rate), 2),
            "surge_ratio": round(float(surge_ratio), 2),
            "reactions": reps,
        })

    peaks.sort(key=lambda x: x["chat_score"], reverse=True)
    if not peaks:
        return {
            "status": "low_activity",
            "status_message": (
                f"Live Chat Replay analyzed ({n_msgs} messages, {win_len}s pre-peak window): "
                "no sustained chat spike passed threshold — using audio and video analysis."
            ),
            "message_count": n_msgs,
            "window_sec": win_len,
            "sensitivity": sens_k,
            "peaks": [],
        }

    return {
        "status": "analyzed",
        "status_message": (
            f"Live Chat Replay analyzed ({n_msgs} messages · {win_len}s pre-peak window · {sens_k} sensitivity): "
            f"detected {len(peaks)} audience reaction peak(s)."
        ),
        "message_count": n_msgs,
        "window_sec": win_len,
        "sensitivity": sens_k,
        "peaks": peaks,
    }
