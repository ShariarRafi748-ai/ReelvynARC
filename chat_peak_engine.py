"""Chat-First YouTube Live Chat Replay analyzer & Comment Timestamp extractor for Reelvyn ARC."""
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

PARSER_VERSION = 2

UNICODE_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
REACTION_EMOJI_SET = frozenset({"😂", "🤣", "💀", "😭", "😱", "🤯", "🔥", "😮", "😳", "👏", "💯", "💀"})

CHAT_LAUGH_RE = re.compile(
    r"\b(lmao+|lmfao+|lol+|kekw|lulw?|omegalul|ha(?:ha)+|ahaha+|rofl|dead|i'?m crying|bro|xd+)\b",
    re.I,
)
CHAT_HYPE_RE = re.compile(
    r"\b(w+|pog(?:gers|champ)?|insane|crazy|no way|let'?s go|lets go|clip it|clip that|"
    r"goat|clutch|gg|holy|sheesh|massive|cinema|peak|omg|oh my god|aint no way|ain't no way)\b",
    re.I,
)
CHAT_FAIL_RE = re.compile(
    r"\b(l|f|rip|oh no|bruh|oof|cooked|choked|sold|throw|thrown|yikes|pain)\b",
    re.I,
)
CHAT_SHOCK_PUNCT_RE = re.compile(r"(\?\?\+|!!+|\?!|!\?|\bwtf\b|\bwth\b)", re.I)

GREETING_SOLO_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+|heya+|yo+|sup|gm|gn|good morning|good afternoon|good evening|good night|"
    r"first|1st|early|here|im here|i'm here|just joined|new here|wassup|what'?s up|"
    r"sub|subbed|subscribed|new sub|raid|raiding|welcome|hi chat|hello chat|hey chat|"
    r"thanks for the sub|ty for the sub|ty for sub|thanks for sub|gifted sub|donated"
    r")[!.\s]*$",
    re.I,
)

SHORT_POLL_ANSWER_RE = re.compile(
    r"^(?:[0-9]{1,3}|[a-d]|yes|no|yeah|nah|yep|nope|true|false|t|f|same|me|idk|none|all|both)[!.]*$",
    re.I,
)

KNOWN_BOT_NAMES = frozenset({
    "nightbot", "streamelements", "moobot", "fossabot", "streamlabs",
    "wizebot", "soundalerts", "botrix", "sery_bot", "phantombot",
    "cloudbot", "stay_hydrated_bot", "commanderroot", "ankhbot",
})

COMMENT_TS_RE = re.compile(r"(?<!\d)(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?!\d)")

SENSITIVITY_PRESETS = {
    "low": {"z_thresh": 3.4, "min_reactors": 5, "scale": 0.92},
    "medium": {"z_thresh": 2.4, "min_reactors": 3, "scale": 1.00},
    "high": {"z_thresh": 1.7, "min_reactors": 2, "scale": 1.10},
}


def _rolling_median_1d(arr: np.ndarray, half_win: int) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return arr.astype(np.float32)
    w = min(n, max(3, 2 * int(half_win) + 1))
    if w % 2 == 0:
        w = max(3, w - 1)
    if w > n:
        med = float(np.median(arr))
        return np.full(n, med, dtype=np.float32)
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    step = 4 if n > 1200 else 1
    views = np.lib.stride_tricks.sliding_window_view(padded, w)[::step]
    meds = np.median(views, axis=-1)
    if step == 1:
        return meds.astype(np.float32)
    idx_sub = np.arange(0, n, step)
    return np.interp(np.arange(n), idx_sub, meds).astype(np.float32)


def _extract_badges(renderer: dict) -> tuple[bool, bool, bool]:
    is_owner = False
    is_mod = False
    is_member = False
    for b in (renderer.get("authorBadges") or []):
        if not isinstance(b, dict):
            continue
        br = b.get("liveChatAuthorBadgeRenderer") or b
        if not isinstance(br, dict):
            continue
        icon_type = str((br.get("icon") or {}).get("iconType") or "").upper()
        tip = str(br.get("tooltip") or "").lower()
        acc = str(((br.get("accessibility") or {}).get("accessibilityData") or {}).get("label") or "").lower()
        hint = f"{icon_type} {tip} {acc}"
        if icon_type == "OWNER" or "owner" in hint or "broadcaster" in hint:
            is_owner = True
        elif icon_type == "MODERATOR" or "moderator" in hint:
            is_mod = True
        if br.get("customThumbnail") or "member" in hint or "sponsor" in hint:
            is_member = True
    return is_owner, is_mod, is_member


def _extract_renderer_msg(renderer: dict, is_paid: bool = False) -> dict:
    parts: list[str] = []
    emojis: list[str] = []
    emote_tokens: list[str] = []
    msg_obj = renderer.get("message") or renderer.get("headerSubtext") or {}
    for run in (msg_obj.get("runs") or []):
        if not isinstance(run, dict):
            continue
        if "text" in run:
            t = str(run.get("text") or "")
            if t:
                parts.append(t)
                found_u = UNICODE_EMOJI_RE.findall(t)
                emojis.extend(found_u)
                emote_tokens.extend(found_u)
        elif "emoji" in run:
            em = run.get("emoji") or {}
            scs = em.get("shortcuts") or []
            tok = str(scs[0] if scs else (em.get("emojiId") or "")).strip()
            if tok:
                parts.append(f" {tok} ")
                emojis.append(tok)
                emote_tokens.append(tok.lower())
    text = re.sub(r"\s+", " ", "".join(parts)).strip()[:220]
    if is_paid and not text:
        amt = str((renderer.get("purchaseAmountText") or {}).get("simpleText") or "").strip()
        if amt:
            text = amt

    author_name = str((renderer.get("authorName") or {}).get("simpleText") or "").strip()
    author_id = str(renderer.get("authorExternalChannelId") or "").strip()
    if not author_id and author_name:
        author_id = "name:" + author_name.lower()
    is_owner, is_mod, is_member = _extract_badges(renderer)

    repeated_single_emote = False
    if len(emote_tokens) >= 2:
        cnt_em = collections.Counter(emote_tokens)
        top_tok, top_cnt = cnt_em.most_common(1)[0]
        if top_cnt >= 2:
            leftover = re.sub(r"\s+", "", text)
            if len(leftover) <= len(emote_tokens) * (len(top_tok) + 2) + 8:
                repeated_single_emote = True
    if not repeated_single_emote and text:
        words_raw = text.lower().split()
        if len(words_raw) >= 3 and len(set(words_raw)) == 1 and len(words_raw[0]) <= 14:
            repeated_single_emote = True

    return {
        "author_id": author_id or "anon",
        "author_name": author_name,
        "is_owner": is_owner,
        "is_mod": is_mod,
        "is_member": is_member,
        "text": text,
        "emojis": emojis[:24],
        "emote_count": len(emote_tokens),
        "repeated_single_emote": repeated_single_emote,
        "paid": bool(is_paid),
    }


def _parse_live_chat_ndjson(ndjson_path: str, check_cancel_fn=None, progress_cb=None) -> list[dict]:
    """Stream-parses yt-dlp .live_chat.json NDJSON into sorted timestamped records with author & badge metadata."""
    messages: list[dict] = []
    with open(ndjson_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_no, raw_line in enumerate(f, 1):
            if line_no % 1000 == 0:
                if check_cancel_fn:
                    check_cancel_fn()
                if progress_cb:
                    try:
                        progress_cb(len(messages))
                    except Exception:
                        pass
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
                    rec = _extract_renderer_msg(item["liveChatTextMessageRenderer"], is_paid=False)
                elif "liveChatPaidMessageRenderer" in item:
                    rec = _extract_renderer_msg(item["liveChatPaidMessageRenderer"], is_paid=True)
                elif "liveChatPaidStickerRenderer" in item:
                    st = item["liveChatPaidStickerRenderer"]
                    rec = _extract_renderer_msg(st, is_paid=True)
                    if not rec["text"]:
                        rec["text"] = "[Super Sticker]"
                    rec["emote_count"] = max(1, rec["emote_count"])
                elif "liveChatMembershipItemRenderer" in item:
                    rec = _extract_renderer_msg(item["liveChatMembershipItemRenderer"], is_paid=False)
                    rec["is_member"] = True
                else:
                    continue
                if not rec["text"] and rec["emote_count"] == 0 and not rec["paid"]:
                    continue
                rec["t"] = round(t_sec, 2)
                messages.append(rec)
    messages.sort(key=lambda m: m["t"])
    if progress_cb:
        try:
            progress_cb(len(messages))
        except Exception:
            pass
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
    timeout_sec: float = 55.0,
    progress_cb=None,
) -> dict:
    """Retrieves and parses timestamped YouTube Live Chat Replay into `<sess_dir>/chat_replay_v2.json`
    strictly bound to `canonical_id` and `video_id`. Never downloads video or audio."""
    os.makedirs(sess_dir, exist_ok=True)
    cache_path = os.path.join(sess_dir, "chat_replay_v2.json")
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                isinstance(cached, dict)
                and cached.get("parser_version") == PARSER_VERSION
                and cached.get("canonical_id") == canonical_id
                and cached.get("video_id") == video_id
                and isinstance(cached.get("messages"), list)
            ):
                if cached.get("status") == "ok" and cached.get("messages"):
                    if progress_cb:
                        try:
                            progress_cb(len(cached["messages"]))
                        except Exception:
                            pass
                    if log_fn:
                        log_fn(f"  Resumed cached Live Chat Replay ({len(cached['messages'])} messages).")
                    return cached
                if not has_live_chat and cached.get("status") == "unavailable":
                    return cached
        except Exception:
            pass

    if not has_live_chat:
        msg = "Live Chat Replay is disabled or unavailable for this video — falling back to lightweight audio/comment peaks (no full-video transcription)."
        return {
            "parser_version": PARSER_VERSION,
            "canonical_id": canonical_id,
            "video_id": video_id,
            "status": "unavailable",
            "status_message": msg,
            "message_count": 0,
            "messages": [],
        }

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
    timed_out = False
    try:
        proc = popen_fn(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t0 = time.time()
        last_bytes = 0
        while True:
            try:
                _, err_b = proc.communicate(timeout=0.4)
                stderr_txt = (err_b or b"").decode("utf-8", errors="ignore").strip()
                break
            except subprocess.TimeoutExpired:
                check_cancel_fn()
                if progress_cb and os.path.isdir(sess_dir):
                    for fn in os.listdir(sess_dir):
                        if fn.startswith(dl_tag) and ".live_chat." in fn:
                            try:
                                sz = os.path.getsize(os.path.join(sess_dir, fn))
                                if sz > last_bytes + 65536:
                                    last_bytes = sz
                                    # Rough NDJSON estimate ~1.6 KB/msg while fragment download is streaming
                                    progress_cb(max(1, int(sz // 1600)))
                            except OSError:
                                pass
                if time.time() - t0 > timeout_sec:
                    timed_out = True
                    kill_tree_fn(proc)
                    time.sleep(0.15)
                    break
        check_cancel_fn()

        chat_file = None
        for fn in os.listdir(sess_dir):
            if fn.startswith(dl_tag) and (fn.endswith(".live_chat.json") or fn.endswith(".live_chat.json.part")):
                cand_p = os.path.join(sess_dir, fn)
                if chat_file is None or os.path.getsize(cand_p) > os.path.getsize(chat_file):
                    chat_file = cand_p

        if not chat_file or not os.path.isfile(chat_file) or os.path.getsize(chat_file) < 4:
            if timed_out:
                return {
                    "parser_version": PARSER_VERSION,
                    "canonical_id": canonical_id,
                    "video_id": video_id,
                    "status": "unavailable",
                    "status_message": "Live Chat Replay retrieval timed out before messages arrived — falling back to lightweight audio/comment peaks.",
                    "message_count": 0,
                    "messages": [],
                }
            detail = f" ({stderr_txt[-120:]})" if (proc.returncode and stderr_txt) else ""
            return {
                "parser_version": PARSER_VERSION,
                "canonical_id": canonical_id,
                "video_id": video_id,
                "status": "unavailable",
                "status_message": f"Live Chat Replay unavailable or empty{detail} — falling back to lightweight audio/comment peaks.",
                "message_count": 0,
                "messages": [],
            }

        messages = _parse_live_chat_ndjson(chat_file, check_cancel_fn=check_cancel_fn, progress_cb=progress_cb)
        check_cancel_fn()
        if not messages:
            return {
                "parser_version": PARSER_VERSION,
                "canonical_id": canonical_id,
                "video_id": video_id,
                "status": "low_activity",
                "status_message": "Live Chat Replay contained 0 timestamped viewer messages — falling back to lightweight audio/comment peaks.",
                "message_count": 0,
                "messages": [],
            }

        partial_note = f" (partial {int(timeout_sec)}s cap on high-velocity stream)" if timed_out else ""
        res = {
            "parser_version": PARSER_VERSION,
            "canonical_id": canonical_id,
            "video_id": video_id,
            "status": "ok",
            "partial": bool(timed_out),
            "status_message": f"Retrieved {len(messages):,} Live Chat Replay messages{partial_note}.",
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
            log_fn(f"  Retrieved {len(messages):,} timestamped Live Chat Replay messages{partial_note} (id={video_id}).")
        return res
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        return {
            "parser_version": PARSER_VERSION,
            "canonical_id": canonical_id,
            "video_id": video_id,
            "status": "unavailable",
            "status_message": f"Could not retrieve Live Chat Replay ({exc}) — falling back to lightweight audio/comment peaks.",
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


def _norm_author_key(msg: dict) -> str:
    aid = str(msg.get("author_id") or "").strip()
    if aid:
        return aid
    nm = str(msg.get("author_name") or "").strip().lower()
    return f"name:{nm}" if nm else "anon"


def _is_bot_message(msg: dict, timer_bot_authors: set[str]) -> bool:
    nm = str(msg.get("author_name") or "").strip().lower()
    ak = _norm_author_key(msg)
    if nm in KNOWN_BOT_NAMES or ak in timer_bot_authors:
        return True
    txt = str(msg.get("text") or "").strip()
    if txt.startswith("!") or txt.startswith("/"):
        return True
    if nm.endswith("bot") and ("http://" in txt.lower() or "https://" in txt.lower() or txt.startswith("!")):
        return True
    return False


def _detect_timer_repeat_authors(messages: list[dict]) -> set[str]:
    """Identifies accounts posting identical normalized announcements/timers >= 3 times across the stream."""
    author_texts: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in messages:
        if m.get("is_owner") or m.get("is_mod"):
            continue
        txt = re.sub(r"\s+", " ", str(m.get("text") or "").strip().lower())
        if len(txt) < 12:
            continue
        ak = _norm_author_key(m)
        if ak != "anon":
            author_texts[ak][txt].append(float(m.get("t", 0.0)))

    timer_bots: set[str] = set()
    for ak, text_map in author_texts.items():
        for txt, ts_list in text_map.items():
            if len(ts_list) >= 3:
                span = max(ts_list) - min(ts_list)
                # Repeating exact promo/link text spaced out across >= 45s indicates timer bot
                if span >= 45.0 or "http" in txt or "discord" in txt or "subscribe" in txt:
                    timer_bots.add(ak)
                    break
    return timer_bots


def _is_greeting_or_sub_msg(text: str) -> bool:
    t = re.sub(r"\s+", " ", str(text or "").strip())
    if not t:
        return False
    if GREETING_SOLO_RE.match(t):
        return True
    tl = t.lower()
    if len(tl) <= 48 and any(p in tl for p in ("thanks for the sub", "thank you for the sub", "thanks for raiding", "welcome to the stream", "gifted a membership")):
        return True
    return False


def _classify_reaction(msg: dict) -> tuple[bool, list[str], float]:
    """Classifies whether a filtered viewer message expresses genuine reaction (laugh/hype/fail/shock/emote)."""
    txt = str(msg.get("text") or "").strip()
    em_cnt = int(msg.get("emote_count") or 0)
    if em_cnt == 0 and txt:
        em_cnt = len(UNICODE_EMOJI_RE.findall(txt))
    rep_emote = bool(msg.get("repeated_single_emote"))
    emojis = msg.get("emojis") or UNICODE_EMOJI_RE.findall(txt)
    shock_emoji_hits = [e for e in emojis if e in REACTION_EMOJI_SET]

    tags: list[str] = []
    is_react = False

    if CHAT_LAUGH_RE.search(txt):
        is_react = True
        tags.append("laugh")
    if shock_emoji_hits:
        is_react = True
        tags.append("emoji")
    if CHAT_HYPE_RE.search(txt):
        is_react = True
        tags.append("hype")
    if CHAT_FAIL_RE.search(txt):
        is_react = True
        tags.append("fail")
    if CHAT_SHOCK_PUNCT_RE.search(txt):
        is_react = True
        tags.append("shock")
    if rep_emote or em_cnt >= 2:
        is_react = True
        tags.append("emote")

    # ALL-CAPS short burst (not plain poll words YES/NO/TRUE/FALSE)
    alpha = [c for c in txt if c.isalpha()]
    words = txt.split()
    if 1 <= len(words) <= 6 and len(alpha) >= 3 and not SHORT_POLL_ANSWER_RE.match(txt):
        if sum(c.isupper() for c in alpha) / len(alpha) >= 0.80:
            is_react = True
            if "hype" not in tags and "laugh" not in tags:
                tags.append("caps")

    density = float(min(6, em_cnt + (2 if rep_emote else 0)))
    return is_react, tags, density


def _norm_long_copypasta_key(text: str) -> str:
    clean = re.sub(r"[^a-z0-9\s]+", "", str(text or "").lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean) >= 24 or len(clean.split()) >= 5:
        return clean[:48]
    return ""


def _is_qa_or_poll_burst(win_all_msgs: list[dict], context_msgs: list[dict], w_start: float, w_end: float) -> bool:
    """Detects when a streamer/mod asked a question and chat flooded with short poll answers ('1', '2', 'yes')."""
    if len(win_all_msgs) < 4:
        return False

    has_recent_q = False
    for cm in context_msgs:
        ct = float(cm["t"])
        if w_start - 35.0 <= ct <= w_end:
            ctxt = str(cm.get("text") or "").lower()
            if "?" in ctxt or any(k in ctxt for k in ("type 1", "press 1", "vote", "poll", "yes or no", "1 or 2", "which ")):
                has_recent_q = True
                break

    by_author: dict[str, str] = {}
    for m in win_all_msgs:
        ak = _norm_author_key(m)
        if ak not in by_author:
            by_author[ak] = str(m.get("text") or "").strip()

    n_auth = len(by_author)
    if n_auth < 4:
        return False

    poll_tok_authors = 0
    short_norm_cnt: collections.Counter[str] = collections.Counter()
    non_poll_react_cnt = 0

    for ak, txt in by_author.items():
        clean = re.sub(r"\s+", " ", txt).strip()
        if SHORT_POLL_ANSWER_RE.match(clean):
            poll_tok_authors += 1
            short_norm_cnt[clean.lower().rstrip("!. ")] += 1
            continue
        toks = clean.split()
        if 1 <= len(toks) <= 2 and not CHAT_LAUGH_RE.search(clean) and not UNICODE_EMOJI_RE.search(clean):
            norm_s = re.sub(r"[^a-z0-9]+", "", clean.lower())
            if norm_s and norm_s not in ("lol", "lmao", "haha", "kekw", "pog", "omg", "wtf", "bro", "rip", "oof", "bruh", "w", "l", "f"):
                short_norm_cnt[norm_s] += 1
                continue
        non_poll_react_cnt += 1

    top2_same = sum(c for _, c in short_norm_cnt.most_common(2))
    poll_ratio = poll_tok_authors / max(1, n_auth)
    answer_ratio = max(poll_tok_authors, top2_same) / max(1, n_auth)

    if has_recent_q and answer_ratio >= 0.45:
        return True
    if n_auth >= 6 and poll_ratio >= 0.65 and (non_poll_react_cnt / max(1, n_auth)) < 0.30:
        return True
    return False


def _extract_representative_reactions(win_msgs: list[dict], top_k: int = 4) -> list[str]:
    phrase_counts: collections.Counter[str] = collections.Counter()
    display_map: dict[str, str] = {}
    seen_per_author: dict[str, set[str]] = collections.defaultdict(set)

    for m in win_msgs:
        txt = str(m.get("text") or "").strip()
        ak = _norm_author_key(m)
        if not txt:
            continue
        for pat, up_short in ((CHAT_LAUGH_RE, True), (CHAT_HYPE_RE, True), (CHAT_FAIL_RE, True)):
            for mt in pat.findall(txt):
                nk = mt.lower()[:12]
                if nk not in seen_per_author[ak]:
                    seen_per_author[ak].add(nk)
                    phrase_counts[nk] += 1
                    display_map.setdefault(nk, mt.upper() if (up_short and len(mt) <= 5) else mt.title())
        for uem in UNICODE_EMOJI_RE.findall(txt):
            if uem not in seen_per_author[ak]:
                seen_per_author[ak].add(uem)
                phrase_counts[uem] += 1
                display_map.setdefault(uem, uem)
        if "?" in txt or "!" in txt:
            for mt in CHAT_SHOCK_PUNCT_RE.findall(txt):
                nk = mt.lower()[:6]
                if nk not in seen_per_author[ak]:
                    seen_per_author[ak].add(nk)
                    phrase_counts[nk] += 1
                    display_map.setdefault(nk, mt.upper())

    out: list[str] = []
    for nk, cnt in phrase_counts.most_common(10):
        lbl = display_map.get(nk, nk)
        out.append(f"{lbl} x{cnt}" if cnt >= 2 else lbl)
        if len(out) >= top_k:
            break
    return out


def detect_chat_peaks(
    messages: list[dict],
    batch_start: float,
    batch_end: float,
    window_sec: int = 10,
    sensitivity: str = "medium",
    max_peaks: int = 24,
    ignore_first_sec: float = 300.0,
    nms_gap_sec: float = 90.0,
) -> dict:
    """Chat-First Step 2:
    Analyzes live chat in 10s sliding windows (5s step), filtering bots/mods/owner/greetings/timer-bots,
    capping at 1 reaction per author per window, discounting copypasta, dropping Q&A answer bursts,
    normalizing via rolling median + MAD, and merging/NMS-selecting peaks >= 90s apart."""
    sens_k = sensitivity if sensitivity in SENSITIVITY_PRESETS else "medium"
    cfg = SENSITIVITY_PRESETS[sens_k]
    dur_s = max(1.0, float(batch_end) - float(batch_start))

    raw_in_batch = [
        m for m in (messages or [])
        if batch_start <= float(m.get("t", -1.0)) <= batch_end
    ]
    n_raw = len(raw_in_batch)
    if n_raw < 4 or dur_s < 10.0:
        return {
            "status": "low_activity",
            "status_message": f"Live Chat Replay ({n_raw} messages in range) — insufficient activity for chat peaks; falling back to lightweight audio/comment peaks.",
            "message_count": n_raw,
            "window_sec": 10,
            "sensitivity": sens_k,
            "peaks": [],
        }

    # Pre-count noise filters
    timer_bots = _detect_timer_repeat_authors(raw_in_batch)
    eff_ignore_sec = float(ignore_first_sec)
    if batch_start == 0.0 and dur_s < 360.0 and eff_ignore_sec > dur_s * 0.25:
        # Respect test or short stream VODs under 6 minutes without dropping 80% of the video
        eff_ignore_sec = min(eff_ignore_sec, round(dur_s * 0.12, 1))

    context_msgs: list[dict] = []
    viewer_msgs: list[dict] = []
    for m in raw_in_batch:
        t = float(m.get("t", 0.0))
        if m.get("is_owner") or m.get("is_mod"):
            context_msgs.append(m)
            continue
        if _is_bot_message(m, timer_bots):
            continue
        if t < eff_ignore_sec:
            continue
        if _is_greeting_or_sub_msg(str(m.get("text") or "")):
            continue
        viewer_msgs.append(m)

    if len(viewer_msgs) < cfg["min_reactors"]:
        return {
            "status": "low_activity",
            "status_message": f"Live Chat Replay filtered ({len(viewer_msgs)} non-noise messages) — no qualifying reaction spikes detected.",
            "message_count": n_raw,
            "filtered_message_count": len(viewer_msgs),
            "window_sec": 10,
            "sensitivity": sens_k,
            "peaks": [],
        }

    viewer_ts = np.array([float(m["t"]) for m in viewer_msgs], dtype=np.float64)
    win_w = 10.0
    step_s = 5.0
    starts = np.arange(float(batch_start), max(float(batch_start) + step_s, float(batch_end) - win_w + step_s), step_s)
    n_steps = len(starts)
    if n_steps < 2:
        return {
            "status": "low_activity",
            "status_message": "Stream range too short for sliding chat peak analysis.",
            "message_count": n_raw,
            "window_sec": 10,
            "sensitivity": sens_k,
            "peaks": [],
        }

    win_scores = np.zeros(n_steps, dtype=np.float32)
    win_reactors = np.zeros(n_steps, dtype=np.float32)
    win_raw_reactors = np.zeros(n_steps, dtype=np.int32)
    win_qa_dropped = np.zeros(n_steps, dtype=bool)
    win_meta: list[dict] = [{} for _ in range(n_steps)]

    prev_eff = 0.0
    for idx_w, w_s in enumerate(starts):
        w_e = float(w_s) + win_w
        j0 = int(np.searchsorted(viewer_ts, float(w_s), side="left"))
        j1 = int(np.searchsorted(viewer_ts, w_e, side="right"))
        if j1 <= j0:
            prev_eff = 0.0
            continue
        sub_msgs = viewer_msgs[j0:j1]

        if _is_qa_or_poll_burst(sub_msgs, context_msgs, float(w_s), w_e):
            win_qa_dropped[idx_w] = True
            prev_eff = 0.0
            continue

        # Distinct reacting users (at most 1 contribution per user per 10s window)
        author_react: dict[str, tuple[list[str], float, dict]] = {}
        for m in sub_msgs:
            is_r, tags, dens = _classify_reaction(m)
            if not is_r:
                continue
            ak = _norm_author_key(m)
            prev_r = author_react.get(ak)
            if prev_r is None or dens > prev_r[1]:
                author_react[ak] = (tags, dens, m)

        if not author_react:
            prev_eff = 0.0
            continue

        # Copypasta discount: long near-identical messages posted by >= 4 users count as 1.5 total instead of N
        pasta_groups: dict[str, list[str]] = collections.defaultdict(list)
        non_pasta_cnt = 0
        for ak, (_, _, m) in author_react.items():
            pk = _norm_long_copypasta_key(str(m.get("text") or ""))
            if pk:
                pasta_groups[pk].append(ak)
            else:
                non_pasta_cnt += 1

        eff_reactors = float(non_pasta_cnt)
        discounted_cnt = non_pasta_cnt
        kept_msgs: list[dict] = [v[2] for ak, v in author_react.items() if not _norm_long_copypasta_key(str(v[2].get("text") or ""))]
        for pk, aks in pasta_groups.items():
            if len(aks) >= 4:
                eff_reactors += 1.5
                discounted_cnt += 2
                kept_msgs.append(author_react[aks[0]][2])
            else:
                eff_reactors += float(len(aks))
                discounted_cnt += len(aks)
                kept_msgs.extend(author_react[ak][2] for ak in aks)

        tag_counts: collections.Counter[str] = collections.Counter()
        dens_sum = 0.0
        for ak, (tags, dens, _) in author_react.items():
            dens_sum += dens
            for tg in tags:
                tag_counts[tg] += 1

        emoji_density = dens_sum / max(1.0, float(len(author_react)))
        vel_bonus = max(0.0, (eff_reactors - prev_eff)) * 0.16
        score_w = (
            eff_reactors
            + min(eff_reactors * 0.28, emoji_density * 1.15)
            + min(eff_reactors * 0.22, vel_bonus)
        )

        win_scores[idx_w] = float(score_w)
        win_reactors[idx_w] = float(eff_reactors)
        win_raw_reactors[idx_w] = int(discounted_cnt)
        win_meta[idx_w] = {
            "msgs": kept_msgs,
            "tag_counts": dict(tag_counts),
            "raw_authors": int(len(author_react)),
        }
        prev_eff = eff_reactors

    # Stream-adaptive rolling median + MAD (~30 min context around each point, or full short stream)
    half_win = min(180, max(12, n_steps // 6))
    base_score = _rolling_median_1d(win_scores, half_win)
    base_react = _rolling_median_1d(win_reactors, half_win)
    mad = _rolling_median_1d(np.abs(win_scores - base_score), half_win)
    sigma = np.maximum(np.maximum(1.0, 0.22 * np.maximum(base_score, 1.0)), 1.4826 * mad)
    z_arr = (win_scores - base_score) / np.maximum(sigma, 1e-6)

    min_react = max(2, int(cfg["min_reactors"]))
    z_thresh = float(cfg["z_thresh"])

    above = []
    for idx_w in range(n_steps):
        if win_qa_dropped[idx_w]:
            continue
        if win_raw_reactors[idx_w] < min_react:
            continue
        if float(z_arr[idx_w]) >= z_thresh:
            above.append(idx_w)

    if not above:
        return {
            "status": "low_activity",
            "status_message": (
                f"Live Chat Replay analyzed ({n_raw:,} msgs, {sens_k} sensitivity): "
                "no multi-user reaction spike exceeded baseline — using lightweight audio/comment peaks."
            ),
            "message_count": n_raw,
            "filtered_message_count": len(viewer_msgs),
            "window_sec": 10,
            "sensitivity": sens_k,
            "peaks": [],
        }

    # Merge adjacent above-threshold windows (separated by <= 1 step) into contiguous spikes
    clusters: list[list[int]] = []
    for idx_w in above:
        if clusters and (idx_w - clusters[-1][-1]) <= 2:
            clusters[-1].append(idx_w)
        else:
            clusters.append([idx_w])

    merged_candidates: list[dict] = []
    for cl in clusters:
        best_i = max(cl, key=lambda i: (int(win_raw_reactors[i]), float(z_arr[i]), float(win_scores[i])))
        w_s = round(float(starts[cl[0]]), 2)
        w_e = round(float(starts[cl[-1]]) + win_w, 2)
        t_pk = round(float(starts[best_i]) + win_w * 0.5, 2)
        z_pk = float(z_arr[best_i])
        eff_r = int(round(float(win_reactors[best_i])))
        raw_r = int(win_raw_reactors[best_i])
        base_r = max(1.0, float(base_react[best_i]))
        spike_mult = round(eff_r / base_r, 1)
        meta_i = win_meta[best_i]
        msgs_pk = meta_i.get("msgs") or []
        reps = _extract_representative_reactions(msgs_pk, top_k=4)
        tags_c = meta_i.get("tag_counts") or {}
        dom_tag = max(tags_c.items(), key=lambda kv: kv[1])[0] if tags_c else "reaction"

        raw_cs = (min(48.0, z_pk * 7.5) + min(36.0, eff_r * 1.15) + min(15.0, spike_mult * 2.2)) * cfg["scale"]
        chat_score = round(min(99.9, max(12.0, raw_cs)), 1)
        chat_pts = round(min(22.0, chat_score * 0.22), 2)

        merged_candidates.append({
            "t": t_pk,
            "window_start": w_s,
            "window_end": w_e,
            "chat_score": chat_score,
            "chat_pts": chat_pts,
            "distinct_reactors": max(eff_r, raw_r),
            "msg_count_win": max(eff_r, raw_r),
            "z_score": round(z_pk, 2),
            "spike_mult": spike_mult,
            "msg_rate": round(eff_r / win_w, 2),
            "baseline_rate": round(base_r / win_w, 2),
            "surge_ratio": spike_mult,
            "dominant_kind": dom_tag,
            "reactions": reps,
            "comment_likes": 0,
            "comment_boost": 0.0,
            "origin": "live_chat",
        })

    # Non-Maximum Suppression: peaks at least ~90s apart, ranked by z_score * log-reactor strength
    merged_candidates.sort(key=lambda p: (p["z_score"] * 2.0 + math.log1p(p["distinct_reactors"])), reverse=True)
    chosen: list[dict] = []
    gap_req = max(10.0, float(nms_gap_sec))
    for cand in merged_candidates:
        if all(abs(cand["t"] - ch["t"]) >= gap_req for ch in chosen):
            chosen.append(cand)
        if len(chosen) >= max_peaks:
            break

    chosen.sort(key=lambda x: x["chat_score"], reverse=True)
    return {
        "status": "analyzed",
        "status_message": (
            f"Live Chat Replay analyzed ({n_raw:,} msgs, {len(viewer_msgs):,} filtered viewer msgs): "
            f"detected {len(chosen)} reaction spike(s)."
        ),
        "message_count": n_raw,
        "filtered_message_count": len(viewer_msgs),
        "window_sec": 10,
        "sensitivity": sens_k,
        "peaks": chosen,
    }


def analyze_chat_peaks(
    messages: list[dict],
    batch_start: float,
    batch_end: float,
    window_sec: int = 20,
    sensitivity: str = "medium",
    max_peaks: int = 24,
    ignore_first_sec: float = 300.0,
    nms_gap_sec: float = 90.0,
) -> dict:
    """Backwards-compatible alias delegating to Chat-First `detect_chat_peaks`."""
    return detect_chat_peaks(
        messages=messages,
        batch_start=batch_start,
        batch_end=batch_end,
        window_sec=window_sec,
        sensitivity=sensitivity,
        max_peaks=max_peaks,
        ignore_first_sec=ignore_first_sec,
        nms_gap_sec=nms_gap_sec,
    )


def _parse_timestamp_str(h_str: str | None, m_str: str, s_str: str) -> float | None:
    try:
        m = int(m_str)
        s = int(s_str)
        if s >= 60:
            return None
        if h_str is not None:
            h = int(h_str)
            if m >= 60:
                return None
            return float(h * 3600 + m * 60 + s)
        return float(m * 60 + s)
    except (TypeError, ValueError):
        return None


def extract_comment_timestamps_from_list(comments: list[dict], duration: float = 0.0) -> list[dict]:
    """Parses timestamp mentions like '2:13:40 LMAO' from comment objects and clusters nearby timestamps."""
    mentions: list[dict] = []
    for c in (comments or []):
        if not isinstance(c, dict):
            continue
        txt = str(c.get("text") or "").strip()
        if not txt:
            continue
        likes = max(0, int(c.get("like_count") or 0))
        for m in COMMENT_TS_RE.finditer(txt):
            t_s = _parse_timestamp_str(m.group(1), m.group(2), m.group(3))
            if t_s is None or t_s < 5.0:
                continue
            if duration > 0.0 and t_s > duration - 3.0:
                continue
            w = 1.0 + math.log1p(likes)
            mentions.append({"t": round(t_s, 1), "likes": likes, "weight": w, "text": txt[:140]})

    if not mentions:
        return []
    mentions.sort(key=lambda x: x["t"])

    clusters: list[dict] = []
    for mn in mentions:
        if clusters and abs(mn["t"] - clusters[-1]["t"]) <= 15.0:
            cl = clusters[-1]
            cl["total_likes"] += mn["likes"]
            cl["weight"] += mn["weight"]
            cl["comment_count"] += 1
            if mn["likes"] > cl["best_likes"]:
                cl["best_likes"] = mn["likes"]
                cl["t"] = mn["t"]
                cl["sample_text"] = mn["text"]
        else:
            clusters.append({
                "t": mn["t"],
                "total_likes": mn["likes"],
                "best_likes": mn["likes"],
                "weight": mn["weight"],
                "comment_count": 1,
                "sample_text": mn["text"],
            })

    clusters.sort(key=lambda x: (x["weight"], x["total_likes"]), reverse=True)
    return clusters[:40]


def fetch_youtube_comments_timestamps(
    src: str,
    canonical_id: str,
    video_id: str,
    duration: float,
    sess_dir: str,
    ytdlp_cmd_fn,
    popen_fn,
    kill_tree_fn,
    untrack_fn,
    check_cancel_fn,
    log_fn=None,
    max_comments: int = 250,
    timeout_sec: float = 45.0,
) -> list[dict]:
    """Fetches top YouTube comments (hard cap, fast, skips gracefully if disabled) and extracts timestamps."""
    if not video_id or "youtube" not in canonical_id:
        return []
    os.makedirs(sess_dir, exist_ok=True)
    cache_path = os.path.join(sess_dir, "comment_timestamps.json")
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                isinstance(cached, dict)
                and cached.get("canonical_id") == canonical_id
                and cached.get("video_id") == video_id
                and isinstance(cached.get("timestamps"), list)
            ):
                if log_fn and cached["timestamps"]:
                    log_fn(f"  Resumed cached comment timestamps ({len(cached['timestamps'])} timestamped clusters).")
                return cached["timestamps"]
        except Exception:
            pass

    dl_tag = f"cmts_{video_id}_{uuid.uuid4().hex[:8]}"
    out_tmpl = os.path.join(sess_dir, f"{dl_tag}.%(ext)s")
    cap = max(50, min(400, int(max_comments)))
    cmd = [
        *ytdlp_cmd_fn(),
        "-q",
        "--no-playlist",
        "--skip-download",
        "--write-comments",
        "--write-info-json",
        "--extractor-args",
        f"youtube:max_comments={cap},all,0,0;comment_sort=top",
        "-o",
        out_tmpl,
        src,
    ]
    proc = None
    try:
        proc = popen_fn(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t0 = time.time()
        while True:
            try:
                proc.communicate(timeout=0.35)
                break
            except subprocess.TimeoutExpired:
                check_cancel_fn()
                if time.time() - t0 > timeout_sec:
                    kill_tree_fn(proc)
                    return []
        check_cancel_fn()

        info_p = None
        for fn in os.listdir(sess_dir):
            if fn.startswith(dl_tag) and fn.endswith(".info.json"):
                info_p = os.path.join(sess_dir, fn)
                break
        if not info_p or not os.path.isfile(info_p):
            return []

        with open(info_p, "r", encoding="utf-8", errors="ignore") as f:
            info = json.load(f)
        raw_cmts = info.get("comments") or []
        timestamps = extract_comment_timestamps_from_list(raw_cmts, duration=duration)

        tmp_p = f"{cache_path}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            with open(tmp_p, "w", encoding="utf-8") as f:
                json.dump({
                    "canonical_id": canonical_id,
                    "video_id": video_id,
                    "comment_count_scanned": len(raw_cmts),
                    "timestamps": timestamps,
                }, f, ensure_ascii=False)
            os.replace(tmp_p, cache_path)
        except Exception:
            if os.path.isfile(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
        if log_fn:
            log_fn(f"  Scanned {len(raw_cmts)} top comments -> {len(timestamps)} timestamped highlight cue(s).")
        return timestamps
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        if log_fn:
            log_fn("  Comment timestamp scan skipped (comments disabled or unavailable).")
        return []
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


def merge_comment_timestamps(
    chat_peaks: list[dict],
    comment_timestamps: list[dict],
    batch_start: float,
    batch_end: float,
    nms_gap_sec: float = 90.0,
) -> list[dict]:
    """Boosts chat peaks within ±30s of liked comment timestamps and promotes strongly liked standalone timestamps."""
    peaks = [dict(p) for p in (chat_peaks or [])]
    if not comment_timestamps:
        return peaks

    in_range_cmts = [c for c in comment_timestamps if batch_start <= float(c.get("t", -1.0)) <= batch_end]
    standalone_adds: list[dict] = []

    for ct in in_range_cmts:
        t_c = float(ct["t"])
        likes = int(ct.get("total_likes") or 0)
        cnt = int(ct.get("comment_count") or 1)
        boost_val = round(min(18.0, 4.0 + math.log1p(max(0, likes)) * 2.2 + (cnt - 1) * 1.8), 2)

        best_match = None
        best_dist = 31.0
        for pk in peaks:
            d = abs(float(pk["t"]) - t_c)
            if d <= 30.0 and d < best_dist:
                best_dist = d
                best_match = pk

        if best_match is not None:
            best_match["comment_likes"] = max(int(best_match.get("comment_likes", 0)), likes)
            best_match["comment_boost"] = round(float(best_match.get("comment_boost", 0.0)) + boost_val, 2)
            best_match["chat_score"] = round(min(99.9, float(best_match.get("chat_score", 0.0)) + boost_val), 1)
            best_match["z_score"] = round(float(best_match.get("z_score", 0.0)) + boost_val * 0.12, 2)
            if ct.get("sample_text"):
                best_match["comment_sample"] = ct["sample_text"]
        else:
            # Promote strongly liked standalone timestamp (even with no chat peak)
            if (likes >= 10 or cnt >= 2) and all(abs(float(pk["t"]) - t_c) >= nms_gap_sec for pk in peaks + standalone_adds):
                standalone_adds.append({
                    "t": round(t_c, 2),
                    "window_start": round(max(batch_start, t_c - 15.0), 2),
                    "window_end": round(min(batch_end, t_c + 10.0), 2),
                    "chat_score": round(min(92.0, 45.0 + boost_val * 1.8), 1),
                    "chat_pts": round(min(18.0, 8.0 + boost_val * 0.5), 2),
                    "distinct_reactors": 0,
                    "msg_count_win": 0,
                    "z_score": round(2.2 + boost_val * 0.15, 2),
                    "spike_mult": 1.0,
                    "msg_rate": 0.0,
                    "baseline_rate": 0.0,
                    "surge_ratio": 1.0,
                    "dominant_kind": "comment_timestamp",
                    "reactions": ["Liked Timestamp"],
                    "comment_likes": likes,
                    "comment_boost": boost_val,
                    "comment_sample": ct.get("sample_text", ""),
                    "origin": "comment_timestamp",
                })

    combined = peaks + standalone_adds
    combined.sort(key=lambda x: (float(x.get("chat_score", 0.0)) + float(x.get("comment_boost", 0.0))), reverse=True)
    return combined
