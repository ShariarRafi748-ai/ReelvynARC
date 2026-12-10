"""Reelvyn ARC - Context-Aware Multimodal Engine, 5-Hour Batch Manager & ASS Caption Renderer.
Optimized for Intel Core i5-10210U (4C/8T) with 8 GB RAM (CPU + Integrated Intel UHD QuickSync, zero paid APIs).
All models, checkpoints, cache, and temp files stay strictly inside D:\\ReelvynARC.
"""
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import re
import threading
import time
import urllib.request
import wave
from urllib.parse import parse_qs, urlparse
import cv2
import numpy as np

BATCH_SEC = 5 * 3600.0              # 5-hour batch size (18,000 seconds)
BATCH_ACTIVATION_SEC = 15 * 3600.0  # Activate sequential 5-hour batches ONLY when source >= 15 hours (54,000s)
BATCH_OVERLAP_SEC = 45.0            # look-back overlap so boundary moments keep full setup context
CHUNK_SEC = 600.0                   # 10-minute checkpointed audio/transcription chunks (low RAM, resumable)
SR = 16000
WIN = 0.5

# Semantic entertainment & storytelling prototypes for all-MiniLM-L6-v2 (works across comedy, reactions, podcasts, commentary, education, and gaming)
POSITIVE_PROTOTYPES = {
    "Funny Roast & Comedy Punchline": [
        "That joke was hilarious, everyone burst out laughing at the unexpected punchline.",
        "Funny sarcastic roast, witty comeback, and playful comedy banter that lands perfectly.",
        "Wait what did you just say, that makes no sense at all, I am crying laughing.",
    ],
    "Engaging Story & Anecdote": [
        "Let me tell you the craziest true story that happened to me, and you will not believe the ending.",
        "Here is what actually happened step by step, building up to a hilarious or shocking payoff.",
        "Remember that time when everything went completely wrong and turned into an unforgettable moment.",
    ],
    "Insightful Take & Explanation": [
        "Here is the real reason why this happens and the key insight most people completely miss.",
        "A clear, smart explanation or practical advice that makes you think differently immediately.",
        "Breaking down a surprising truth with a memorable example and a clear takeaway.",
    ],
    "Shock & Unexpected Twist": [
        "Oh my goodness what just happened, nobody saw that coming at all, complete shock and disbelief.",
        "Wait hold on how is that even possible, something completely unexpected just happened.",
        "Sudden plot twist and stunned reaction after everything seemed completely normal.",
    ],
    "Lively Debate & Hot Take": [
        "Heated funny argument and bold controversial opinion that sparks an immediate reaction.",
        "Calling out a wild mistake and passionately debating what actually happened right there.",
    ],
    "Clutch & Exciting Gameplay": [
        "Intense close fight and clutch victory at the last second under heavy pressure.",
        "Watch this play, dodging every attack and winning an impossible round.",
        "Huge high-stakes action moment where everything goes chaotic right now.",
    ],
    "Emotional & Relatable Moment": [
        "A genuinely heartfelt, relatable, or wholesome realization that hits home emotionally.",
        "Honest personal reflection about life, friendship, or hard work that resonates deeply.",
    ],
}

NEGATIVE_PROTOTYPES = [
    "Be right back going AFK for a few minutes grab some water dead air waiting screen.",
    "Let me adjust my microphone volume audio settings obs bitrate testing one two three.",
    "Hey guys welcome back to my channel make sure to like subscribe hit the notification bell use my sponsor code in the description.",
    "Thanks for watching this video see you guys in the next one goodbye peace out.",
    "Loading screen menu waiting in queue lobby nothing happening right now random rambling.",
]

LAUGH_RE = re.compile(r"\b(haha\w*|hehe\w*|lmao|lmfao|rofl|dying|laugh\w*|crying|dead|hilarious)\b", re.I)
QUESTION_RE = re.compile(r"\?|\b(why|what|how|who|where|when|wait|really|seriously|ever wonder|imagine)\b", re.I)
HOOK_RE = re.compile(
    r"\?|\b(imagine|listen|look at|watch this|you know what|hear me out|the craziest|the funniest|"
    r"the truth is|nobody talks about|here is why|here's why|never|always|literally|wait a second|"
    r"bro|guys|actually|honestly|fun fact|did you know|what if|the problem with|secret|story)\b",
    re.I,
)
REACTION_RE = re.compile(
    r"\b(no way|oh my god|what the|hold on|wait a second|are you kidding|are you serious|"
    r"bro what|let's go|lets go|holy|insane|crazy|unbelievable|clutch|cooked|nah|wild|genius)\b", re.I,
)
FILLER_RE = re.compile(
    r"\b(sponsor\w*|sponsored by|use code|promo code|subscribe|notification bell|link in description|"
    r"welcome back to|thanks for watching|see you in the next|smash that like|hit the like|"
    r"be right back|brb|can you hear me|mic check|testing one two|audio check)\b", re.I,
)
DANGLING_START_RE = re.compile(
    r"^(and|but|so|because|then|also|or|which|that's why|thats why|though|however|anyway|anyways|"
    r"yeah and|um|uh|like,|well,)\b", re.I,
)
FILLER_START_RE = re.compile(
    r"^(um+|uh+|yeah+|yep|okay|ok|alright|right|so anyway|wait wait|like|well)\b[,.!\s]*$", re.I,
)
FRAGMENT_REASON_RE = re.compile(
    r"\b(out[- ]of[- ]context|fragmented|unrelated|incomplete|no clear|random cut|mid[- ]sentence)\b", re.I,
)
DANGLING_END_RE = re.compile(
    r"\b(and|but|so|because|or|that|which|when|if|the|a|an|to|of|in|for|with|like|um|uh)\s*$", re.I,
)
TERMINAL_PUNCT_RE = re.compile(r"[.!?।\"']\s*$")


def generate_hook_title(text: str, category: str = "Highlight") -> str:
    """Extracts a crisp Opus Clip-style 4-9 word hook headline from the opening or peak line."""
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return f"{category or 'Highlight'} Moment"
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", raw) if p.strip()]
    best = parts[0] if parts else raw
    for cand in parts[:3]:
        if (HOOK_RE.search(cand) or QUESTION_RE.search(cand)) and len(cand.split()) >= 4:
            best = cand
            break
    words = best.split()
    if len(words) > 9:
        best = " ".join(words[:9]).rstrip(",;:-") + "..."
    return best[0].upper() + best[1:] if len(best) > 1 else best.upper()
STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "at", "for", "with", "it", "this", "that", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "so", "just", "like", "yeah", "uh", "um", "oh",
    "okay", "ok", "bro", "man", "do", "does", "did", "have", "has", "had", "not", "no", "yes",
})


# ---------------- Session & 5-Hour Batch Persistence ----------------
YOUTUBE_HOSTS = frozenset({
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "www.youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com",
})
YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_youtube_video_id(src: str) -> str | None:
    """Extracts the case-sensitive 11-character YouTube video ID from any supported YouTube URL."""
    s = (src or "").strip().strip('"')
    if not s or not re.match(r"^https?://", s, re.I):
        return None
    try:
        parsed = urlparse(s)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS and not host.endswith(".youtube.com") and not host.endswith(".youtu.be"):
        return None
    path_parts = [p for p in (parsed.path or "").split("/") if p]
    cand = None
    if host in ("youtu.be", "www.youtu.be") or host.endswith(".youtu.be"):
        if path_parts:
            cand = path_parts[0]
    else:
        qs = parse_qs(parsed.query or "")
        if qs.get("v"):
            cand = qs["v"][0]
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v", "e"):
            cand = path_parts[1]
    if cand and YT_ID_RE.match(cand):
        return cand
    return None


def canonical_source_id(src: str) -> str:
    """Returns a case-preserving canonical identity string for YouTube URLs, other URLs, or local files."""
    s = (src or "").strip().strip('"')
    if re.match(r"^https?://", s, re.I):
        vid = extract_youtube_video_id(s)
        if vid:
            return f"youtube:{vid}"
        parsed = urlparse(s)
        scheme = (parsed.scheme or "https").lower()
        netloc = (parsed.netloc or "").lower()
        path = parsed.path or ""
        query = f"?{parsed.query}" if parsed.query else ""
        return f"url:{scheme}://{netloc}{path}{query}"
    if not s:
        return "empty:"
    return f"file:{os.path.normcase(os.path.abspath(s))}"


def source_key(src: str) -> str:
    cid = canonical_source_id(src)
    return hashlib.sha256(cid.encode("utf-8", errors="ignore")).hexdigest()[:16]


def compute_batches(
    total_dur: float,
    batch_sec: float = BATCH_SEC,
    activation_sec: float = BATCH_ACTIVATION_SEC,
) -> list:
    total_dur = max(1.0, float(total_dur))
    if total_dur < float(activation_sec):
        return [{
            "index": 1,
            "start": 0.0,
            "end": round(total_dur, 2),
            "label": f"Full Video (00:00:00–{fmt_hms(total_dur)})",
            "batch_mode": False,
        }]

    batches = []
    idx = 1
    t = 0.0
    while t < total_dur - 1.0:
        end = min(total_dur, t + batch_sec)
        # Only merge an insignificantly tiny tail (< 60s) so 15h->3, 16h->4, 20h->4, 25h->5 hold strictly.
        if batches and (end - t) < 60.0:
            batches[-1]["end"] = round(end, 2)
            batches[-1]["label"] = f"Batch {batches[-1]['index']} ({fmt_hms(batches[-1]['start'])}–{fmt_hms(end)})"
            break
        batches.append({
            "index": idx,
            "start": round(t, 2),
            "end": round(end, 2),
            "label": f"Batch {idx} ({fmt_hms(t)}–{fmt_hms(end)})",
            "batch_mode": True,
        })
        t = end
        idx += 1
    return batches


def fmt_hms(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class BatchSessionStore:
    """Persists 5-hour batch progress, checkpoints, and selected moments on D:\\ReelvynARC\\cache\\sessions."""

    def __init__(self, cache_root: str):
        self.root = os.path.join(cache_root, "sessions")
        self._lock = threading.Lock()
        os.makedirs(self.root, exist_ok=True)

    def session_dir(self, src: str) -> str:
        d = os.path.join(self.root, source_key(src))
        os.makedirs(d, exist_ok=True)
        return d

    def state_path(self, src: str) -> str:
        return os.path.join(self.session_dir(src), "session.json")

    def load(self, src: str) -> dict | None:
        with self._lock:
            p = self.state_path(src)
            if not os.path.isfile(p):
                return None
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None

    def init_or_resume(self, src: str, meta: dict, resume: bool = True) -> dict:
        cid = canonical_source_id(src)
        vid = str((meta or {}).get("video_id") or extract_youtube_video_id(src) or "")
        existing = self.load(src) if resume else None
        dur = float(meta.get("duration") or 0.0)
        batches = compute_batches(dur)
        batch_mode = bool(batches and batches[0].get("batch_mode", False))
        if existing and (
            existing.get("canonical_id") == cid
            or (not existing.get("canonical_id") and existing.get("source") == src)
        ):
            old_done = {int(k): v for k, v in existing.get("completed_batches", {}).items()}
            existing["canonical_id"] = cid
            existing["video_id"] = vid
            existing["source"] = src
            existing["duration"] = dur
            existing["title"] = meta.get("title", existing.get("title", ""))
            existing["batches"] = batches
            existing["total_batches"] = len(batches)
            existing["batch_mode"] = batch_mode
            existing["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            next_b = 1
            for b in batches:
                if b["index"] not in old_done:
                    next_b = b["index"]
                    break
            else:
                next_b = len(batches)
            existing["current_batch"] = min(max(1, int(existing.get("current_batch", next_b))), len(batches))
            self.save(src, existing)
            return existing

        st = {
            "session_id": source_key(src),
            "canonical_id": cid,
            "video_id": vid,
            "source": src,
            "title": meta.get("title", ""),
            "duration": dur,
            "batches": batches,
            "total_batches": len(batches),
            "batch_mode": batch_mode,
            "current_batch": 1,
            "completed_batches": {},
            "selected_moments": [],
            "interrupted_stage": None,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.save(src, st)
        return st

    def save(self, src: str, state: dict):
        with self._lock:
            state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            p = self.state_path(src)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f"{p}.{threading.get_ident()}.{time.time_ns()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
                f.flush()
            for attempt in range(6):
                try:
                    os.replace(tmp, p)
                    return
                except PermissionError:
                    if attempt == 5:
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def list_resumable(self) -> list:
        out = []
        with self._lock:
            if not os.path.isdir(self.root):
                return out
            for name in os.listdir(self.root):
                p = os.path.join(self.root, name, "session.json")
                if os.path.isfile(p):
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            st = json.load(f)
                        tot = int(st.get("total_batches", 1))
                        is_batch = bool(st.get("batch_mode", False) or tot > 1)
                        if not is_batch:
                            continue
                        done_cnt = len(st.get("completed_batches", {}))
                        if done_cnt < tot or st.get("interrupted_stage"):
                            out.append({
                                "session_id": st.get("session_id", name),
                                "source": st.get("source", ""),
                                "title": st.get("title", "Untitled"),
                                "duration": st.get("duration", 0),
                                "completed_batches": done_cnt,
                                "total_batches": tot,
                                "next_batch": st.get("current_batch", 1),
                                "interrupted_stage": st.get("interrupted_stage"),
                                "updated_at": st.get("updated_at", ""),
                            })
                    except Exception:
                        pass
        out.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return out[:10]


# ---------------- Rich Acoustic Feature Extraction ----------------
class AcousticAccumulator:
    """Computes per-0.5s loudness, speech ratio, high-arousal vocal excitement, spectral flux (laughter/gasps),
    and normalized spectral centroid (pitch shift) from streamed 16kHz s16le PCM."""

    def __init__(self):
        self.n = int(SR * WIN)                        # 8000 samples per 0.5s window
        self.sub_n = self.n // 4                      # 2000 samples (125ms) for intra-window laughter/burst flux
        self.freqs = np.fft.rfftfreq(self.n, 1.0 / SR)
        self.speech_band = (self.freqs >= 300) & (self.freqs <= 3400)
        self.excite_band = (self.freqs >= 1200) & (self.freqs <= 4800)
        self.window = np.hanning(self.n).astype(np.float32)
        self.sub_win = np.hanning(self.sub_n).astype(np.float32)
        self.dbs = []
        self.speech = []
        self.excite = []
        self.flux = []
        self.centroid = []
        self._left = b""

    def feed(self, pcm_bytes: bytes) -> bytes:
        """Feed raw s16le bytes, returning the aligned bytes consumed (for optional chunk WAV writing)."""
        data = self._left + pcm_bytes
        use = (len(data) // (self.n * 2)) * (self.n * 2)
        self._left = data[use:]
        if not use:
            return b""
        x = np.frombuffer(data[:use], dtype=np.int16).astype(np.float32) / 32768.0
        x = x.reshape(-1, self.n)
        rms = np.sqrt(np.mean(x ** 2, axis=1)) + 1e-9
        self.dbs.extend((20.0 * np.log10(rms)).tolist())

        spec = np.abs(np.fft.rfft(x * self.window, axis=1)) ** 2
        tot = spec.sum(axis=1) + 1e-12
        self.speech.extend((spec[:, self.speech_band].sum(axis=1) / tot).tolist())
        self.excite.extend((spec[:, self.excite_band].sum(axis=1) / tot).tolist())

        # Spectral centroid normalized to 0..1 over 300..4200 Hz
        mag = np.sqrt(spec)
        cent_hz = (mag * self.freqs).sum(axis=1) / (mag.sum(axis=1) + 1e-9)
        self.centroid.extend(np.clip((cent_hz - 300.0) / 3900.0, 0.0, 1.0).tolist())

        # Sub-window spectral flux (captures rhythmic ha-ha-ha laughter bursts & sudden gasps)
        xs = x.reshape(-1, 4, self.sub_n) * self.sub_win
        sub_mag = np.abs(np.fft.rfft(xs, axis=2))
        sub_mag = sub_mag / (np.sum(sub_mag, axis=2, keepdims=True) + 1e-9)
        diff = np.maximum(0.0, sub_mag[:, 1:, :] - sub_mag[:, :-1, :])
        fl = np.mean(np.sum(diff, axis=2), axis=1)
        self.flux.extend(fl.tolist())
        return data[:use]

    def arrays(self) -> dict:
        return {
            "db": np.array(self.dbs, dtype=np.float32),
            "speech": np.array(self.speech, dtype=np.float32),
            "excite": np.array(self.excite, dtype=np.float32),
            "flux": np.array(self.flux, dtype=np.float32),
            "centroid": np.array(self.centroid, dtype=np.float32),
        }


def rolling_median_fast(arr: np.ndarray, half_win: int) -> np.ndarray:
    """Vectorized rolling median (~25x faster than Python loop on 5-hour arrays)."""
    n = len(arr)
    if n == 0:
        return arr
    w = min(n, max(3, 2 * half_win + 1))
    if w % 2 == 0:
        w -= 1
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    # Subsample stride of 4 (2.0s) and interpolate back to keep RAM tiny (<5 MB) on 36,000-len 5h arrays
    step = 4 if n > 1200 else 1
    views = np.lib.stride_tricks.sliding_window_view(padded, w)[::step]
    meds = np.median(views, axis=-1)
    if step == 1:
        return meds.astype(np.float32)
    idx_sub = np.arange(0, n, step)
    return np.interp(np.arange(n), idx_sub, meds).astype(np.float32)


def compute_acoustic_curve(feats: dict, offset_sec: float = 0.0) -> tuple[np.ndarray, dict]:
    """Combines loudness dynamics, vocal excitement, rhythmic laughter/flux, and pitch jumps."""
    db = feats["db"]
    cnt = len(db)
    if cnt == 0:
        return np.zeros(0, dtype=np.float32), {}
    k = int(60.0 / WIN)
    base_db = rolling_median_fast(db, k)
    loud_rise = db - base_db
    sustained = np.convolve(db, np.ones(6, dtype=np.float32) / 6.0, mode="same") - base_db
    prev = np.convolve(db, np.ones(4, dtype=np.float32) / 4.0, mode="same")
    prev = np.concatenate([[db[0]], prev[:-1]])
    jump = np.clip(db - prev, 0.0, None)

    speech = feats.get("speech", np.full(cnt, 0.5, dtype=np.float32))
    excite = feats.get("excite", np.full(cnt, 0.25, dtype=np.float32))
    flux = feats.get("flux", np.zeros(cnt, dtype=np.float32))
    centroid = feats.get("centroid", np.full(cnt, 0.3, dtype=np.float32))

    base_cent = rolling_median_fast(centroid, int(30.0 / WIN))
    pitch_jump = np.clip(centroid - base_cent, 0.0, 0.6)

    base_flux = rolling_median_fast(flux, int(30.0 / WIN))
    burst_laugh = np.clip(flux - base_flux, 0.0, 0.5) * 14.0

    # Rich prosodic/reaction curve (still works even if speech isn't screaming loud)
    curve = (
        np.clip(loud_rise, -6.0, 24.0) * 0.85
        + 0.35 * np.clip(sustained, 0.0, 18.0)
        + 0.45 * np.clip(jump, 0.0, 16.0)
        + 2.8 * np.clip(speech - 0.42, 0.0, 0.55)
        + 4.2 * np.clip(excite - 0.22, 0.0, 0.55)
        + burst_laugh
        + 5.5 * pitch_jump
    ).astype(np.float32)
    return curve, {"loud_rise": loud_rise, "jump": jump, "burst_laugh": burst_laugh, "pitch_jump": pitch_jump}


# ---------------- Local MiniLM-L6-v2 ONNX Semantic Engine ----------------
class MiniLMSemanticScorer:
    """Runs quantized all-MiniLM-L6-v2 (~23 MB ONNX, ~50 MB RAM) on CPU to evaluate genuine
    conversational meaning, humor/surprise/gameplay archetypes, and setup->payoff narrative shifts."""

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.sess = None
        self.tok = None
        self.in_names = []
        self.pos_embs = {}
        self.neg_emb = None

    def load(self) -> bool:
        sem_dir = os.path.join(self.models_dir, "minilm")
        onnx_p = os.path.join(sem_dir, "onnx", "model_quantized.onnx")
        tok_p = os.path.join(sem_dir, "tokenizer.json")
        if not (os.path.isfile(onnx_p) and os.path.isfile(tok_p)):
            try:
                from huggingface_hub import hf_hub_download
                os.makedirs(sem_dir, exist_ok=True)
                onnx_p = hf_hub_download(repo_id="Xenova/all-MiniLM-L6-v2",
                                         filename="onnx/model_quantized.onnx", local_dir=sem_dir)
                tok_p = hf_hub_download(repo_id="Xenova/all-MiniLM-L6-v2",
                                        filename="tokenizer.json", local_dir=sem_dir)
            except Exception:
                return False
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(onnx_p, sess_options=so, providers=["CPUExecutionProvider"])
            self.in_names = [i.name for i in self.sess.get_inputs()]
            self.tok = Tokenizer.from_file(tok_p)
            self.tok.enable_truncation(max_length=128)
            self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
            for cat, sents in POSITIVE_PROTOTYPES.items():
                self.pos_embs[cat] = self.encode(sents)
            self.neg_emb = self.encode(NEGATIVE_PROTOTYPES)
            return True
        except Exception:
            self.unload()
            return False

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts or self.sess is None:
            return np.zeros((len(texts), 384), dtype=np.float32)
        out_all = []
        for i in range(0, len(texts), 32):
            batch = [t if t.strip() else "." for t in texts[i:i + 32]]
            encs = self.tok.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.in_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            token_embs = self.sess.run(None, feed)[0]               # [B, L, 384]
            m_exp = mask[:, :, None].astype(np.float32)
            pooled = (token_embs * m_exp).sum(axis=1) / np.maximum(m_exp.sum(axis=1), 1e-9)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-9
            out_all.append((pooled / norms).astype(np.float32))
        return np.vstack(out_all)

    def unload(self):
        self.sess = None
        self.tok = None
        self.pos_embs = {}
        self.neg_emb = None
        gc.collect()


# ---------------- Candidate Discovery, Boundary Shaping & Contextual Scoring ----------------
def _is_sentence_boundary(prev_seg: dict | None, curr_seg: dict) -> bool:
    """True if curr_seg begins a fresh sentence or thought after punctuation or a natural pause."""
    if prev_seg is None:
        return True
    gap = float(curr_seg["start"]) - float(prev_seg["end"])
    if gap >= 0.55:
        return True
    prev_txt = (prev_seg.get("text") or "").strip()
    if TERMINAL_PUNCT_RE.search(prev_txt):
        return True
    return False


def _lexical_richness(text: str) -> float:
    """Returns ratio of meaningful unique content words (0..1) to reject repetitive rambling."""
    toks = re.findall(r"[a-zA-Z0-9\u0900-\u09FF']+", text.lower())
    if len(toks) < 4:
        return 0.0
    content = [w for w in toks if len(w) >= 3 and w not in STOPWORDS]
    if not content:
        return 0.0
    return len(set(content)) / max(1.0, float(len(toks)))


def refine_clip_bounds(center_t: float, target_len: float, transcript: list[dict],
                       batch_start: float, batch_end: float, acoustic_curve: np.ndarray,
                       audio_offset: float) -> tuple[float, float]:
    """Shapes clip start & end around true sentence/thought boundaries so every clip opens on a clean
    hook/setup and finishes its punchline/conclusion cleanly without mid-sentence cuts or dead air."""
    min_dur = max(12.0, min(16.0, target_len * 0.58))
    max_dur = min(90.0, max(target_len * 1.32, target_len + 8.0))
    ideal_pre = target_len * 0.45
    ideal_post = target_len * 0.55

    raw_s = max(batch_start, center_t - ideal_pre)
    raw_e = min(batch_end, center_t + ideal_post)
    if raw_e - raw_s < min_dur:
        if raw_s == batch_start:
            raw_e = min(batch_end, raw_s + target_len)
        else:
            raw_s = max(batch_start, raw_e - target_len)

    if not transcript:
        return round(raw_s, 2), round(raw_e, 2)

    # 1. Find cleanest sentence/thought start near raw_s (pull back up to 8.0s or step forward to next clean start)
    best_s = raw_s
    start_candidates: list[tuple[float, float]] = []
    for i, seg in enumerate(transcript):
        s_t = float(seg["start"])
        if s_t < max(batch_start, raw_s - 8.5):
            continue
        if s_t > min(center_t - 2.0, raw_s + 7.5):
            break
        prev_seg = transcript[i - 1] if i > 0 else None
        is_bound = _is_sentence_boundary(prev_seg, seg)
        txt = (seg.get("text") or "").strip()
        dangling = bool(DANGLING_START_RE.match(txt))
        filler_start = bool(FILLER_START_RE.match(txt)) or len(txt.split()) < 3
        hook_hit = bool(HOOK_RE.search(txt) or QUESTION_RE.search(txt))
        dist = abs(s_t - raw_s)
        # Opus Clip Hook-Snap: start cleanly on the hook/question line, skip dead filler openings
        quality = (
            (4.0 if is_bound else 0.0)
            - (3.0 if dangling else 0.0)
            - (2.5 if filler_start else 0.0)
            + (3.0 if (hook_hit and not dangling) else 0.0)
            - dist * 0.35
        )
        start_candidates.append((quality, max(batch_start, s_t - 0.22)))

    if start_candidates:
        start_candidates.sort(key=lambda x: x[0], reverse=True)
        best_s = start_candidates[0][1]
    else:
        for seg in transcript:
            if seg["start"] < raw_s < seg["end"]:
                if raw_s - seg["start"] <= 6.0 and seg["start"] >= batch_start:
                    best_s = max(batch_start, seg["start"] - 0.20)
                else:
                    for w in (seg.get("words") or []):
                        if w["start"] >= raw_s - 0.35:
                            best_s = max(batch_start, w["start"] - 0.15)
                            break
                break

    # Trim leading dead silence (> 1.6s before first speech)
    in_win = [seg for seg in transcript if seg["end"] > best_s and seg["start"] < raw_e + 8.0]
    if in_win and in_win[0]["start"] - best_s > 1.6 and in_win[0]["start"] < center_t - 1.5:
        best_s = max(batch_start, float(in_win[0]["start"]) - 0.25)

    # 2. Find cleanest sentence/payoff ending near raw_e (extend up to +7.5s within max_dur to finish thought)
    best_e = raw_e
    end_candidates: list[tuple[float, float]] = []
    for i, seg in enumerate(transcript):
        e_t = float(seg["end"])
        if e_t < max(best_s + min_dur * 0.85, raw_e - 6.0):
            continue
        if e_t > min(batch_end, best_s + max_dur, raw_e + 7.5):
            break
        nxt_seg = transcript[i + 1] if i + 1 < len(transcript) else None
        gap_after = (float(nxt_seg["start"]) - e_t) if nxt_seg is not None else 1.5
        txt = (seg.get("text") or "").strip()
        has_term = bool(TERMINAL_PUNCT_RE.search(txt))
        dangling_end = bool(DANGLING_END_RE.search(txt))
        dist = abs(e_t - raw_e)
        quality = (
            (4.5 if has_term else 0.0)
            + (2.5 if gap_after >= 0.45 else 0.0)
            - (4.0 if dangling_end else 0.0)
            - dist * 0.30
        )
        end_candidates.append((quality, min(batch_end, e_t + 0.32)))

    if end_candidates:
        end_candidates.sort(key=lambda x: x[0], reverse=True)
        best_e = end_candidates[0][1]
    else:
        for seg in in_win:
            if seg["start"] < best_e < seg["end"]:
                if seg["end"] - best_s <= max_dur and seg["end"] <= batch_end:
                    best_e = min(batch_end, seg["end"] + 0.32)
                else:
                    for w in reversed(seg.get("words") or []):
                        if w["end"] <= best_s + max_dur:
                            best_e = min(batch_end, w["end"] + 0.22)
                            break
                break

    # Extend slightly if laughter/reaction is still peaking right at best_e
    idx_e = int((best_e - audio_offset) / WIN)
    if 0 <= idx_e < len(acoustic_curve) - 4 and best_e - best_s + 2.0 <= max_dur:
        if float(np.max(acoustic_curve[idx_e:idx_e + 4])) > 8.0:
            best_e = min(batch_end, best_e + 1.8)

    # Trim trailing dead air (> 1.8s after last spoken word when acoustic energy is quiet)
    spoken_in = [seg for seg in transcript if seg["end"] > best_s and seg["start"] < best_e]
    if spoken_in:
        last_sp_e = float(spoken_in[-1]["end"])
        if best_e - last_sp_e > 1.8 and (last_sp_e + 0.45) - best_s >= min_dur:
            i_tail0 = max(0, int((last_sp_e - audio_offset) / WIN))
            i_tail1 = min(len(acoustic_curve), int((best_e - audio_offset) / WIN))
            if i_tail1 <= i_tail0 or float(np.max(acoustic_curve[i_tail0:i_tail1])) < 6.0:
                best_e = min(batch_end, last_sp_e + 0.45)

    # Enforce [min_dur, max_dur]
    if best_e - best_s < min_dur:
        need = min_dur - (best_e - best_s)
        best_e = min(batch_end, best_e + need * 0.65)
        best_s = max(batch_start, best_e - min_dur)
    elif best_e - best_s > max_dur:
        best_e = best_s + max_dur

    return round(best_s, 2), round(best_e, 2)


def discover_and_rank_candidates(
    feats: dict,
    audio_offset: float,
    transcript: list[dict],
    batch_start: float,
    batch_end: float,
    top_k: int,
    target_len: float,
    min_score: float,
    models_dir: str,
    prior_moments: list[dict] | None = None,
    progress_cb=None,
    shortlist_cap: int | None = None,
    cancel_cb=None,
    chat_peaks: list[dict] | None = None,
) -> list[dict]:
    """Meaning-first tri-path discovery (Story/Dialogue Boundaries -> Acoustic Reactions -> Live Chat Peaks)
    + MiniLM semantic storytelling ranking + self-contained thought completeness scoring."""
    curve, sub_curves = compute_acoustic_curve(feats, audio_offset)
    cnt = len(curve)
    if cnt == 0:
        return []

    batch_dur = batch_end - batch_start
    skip_head = min(15.0, max(0.0, batch_dur * 0.06)) if batch_start == 0 else 0.0
    skip_tail = min(10.0, max(0.0, batch_dur * 0.04)) if batch_dur >= 90.0 else 3.0
    has_rich_transcript = len(transcript or []) >= 6
    min_gap = max(10.0, target_len * 0.80)
    raw_centers: list[tuple[float, str]] = []

    # Path A (PRIMARY when speech exists): Sentence-boundary Story & Conversational Windows
    # Anchors windows at natural sentence/pause starts instead of a blind time grid!
    if transcript:
        conv_cands: list[tuple[float, float]] = []
        last_anchor = -9999.0
        anchor_step = max(6.0, target_len * 0.30)
        for i, seg in enumerate(transcript):
            s_t = float(seg["start"])
            if s_t < batch_start + skip_head or s_t > batch_end - max(skip_tail, target_len * 0.45):
                continue
            prev_seg = transcript[i - 1] if i > 0 else None
            if not _is_sentence_boundary(prev_seg, seg):
                continue
            if s_t - last_anchor < anchor_step:
                continue
            last_anchor = s_t
            w_s = s_t
            w_e = min(batch_end, s_t + target_len)
            segs = [s for s in transcript if s["end"] > w_s and s["start"] < w_e]
            txt = " ".join(s["text"] for s in segs).strip()
            words_cnt = len(txt.split())
            if words_cnt < 12:
                continue
            first_txt = (segs[0].get("text") or "").strip() if segs else ""
            richness = _lexical_richness(txt)
            # Pre-score for opening hook, storytelling richness, laughter/reaction payoff, and clean boundaries
            disc_h = (
                (3.5 if HOOK_RE.search(first_txt) else 0.0)
                + (2.5 if QUESTION_RE.search(txt) else 0.0)
                + (3.8 if LAUGH_RE.search(txt) else 0.0)
                + (3.2 if REACTION_RE.search(txt) else 0.0)
                + min(3.0, richness * 6.5)
                + min(2.4, txt.count("!") * 0.7)
                + min(2.4, len(segs) * 0.35)
                - (4.0 if DANGLING_START_RE.match(first_txt) else 0.0)
                - (9.0 if FILLER_RE.search(txt) else 0.0)
            )
            conv_cands.append((disc_h + min(2.5, words_cnt / 28.0), round((w_s + w_e) * 0.5, 2)))
        conv_cands.sort(reverse=True)
        for _, tc in conv_cands[:max(28, top_k * 4)]:
            if all(abs(tc - c[0]) >= min_gap * 0.68 for c in raw_centers):
                raw_centers.append((tc, "dialogue"))

    # Path B: Acoustic / laughter / reaction peaks (secondary when speech exists, primary for pure gameplay/silent clips)
    ac_limit = max(14, top_k * 2) if has_rich_transcript else max(24, top_k * 3)
    ac_added = 0
    for idx in np.argsort(curve)[::-1]:
        t = audio_offset + idx * WIN
        if t < batch_start + skip_head or t > batch_end - skip_tail:
            continue
        if all(abs(t - c[0]) >= min_gap * 0.75 for c in raw_centers):
            raw_centers.append((t, "acoustic"))
            ac_added += 1
        if ac_added >= ac_limit:
            break

    # Path C: YouTube Live Chat pre-peak anchors (20s pre-peak window -> locates on-screen event before chat spike)
    chat_pk_list = [
        cp for cp in (chat_peaks or [])
        if batch_start <= float(cp.get("t", -1.0)) <= batch_end
    ]
    if chat_pk_list:
        p65_curve = float(np.percentile(curve, 65)) if cnt else 0.0
        for cp in chat_pk_list:
            t_pk = float(cp["t"])
            win_s = max(batch_start, float(cp.get("window_start", t_pk - 20.0)))
            a0 = max(0, int((win_s - audio_offset) / WIN))
            a1 = min(cnt, max(a0 + 1, int((t_pk - audio_offset) / WIN)))
            if a1 > a0 and float(np.max(curve[a0:a1])) > p65_curve:
                event_t = audio_offset + (a0 + int(np.argmax(curve[a0:a1]))) * WIN
            else:
                segs_pre = [s for s in (transcript or []) if s["end"] > win_s and s["start"] < t_pk]
                if segs_pre:
                    mid_seg = segs_pre[len(segs_pre) // 2]
                    event_t = (float(mid_seg["start"]) + float(mid_seg["end"])) * 0.5
                else:
                    event_t = max(batch_start + 3.0, t_pk - min(6.0, max(2.0, (t_pk - win_s) * 0.35)))
            event_t = max(batch_start + 2.0, min(batch_end - 2.0, event_t))
            if all(abs(event_t - c[0]) >= min_gap * 0.60 for c in raw_centers):
                raw_centers.append((event_t, "chat"))

    if not raw_centers:
        return []

    # Build adaptive sentence-aligned clip windows for each candidate
    candidates = []
    prior = prior_moments or []
    for center_t, origin in raw_centers:
        c_s, c_e = refine_clip_bounds(center_t, target_len, transcript, batch_start, batch_end, curve, audio_offset)
        if any(abs(center_t - float(pm.get("center", -9999))) < target_len * 0.75 for pm in prior):
            continue
        segs = [s for s in transcript if s["end"] > c_s and s["start"] < c_e]
        full_txt = " ".join(s["text"] for s in segs).strip()
        hook_cut = c_s + min(6.0, (c_e - c_s) * 0.25)
        mid_t = c_s + (c_e - c_s) * 0.45
        hook_txt = " ".join(s["text"] for s in segs if s["start"] < hook_cut).strip()
        setup_txt = " ".join(s["text"] for s in segs if s["start"] < mid_t).strip()
        payoff_txt = " ".join(s["text"] for s in segs if s["end"] >= mid_t).strip()

        i0 = max(0, int((c_s - audio_offset) / WIN))
        i1 = min(cnt, max(i0 + 1, int((c_e - audio_offset) / WIN)))
        ac_slice = curve[i0:i1]
        ac_peak = float(np.max(ac_slice)) if len(ac_slice) else 0.0
        ac_p85 = float(np.percentile(ac_slice, 85)) if len(ac_slice) else 0.0
        laugh_v = float(np.max(sub_curves["burst_laugh"][i0:i1])) if len(ac_slice) else 0.0
        jump_v = float(np.max(sub_curves["jump"][i0:i1])) if len(ac_slice) else 0.0

        # Check if acoustic payoff happens in the second half (setup -> climax energy curve!)
        half_i = max(1, len(ac_slice) // 2)
        back_energy = float(np.max(ac_slice[half_i:])) if len(ac_slice) > 2 else ac_peak
        front_energy = float(np.median(ac_slice[:half_i])) if len(ac_slice) > 2 else 0.0
        crescendo = max(0.0, back_energy - front_energy)

        pk_local = int(np.argmax(ac_slice)) if len(ac_slice) else 0
        pk_t = round(c_s + pk_local * WIN, 2)

        candidates.append({
            "center": round(center_t, 2),
            "t": pk_t if origin == "acoustic" else round(center_t, 2),
            "start": c_s,
            "end": c_e,
            "dur": round(c_e - c_s, 2),
            "origin": origin,
            "segs": segs,
            "text": full_txt,
            "hook_text": hook_txt,
            "setup_text": setup_txt,
            "payoff_text": payoff_txt,
            "ac_peak": ac_peak,
            "ac_p85": ac_p85,
            "laugh_v": laugh_v,
            "jump_v": jump_v,
            "crescendo": crescendo,
        })

    # Run MiniLM-L6-v2 ONNX semantic evaluation sequentially (low RAM)
    if cancel_cb:
        cancel_cb()
    if progress_cb:
        progress_cb("contextual", 0, len(candidates), "windows")
    scorer = MiniLMSemanticScorer(models_dir)
    sem_ok = scorer.load()
    try:
        if sem_ok and any(c["text"] for c in candidates):
            full_embs = scorer.encode([c["text"] for c in candidates])
            if cancel_cb:
                cancel_cb()
            setup_embs = scorer.encode([c["setup_text"] for c in candidates])
            if cancel_cb:
                cancel_cb()
            payoff_embs = scorer.encode([c["payoff_text"] for c in candidates])
            if cancel_cb:
                cancel_cb()

            for idx, c in enumerate(candidates):
                if cancel_cb:
                    cancel_cb()
                if not c["text"]:
                    c["sem_score"] = 0.0
                    c["arc_score"] = 0.0
                    c["category"] = "Audio Reaction"
                    continue
                fe = full_embs[idx]
                pe = payoff_embs[idx]
                best_cat, best_sim = "Moment", -1.0
                for cat, proto_mat in scorer.pos_embs.items():
                    sim = max(float(np.max(proto_mat @ fe)), float(np.max(proto_mat @ pe)))
                    if sim > best_sim:
                        best_sim = sim
                        best_cat = cat
                neg_sim = float(np.max(scorer.neg_emb @ fe)) if scorer.neg_emb is not None else 0.0

                # Setup -> Payoff semantic turn (rewards genuine twist/punchline/conclusion when both halves have real substance)
                if len(c["setup_text"].split()) >= 6 and len(c["payoff_text"].split()) >= 6:
                    shift = float(1.0 - np.dot(setup_embs[idx], payoff_embs[idx]))
                    arc_bonus = min(8.0, max(0.0, (shift - 0.18) * 13.0))
                else:
                    arc_bonus = 0.0

                # Topic coherence check across candidate (rewards cohesive single-story flow vs random cuts)
                coh_bonus = 0.0
                segs_c = c.get("segs") or []
                if len(segs_c) >= 3 and len(c["setup_text"].split()) >= 4 and len(c["payoff_text"].split()) >= 4:
                    topic_sim = float(np.dot(setup_embs[idx], payoff_embs[idx]))
                    if 0.32 <= topic_sim <= 0.85:
                        coh_bonus = 4.0
                    elif topic_sim < 0.14:
                        coh_bonus = -5.0

                sem_pts = max(0.0, (best_sim - 0.15) * 48.0) - max(0.0, (neg_sim - 0.28) * 34.0) + coh_bonus
                c["sem_score"] = round(min(30.0, sem_pts), 2)
                c["arc_score"] = round(arc_bonus, 2)
                c["category"] = best_cat
                if progress_cb and (idx + 1) % 4 == 0:
                    progress_cb("contextual", idx + 1, len(candidates), "windows")
        else:
            for c in candidates:
                c["sem_score"] = 0.0
                c["arc_score"] = 0.0
                c["category"] = "Audio Highlight"
    finally:
        scorer.unload()

    # Combine Storytelling/Meaning + Hook + Completeness + Capped Audio + Live Chat
    for c in candidates:
        txt = c["text"]
        words = txt.split()
        wc = len(words)
        segs = c["segs"]
        first_txt = (segs[0].get("text") or "").strip() if segs else ""
        last_txt = (segs[-1].get("text") or "").strip() if segs else ""
        richness = _lexical_richness(txt)

        # 1. Discourse, hook & emotional/comedy cues
        disc = 0.0
        reasons: list[str] = []
        has_hook = bool(HOOK_RE.search(c["hook_text"] or first_txt))
        if has_hook and not DANGLING_START_RE.match(first_txt):
            disc += 4.5
            reasons.append("Strong opening hook")
        if QUESTION_RE.search(c["setup_text"]) and len(c["payoff_text"].split()) >= 5:
            disc += 4.5
            reasons.append("Q&A setup→payoff")
        if LAUGH_RE.search(txt):
            disc += 4.5
            reasons.append("Comedy/laughter payoff")
        rx_hits = len(REACTION_RE.findall(txt))
        disc += min(5.5, rx_hits * 2.0)
        if FILLER_RE.search(txt):
            disc -= 16.0                                        # strongly reject intros, outros, sponsor reads

        # 2. Meaningfulness & self-contained completeness score
        comp = 0.0
        if wc >= 24:
            comp += 6.5
        elif wc >= 14:
            comp += 4.5
        elif wc >= 7:
            comp += 2.0
        elif has_rich_transcript:
            comp -= 8.0                                         # penalize random no-speech bangs in talking videos

        # Substance / lexical diversity (penalizes repetitive filler chatter)
        if richness >= 0.36:
            comp += 4.0
            reasons.append("Rich dialogue")
        elif richness >= 0.24:
            comp += 2.0
        elif has_rich_transcript and wc >= 8:
            comp -= 3.5

        # Setup -> Development -> Payoff structure
        if len(c["setup_text"].split()) >= 6 and len(c["payoff_text"].split()) >= 6:
            comp += 5.0
            if c["arc_score"] >= 3.0 or c["crescendo"] >= 4.0:
                reasons.append("Complete story arc")

        # Clean sentence start & clean sentence end (avoid mid-sentence random cuts)
        if first_txt and not DANGLING_START_RE.match(first_txt):
            comp += 2.5
        elif first_txt:
            comp -= 4.0
        if last_txt and TERMINAL_PUNCT_RE.search(last_txt) and not DANGLING_END_RE.search(last_txt):
            comp += 2.5
        elif last_txt and DANGLING_END_RE.search(last_txt):
            comp -= 3.5

        # Dramatic beat / comedic pause inside clip
        pauses = [segs[k]["start"] - segs[k - 1]["end"] for k in range(1, len(segs))]
        if any(0.35 <= p <= 1.8 for p in pauses):
            comp += 2.0

        # 3. Acoustic score (capped so loud random noise cannot beat a genuinely meaningful story/joke)
        ac_cap = 20.0 if has_rich_transcript else 28.0
        ac_pts = min(ac_cap, max(0.0, c["ac_peak"] * 0.90 + c["ac_p85"] * 0.35 + c["laugh_v"] * 0.65 + min(3.5, c["crescendo"] * 0.35)))
        ctx_pts = max(0.0, c["sem_score"] + c["arc_score"] + disc)

        # 4. Live Chat Replay peak overlap (pre-peak analysis window [window_start, t_peak + 5s])
        best_cp = None
        for cp in chat_pk_list:
            cp_ws = float(cp.get("window_start", float(cp["t"]) - 20.0))
            cp_te = float(cp["t"]) + 5.0
            if cp_ws <= c["end"] and cp_te >= c["start"]:
                if best_cp is None or float(cp.get("chat_score", 0.0)) > float(best_cp.get("chat_score", 0.0)):
                    best_cp = cp
        c["chat_pts"] = round(float(best_cp.get("chat_pts", 0.0)), 2) if best_cp else 0.0
        c["chat_score"] = round(float(best_cp.get("chat_score", 0.0)), 1) if best_cp else 0.0
        c["chat_peak_t"] = round(float(best_cp.get("t", 0.0)), 2) if best_cp else None
        c["chat_reactions"] = list(best_cp.get("reactions") or [])[:4] if best_cp else []
        if best_cp and c["chat_score"] >= 35.0:
            reasons.append("Audience chat spike")
            if c.get("category") in ("Audio Reaction", "Audio Highlight", "Moment"):
                c["category"] = "Chat Peak Reaction"

        c["audio_pts"] = round(ac_pts, 2)
        c["context_pts"] = round(min(42.0, ctx_pts), 2)
        c["complete_pts"] = round(max(0.0, min(22.0, comp)), 2)
        c["hits"] = rx_hits
        c["reason"] = " · ".join(reasons[:2]) if reasons else ("Self-contained moment" if wc >= 12 else "High-energy reaction")
        c["hook_title"] = generate_hook_title(txt, c.get("category", "Highlight"))
        c["hook_score"] = int(max(10, min(99, round((12.0 if has_hook else 5.0) * 3.8 + min(12.0, ac_pts * 0.5) * 2.5))))
        c["flow_score"] = int(max(10, min(99, round((c["complete_pts"] / 22.0) * 95.0))))
        c["value_score"] = int(max(10, min(99, round((c["context_pts"] / 42.0) * 96.0))))
        c["energy_score"] = int(max(10, min(99, round((c["audio_pts"] / max(1.0, ac_cap)) * 92.0))))
        c["coherence_mult"] = 1.0
        c["coherence_cap"] = 99.0
        c["pre_visual_score"] = round(c["audio_pts"] + c["context_pts"] + c["complete_pts"] + c["chat_pts"], 2)

    # Deduplicate overlapping candidate windows, keeping highest combined pre-visual score
    candidates.sort(key=lambda x: x["pre_visual_score"], reverse=True)
    shortlist = []
    cap = shortlist_cap if (shortlist_cap is not None and shortlist_cap > 0) else max(top_k + 3, int(top_k * 1.4))
    max_shortlist = min(len(candidates), cap)
    for c in candidates:
        thresh = max(4.0, float(min_score) * 1.35) if min_score > 0 else float(min_score)
        if c["pre_visual_score"] < thresh:
            continue
        overlap = False
        for s in shortlist:
            inter = min(c["end"], s["end"]) - max(c["start"], s["start"])
            if inter > min(c["dur"], s["dur"]) * 0.15 or abs(c["center"] - s["center"]) < target_len * 0.7:
                overlap = True
                break
        if not overlap:
            shortlist.append(c)
        if len(shortlist) >= max_shortlist:
            break
    return shortlist


def blend_gemini_scores(candidates: list[dict], gemini_scores: dict[int, dict] | None) -> None:
    """Blends Gemini's Opus-Clip-style 4-pillar score with Local AI context and enforces anti-fragmentation gating."""
    if not gemini_scores:
        return
    for idx, c in enumerate(candidates):
        cid = int(c.get("_cand_idx", idx))
        g = gemini_scores.get(cid)
        if not g:
            continue
        g_pts = max(0.0, min(40.0, float(g.get("gemini_score", 0.0))))
        hk = max(0.0, min(25.0, float(g.get("hook_score", g_pts * 0.625))))
        fl = max(0.0, min(25.0, float(g.get("flow_score", g_pts * 0.625))))
        vl = max(0.0, min(25.0, float(g.get("value_score", g_pts * 0.625))))
        ch = max(0.0, min(25.0, float(g.get("coherence_score", g_pts * 0.625))))
        local_ctx = float(c.get("context_pts", 0.0))
        c["local_context_pts"] = local_ctx
        c["gemini_pts"] = round(g_pts, 2)
        c["context_pts"] = round(min(40.0, 0.72 * g_pts + 0.28 * local_ctx), 2)
        sp_bonus = float(g.get("setup_payoff", 5.0)) * 0.4
        c["hook_score"] = int(max(1, min(99, round((hk / 25.0) * 99.0))))
        c["flow_score"] = int(max(1, min(99, round(((fl + ch) / 50.0) * 99.0))))
        c["value_score"] = int(max(1, min(99, round((vl / 25.0) * 99.0))))
        if g.get("hook_title"):
            c["hook_title"] = str(g["hook_title"]).strip()[:72]
        if g.get("category"):
            c["category"] = g["category"]
        if g.get("reason"):
            c["reason"] = g["reason"]

        cat_rsn = f"{c.get('category', '')} {c.get('reason', '')}"
        is_fragmented = (ch <= 8.0) or (g_pts <= 10.0) or bool(FRAGMENT_REASON_RE.search(cat_rsn))
        if is_fragmented:
            c["coherence_mult"] = 0.42
            c["coherence_cap"] = 39.0
        else:
            c["coherence_mult"] = 1.0
            c["coherence_cap"] = 99.0

        c["pre_visual_score"] = round(
            float(c.get("audio_pts", 0.0)) + c["context_pts"] + min(18.0, float(c.get("complete_pts", 0.0)) * 0.8 + sp_bonus) + float(c.get("chat_pts", 0.0)),
            2,
        )


# ---------------- Chat-First Steps 5, 6, 7, 8: Meaning, Framing, Virality, Prompt Re-Rank ----------------
PROMPT_INTENT_GROUPS = [
    (
        ("fail", "choke", "loss", "lost", "died", "death", "rip", "bruh", "worst", "mistake", "embarrassing", "oof"),
        {"l", "f", "rip", "bruh", "oof", "cooked", "choked", "fail", "💀", "😭"},
    ),
    (
        ("win", "clutch", "best", "insane", "crazy", "pog", "gg", "victory", "comeback", "carry", "sick"),
        {"w", "pog", "poggers", "pogchamp", "gg", "insane", "crazy", "clutch", "goat", "🔥", "👏", "hype"},
    ),
    (
        ("funny", "laugh", "hilarious", "comedy", "joke", "roast", "meme", "crying", "funniest"),
        {"lol", "lmao", "lmfao", "haha", "kekw", "lul", "omegalul", "rofl", "dead", "😂", "🤣", "💀", "laugh"},
    ),
    (
        ("rage", "angry", "mad", "scream", "tilt", "tilted", "mald", "furious", "smash"),
        {"wtf", "wth", "!!!", "?!", "bruh", "caps", "shock", "😱", "🤯"},
    ),
]


def evaluate_peak_meaning(
    slice_segs: list[dict],
    start_t: float,
    end_t: float,
    minilm: MiniLMSemanticScorer | None = None,
) -> dict:
    """Step 5 Meaning Check: confirms genuine conversational/entertainment content via MiniLM + lexical depth
    (not silence, music, loading screen, or pure meaningless yelling)."""
    in_clip = [s for s in (slice_segs or []) if float(s["end"]) > start_t and float(s["start"]) < end_t]
    txt = " ".join(str(s.get("text") or "").strip() for s in in_clip).strip()
    dur = max(1.0, float(end_t) - float(start_t))
    toks = re.findall(r"[a-zA-Z0-9\u0900-\u09FF']+", txt.lower())
    wc = len(toks)
    wps = wc / dur
    richness = _lexical_richness(txt)
    content_unique = {w for w in toks if len(w) >= 3 and w not in STOPWORDS}

    if wc < 8 or wps < 0.32:
        return {
            "passed": False,
            "meaning_score": 10.0,
            "category": "Low Speech / Dead Air",
            "hook_title": "Low Speech Clip",
            "reject_reason": f"insufficient speech ({wc} words, {wps:.2f} w/s)",
            "words_per_sec": round(wps, 2),
            "lexical_richness": round(richness, 2),
        }

    if richness < 0.17 and len(content_unique) < 4:
        return {
            "passed": False,
            "meaning_score": 16.0,
            "category": "Repetitive Noise",
            "hook_title": generate_hook_title(txt, "Moment"),
            "reject_reason": f"pure repetition / yelling only (richness={richness:.2f})",
            "words_per_sec": round(wps, 2),
            "lexical_richness": round(richness, 2),
        }

    sem_pos = 0.25
    sem_neg = 0.0
    best_cat = "Highlight"
    if minilm is not None and minilm.sess is not None and txt:
        try:
            emb = minilm.encode([txt[:512]])[0]
            best_pos = -1.0
            for cat, pmat in minilm.pos_embs.items():
                s_val = float(np.max(pmat @ emb))
                if s_val > best_pos:
                    best_pos = s_val
                    best_cat = cat
            sem_pos = max(0.0, best_pos)
            sem_neg = float(np.max(minilm.neg_emb @ emb)) if minilm.neg_emb is not None else 0.0
        except Exception:
            pass

    if FILLER_RE.search(txt) and sem_pos - sem_neg < 0.08:
        return {
            "passed": False,
            "meaning_score": 20.0,
            "category": "Outro / Filler",
            "hook_title": generate_hook_title(txt, "Filler"),
            "reject_reason": "intro/outro/sponsor filler detected",
            "words_per_sec": round(wps, 2),
            "lexical_richness": round(richness, 2),
        }

    # Reaction vocabulary acts strictly as supporting evidence (never sole qualifier)
    react_hits = len(REACTION_RE.findall(txt)) + (2 if LAUGH_RE.search(txt) else 0)
    has_q_or_hook = bool(QUESTION_RE.search(txt) or HOOK_RE.search(txt))
    support_pts = min(14.0, react_hits * 2.5 + (4.0 if has_q_or_hook else 0.0))

    sem_pts = max(0.0, min(45.0, (sem_pos - 0.14) * 78.0 - max(0.0, sem_neg - 0.28) * 45.0 + 14.0))
    substance_pts = min(28.0, richness * 42.0 + min(12.0, len(content_unique) * 0.85))
    pace_pts = 12.0 if 1.4 <= wps <= 4.6 else (7.0 if 0.7 <= wps <= 5.5 else 3.0)
    meaning_score = round(min(99.0, max(5.0, sem_pts + substance_pts + pace_pts + support_pts)), 1)

    passed = meaning_score >= 34.0 and (sem_pos - sem_neg > -0.10 or len(content_unique) >= 6)
    return {
        "passed": bool(passed),
        "meaning_score": meaning_score,
        "category": best_cat,
        "hook_title": generate_hook_title(txt, best_cat),
        "reject_reason": "" if passed else f"low semantic substance ({meaning_score:.0f}/99)",
        "words_per_sec": round(wps, 2),
        "lexical_richness": round(richness, 2),
    }


def build_chat_first_clip_bounds(
    spike_t: float,
    target_len: float,
    slice_segs: list[dict],
    batch_start: float,
    batch_end: float,
    is_chat_spike: bool = True,
) -> tuple[float, float, float]:
    """Step 6 Setup->Peak->Payoff framing: accounts for 12-15s chat lag (`event_t ≈ spike - 13s`),
    starts ~30s before the chat spike and ends ~10s after (scaled to target_len, hard-capped at 60s for Shorts),
    and snaps start & end strictly to Whisper sentence/segment boundaries."""
    req_len = float(target_len or 35.0)
    hard_cap = 60.0 if req_len <= 60.0 else min(90.0, req_len)
    min_dur = max(12.0, min(18.0, req_len * 0.55))
    event_t = max(batch_start + 4.0, float(spike_t) - 13.0) if is_chat_spike else float(spike_t)

    if is_chat_spike:
        # Target ~30s before chat spike and ~10s after at ~40s; ~26s pre / ~9s post at 35s
        scale = min(60.0, max(16.0, req_len))
        pre_spike = min(35.0, max(16.0, scale * 0.75))
        post_spike = min(14.0, max(6.0, scale * 0.25))
        raw_s = max(batch_start, float(spike_t) - pre_spike)
        raw_e = min(batch_end, float(spike_t) + post_spike)
    else:
        raw_s = max(batch_start, event_t - req_len * 0.45)
        raw_e = min(batch_end, event_t + req_len * 0.55)

    if raw_e - raw_s < min_dur:
        raw_e = min(batch_end, raw_s + min_dur)
        if raw_e - raw_s < min_dur:
            raw_s = max(batch_start, raw_e - min_dur)

    segs = sorted(slice_segs or [], key=lambda x: float(x["start"]))
    if not segs:
        if raw_e - raw_s > hard_cap:
            raw_s = max(batch_start, raw_e - hard_cap)
        return round(raw_s, 2), round(raw_e, 2), round(event_t, 2)

    # Snap start to sentence boundary before event (preserve setup, never cut mid-sentence)
    best_s = raw_s
    start_cands: list[tuple[float, float]] = []
    max_s_allowed = min(event_t - 4.0, float(spike_t) - (10.0 if is_chat_spike else 4.0))
    for i, seg in enumerate(segs):
        s_t = float(seg["start"])
        if s_t < max(batch_start, raw_s - 10.0):
            continue
        if s_t > max(raw_s + 6.0, max_s_allowed):
            break
        prev_seg = segs[i - 1] if i > 0 else None
        is_bound = _is_sentence_boundary(prev_seg, seg)
        txt = (seg.get("text") or "").strip()
        dangling = bool(DANGLING_START_RE.match(txt))
        filler = bool(FILLER_START_RE.match(txt)) or len(txt.split()) < 3
        hook_hit = bool(HOOK_RE.search(txt) or QUESTION_RE.search(txt))
        qual = (5.0 if is_bound else 0.0) - (3.5 if dangling else 0.0) - (2.5 if filler else 0.0) + (2.5 if hook_hit else 0.0) - abs(s_t - raw_s) * 0.30
        start_cands.append((qual, max(batch_start, s_t - 0.18)))

    if start_cands:
        start_cands.sort(key=lambda x: x[0], reverse=True)
        best_s = start_cands[0][1]
    else:
        for seg in segs:
            if float(seg["start"]) <= raw_s <= float(seg["end"]):
                if float(seg["start"]) >= batch_start and (raw_s - float(seg["start"])) <= 8.0:
                    best_s = max(batch_start, float(seg["start"]) - 0.18)
                break

    # Snap end to clean sentence termination after peak payoff (never cut mid-thought, <= hard_cap)
    best_e = min(batch_end, best_s + hard_cap, raw_e)
    min_end_req = max(best_s + min_dur, (float(spike_t) + 2.0) if is_chat_spike else (event_t + 3.0))
    end_cands: list[tuple[float, float]] = []
    for i, seg in enumerate(segs):
        e_t = float(seg["end"])
        if e_t < min(min_end_req - 2.0, raw_e - 6.0):
            continue
        if e_t > min(batch_end, best_s + hard_cap - 0.25):
            break
        nxt_seg = segs[i + 1] if i + 1 < len(segs) else None
        gap_after = (float(nxt_seg["start"]) - e_t) if nxt_seg is not None else 1.2
        txt = (seg.get("text") or "").strip()
        has_term = bool(TERMINAL_PUNCT_RE.search(txt))
        dangling_e = bool(DANGLING_END_RE.search(txt))
        qual = (5.0 if has_term else 0.0) + (3.0 if gap_after >= 0.45 else 0.0) - (4.0 if dangling_e else 0.0) - abs(e_t - raw_e) * 0.28
        end_cands.append((qual, min(batch_end, best_s + hard_cap, e_t + 0.28)))

    if end_cands:
        end_cands.sort(key=lambda x: x[0], reverse=True)
        best_e = end_cands[0][1]
    else:
        for seg in segs:
            if float(seg["start"]) < best_e < float(seg["end"]):
                if float(seg["end"]) - best_s <= hard_cap:
                    best_e = min(batch_end, float(seg["end"]) + 0.28)
                break

    # Final clamping inside [min_dur, hard_cap] without leaving speech truncated unnecessarily
    if best_e - best_s > hard_cap:
        best_s = max(batch_start, best_e - hard_cap)
    if best_e - best_s < min_dur:
        best_e = min(batch_end, best_s + min_dur)
        if best_e - best_s < min_dur:
            best_s = max(batch_start, best_e - min_dur)

    return round(best_s, 2), round(best_e, 2), round(event_t, 2)


def score_virality_v3(
    clip_segs: list[dict],
    start_t: float,
    end_t: float,
    peak_info: dict,
    meaning_res: dict,
    ac_slice: np.ndarray | None = None,
) -> dict:
    """Step 7 Virality Score (0-99) combining hook strength (first 3-5s), pacing, chat z-score/spike_mult,
    distinct reacting users, comment-timestamp boost, and Step 5 meaning score."""
    segs = [s for s in (clip_segs or []) if float(s["end"]) > start_t and float(s["start"]) < end_t]
    dur = max(1.0, float(end_t) - float(start_t))

    # Hook strength in first 4.5s
    hook_cut = start_t + min(4.5, dur * 0.22)
    hook_segs = [s for s in segs if float(s["start"]) < hook_cut]
    hook_txt = " ".join(str(s.get("text") or "").strip() for s in hook_segs).strip()
    first_txt = str(segs[0].get("text") or "").strip() if segs else ""
    lead_gap = (float(segs[0]["start"]) - start_t) if segs else 4.0
    has_hook = bool(HOOK_RE.search(hook_txt) or QUESTION_RE.search(hook_txt) or REACTION_RE.search(hook_txt))
    clean_start = bool(first_txt) and not bool(DANGLING_START_RE.match(first_txt))
    hook_score = int(max(15, min(99, round(
        42.0
        + (26.0 if has_hook else 0.0)
        + (16.0 if clean_start else -10.0)
        + (12.0 if lead_gap <= 1.2 else (-8.0 if lead_gap > 2.5 else 4.0))
        + min(8.0, len(hook_txt.split()) * 0.8)
    ))))

    # Pacing & completeness
    wps = float(meaning_res.get("words_per_sec", 0.0))
    last_txt = str(segs[-1].get("text") or "").strip() if segs else ""
    clean_end = bool(TERMINAL_PUNCT_RE.search(last_txt)) and not bool(DANGLING_END_RE.search(last_txt))
    pace_core = 82.0 if 1.8 <= wps <= 4.2 else (65.0 if 1.0 <= wps <= 5.0 else 42.0)
    flow_score = int(max(15, min(99, round(pace_core + (14.0 if clean_end else -6.0)))))

    distinct_r = int(peak_info.get("distinct_reactors") or 0)
    z_val = float(peak_info.get("z_score") or 0.0)
    spike_mult = float(peak_info.get("spike_mult") or 1.0)
    c_likes = int(peak_info.get("comment_likes") or 0)
    c_boost = float(peak_info.get("comment_boost") or 0.0)
    meaning_sc = float(meaning_res.get("meaning_score") or 40.0)

    chat_pts = min(30.0, z_val * 3.4 + math.log1p(distinct_r) * 3.8 + min(8.0, max(0.0, spike_mult - 1.0) * 1.4)) if distinct_r > 0 else 0.0
    cmt_pts = min(14.0, c_boost * 0.75 + (4.0 if c_likes >= 10 else 0.0)) if (c_boost > 0 or c_likes > 0) else 0.0
    hook_pts = (hook_score / 99.0) * 18.0
    pace_pts = (flow_score / 99.0) * 14.0
    meaning_pts = (meaning_sc / 99.0) * 24.0

    # Mild audio energy tie-breaker
    ac_bonus = 0.0
    if ac_slice is not None and len(ac_slice) > 0:
        ac_bonus = min(6.0, max(0.0, float(np.percentile(ac_slice, 90)) * 0.25))

    total = round(min(99.0, max(12.0, chat_pts + cmt_pts + hook_pts + pace_pts + meaning_pts + ac_bonus)), 1)

    # Concise human reason line
    r_parts: list[str] = []
    if distinct_r > 0:
        mult_lbl = f"{spike_mult:.1f}x" if spike_mult >= 1.5 else f"z={z_val:.1f}"
        dom = str(peak_info.get("dominant_kind") or "reacting")
        verb = {"laugh": "laughing", "hype": "hyped", "fail": "reacting (L/RIP)", "shock": "shocked"}.get(dom, "reacting")
        r_parts.append(f"chat spike {mult_lbl}, {distinct_r} users {verb}")
    if c_likes > 0 or c_boost > 0:
        r_parts.append(f"liked timestamp ({c_likes} likes)" if c_likes > 0 else "liked timestamp")
    if hook_score >= 76:
        r_parts.append("strong hook")
    if meaning_sc >= 70 and len(r_parts) < 3:
        r_parts.append(meaning_res.get("category") or "meaningful moment")
    if not r_parts:
        r_parts.append(meaning_res.get("category") or "AI highlight")

    energy_sc = int(max(15, min(99, round(min(99.0, 28.0 + chat_pts * 1.8 + ac_bonus * 4.0)))))
    return {
        "score": total,
        "hook_score": hook_score,
        "flow_score": flow_score,
        "value_score": int(round(meaning_sc)),
        "energy_score": energy_sc,
        "reason": ", ".join(r_parts[:3]),
        "context_pts": round(meaning_pts, 2),
        "audio_pts": round(ac_bonus + 8.0, 2),
        "complete_pts": round(pace_pts, 2),
    }


def rerank_peaks_with_prompt(
    peaks: list[dict],
    prompt: str,
    minilm: MiniLMSemanticScorer | None = None,
    models_dir: str = "",
) -> list[dict]:
    """Step 8 ClipAnything-style prompt re-ranker: embeds prompt with MiniLM and re-ranks already-found
    peaks by semantic match + matching chat reaction vocabulary (e.g. fail -> L/F/RIP, win -> W/POG/GG)."""
    q = str(prompt or "").strip()
    if not q or not peaks:
        return list(peaks or [])

    q_lower = q.lower()
    target_vocab: set[str] = set()
    for triggers, vocab in PROMPT_INTENT_GROUPS:
        if any(tr in q_lower for tr in triggers):
            target_vocab |= vocab

    own_scorer = False
    scorer = minilm
    if scorer is None or scorer.sess is None:
        if models_dir:
            scorer = MiniLMSemanticScorer(models_dir)
            if scorer.load():
                own_scorer = True
            else:
                scorer = None

    try:
        texts = [
            " ".join(str(s.get("text") or "") for s in (p.get("segs") or []))[:512]
            or str(p.get("snippet") or p.get("hook_title") or "")
            for p in peaks
        ]
        sims = np.zeros(len(peaks), dtype=np.float32)
        if scorer is not None and scorer.sess is not None:
            q_emb = scorer.encode([q])[0]
            t_embs = scorer.encode(texts)
            sims = t_embs @ q_emb

        reranked: list[dict] = []
        for idx, p in enumerate(peaks):
            cp = dict(p)
            base_sc = float(cp.get("base_score") or cp.get("score") or 50.0)
            cp["base_score"] = base_sc

            # Chat reaction + transcript lexical overlap with prompt intent
            rx_str = " ".join(str(r) for r in (cp.get("chat_reactions") or [])).lower()
            tx_lower = texts[idx].lower()
            vocab_hits = sum(1 for tok in target_vocab if tok in rx_str or re.search(rf"\b{re.escape(tok)}\b", tx_lower))
            q_words = [w for w in re.findall(r"[a-z0-9]+", q_lower) if len(w) >= 3 and w not in STOPWORDS]
            direct_hits = sum(1 for w in q_words if w in tx_lower or w in rx_str)

            sem_norm = max(0.0, min(99.0, (float(sims[idx]) - 0.08) * 145.0 + 25.0)) if (scorer is not None and scorer.sess is not None) else 40.0
            vocab_bonus = min(32.0, vocab_hits * 7.5 + direct_hits * 9.0)
            prompt_match = round(min(99.0, max(5.0, sem_norm * 0.72 + vocab_bonus + 8.0)), 1)

            cp["prompt_score"] = prompt_match
            cp["score"] = round(min(99.0, max(10.0, prompt_match * 0.56 + base_sc * 0.44)), 1)
            raw_rsn = str(cp.get("reason") or "")
            raw_rsn = re.sub(r"^prompt match \(\d+%?\),\s*", "", raw_rsn)
            cp["reason"] = f"prompt match ({int(round(prompt_match))}%), {raw_rsn}".strip(", ")
            reranked.append(cp)

        reranked.sort(key=lambda x: (-float(x["score"]), -float(x.get("prompt_score", 0.0))))
        for new_i, item in enumerate(reranked, 1):
            item["i"] = new_i
        return reranked
    finally:
        if own_scorer and scorer is not None:
            scorer.unload()


# ---------------- Audio Laughter & 'Silence Then Burst' Detector + Joke-Centered Framing ----------------
def analyze_audio_laughter_and_bursts(wav_path: str, slice_start: float = 0.0) -> dict:
    """Lightweight numpy DSP on a 16kHz mono WAV slice (~50ms CPU):
    1. Detects rhythmic human laughter modulation (3.5-9.0 Hz vocal envelope) + breathy spectral flux.
    2. Detects comedic 'silence then burst' drops (>= 7 dB pause followed by >= +11 dB vocal spike).
    3. Estimates reaction_fade_t after the reaction burst so clips end 2-3s after the laugh fades."""
    empty = {
        "streamer_laughing": False,
        "laughter_score": 0.0,
        "laughter_peak_t": None,
        "laughter_intervals": [],
        "silence_burst": False,
        "silence_burst_times": [],
        "reaction_fade_t": None,
    }
    if not wav_path or not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 4096:
        return empty
    try:
        with wave.open(wav_path, "rb") as wf:
            sr = int(wf.getframerate() or SR)
            n_ch = int(wf.getnchannels() or 1)
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            samples = samples.reshape(-1, n_ch).mean(axis=1)
        if len(samples) < sr * 2:
            return empty
    except Exception:
        return empty

    # Frame analysis: 1024-sample Hann window (64ms), hop = 400 samples (25ms -> 40 Hz rate)
    frame_n = 1024
    hop = max(160, int(round(sr * 0.025)))
    n_frames = 1 + max(0, (len(samples) - frame_n) // hop)
    if n_frames < 20:
        return empty

    strides = (samples.strides[0] * hop, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, frame_n), strides=strides)
    win = np.hanning(frame_n).astype(np.float32)
    win_frames = frames * win[None, :]

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    db = 20.0 * np.log10(rms + 1e-6)

    mag = np.abs(np.fft.rfft(win_frames, axis=1))
    freqs = np.fft.rfftfreq(frame_n, d=1.0 / sr)
    total_e = np.sum(mag * mag, axis=1) + 1e-9
    vocal_mask = (freqs >= 280.0) & (freqs <= 3400.0)
    laugh_band = (freqs >= 1100.0) & (freqs <= 3800.0)
    vocal_ratio = np.sum(mag[:, vocal_mask] ** 2, axis=1) / total_e
    breathy_ratio = np.sum(mag[:, laugh_band] ** 2, axis=1) / total_e

    # Half-wave rectified spectral flux on normalized spectrum (peaks during 'ha-ha-ha' bursts)
    spec_n = mag / (np.sum(mag, axis=1, keepdims=True) + 1e-8)
    flux = np.zeros(n_frames, dtype=np.float32)
    flux[1:] = np.sum(np.maximum(0.0, spec_n[1:] - spec_n[:-1]), axis=1)

    med_db = float(np.median(db))
    env_rate = sr / hop  # ~40 Hz

    # 1. Rhythmic laughter detector (4.0-8.2 Hz burst modulation inside 1.6s sliding windows)
    # Tight thresholds prevent normal conversational syllables or synth music from false-triggering.
    win_f = int(round(1.6 * env_rate))
    step_f = max(4, int(round(0.4 * env_rate)))
    laugh_cands: list[tuple[float, float]] = []
    if n_frames > win_f + 4:
        mod_freqs = np.fft.rfftfreq(win_f, d=1.0 / env_rate)
        laugh_mod_mask = (mod_freqs >= 4.0) & (mod_freqs <= 8.2)
        total_mod_mask = (mod_freqs >= 1.0) & (mod_freqs <= 12.0)
        for f0 in range(0, n_frames - win_f, step_f):
            seg_rms = rms[f0 : f0 + win_f]
            seg_db = float(np.mean(db[f0 : f0 + win_f]))
            seg_voc = float(np.mean(vocal_ratio[f0 : f0 + win_f]))
            if seg_db < med_db + 4.2 or seg_db < -30.0 or seg_voc < 0.50:
                continue
            mean_rms = float(np.mean(seg_rms)) + 1e-8
            cv_rms = float(np.std(seg_rms)) / mean_rms
            if cv_rms < 0.36:
                continue
            centered = seg_rms - mean_rms
            p_fft = np.abs(np.fft.rfft(centered)) ** 2
            tot_m = float(np.sum(p_fft[total_mod_mask])) + 1e-9
            mod_ratio = float(np.sum(p_fft[laugh_mod_mask])) / tot_m
            seg_breathy = float(np.mean(breathy_ratio[f0 : f0 + win_f]))
            seg_flux = float(np.mean(flux[f0 : f0 + win_f]))
            l_sc = (
                mod_ratio * 0.45
                + min(0.24, cv_rms * 0.36)
                + min(0.20, seg_breathy * 0.55)
                + min(0.18, seg_flux * 0.45)
                + min(0.22, max(0.0, (seg_db - med_db - 2.0) / 18.0))
            )
            if mod_ratio >= 0.42 and l_sc >= 0.64:
                t_c = slice_start + (f0 + win_f * 0.5) / env_rate
                laugh_cands.append((round(t_c, 2), round(min(1.0, l_sc), 3)))

    # Merge contiguous laugh windows into intervals
    laugh_intervals: list[tuple[float, float]] = []
    best_laugh_sc = 0.0
    best_laugh_t = None
    for tc, lsc in laugh_cands:
        if lsc > best_laugh_sc:
            best_laugh_sc = lsc
            best_laugh_t = tc
        if laugh_intervals and tc - laugh_intervals[-1][1] <= 1.2:
            laugh_intervals[-1] = (laugh_intervals[-1][0], round(tc + 0.8, 2))
        else:
            laugh_intervals.append((round(max(slice_start, tc - 0.8), 2), round(tc + 0.8, 2)))

    # 2. Comedic 'silence then burst' detector (pause <= 0.7s..3.5s, >= 7 dB below med -> >= +11 dB burst within 0.6s)
    smooth_step = max(2, int(round(0.2 * env_rate)))
    db_200ms = np.array([float(np.mean(db[i : i + smooth_step])) for i in range(0, n_frames - smooth_step + 1, smooth_step)], dtype=np.float32)
    voc_200ms = np.array([float(np.mean(vocal_ratio[i : i + smooth_step])) for i in range(0, n_frames - smooth_step + 1, smooth_step)], dtype=np.float32)
    silence_burst_times: list[float] = []
    if len(db_200ms) >= 12:
        med_200 = float(np.median(db_200ms))
        quiet_mask = db_200ms <= min(med_200 - 6.5, -24.0)
        idx_q = 0
        while idx_q < len(db_200ms):
            if not quiet_mask[idx_q]:
                idx_q += 1
                continue
            j_q = idx_q
            while j_q < len(db_200ms) and quiet_mask[j_q]:
                j_q += 1
            dur_q = (j_q - idx_q) * 0.2
            if 0.6 <= dur_q <= 4.0 and j_q < len(db_200ms):
                post_end = min(len(db_200ms), j_q + 5)  # check next 1.0s
                q_floor = float(np.mean(db_200ms[idx_q:j_q]))
                post_peak = float(np.max(db_200ms[j_q:post_end]))
                post_idx = j_q + int(np.argmax(db_200ms[j_q:post_end]))
                if (post_peak - q_floor) >= 12.0 and post_peak >= med_200 + 6.5 and float(voc_200ms[post_idx]) >= 0.45:
                    tb = round(slice_start + post_idx * 0.2, 2)
                    if not silence_burst_times or tb - silence_burst_times[-1] >= 4.0:
                        silence_burst_times.append(tb)
            idx_q = j_q + 1

    # 3. Estimate reaction fade timestamp after peak reaction/laughter
    anchor_t = best_laugh_t if best_laugh_t is not None else (silence_burst_times[0] if silence_burst_times else None)
    if anchor_t is None and len(db_200ms) >= 8:
        # Fallback to global vocal excitement peak in the slice
        exc_idx = int(np.argmax(db_200ms))
        if float(db_200ms[exc_idx]) >= med_db + 6.0:
            anchor_t = slice_start + exc_idx * 0.2
    reaction_fade_t = None
    if anchor_t is not None and len(db_200ms) >= 6:
        start_b = max(0, int(round((anchor_t - slice_start) / 0.2)))
        calm_streak = 0
        for b_i in range(start_b, min(len(db_200ms), start_b + 55)):
            if float(db_200ms[b_i]) <= med_db + 2.8:
                calm_streak += 1
                if calm_streak >= 4:  # 0.8s calm
                    reaction_fade_t = round(slice_start + max(start_b, b_i - 3) * 0.2, 2)
                    break
            else:
                calm_streak = 0
        if reaction_fade_t is None:
            reaction_fade_t = round(min(slice_start + n_frames / env_rate, anchor_t + 3.5), 2)

    streamer_laugh = bool(best_laugh_sc >= 0.66 and len(laugh_intervals) >= 1)
    return {
        "streamer_laughing": streamer_laugh,
        "laughter_score": round(best_laugh_sc, 3),
        "laughter_peak_t": best_laugh_t,
        "laughter_intervals": laugh_intervals[:6],
        "silence_burst": len(silence_burst_times) > 0,
        "silence_burst_times": silence_burst_times[:5],
        "reaction_fade_t": reaction_fade_t,
    }


_MUSIC_OR_BOILERPLATE_RE = re.compile(
    r"(?:♪|♫|\[(?:music|applause|laughter|singing)\]|\((?:music|applause|singing)\)|"
    r"thank you (?:so much )?for watching|thanks for watching|subtitles by|amara\.org|"
    r"don't forget to subscribe|transcribed by)",
    re.I,
)


def check_slice_has_speech(wav_path: str) -> dict:
    """Fast ~20ms CPU audio gate to skip silent/music-only 90s slices BEFORE running faster-whisper."""
    if not wav_path or not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 4096:
        return {"has_speech": False, "speech_sec": 0.0, "active_ratio": 0.0, "vocal_ratio": 0.0, "reason": "empty_wav"}
    try:
        with wave.open(wav_path, "rb") as wf:
            sr = int(wf.getframerate() or SR)
            n_ch = int(wf.getnchannels() or 1)
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            samples = samples.reshape(-1, n_ch).mean(axis=1)
        dur_s = len(samples) / max(1, sr)
        if dur_s < 1.0:
            return {"has_speech": False, "speech_sec": 0.0, "active_ratio": 0.0, "vocal_ratio": 0.0, "reason": "too_short"}

        frame_n = 1024
        hop = 512
        n_frames = 1 + max(0, (len(samples) - frame_n) // hop)
        if n_frames < 4:
            return {"has_speech": False, "speech_sec": 0.0, "active_ratio": 0.0, "vocal_ratio": 0.0, "reason": "too_few_frames"}
        strides = (samples.strides[0] * hop, samples.strides[0])
        frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, frame_n), strides=strides)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
        db = 20.0 * np.log10(rms + 1e-6)
        win = np.hanning(frame_n).astype(np.float32)
        mag = np.abs(np.fft.rfft(frames * win[None, :], axis=1))
        freqs = np.fft.rfftfreq(frame_n, d=1.0 / sr)
        tot_e = np.sum(mag * mag, axis=1) + 1e-9
        voc_e = np.sum(mag[:, (freqs >= 300.0) & (freqs <= 3400.0)] ** 2, axis=1) / tot_e
        bass_e = np.sum(mag[:, (freqs >= 20.0) & (freqs <= 180.0)] ** 2, axis=1) / tot_e

        speech_mask = (db >= -40.0) & (voc_e >= 0.34) & (bass_e <= 0.45)
        speech_frames = int(np.sum(speech_mask))
        speech_sec = round(speech_frames * hop / sr, 2)
        active_ratio = round(speech_frames / max(1, n_frames), 3)
        med_voc = round(float(np.median(voc_e[speech_mask])) if speech_frames > 0 else float(np.median(voc_e)), 3)

        min_sec = min(4.0, max(1.2, dur_s * 0.12))
        has_speech = bool(speech_sec >= min_sec and med_voc >= 0.34)
        rsn = "ok" if has_speech else f"low vocal speech ({speech_sec:.1f}s/{dur_s:.0f}s, voc={med_voc:.2f})"
        return {
            "has_speech": has_speech,
            "speech_sec": speech_sec,
            "active_ratio": active_ratio,
            "vocal_ratio": med_voc,
            "reason": rsn,
        }
    except Exception:
        return {"has_speech": True, "speech_sec": 0.0, "active_ratio": 0.0, "vocal_ratio": 0.0, "reason": "check_error"}


def is_hallucinated_whisper_seg(
    text: str,
    no_speech_prob: float = 0.0,
    avg_logprob: float = 0.0,
    compression_ratio: float = 1.0,
    words: list[dict] | None = None,
) -> bool:
    """Rejects Whisper music/lyric/silence hallucinations using confidence + repetition heuristics."""
    t = str(text or "").strip()
    if not t:
        return True
    if float(no_speech_prob or 0.0) > 0.58:
        return True
    if float(avg_logprob or 0.0) < -1.15:
        return True
    if float(compression_ratio or 1.0) > 2.2:
        return True
    if _MUSIC_OR_BOILERPLATE_RE.search(t):
        return True
    toks = re.findall(r"[a-z0-9']+", t.lower())
    if len(toks) >= 8:
        if len(set(toks)) <= 3:
            return True
        bigrams = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
        if bigrams and len(set(bigrams)) / len(bigrams) < 0.45:
            return True
    if isinstance(words, list) and 0 < len(words) <= 2:
        probs = [float(w.get("prob", 1.0)) for w in words if "prob" in w]
        if probs and (sum(probs) / len(probs)) < 0.35:
            return True
    return False


def _match_sentence_seg(segs: list[dict], target_sentence: str, default_frac: float = 0.65) -> tuple[int, dict | None]:
    clean = [s for s in (segs or []) if str(s.get("text") or "").strip()]
    if not clean:
        return -1, None
    q_toks = set(re.findall(r"[a-z0-9']+", str(target_sentence or "").lower()))
    if len(q_toks) >= 2:
        best_idx = -1
        best_ov = 0.0
        for idx, s in enumerate(clean):
            s_toks = set(re.findall(r"[a-z0-9']+", str(s.get("text") or "").lower()))
            if not s_toks:
                continue
            ov = len(q_toks & s_toks) / max(1, min(len(q_toks), len(s_toks)))
            if ov > best_ov:
                best_ov = ov
                best_idx = idx
        if best_idx >= 0 and best_ov >= 0.45:
            return best_idx, clean[best_idx]
    fb_i = min(len(clean) - 1, max(0, int(round((len(clean) - 1) * default_frac))))
    return fb_i, clean[fb_i]


def build_joke_clip_bounds(
    slice_segs: list[dict],
    punchline_sentence: str,
    setup_sentence: str,
    audio_info: dict | None,
    spike_t: float,
    max_len: float,
    batch_start: float,
    batch_end: float,
    preset: str = "meme",
) -> tuple[float, float, float, str]:
    """Frames clip cleanly around SETUP -> PUNCHLINE -> REACTION:
    - Auto length 12-35s in 'meme' preset (Select Time treated as MAXIMUM cap).
    - Starts at beginning of setup (punchline sits ~60-70% into clip).
    - Ends 2-3s after reaction fades; never cuts mid-sentence."""
    req_max = max(12.0, min(90.0, float(max_len or 35.0)))
    auto_cap = min(35.0, req_max) if preset == "meme" else min(60.0, req_max)
    min_dur = 12.0
    event_fb = max(batch_start + 4.0, float(spike_t) - 13.0)

    segs = sorted([s for s in (slice_segs or []) if str(s.get("text") or "").strip()], key=lambda x: float(x["start"]))
    if not segs:
        s0 = max(batch_start, event_fb - min(22.0, auto_cap * 0.65))
        e0 = min(batch_end, s0 + min(auto_cap, max(min_dur, 24.0)))
        return round(s0, 2), round(e0, 2), round(event_fb, 2), str(punchline_sentence or "")

    # 1. Locate punchline segment in Whisper timeline
    p_idx, p_seg = _match_sentence_seg(segs, punchline_sentence, default_frac=0.62)
    if (not punchline_sentence or len(punchline_sentence.split()) < 2) and isinstance(audio_info, dict) and audio_info.get("laughter_peak_t") is not None:
        lt = float(audio_info["laughter_peak_t"])
        before_l = [(i, s) for i, s in enumerate(segs) if float(s["start"]) <= lt + 0.5]
        if before_l:
            p_idx, p_seg = before_l[-1]
    assert p_seg is not None
    punch_s = float(p_seg["start"])
    punch_e = float(p_seg["end"])
    punch_txt = str(p_seg.get("text") or punchline_sentence or "").strip()

    # 2. Compute end 2-3s after reaction fades (snapped to clean sentence end, never mid-sentence)
    fade_t = (audio_info or {}).get("reaction_fade_t")
    if fade_t is not None and punch_s <= float(fade_t) <= punch_e + 12.0:
        raw_e = float(fade_t) + 2.5
    else:
        raw_e = punch_e + 3.0
    raw_e = min(batch_end, max(punch_e + 1.8, raw_e))

    best_e = raw_e
    end_cands: list[tuple[float, float]] = []
    for i, seg in enumerate(segs):
        et = float(seg["end"])
        if et < punch_e + 0.8:
            continue
        if et > min(batch_end, punch_e + 12.0):
            break
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        gap = (float(nxt["start"]) - et) if nxt is not None else 1.5
        txt = str(seg.get("text") or "")
        q = (5.0 if TERMINAL_PUNCT_RE.search(txt) else 0.0) + (3.0 if gap >= 0.45 else 0.0) - (4.0 if DANGLING_END_RE.search(txt) else 0.0) - abs(et - raw_e) * 0.45
        end_cands.append((q, min(batch_end, et + 0.25)))
    if end_cands:
        end_cands.sort(key=lambda x: x[0], reverse=True)
        best_e = end_cands[0][1]
    if fade_t is not None and float(fade_t) + 2.5 > best_e and (float(fade_t) + 2.5 - punch_s) <= auto_cap * 0.42:
        best_e = min(batch_end, float(fade_t) + 2.5)

    # 3. Anchor start at setup opening so punchline sits ~60-70% into clip and total <= auto_cap
    post_len = max(2.5, best_e - punch_s)
    ideal_setup = max(6.5, min(auto_cap - post_len, post_len * 1.9))
    if setup_sentence and len(setup_sentence.split()) >= 3:
        _, s_seg = _match_sentence_seg(segs[: max(1, p_idx)], setup_sentence, default_frac=0.0)
        if s_seg is not None and 4.0 <= (punch_s - float(s_seg["start"])) <= auto_cap - post_len:
            ideal_setup = punch_s - float(s_seg["start"])

    raw_s = max(batch_start, best_e - auto_cap, punch_s - ideal_setup)
    best_s = raw_s
    start_cands: list[tuple[float, float]] = []
    earliest_s = max(batch_start, best_e - auto_cap)
    latest_s = min(punch_s - 2.5, best_e - min_dur)
    for i, seg in enumerate(segs):
        st = float(seg["start"])
        if st < earliest_s - 0.5:
            continue
        if st > latest_s:
            break
        prev = segs[i - 1] if i > 0 else None
        is_bound = _is_sentence_boundary(prev, seg)
        txt = str(seg.get("text") or "").strip()
        dangling = bool(DANGLING_START_RE.match(txt))
        filler = bool(FILLER_START_RE.match(txt)) or len(txt.split()) < 3
        hook_hit = bool(HOOK_RE.search(txt) or QUESTION_RE.search(txt))
        dur_est = best_e - st
        p_frac = (punch_s - st) / max(1.0, dur_est)
        # Reward punchline landing in 0.55..0.75 range!
        frac_bonus = 3.5 if 0.52 <= p_frac <= 0.76 else 0.0
        q = (5.0 if is_bound else 0.0) + frac_bonus + (2.0 if hook_hit else 0.0) - (3.5 if dangling else 0.0) - (2.5 if filler else 0.0) - abs(st - raw_s) * 0.25
        start_cands.append((q, max(earliest_s, st - 0.18)))

    if start_cands:
        start_cands.sort(key=lambda x: x[0], reverse=True)
        best_s = start_cands[0][1]

    # Enforce [min_dur, auto_cap] strictly
    if best_e - best_s > auto_cap:
        best_s = max(batch_start, best_e - auto_cap)
    if best_e - best_s < min_dur:
        best_e = min(batch_end, best_s + min_dur)
        if best_e - best_s < min_dur:
            best_s = max(batch_start, best_e - min_dur)

    return round(best_s, 2), round(best_e, 2), round(punch_s, 2), punch_txt


def format_why_this_clip(
    punchline: str,
    chat_laughter_users: int,
    streamer_laughing: bool,
    funny_score: float,
    silence_burst: bool = False,
) -> str:
    """Formats exact one-line explanation:
    'joke: <punchline> | chat laughter N users | streamer laughing | funny score X/10'."""
    p_clean = re.sub(r"\s+", " ", str(punchline or "")).strip().strip('"')
    if len(p_clean) > 84:
        p_clean = p_clean[:81].rstrip() + "..."
    parts = [f"joke: {p_clean or 'unexpected moment'}"]
    parts.append(f"chat laughter {int(max(0, chat_laughter_users))} users")
    if streamer_laughing:
        parts.append("streamer laughing")
    if silence_burst:
        parts.append("silence->burst")
    f_disp = int(round(funny_score)) if abs(funny_score - round(funny_score)) < 0.15 else round(float(funny_score), 1)
    parts.append(f"funny score {f_disp}/10")
    return " | ".join(parts)


# ---------------- Fast Frame Sampling, YuNet Facecam Detection & Visual Scoring ----------------
def sample_segment_frames(video_path: str, offset_sec: float, dur_sec: float, n_frames: int = 8) -> list[np.ndarray]:
    """Samples `n_frames` evenly across [offset_sec, offset_sec + dur_sec] via OpenCV C++ VideoCapture
    (~20x faster than spawning separate FFmpeg processes)."""
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return frames
    try:
        fracs = np.linspace(0.08, 0.92, max(2, n_frames))
        for fr in fracs:
            t_ms = max(0.0, (offset_sec + dur_sec * float(fr)) * 1000.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
            ok, img = cap.read()
            if ok and img is not None and img.size > 0:
                h, w = img.shape[:2]
                if w > 960:
                    nh = max(2, int(round(h * 960.0 / w / 2)) * 2)
                    img = cv2.resize(img, (960, nh), interpolation=cv2.INTER_AREA)
                frames.append(img)
    finally:
        cap.release()
    return frames


def _square_face_box(fx: float, fy: float, fw: float, fh: float, w: int, h: int, pad_mult: float = 2.35) -> list[float]:
    """Computes a true 1:1 pixel-square normalized box [x, y, cw, ch] centered on the face without pulling outer OBS borders."""
    side_px = max(fw * w * pad_mult, fh * h * (pad_mult - 0.15), min(w, h) * 0.22)
    side_px = min(side_px, min(w, h) * 0.41)
    cw = max(0.08, min(0.95, side_px / max(1, w)))
    ch = max(0.08, min(0.95, side_px / max(1, h)))
    cx = fx + fw * 0.50
    cy = fy + fh * 0.44  # Slight upward bias keeps full hair/forehead & chin framed
    x = min(max(cx - cw * 0.50, 0.0), 1.0 - cw)
    y = min(max(cy - ch * 0.50, 0.0), 1.0 - ch)
    return [round(x, 4), round(y, 4), round(cw, 4), round(ch, 4)]


def _merge_intervals(times: list[float], pad_pre: float, pad_post: float, dur_sec: float, gap: float = 0.9) -> list[tuple[float, float]]:
    """Merges sorted event timestamps into padded non-overlapping intervals within [0, dur_sec]."""
    ivs: list[tuple[float, float]] = []
    for t_rel in sorted(times):
        a = max(0.0, t_rel - pad_pre)
        b = min(dur_sec, t_rel + pad_post)
        if ivs and a <= ivs[-1][1] + gap:
            ivs[-1] = (ivs[-1][0], max(ivs[-1][1], b))
        else:
            ivs.append((round(a, 2), round(b, 2)))
    return ivs


def _normalize_cam_list(cam) -> list[list[float]]:
    """Normalizes None, a single [x,y,w,h] box, or list[list[float]] into validated normalized boxes."""
    if not cam:
        return []
    if isinstance(cam, (list, tuple)) and len(cam) == 4 and all(isinstance(v, (int, float)) for v in cam):
        return [[float(v) for v in cam]]
    out: list[list[float]] = []
    if isinstance(cam, (list, tuple)):
        for item in cam:
            if isinstance(item, (list, tuple)) and len(item) == 4 and all(isinstance(v, (int, float)) for v in item):
                out.append([float(v) for v in item])
    return out


def _box_iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, aw * ah + bw * bh - inter)


def analyze_clip_facecam_bounds(
    video_path: str,
    start_sec: float,
    dur_sec: float,
    cam: list[float] | list[list[float]] | None,
    models_dir: str,
    aspect: str = "9:16",
    cancel_cb=None,
) -> dict:
    """Scans ~12-32 frames across the clip timeline to determine whether the source video already contains
    one or more baked-in streamer facecams (`has_source_facecam`), full-screen camera cutaways (`hide_pip_ivs`), and
    facecam-free horizontal background crop offset (`bg_x_norm`). Never removes or smears source pixels."""
    cam_list = _normalize_cam_list(cam)
    if not cam_list or aspect not in ("9:16", "4:5"):
        return {
            "bg_x_norm": None,
            "hide_pip_ivs": [],
            "cam_side": "none",
            "min_right_edge": 0.57,
            "has_source_facecam": False,
            "source_facecam_frames": 0,
            "src_w": 0,
            "src_h": 0,
        }

    cx, cy, cw, ch = cam_list[0]
    cam_cx = cx + cw * 0.5
    cam_side = "right" if cam_cx >= 0.55 else ("left" if cam_cx <= 0.45 else "center")
    target_ar = 9.0 / 16.0 if aspect == "9:16" else 4.0 / 5.0

    src_ar = 16.0 / 9.0
    src_w = 0
    src_h = 0
    crop_w_norm = min(1.0, target_ar / src_ar)
    min_right_edge = min(0.57, cx - 0.06)
    max_left_edge = max(0.43, cx + cw + 0.06)
    for c_item in cam_list[1:]:
        ocx, _, ocw, _ = c_item
        oc_mid = ocx + ocw * 0.5
        if oc_mid >= 0.55:
            min_right_edge = min(min_right_edge, ocx - 0.06)
        elif oc_mid <= 0.45:
            max_left_edge = max(max_left_edge, ocx + ocw + 0.06)
    fullcam_times: list[float] = []
    edge_face_frames = 0
    border_frames = 0
    sampled = 0

    yunet_p = os.path.join(models_dir, "yunet", "face_detection_yunet_2023mar.onnx")
    detector = None
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        try:
            n_samp = max(12, min(32, int(math.ceil(max(2.0, dur_sec) * 0.75))))
            ts_list = np.linspace(max(0.0, start_sec + 0.08), max(start_sec + 0.15, start_sec + dur_sec - 0.08), n_samp)
            for t_abs in ts_list:
                if cancel_cb:
                    cancel_cb()
                t_rel = float(t_abs - start_sec)
                cap.set(cv2.CAP_PROP_POS_MSEC, float(t_abs) * 1000.0)
                ok, fr = cap.read()
                if not ok or fr is None or fr.size == 0:
                    continue
                sampled += 1
                h, w = fr.shape[:2]
                src_w, src_h = w, h
                src_ar = w / max(1, h)
                crop_w_norm = min(1.0, target_ar / max(0.2, src_ar))
                if w > 640:
                    nh = max(2, int(round(h * 640.0 / w / 2)) * 2)
                    fr_s = cv2.resize(fr, (640, nh), interpolation=cv2.INTER_AREA)
                else:
                    fr_s = fr
                sh, sw = fr_s.shape[:2]
                if detector is None and os.path.isfile(yunet_p) and hasattr(cv2, "FaceDetectorYN"):
                    try:
                        detector = cv2.FaceDetectorYN.create(yunet_p, "", (sw, sh), 0.50, 0.3, 40)
                    except Exception:
                        detector = None
                if detector is None:
                    continue
                detector.setInputSize((sw, sh))
                _, faces = detector.detect(fr_s)

                found_edge_face = False
                if faces is not None:
                    for row in faces:
                        fx, fy, fw, fh = float(row[0]) / sw, float(row[1]) / sh, float(row[2]) / sw, float(row[3]) / sh
                        score = float(row[14]) if len(row) > 14 else 0.7
                        if score < 0.48 or fw < 0.025:
                            continue
                        fcx = fx + fw * 0.5
                        fcy = fy + fh * 0.5
                        if fw >= 0.28 and 0.28 <= fcx <= 0.72:
                            fullcam_times.append(t_rel)
                            continue
                        near_any_cam = any(
                            abs(fcx - (c_i[0] + c_i[2] * 0.5)) <= 0.22 and abs(fcy - (c_i[1] + c_i[3] * 0.5)) <= 0.24
                            for c_i in cam_list
                        )
                        on_edge = (
                            fcx >= 0.55
                            or fcx <= 0.45
                            or fcy <= 0.35
                            or fcy >= 0.65
                            or near_any_cam
                        )
                        if on_edge:
                            found_edge_face = True
                            if fcx >= 0.55:
                                min_right_edge = min(min_right_edge, max(0.0, fx - max(fw * 1.05, cw * 0.65)))
                            elif fcx <= 0.45:
                                max_left_edge = max(max_left_edge, min(1.0, fx + fw + max(fw * 1.05, cw * 0.65)))
                if found_edge_face:
                    edge_face_frames += 1

                # Detect thin saturated OBS webcam frame border inside any detected cam region
                has_border = False
                for bcx, bcy, bcw, bch in cam_list:
                    ix1 = max(0, int(sw * max(0.0, bcx - 0.05)))
                    ix2 = min(sw, int(sw * min(1.0, bcx + bcw + 0.05)))
                    iy1 = max(0, int(sh * max(0.0, bcy - 0.05)))
                    iy2 = min(sh, int(sh * min(1.0, bcy + bch + 0.05)))
                    if ix2 - ix1 > 12 and iy2 - iy1 > 12:
                        hsv_i = cv2.cvtColor(fr_s[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
                        sat_i = (hsv_i[:, :, 1] > 140) & (hsv_i[:, :, 2] > 150)
                        col_frac = sat_i.mean(axis=0)
                        row_frac = sat_i.mean(axis=1)
                        cols = np.where(col_frac > 0.40)[0]
                        rows = np.where(row_frac > 0.38)[0]
                        if (0 < cols.size <= max(4, int((ix2 - ix1) * 0.25))) or (0 < rows.size <= max(4, int((iy2 - iy1) * 0.25))):
                            has_border = True
                            break
                if has_border:
                    border_frames += 1
        finally:
            cap.release()

    hide_pip_ivs = _merge_intervals(fullcam_times, 0.60, 0.90, dur_sec, gap=0.6)
    has_source_facecam = (
        edge_face_frames >= 1
        or len(fullcam_times) >= 1
        or (sampled > 0 and (border_frames / sampled) >= 0.18)
    )

    center_x = max(0.0, 0.5 - crop_w_norm * 0.5)
    if cam_side == "right":
        safe_right = min(min_right_edge - 0.035, cx - 0.06, 0.57)
        bg_x = max(0.01, min(center_x, safe_right - crop_w_norm))
    elif cam_side == "left":
        safe_left = max(max_left_edge + 0.035, cx + cw + 0.06, 0.43)
        bg_x = min(1.0 - crop_w_norm - 0.01, max(center_x, safe_left))
    else:
        bg_x = center_x

    return {
        "bg_x_norm": round(max(0.0, min(1.0 - crop_w_norm, bg_x)), 4),
        "hide_pip_ivs": hide_pip_ivs,
        "cam_side": cam_side,
        "min_right_edge": round(min_right_edge, 4),
        "has_source_facecam": has_source_facecam,
        "source_facecam_frames": edge_face_frames,
        "src_w": src_w,
        "src_h": src_h,
    }


def detect_facecams_yunet(
    frames: list[np.ndarray],
    models_dir: str,
    cancel_cb=None,
    max_cams: int = 4,
    allow_multi: bool = True,
) -> tuple[list[list[float]], float, bool, str]:
    """Detects 1..max_cams consistent fixed streamer facecam regions using YuNet ONNX,
    supporting multi-cam / co-stream overlays without false fallback penalties."""
    if not frames:
        return [], 0.0, True, "No video frames sampled for facecam detection."
    yunet_p = os.path.join(models_dir, "yunet", "face_detection_yunet_2023mar.onnx")
    if not os.path.isfile(yunet_p):
        try:
            os.makedirs(os.path.dirname(yunet_p), exist_ok=True)
            urllib.request.urlretrieve(
                "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                yunet_p,
            )
        except Exception:
            pass

    hits = []
    w0, h0 = frames[0].shape[1], frames[0].shape[0]
    nframes = max(1, len(frames))

    detector = None
    if os.path.isfile(yunet_p) and hasattr(cv2, "FaceDetectorYN"):
        try:
            detector = cv2.FaceDetectorYN.create(yunet_p, "", (w0, h0), 0.58, 0.3, 50)
        except Exception:
            detector = None

    for idx, fr in enumerate(frames):
        if cancel_cb:
            cancel_cb()
        h, w = fr.shape[:2]
        w0, h0 = w, h
        if detector is not None:
            detector.setInputSize((w, h))
            _, faces = detector.detect(fr)
            if faces is not None:
                for row in faces:
                    fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    score = float(row[14]) if len(row) > 14 else 0.7
                    if 0.022 <= fw / w <= 0.36 and 0.035 <= fh / h <= 0.58 and score >= 0.50:
                        hits.append((idx, fx / w, fy / h, fw / w, fh / h, score))
        elif hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            g = cv2.equalizeHist(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
            for (fx, fy, fw, fh) in c.detectMultiScale(g, 1.1, 5, minSize=(int(w * 0.03), int(w * 0.03))):
                if 0.025 <= fw / w <= 0.34:
                    hits.append((idx, fx / w, fy / h, fw / w, fh / h, 0.65))

    def _safe_corner_fallback() -> list[float]:
        side_px = min(w0, h0) * 0.30
        cw = round(side_px / max(1, w0), 4)
        ch = round(side_px / max(1, h0), 4)
        return [0.015, round(max(0.0, 1.0 - ch - 0.02), 4), cw, ch]

    if not hits:
        warn = "No clear facecam detected (low confidence). Applied safe bottom-left 1:1 fallback crop — check preview or switch off Facecam."
        return [_safe_corner_fallback()], 0.0, True, warn

    # Spatial proximity clustering so legitimate multi-cam layouts don't penalize each other
    clusters: list[dict] = []
    for hit in hits:
        _, hx, hy, hfw, hfh, _ = hit
        mcx, mcy = hx + hfw * 0.5, hy + hfh * 0.5
        best_cl = None
        best_d = 0.14
        for cl in clusters:
            d = math.hypot(mcx - cl["cx"], mcy - cl["cy"])
            if d <= best_d:
                best_d = d
                best_cl = cl
        if best_cl is not None:
            best_cl["hits"].append(hit)
            n_h = len(best_cl["hits"])
            best_cl["cx"] = ((best_cl["cx"] * (n_h - 1)) + mcx) / n_h
            best_cl["cy"] = ((best_cl["cy"] * (n_h - 1)) + mcy) / n_h
        else:
            clusters.append({"cx": mcx, "cy": mcy, "hits": [hit]})

    scored_clusters = []
    for cl in clusters:
        lst = cl["hits"]
        consistency = len({h[0] for h in lst}) / nframes
        avg_det = float(np.mean([h[5] for h in lst]))
        xs = [h[1] + h[3] * 0.5 for h in lst]
        ys = [h[2] + h[4] * 0.5 for h in lst]
        jitter = math.hypot(float(np.std(xs)), float(np.std(ys)))
        med_cx, med_cy = float(np.median(xs)), float(np.median(ys))
        edge_w = 1.0 if min(med_cx, 1.0 - med_cx, med_cy, 1.0 - med_cy) < 0.34 else 0.42
        jitter_w = 1.0 if jitter <= 0.048 else 0.55
        conf_i = max(0.0, min(1.0, consistency * (0.75 + 0.25 * avg_det) * edge_w * jitter_w))
        scored_clusters.append({
            "conf": conf_i,
            "consistency": consistency,
            "avg_det": avg_det,
            "jitter": jitter,
            "med_cx": med_cx,
            "med_cy": med_cy,
            "is_edge": edge_w > 0.5,
            "hits": lst,
        })

    scored_clusters.sort(key=lambda c: c["conf"], reverse=True)
    c0 = scored_clusters[0]
    conf = c0["conf"]
    best0 = np.median(np.array([h[1:5] for h in c0["hits"]]), axis=0)
    fx0, fy0, fw0, fh0 = [float(v) for v in best0]

    if conf >= 0.45:
        box0 = _square_face_box(fx0, fy0, fw0, fh0, w0, h0, pad_mult=2.35)
        cams = [box0]
        if allow_multi and max_cams > 1:
            centers = [(c0["med_cx"], c0["med_cy"])]
            for ck in scored_clusters[1:]:
                if len(cams) >= max_cams:
                    break
                if ck["consistency"] < max(0.28, c0["consistency"] * 0.45) or ck["avg_det"] < 0.54:
                    continue
                if not ck["is_edge"] and ck["jitter"] > 0.045:
                    continue
                if any(math.hypot(ck["med_cx"] - px, ck["med_cy"] - py) < 0.16 for px, py in centers):
                    continue
                b_med = np.median(np.array([h[1:5] for h in ck["hits"]]), axis=0)
                box_k = _square_face_box(float(b_med[0]), float(b_med[1]), float(b_med[2]), float(b_med[3]), w0, h0, pad_mult=2.35)
                if any(_box_iou(box_k, existing) >= 0.20 for existing in cams):
                    continue
                cams.append(box_k)
                centers.append((ck["med_cx"], ck["med_cy"]))
            if len(cams) > 1:
                cams.sort(key=lambda b: (round(b[1], 1), round(b[0], 2)))
        return cams, round(conf, 2), False, ""
    elif conf >= 0.22:
        box0 = _square_face_box(fx0, fy0, fw0, fh0, w0, h0, pad_mult=2.85)
        warn = f"Low face detection confidence ({int(round(conf * 100))}%). Applied generous centered 1:1 fallback crop — verify in preview before rendering."
        return [box0], round(conf, 2), True, warn
    else:
        warn = f"Very low facecam confidence ({int(round(conf * 100))}%). Applied safe 1:1 corner fallback crop — adjust Facecam X/Y if needed."
        return [_safe_corner_fallback()], round(conf, 2), True, warn


def detect_facecam_yunet(
    frames: list[np.ndarray],
    models_dir: str,
    cancel_cb=None,
) -> tuple[list[float] | None, float, bool, str]:
    """Single-cam compatibility wrapper returning the primary detected facecam box."""
    cams, conf, fb, warn = detect_facecams_yunet(frames, models_dir, cancel_cb=cancel_cb, max_cams=1, allow_multi=False)
    return (cams[0] if cams else None), conf, fb, warn


def score_visual_frames(frames: list[np.ndarray], cam_box: list[float] | list[list[float]] | None) -> dict:
    """Computes real visual activity metrics from sampled frames (never claims full-video vision):
    gameplay motion intensity, scene/HUD transitions, and facecam physical reaction movement."""
    if len(frames) < 2:
        return {"visual_pts": 0.0, "motion": 0.0, "scene_cut": 0.0, "cam_motion": 0.0, "sampled_frames": len(frames)}

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    h, w = grays[0].shape[:2]
    cam_mask = np.zeros((h, w), dtype=bool)
    for cx, cy, cw, ch in _normalize_cam_list(cam_box):
        x0, x1 = int(w * cx), min(w, int(w * (cx + cw)))
        y0, y1 = int(h * cy), min(h, int(h * (cy + ch)))
        if x1 > x0 + 4 and y1 > y0 + 4:
            cam_mask[y0:y1, x0:x1] = True

    game_diffs = []
    cam_diffs = []
    scene_cuts = []
    prev_hist = None
    for idx, f in enumerate(frames):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            scene_cuts.append(max(0.0, 1.0 - corr))
            adiff = np.abs(grays[idx] - grays[idx - 1])
            game_px = adiff[~cam_mask]
            game_diffs.append(float(np.mean(game_px)) if game_px.size else float(np.mean(adiff)))
            if cam_mask.any():
                cam_diffs.append(float(np.mean(adiff[cam_mask])))
        prev_hist = hist

    motion = float(np.percentile(game_diffs, 75)) if game_diffs else 0.0
    cut_pk = float(np.max(scene_cuts)) if scene_cuts else 0.0
    cam_mot = float(np.percentile(cam_diffs, 75)) if cam_diffs else 0.0

    # Normalize onto 0..18 visual support points
    vis_pts = (
        min(8.0, motion / 3.2)
        + min(5.0, cut_pk * 9.0)
        + min(5.0, cam_mot / 2.4)
    )
    return {
        "visual_pts": round(min(18.0, vis_pts), 2),
        "motion": round(motion, 2),
        "scene_cut": round(cut_pk, 2),
        "cam_motion": round(cam_mot, 2),
        "sampled_frames": len(frames),
    }


# ---------------- Word-Highlighted ASS Captions & Streamer Name Badge ----------------
def _ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100.0)))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc_ass(txt: str) -> str:
    return txt.replace("\\", "").replace("{", "(").replace("}", ")").strip()


def write_rich_ass(
    segs: list[dict] | list[tuple],
    head: float,
    dur: float,
    ass_path: str,
    cw: int,
    ch: int,
    cap_style: str = "bold_yellow",
    captions_on: bool = True,
    streamer_name: str = "",
    split_y: int = 0,
    pip_rect: tuple[int, int, int, int] | None = None,
    logo_rect: tuple[int, int, int, int] | None = None,
    game_rect: tuple[int, int, int, int] | None = None,
):
    """Writes an exact-resolution ASS subtitle file combining:
    1. Word/phrase-highlighted English captions inside a safe zone (never touching PIP facecam, HUD, or edges).
    2. Optional persistent Streamer Name label in a separate non-overlapping area.
    """
    sc = cw / 1080.0 if cw <= ch else ch / 1080.0
    # Caption style presets (ASS uses &HAABBGGRR); support both current and legacy preset keys
    styles = {
        "bold_yellow":   ("&H00FFFFFF", "&H003CE0FF", "&H00000000", 62, 1),
        "yellow":        ("&H00FFFFFF", "&H003CE0FF", "&H00000000", 62, 1),
        "bold":          ("&H00FFFFFF", "&H008D4DFF", "&H00000000", 62, 1),
        "streamer_pink": ("&H00FFFFFF", "&H008D4DFF", "&H00000000", 62, 1),
        "neon_cyan":     ("&H00F8F2FF", "&H00F8BD38", "&H00180C1E", 62, 1),
        "neon":          ("&H00F8F2FF", "&H00FFBD38", "&H00180C1E", 62, 1),
        "clean_white":   ("&H00F8F8F8", "&H00FFFFFF", "&H00141414", 54, 1),
        "minimal":       ("&H00F4F4F4", "&H00FFFFFF", "&H00101010", 48, 0),
    }
    pri, hi_col, out_col, base_fs, bold_flag = styles.get(cap_style, styles["bold_yellow"])
    fs = max(24, int(round(base_fs * sc)))
    outline = max(2, int(round((4.5 if bold_flag else 2.5) * sc)))
    shadow = max(1, int(round(2.0 * sc)))
    margin_lr = max(36, int(round(76 * sc)))

    # Safe MarginV: keep captions above bottom bar and clear of bottom Square PIP or centered gameplay strip
    margin_v = int(round(265 * (ch / 1920.0))) if ch > cw else int(round(95 * (ch / 1080.0)))
    if game_rect is not None and ch > cw:
        fg_bottom = game_rect[1] + game_rect[3]
        margin_v = max(int(round(260 * sc)), min(int(round(ch * 0.30)), ch - (fg_bottom + int(round(255 * sc)))))
    elif pip_rect is not None and ch > cw:
        px, py, pw, ph = pip_rect
        if py + ph > ch * 0.56:
            # Place captions neatly above the bottom Square PIP, staying below central gameplay
            margin_v = max(margin_v, min(int(round(ch * 0.43)), (ch - py) + max(28, int(round(36 * sc)))))

    tag_fs = max(18, int(round(28 * sc)))
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {cw}",
        f"PlayResY: {ch}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Caption,Arial,{fs},{pri},{pri},{out_col},&H64000000,{bold_flag},0,0,0,100,100,0,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1",
        f"Style: StreamerTag,Arial,{tag_fs},&H00F8F7F4,&H00F8F7F4,&H66121018,&HAA121018,1,0,0,0,100,100,1,0,3,{max(6, int(round(10*sc)))},0,1,32,32,32,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events = []

    # 1. Persistent Streamer Name label in a separate non-overlapping area (never over facecam/captions/gameplay)
    clean_streamer = _esc_ass(streamer_name)
    if clean_streamer:
        pad = max(24, int(round(34 * sc)))
        if game_rect is not None and ch > cw:
            fg_bottom = game_rect[1] + game_rect[3]
            lx = max(pad, (pip_rect[0] + 4) if pip_rect is not None else pad)
            ly = fg_bottom + max(18, int(round(22 * sc)))
            align_override = f"\\an7\\pos({lx},{ly})"
        elif split_y > 0 and ch > cw:
            ty = split_y + max(26, int(round(42 * sc)))
            align_override = f"\\an7\\pos({pad},{ty})"
        elif pip_rect is not None and ch > cw:
            px, py, pw, ph = pip_rect
            if py + ph + int(round(56 * sc)) <= ch - pad:
                # Dedicated clean band directly below the Square PIP
                align_override = f"\\an7\\pos({max(pad, px + 6)},{py + ph + max(14, int(round(18 * sc)))})"
            elif px < cw * 0.45:
                # Bottom-left PIP too close to bottom edge -> place Streamer Name bottom-right opposite PIP
                align_override = f"\\an3\\pos({cw - pad},{ch - pad})"
            else:
                align_override = f"\\an1\\pos({pad},{ch - pad})"
        else:
            # No bottom-left PIP conflict -> bottom-left corner below captions
            align_override = f"\\an1\\pos({pad},{ch - pad})"
        badge_txt = f"{{{align_override}}}{{\\c&H008D4DFF&}}▸ {{\\c&H00F8F7F4&}}{clean_streamer.upper()}"
        events.append(f"Dialogue: 2,0:00:00.00,{_ass_time(dur)},StreamerTag,,0,0,0,,{badge_txt}")

    # 2. Word/Phrase-Highlighted Captions
    if captions_on and segs:
        word_items = []
        for s in segs:
            if isinstance(s, dict):
                a, b, txt = float(s["start"]), float(s["end"]), str(s["text"])
                wlist = s.get("words") or []
            else:
                a, b, txt = float(s[0]), float(s[1]), str(s[2])
                wlist = []
            if b <= head or a >= head + dur:
                continue
            if wlist:
                for w in wlist:
                    ws, we = float(w["start"]) - head, float(w["end"]) - head
                    wt = _esc_ass(str(w["word"]))
                    if we > 0.02 and ws < dur - 0.02 and wt:
                        word_items.append((max(0.0, ws), min(dur, max(ws + 0.08, we)), wt))
            else:
                # Proportional word timing fallback if segment lacks per-word timestamps
                sa, sb = max(0.0, a - head), min(dur, b - head)
                toks = [t for t in _esc_ass(txt).split() if t]
                if toks and sb > sa + 0.05:
                    step = (sb - sa) / len(toks)
                    for k, wt in enumerate(toks):
                        word_items.append((sa + k * step, sa + (k + 1) * step, wt))

        # Group words into punchy 4-5 word readable chunks (never overflowing safe width)
        chunks = []
        cur_c = []
        cur_chars = 0
        for item in word_items:
            w_len = len(item[2])
            gap = (item[0] - cur_c[-1][1]) if cur_c else 0.0
            if cur_c and (len(cur_c) >= 5 or cur_chars + w_len > 28 or gap > 0.55):
                chunks.append(cur_c)
                cur_c = []
                cur_chars = 0
            cur_c.append(item)
            cur_chars += w_len + 1
            if item[2].endswith((".", "!", "?")):
                chunks.append(cur_c)
                cur_c = []
                cur_chars = 0
        if cur_c:
            chunks.append(cur_c)

        prev_end = 0.0
        for c_i, ch_words in enumerate(chunks):
            next_chunk_start = chunks[c_i + 1][0][0] if c_i + 1 < len(chunks) else dur
            # Emit one crisp non-overlapping event per active word in the phrase for clean word highlighting
            for idx, (ws, we, _) in enumerate(ch_words):
                ws_adj = max(ws, prev_end)
                if idx + 1 < len(ch_words):
                    ev_end = ch_words[idx + 1][0]
                else:
                    ev_end = min(dur, we + 0.16)
                    if c_i + 1 < len(chunks):
                        ev_end = min(ev_end, next_chunk_start)
                if ev_end <= ws_adj + 0.03:
                    ev_end = min(dur, ws_adj + 0.08)
                    if c_i + 1 < len(chunks) and idx + 1 == len(ch_words):
                        ev_end = min(ev_end, next_chunk_start)
                if ev_end <= ws_adj + 0.01:
                    continue
                prev_end = ev_end
                rendered_tokens = []
                for j, (_, _, wt) in enumerate(ch_words):
                    if j == idx and cap_style != "minimal":
                        rendered_tokens.append(f"{{\\c{hi_col}\\fscx106\\fscy106}}{wt}{{\\c{pri}\\fscx100\\fscy100}}")
                    else:
                        rendered_tokens.append(wt)
                # Smart 2-line wrap if > 18 chars
                plain = " ".join(w[2] for w in ch_words)
                if len(plain) > 20 and len(rendered_tokens) >= 3:
                    mid = len(rendered_tokens) // 2
                    line = " ".join(rendered_tokens[:mid]) + "\\N" + " ".join(rendered_tokens[mid:])
                else:
                    line = " ".join(rendered_tokens)
                events.append(f"Dialogue: 1,{_ass_time(ws_adj)},{_ass_time(ev_end)},Caption,,0,0,0,,{line}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + events) + "\n")
