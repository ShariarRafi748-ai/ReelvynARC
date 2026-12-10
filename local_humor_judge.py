"""Local 'Is It Funny' Judge for Reelvyn ARC:
Uses a compact quantized local GGUF LLM (Qwen2.5-1.5B-Instruct Q4 via llama-cpp-python on CPU)
on top ~8 candidate transcripts, with automatic offline MiniLM-L6-v2 fallback when unavailable."""
from __future__ import annotations

import ctypes
import gc
import importlib.util
import json
import os
import re
import socket
import subprocess
import time
import urllib.request
import uuid
import zipfile

import numpy as np

from arc_engine import (
    FILLER_RE,
    HOOK_RE,
    LAUGH_RE,
    MiniLMSemanticScorer,
    QUESTION_RE,
    REACTION_RE,
    _lexical_richness,
)

LLM_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LLM_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LLAMA_SERVER_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-win-cpu-x64.zip"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MEME_POS_PROTOS = [
    "Hilarious joke with a sharp setup and an unexpected punchline that makes everyone burst out laughing.",
    "Absurd comedy moment or embarrassing fail where everything goes hilariously wrong right at the worst time.",
    "Witty roast, sarcastic comeback, or ridiculous remark that a stranger would find funny even without context.",
    "Sudden comedic twist after a brief pause that makes the speaker crack up laughing.",
]

MEME_NEG_PROTOS = [
    "Thank you so much for the subscription, donation, raid, or channel membership, welcome to the stream.",
    "Stream announcement, schedule update, sponsor promotion, like and subscribe, checking audio settings.",
    "Heartfelt emotional story, grateful serious speech about family or career with no joke or punchline.",
    "Routine mundane gameplay commentary or flat informational explanation with no joke, twist, or punchline.",
    "Generic hype cheering like let's go or good game with zero comedic setup or punchline.",
]

NON_FUNNY_TOPIC_RE = re.compile(
    r"\b(thank you for the sub|thanks for sub|thanks for donating|thank you for the raid|welcome raiders|"
    r"gifted subs|membership|use code|promo code|subscribe to the channel|hit the bell|sponsored by)\b",
    re.I,
)


def _extract_json_obj(raw_txt: str) -> dict | None:
    s = str(raw_txt or "").strip()
    if not s:
        return None
    # Strip markdown code fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 < 0 or i1 <= i0:
        return None
    try:
        obj = json.loads(s[i0 : i1 + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _pick_punchline_and_setup(
    segs: list[dict],
    audio_info: dict | None = None,
    minilm: MiniLMSemanticScorer | None = None,
) -> tuple[str, str]:
    """Selects the punchline sentence (ideally right before streamer laughter/peak) and opening setup sentence."""
    clean_segs = [s for s in (segs or []) if str(s.get("text") or "").strip()]
    if not clean_segs:
        return "", ""
    setup_s = str(clean_segs[0].get("text") or "").strip()
    if len(clean_segs) == 1:
        return clean_segs[0]["text"].strip(), setup_s

    laugh_t = None
    if isinstance(audio_info, dict) and audio_info.get("laughter_peak_t") is not None:
        laugh_t = float(audio_info["laughter_peak_t"])

    best_idx = max(0, len(clean_segs) - 2)
    best_sc = -1e9
    meme_q = None
    if minilm is not None and minilm.sess is not None:
        try:
            meme_q = minilm.encode(["hilarious punchline joke unexpected twist"])[0]
        except Exception:
            meme_q = None

    for idx, seg in enumerate(clean_segs):
        txt = str(seg.get("text") or "").strip()
        words = txt.split()
        if len(words) < 3:
            continue
        frac = idx / max(1, len(clean_segs) - 1)
        sc = 0.0
        # Punchlines naturally sit ~50%-85% through a setup->punchline->reaction clip
        if 0.42 <= frac <= 0.88:
            sc += 2.2
        if REACTION_RE.search(txt) or "?" in txt or "!" in txt:
            sc += 1.4
        if LAUGH_RE.search(txt):
            sc += 1.0
        if laugh_t is not None:
            dt = laugh_t - float(seg.get("end", seg.get("start", 0.0)))
            if -0.5 <= dt <= 4.5:
                sc += 3.0
        if meme_q is not None:
            try:
                emb = minilm.encode([txt[:256]])[0]
                sc += float(np.dot(emb, meme_q)) * 4.5
            except Exception:
                pass
        if sc > best_sc:
            best_sc = sc
            best_idx = idx

    punch_s = str(clean_segs[best_idx].get("text") or "").strip()
    # Setup starts at earliest clean non-filler line before punchline
    for seg in clean_segs[: max(1, best_idx)]:
        stxt = str(seg.get("text") or "").strip()
        if len(stxt.split()) >= 4 and not FILLER_RE.search(stxt):
            setup_s = stxt
            break
    return punch_s, setup_s


def judge_with_minilm(
    segs: list[dict],
    chat_laughter_cnt: int = 0,
    audio_info: dict | None = None,
    preset: str = "meme",
    minilm: MiniLMSemanticScorer | None = None,
) -> dict:
    """Offline CPU fallback humor judge using MiniLM-L6-v2 meme vs boring prototypes + convergence signals."""
    txt = " ".join(str(s.get("text") or "").strip() for s in (segs or [])).strip()
    words = txt.split()
    wc = len(words)
    richness = _lexical_richness(txt)
    punch_s, setup_s = _pick_punchline_and_setup(segs, audio_info=audio_info, minilm=minilm)

    if wc < 14 and chat_laughter_cnt < 15:
        return {
            "what_happened": "Little or no spoken dialogue in this segment.",
            "funny_type": "none",
            "funny_score": 2.0 if chat_laughter_cnt >= 3 else 1.0,
            "punchline_sentence": punch_s,
            "setup_sentence": setup_s,
            "reason": "insufficient dialogue for a self-contained joke",
            "engine": "minilm_fallback",
        }

    if NON_FUNNY_TOPIC_RE.search(txt) and chat_laughter_cnt < 5:
        return {
            "what_happened": "Stream shoutout, sub/donation thank-you, or promo announcement.",
            "funny_type": "none",
            "funny_score": 2.0,
            "punchline_sentence": punch_s,
            "setup_sentence": setup_s,
            "reason": "sub/donation/promo announcement without comedy",
            "engine": "minilm_fallback",
        }

    pos_sim = 0.25
    neg_sim = 0.22
    if minilm is not None and minilm.sess is not None:
        try:
            emb = minilm.encode([txt[:512]])[0]
            pos_mat = minilm.encode(MEME_POS_PROTOS)
            neg_mat = minilm.encode(MEME_NEG_PROTOS)
            pos_sim = float(np.max(pos_mat @ emb))
            neg_sim = float(np.max(neg_mat @ emb))
        except Exception:
            pass

    audio_laugh = bool((audio_info or {}).get("streamer_laughing"))
    silence_burst = bool((audio_info or {}).get("silence_burst"))
    has_laugh_txt = bool(LAUGH_RE.search(txt))
    has_react = bool(REACTION_RE.search(txt) or HOOK_RE.search(txt) or QUESTION_RE.search(txt))

    audio_bonus = (1.5 if audio_laugh else 0.0) + (0.8 if silence_burst else 0.0)
    if chat_laughter_cnt < 3 and not has_laugh_txt:
        # Uncorroborated audio bursts alone (e.g. music beats/sfx) cannot elevate a non-comedy clip past 6/10
        audio_bonus = min(1.0, audio_bonus)

    # Calibrated 0..10 score: requires real comedic margin + humor proof to pass >= 6/10
    margin = pos_sim - neg_sim
    raw_sc = (
        2.3
        + max(-1.5, min(3.2, (pos_sim - 0.16) * 10.5))
        + max(-2.2, min(2.6, margin * 13.0))
        + (0.5 if richness >= 0.30 else (-1.0 if richness < 0.18 else 0.0))
        + (0.7 if has_react else 0.0)
        + (1.2 if has_laugh_txt else 0.0)
        + (1.8 if chat_laughter_cnt >= 6 else (0.9 if chat_laughter_cnt >= 3 else 0.0))
        + audio_bonus
    )
    if FILLER_RE.search(txt):
        raw_sc -= 2.5
    if margin < -0.02 and not has_laugh_txt and not audio_laugh and chat_laughter_cnt < 5:
        raw_sc = min(raw_sc, 4.8)

    score_10 = round(max(0.0, min(10.0, raw_sc)), 1)
    if has_laugh_txt or audio_laugh or chat_laughter_cnt >= 5:
        ftype = "joke" if pos_sim >= 0.28 else "reaction"
    elif margin > 0.04:
        ftype = "absurd"
    else:
        ftype = "none" if score_10 < 5.0 else "reaction"

    why_parts = []
    if chat_laughter_cnt >= 2:
        why_parts.append(f"{chat_laughter_cnt} chatters laughing")
    if audio_laugh:
        why_parts.append("streamer laughing")
    if silence_burst:
        why_parts.append("comedic pause then burst")
    if not why_parts:
        why_parts.append("strong comedic margin" if score_10 >= 6.0 else "weak joke/punchline signal")

    return {
        "what_happened": punch_s or txt[:120],
        "funny_type": ftype,
        "funny_score": score_10,
        "punchline_sentence": punch_s,
        "setup_sentence": setup_s,
        "reason": ", ".join(why_parts),
        "engine": "minilm_fallback",
    }


_DLL_DIR_HANDLES: list = []
_LLAMA_DLLS_PREPARED = False


def _prepare_windows_llama_dlls() -> None:
    """Workaround for llama-cpp-python on Windows: its loader passes winmode=ctypes.RTLD_GLOBAL (0)
    which ignores os.add_dll_directory() for transitive ggml DLLs unless preloaded with default CDLL."""
    global _LLAMA_DLLS_PREPARED
    if _LLAMA_DLLS_PREPARED or os.name != "nt":
        _LLAMA_DLLS_PREPARED = True
        return
    try:
        spec = importlib.util.find_spec("llama_cpp")
        if not spec or not spec.submodule_search_locations:
            return
        pkg_dir = list(spec.submodule_search_locations)[0]
        lib_dir = os.path.join(pkg_dir, "lib")
        if not os.path.isdir(lib_dir):
            return
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(lib_dir))
        except Exception:
            pass
        cur_path = os.environ.get("PATH", "")
        if lib_dir.lower() not in cur_path.lower():
            os.environ["PATH"] = lib_dir + os.pathsep + cur_path
        for dep in ("ggml-base.dll", "ggml-cpu.dll", "ggml.dll"):
            dp = os.path.join(lib_dir, dep)
            if os.path.isfile(dp):
                ctypes.CDLL(dp)
        _LLAMA_DLLS_PREPARED = True
    except Exception:
        pass


class LocalHumorJudge:
    """Runs Qwen2.5-1.5B-Instruct Q4 (CPU llama-server.exe subprocess, with optional llama-cpp-python)
    on top ~8 candidate clips sequentially, falling back gracefully to offline MiniLM when unavailable."""

    def __init__(self, models_dir: str, enabled: bool = True, allow_download: bool = True, log_fn=None):
        self.models_dir = models_dir
        self.enabled = bool(enabled)
        self.allow_download = bool(allow_download)
        self.log_fn = log_fn
        self._llm = None
        self._server_proc = None
        self._server_port = 0
        self.engine_name = "minilm_fallback"

    def _find_or_download_llama_server(self) -> str | None:
        bin_dir = os.path.join(self.models_dir, "llm", "llama_bin")
        exe_path = os.path.join(bin_dir, "llama-server.exe")
        if os.path.isfile(exe_path) and os.path.getsize(exe_path) > 4_000:
            return exe_path
        if not self.allow_download or os.name != "nt":
            return None
        tmp_zip = os.path.join(bin_dir, f"llama_cpu_{uuid.uuid4().hex[:6]}.zip")
        try:
            os.makedirs(bin_dir, exist_ok=True)
            if self.log_fn:
                self.log_fn("  Downloading one-time local CPU llama-server runtime (b13132)...")
            req = urllib.request.Request(LLAMA_SERVER_URL, headers={"User-Agent": "ReelvynARC/1.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_zip, "wb") as out_f:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    out_f.write(chunk)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    base = os.path.basename(info.filename)
                    if not base or not base.lower().endswith((".exe", ".dll")):
                        continue
                    dest = os.path.join(bin_dir, base)
                    with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                        dst_f.write(src_f.read())
            return exe_path if os.path.isfile(exe_path) and os.path.getsize(exe_path) > 4_000 else None
        except Exception as exc:
            if self.log_fn:
                self.log_fn(f"  llama-server download skipped ({exc}) — trying fallback runtime.")
            return None
        finally:
            if os.path.isfile(tmp_zip):
                try:
                    os.remove(tmp_zip)
                except OSError:
                    pass

    def _find_or_download_gguf(self) -> str | None:
        llm_dir = os.path.join(self.models_dir, "llm")
        local_p = os.path.join(llm_dir, LLM_FILENAME)
        if os.path.isfile(local_p) and os.path.getsize(local_p) > 50_000_000:
            return local_p
        if not self.allow_download:
            return None
        try:
            from huggingface_hub import hf_hub_download
            os.makedirs(llm_dir, exist_ok=True)
            if self.log_fn:
                self.log_fn(f"  Downloading one-time local judge model ({LLM_FILENAME})...")
            dl_p = hf_hub_download(repo_id=LLM_REPO_ID, filename=LLM_FILENAME, local_dir=llm_dir)
            return dl_p if os.path.isfile(dl_p) else None
        except Exception as exc:
            if self.log_fn:
                self.log_fn(f"  Local LLM download skipped ({exc}) — using MiniLM humor fallback.")
            return None

    def load(self) -> tuple[bool, str]:
        if not self.enabled:
            self.engine_name = "minilm_fallback"
            return False, self.engine_name

        gguf = self._find_or_download_gguf()
        if not gguf:
            self.engine_name = "minilm_fallback"
            return False, self.engine_name

        # Priority 1: standalone llama.cpp CPU release (llama-server.exe)
        srv_exe = self._find_or_download_llama_server()
        if srv_exe:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
                sock.close()
                cmd = [
                    srv_exe,
                    "-m", gguf,
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "-c", "1536",
                    "-t", "4",
                    "-b", "256",
                    "--log-disable",
                ]
                cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._server_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=cflags,
                    cwd=os.path.dirname(srv_exe),
                )
                t_dead = time.monotonic() + 35.0
                health_url = f"http://127.0.0.1:{port}/health"
                ready = False
                while time.monotonic() < t_dead:
                    if self._server_proc.poll() is not None:
                        break
                    try:
                        with _LOCAL_OPENER.open(health_url, timeout=1.2) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        pass
                    time.sleep(0.4)
                if ready:
                    self._server_port = port
                    self.engine_name = f"llama-server:{LLM_FILENAME}"
                    if self.log_fn:
                        self.log_fn(f"  Loaded Local Humor Judge ({self.engine_name}, CPU INT4).")
                    return True, self.engine_name
                if self.log_fn:
                    self.log_fn("  llama-server failed health check — falling back.")
            except Exception as exc:
                if self.log_fn:
                    self.log_fn(f"  llama-server launch error ({exc}) — falling back.")
            self.unload()

        # Priority 2: optional in-process llama-cpp-python if installed
        _prepare_windows_llama_dlls()
        try:
            from llama_cpp import Llama
            self._llm = Llama(
                model_path=gguf,
                n_ctx=1536,
                n_threads=4,
                n_batch=256,
                verbose=False,
            )
            self.engine_name = f"llm:{LLM_FILENAME}"
            if self.log_fn:
                self.log_fn(f"  Loaded Local Humor Judge ({LLM_FILENAME}, CPU INT4).")
            return True, self.engine_name
        except Exception as exc:
            self._llm = None
            self.engine_name = "minilm_fallback"
            if self.log_fn:
                self.log_fn(f"  Local LLM unavailable ({exc}) — falling back to MiniLM.")
            return False, self.engine_name

    def judge_candidate(
        self,
        segs: list[dict],
        chat_laughter_cnt: int = 0,
        audio_info: dict | None = None,
        preset: str = "meme",
        minilm: MiniLMSemanticScorer | None = None,
    ) -> dict:
        if self._server_port <= 0 and self._llm is None:
            return judge_with_minilm(
                segs,
                chat_laughter_cnt=chat_laughter_cnt,
                audio_info=audio_info,
                preset=preset,
                minilm=minilm,
            )

        clean_segs = [s for s in (segs or []) if str(s.get("text") or "").strip()]
        if len(" ".join(s["text"] for s in clean_segs).split()) < 8:
            return judge_with_minilm(segs, chat_laughter_cnt, audio_info, preset, minilm=minilm)

        lines = "\n".join(f"[{float(s['start']):.1f}s] {s['text'].strip()}" for s in clean_segs[:28])
        sys_msg = (
            "You judge livestream clip transcripts for short funny/meme appeal. "
            "Reply ONLY with a valid JSON object matching this exact schema:\n"
            '{"what_happened":"1 short sentence","funny_type":"joke|fail|absurd|roast|reaction|none",'
            '"funny_score":0,"punchline_sentence":"exact quote from transcript",'
            '"setup_sentence":"exact setup quote from transcript","reason":"brief explanation"}\n'
            "Score 0-10 on whether a stranger who NEVER saw this stream would laugh or smile without context. "
            "Give 0-4 to plain announcements, donations/subs/raids, boring rambling, or context-less cuts. "
            "Give 6-10 only when there is a real joke, fail, roast, or absurd payoff."
        )
        ctx_notes = (
            f"Signals: chat_laughter_users={chat_laughter_cnt}, "
            f"streamer_laughing={bool((audio_info or {}).get('streamer_laughing'))}, "
            f"silence_then_burst={bool((audio_info or {}).get('silence_burst'))}\n"
            f"Transcript:\n{lines[:1800]}"
        )
        try:
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": ctx_notes},
            ]
            if self._server_port > 0:
                body = json.dumps({
                    "messages": msgs,
                    "temperature": 0.1,
                    "max_tokens": 220,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self._server_port}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _LOCAL_OPENER.open(req, timeout=45) as r:
                    resp = json.loads(r.read().decode("utf-8"))
            else:
                resp = self._llm.create_chat_completion(
                    messages=msgs,
                    temperature=0.1,
                    max_tokens=220,
                )
            raw = resp["choices"][0]["message"]["content"]
            parsed = _extract_json_obj(raw)
            if not parsed:
                return judge_with_minilm(segs, chat_laughter_cnt, audio_info, preset, minilm=minilm)
            f_sc = max(0.0, min(10.0, float(parsed.get("funny_score", 0))))
            punch = re.sub(r"^\[\d+(?:\.\d+)?s\]\s*", "", str(parsed.get("punchline_sentence") or "").strip())
            setup = re.sub(r"^\[\d+(?:\.\d+)?s\]\s*", "", str(parsed.get("setup_sentence") or "").strip())
            if punch.lower().startswith("exact quote"):
                punch = ""
            if setup.lower().startswith("exact setup quote"):
                setup = ""
            if not punch or len(punch.split()) < 2:
                punch, setup_fb = _pick_punchline_and_setup(segs, audio_info=audio_info, minilm=minilm)
                setup = setup or setup_fb
            return {
                "what_happened": str(parsed.get("what_happened") or "")[:180],
                "funny_type": str(parsed.get("funny_type") or "none").lower(),
                "funny_score": round(f_sc, 1),
                "punchline_sentence": punch[:220],
                "setup_sentence": setup[:220],
                "reason": str(parsed.get("reason") or "")[:160],
                "engine": self.engine_name,
            }
        except Exception:
            return judge_with_minilm(segs, chat_laughter_cnt, audio_info, preset, minilm=minilm)

    def unload(self):
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=4)
            except Exception:
                try:
                    self._server_proc.kill()
                except Exception:
                    pass
            self._server_proc = None
        self._server_port = 0
        if self._llm is not None:
            try:
                del self._llm
            except Exception:
                pass
            self._llm = None
            gc.collect()


def load_humor_cache(sess_dir: str, canonical_id: str) -> dict:
    p = os.path.join(sess_dir, "humor_judge_cache.json")
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("canonical_id") == canonical_id:
            return d.get("items") or {}
    except Exception:
        pass
    return {}


def save_humor_cache(sess_dir: str, canonical_id: str, items: dict) -> None:
    os.makedirs(sess_dir, exist_ok=True)
    p = os.path.join(sess_dir, "humor_judge_cache.json")
    tmp = f"{p}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"canonical_id": canonical_id, "items": items}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, p)
    except Exception:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
