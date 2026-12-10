"""Unit tests for long-stream two-pass InnerTube sampling, comment laugh-cue promotion,
range validation, speech/hallucination gates, no-low-score export gate, and local humor judge."""
import bisect
import math
import os
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import arc_engine
import chat_peak_engine as cpe
import config_store
import reelvyn_arc as app_mod
from local_humor_judge import LocalHumorJudge


def _msg(t, author_id, text, author_name="", paid=False, is_mod=False, is_owner=False):
    return {
        "t": float(t),
        "author_id": author_id,
        "author_name": author_name or author_id,
        "is_owner": is_owner,
        "is_mod": is_mod,
        "is_member": False,
        "text": text,
        "emojis": [],
        "emote_count": 0,
        "repeated_single_emote": False,
        "paid": paid,
    }


def _slice_msgs(sorted_msgs, ts_index, ws, we):
    i0 = bisect.bisect_left(ts_index, float(ws))
    i1 = bisect.bisect_right(ts_index, float(we))
    return sorted_msgs[i0:i1]


def test_10_hour_two_pass_chat():
    dur = 36000.0  # 10 hours
    msgs = []
    # Baseline calm chatter every ~22s across 10 hours
    for k, t in enumerate(range(320, int(dur) - 60, 22)):
        msgs.append(_msg(t, f"calm_{k % 40}", "nice stream just watching"))

    # 1) Start hello flood (t=20..240s, 45 users)
    for u in range(45):
        msgs.append(_msg(25.0 + u * 4.5, f"hello_{u}", "hi everyone gm first!!"))

    # 2) Hour 3 (t=10800s): single spammer sending 200 laughing messages inside 8s
    for i in range(200):
        msgs.append(_msg(10800.0 + (i % 80) * 0.1, "UC_SPAMMER_H3", "KEKW LMAO 😂😂 BRO DEAD"))

    # 3) Hour 5 (t=18000..18020s): donation/sub flood from 30 users with no laughter
    for u in range(30):
        msgs.append(_msg(18005.0 + u * 0.4, f"donor_{u}", "thank you for the gifted sub hype", paid=True))

    # 4) Hour 7 (7h05m, t=25520s): 35 distinct users sending genuine varied laughter
    laugh_variants = [
        "KEKW 😂😂",
        "OMEGALUL dead 💀",
        "LMAO I'm dying 🤣",
        "bro haha no way 😂",
        "LULW clip it 💀",
    ]
    for u in range(35):
        msgs.append(_msg(25520.0 + u * 0.25, f"laugher_{u}", laugh_variants[u % len(laugh_variants)]))

    # 5) Hidden mid-grid moment at 4:12:30 (t=15150s): 18 laughers between Pass-1 samples
    mid_variants = ["LMAO 😂", "bro dead 💀", "no way 🤣"]
    for u in range(18):
        msgs.append(_msg(15148.0 + u * 0.4, f"midlaugh_{u}", mid_variants[u % len(mid_variants)]))

    msgs.sort(key=lambda m: m["t"])
    ts_idx = [m["t"] for m in msgs]
    fetched_spans = []

    def fake_fetch(ws, we):
        fetched_spans.append((ws, we))
        return _slice_msgs(msgs, ts_idx, ws, we)

    # Liked comment cue at 4:12:30 with laugh tokens
    comment_cues = [
        {"t": 15150.0, "total_likes": 25, "comment_count": 2, "sample_text": "4:12:30 LMAO dead bro 💀"}
    ]

    res = cpe.sample_chat_two_pass(
        duration=dur,
        top_k=3,
        sensitivity="medium",
        preset="meme",
        comment_timestamps=comment_cues,
        session={"video_id": "SYN_10H"},
        fetch_window_fn=fake_fetch,
    )
    assert res["status"] == "analyzed", f"Unexpected two-pass status: {res}"
    assert res["pass1_samples"] >= 50, f"Expected >=50 Pass-1 samples across 10h, got {res['pass1_samples']}"
    assert len(res["hot_regions"]) >= 1 and 25450.0 <= float(res["hot_regions"][0]["t"]) <= 25590.0, (
        f"Hour-7 laugh burst should be Pass-1 #1 hot region, got {res['hot_regions']}"
    )
    assert len(res["peaks"]) >= 1, "No peaks detected in 10h synthetic stream"

    top_peak = res["peaks"][0]
    assert 25450.0 <= float(top_peak["t"]) <= 25590.0, f"Hour-7 laugh burst should be #1, got t={top_peak['t']}"
    assert int(top_peak.get("laughter_reactors", 0)) >= 30, f"Expected >=30 laughers, got {top_peak}"

    # Verify Hour-3 spammer and Start hello flood produced NO peaks, and Hour-5 donation didn't top
    for pk in res["peaks"]:
        pt = float(pk["t"])
        assert pt > 300.0, f"Start hello flood created peak at t={pt}"
        assert not (10740.0 <= pt <= 10860.0), f"Single spammer at hour 3 created peak at t={pt}"
        assert not (17960.0 <= pt <= 18060.0), f"Paid sub/donation flood at hour 5 created peak at t={pt}"

    # Verify 4:12:30 liked laugh comment was rescued despite sitting between Pass-1 grid samples
    assert any(15090.0 <= float(pk["t"]) <= 15210.0 for pk in res["peaks"]), (
        f"4:12:30 liked laugh comment cue was not rescued into Pass-2 peaks: {res['peaks']}"
    )
    print(f"[PASS] 10h two-pass chat: #1 peak t={top_peak['t']:.1f}s (laughers={top_peak['laughter_reactors']}), 4:12:30 rescued, noise ignored")


def test_time_range_and_settings_validation():
    assert cpe.parse_time_spec("1:30:00") == 5400.0
    assert cpe.parse_time_spec("45:10") == 2710.0
    assert cpe.parse_time_spec("120") == 120.0
    assert cpe.parse_time_spec("") is None
    assert config_store.DEFAULT_SETTINGS["humor"]["include_low_score"] is False

    prev_store = app_mod.CFG_STORE
    with tempfile.TemporaryDirectory() as td:
        app_mod.CFG_STORE = config_store.ConfigStore(td)
        client = app_mod.app.test_client()
        try:
            r_ok = client.post(
                "/api/settings/humor",
                json={"include_low_score": False, "analyse_from": "1:00:00", "analyse_to": "2:30:00"},
            )
            assert r_ok.status_code == 200 and r_ok.get_json()["ok"] is True
            h = r_ok.get_json()["humor"]
            assert h["include_low_score"] is False
            assert h["analyse_from"] == "1:00:00" and h["analyse_to"] == "2:30:00"

            r_bad_order = client.post(
                "/api/settings/humor",
                json={"analyse_from": "3:00:00", "analyse_to": "1:30:00"},
            )
            assert r_bad_order.status_code == 400

            r_bad_fmt = client.post("/api/settings/humor", json={"analyse_from": "not_a_time"})
            assert r_bad_fmt.status_code == 400
        finally:
            app_mod.CFG_STORE = prev_store
    print("[PASS] parse_time_spec + /api/settings/humor validation + include_low_score default=False")


def _write_wav(path: str, samples: np.ndarray, sr: int = 16000):
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_speech_gate_and_hallucination_filter():
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        silent_wav = os.path.join(td, "silent.wav")
        _write_wav(silent_wav, np.zeros_like(t), sr)
        r_sil = arc_engine.check_slice_has_speech(silent_wav)
        assert r_sil["has_speech"] is False, f"Silent WAV flagged as speech: {r_sil}"

        # Sub-bass drone only (45 Hz, outside vocal 300-3400 Hz band)
        bass_wav = os.path.join(td, "bass.wav")
        _write_wav(bass_wav, 0.25 * np.sin(2.0 * math.pi * 45.0 * t), sr)
        r_bass = arc_engine.check_slice_has_speech(bass_wav)
        assert r_bass["has_speech"] is False, f"Pure 45 Hz bass flagged as speech: {r_bass}"

        # Speech-like syllables in vocal band (pulsed 450 + 950 + 1600 Hz harmonics with pauses)
        env = (np.sin(2.0 * math.pi * 2.5 * t) > -0.2).astype(np.float32)
        vox = env * 0.22 * (
            0.5 * np.sin(2.0 * math.pi * 450.0 * t)
            + 0.35 * np.sin(2.0 * math.pi * 950.0 * t)
            + 0.2 * np.sin(2.0 * math.pi * 1650.0 * t)
        )
        speech_wav = os.path.join(td, "speech.wav")
        _write_wav(speech_wav, vox, sr)
        r_vox = arc_engine.check_slice_has_speech(speech_wav)
        assert r_vox["has_speech"] is True, f"Voiced synthetic signal missed by gate: {r_vox}"

    assert arc_engine.is_hallucinated_whisper_seg("Thanks for watching!", no_speech_prob=0.88) is True
    assert arc_engine.is_hallucinated_whisper_seg("la la la la la la la", compression_ratio=3.1) is True
    assert arc_engine.is_hallucinated_whisper_seg("Yeah yeah yeah yeah yeah yeah yeah yeah", no_speech_prob=0.1) is True
    assert arc_engine.is_hallucinated_whisper_seg("mumbled lyric phrase", no_speech_prob=0.1, avg_logprob=-1.5) is True
    assert arc_engine.is_hallucinated_whisper_seg(
        "I drove the truck over the cardboard bridge and it exploded.",
        no_speech_prob=0.05,
        avg_logprob=-0.35,
        compression_ratio=1.15,
    ) is False
    print("[PASS] check_slice_has_speech & is_hallucinated_whisper_seg gates")


def test_local_humor_judge_offline():
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    gguf_p = os.path.join(models_dir, "llm", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
    srv_p = os.path.join(models_dir, "llm", "llama_bin", "llama-server.exe")
    if not (os.path.isfile(gguf_p) and os.path.isfile(srv_p)):
        print("[SKIP] Local GGUF or llama-server.exe not present locally")
        return
    judge = LocalHumorJudge(models_dir, enabled=True, allow_download=False)
    try:
        ok, eng = judge.load()
        assert ok and eng.startswith("llama-server:"), f"Expected llama-server engine, got ok={ok}, eng={eng}"
        joke = judge.judge_candidate(
            [
                {"start": 0.0, "end": 3.5, "text": "Wait watch what happens if I drive this truck over the cardboard bridge."},
                {"start": 3.6, "end": 7.0, "text": "It snapped in half immediately and dumped everyone in the ocean, haha!"},
            ],
            chat_laughter_cnt=42,
            audio_info={"streamer_laughing": True, "silence_burst": True},
        )
        donation = judge.judge_candidate(
            [
                {"start": 0.0, "end": 4.0, "text": "Thank you Mike for the five gifted subs, really appreciate it."},
                {"start": 4.1, "end": 8.0, "text": "Don't forget to follow the channel and join our Discord server."},
            ],
            chat_laughter_cnt=0,
            audio_info={"streamer_laughing": False, "silence_burst": False},
        )
        assert float(joke["funny_score"]) >= 6.0, f"Joke scored too low: {joke}"
        assert float(donation["funny_score"]) < 6.0, f"Donation scored too high: {donation}"
        print(f"[PASS] Offline llama-server judge: joke={joke['funny_score']}/10 vs donation={donation['funny_score']}/10")
    finally:
        judge.unload()


if __name__ == "__main__":
    test_10_hour_two_pass_chat()
    test_time_range_and_settings_validation()
    test_speech_gate_and_hallucination_filter()
    test_local_humor_judge_offline()
    print("ALL LONG-STREAM AND FIXES TESTS PASSED")
