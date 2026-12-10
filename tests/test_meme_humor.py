"""Synthetic & integration tests for Meme / Funny detection, humor chat scoring,
audio laughter + silence-then-burst detection, joke framing, local judge, and Settings UI."""
import math
import os
import re
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import arc_engine
import chat_peak_engine as cpe
import config_store
import local_humor_judge as lhj


def _msg(t, author_id, text, author_name="", paid=False, is_member=False):
    return {
        "t": float(t),
        "author_id": author_id,
        "author_name": author_name or author_id,
        "is_owner": False,
        "is_mod": False,
        "is_member": is_member,
        "is_membership_event": False,
        "text": text,
        "emojis": [],
        "emote_count": 0,
        "repeated_single_emote": False,
        "paid": paid,
    }


def _baseline(duration=1800.0):
    out = []
    for k, t in enumerate(range(310, int(duration) - 20, 22)):
        out.append(_msg(t, f"calm_{k % 24}", "just hanging out watching"))
    return out


def test_1_donation_sub_flood_never_outranks_laughter():
    msgs = _baseline()
    # 35 donation / sub thank-you / gifted sub messages clustered at t=600s (NO laughter)
    dono_texts = [
        "thanks for the sub!!",
        "welcome new sub gifted subs hype",
        "thank you for the donation $10!",
        "5 gifted subs let's go!",
        "membership tier 2 renewed sub hype",
    ]
    for i in range(35):
        msgs.append(_msg(
            600.0 + (i % 8) * 0.6,
            f"UC_DONO_{i}",
            dono_texts[i % len(dono_texts)],
            paid=(i % 2 == 0),
        ))

    # 12 distinct real chatters laughing at t=1150s
    laugh_texts = ["KEKW BRO WHAT", "LMAO 😂", "I'M DEAD 💀", "LULW", "HAHAHA NO WAY", "OMEGALUL 🤣"]
    for i in range(12):
        msgs.append(_msg(1150.0 + (i % 7) * 0.7, f"UC_LAUGH_{i}", laugh_texts[i % len(laugh_texts)]))

    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="medium", preset="meme")
    assert res["peaks"], "Expected real laughter burst to be detected!"
    top = res["peaks"][0]
    assert 1140.0 <= top["t"] <= 1165.0, f"Laughter peak expected around t=1155s, got {top}"
    for pk in res["peaks"]:
        assert not (590.0 <= pk["t"] <= 620.0), f"Donation/sub flood falsely formed peak: {pk}"
    print(f"[PASS] (1) Donation/sub flood (35 msgs) excluded; 12-user laugh burst ranked #1 (t={top['t']}s)")


def test_2_raid_flood_ignored():
    msgs = _baseline()
    raid_msgs = [
        "RAID!! welcome raiders!",
        "raiders arriving!",
        "raid hype welcome raiders everyone!",
        "follow for follow giveaway raid!",
    ]
    for i in range(40):
        msgs.append(_msg(780.0 + (i % 8) * 0.5, f"UC_RAID_{i}", raid_msgs[i % len(raid_msgs)]))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="high", preset="meme")
    assert len(res["peaks"]) == 0, f"Raid flood falsely created peaks: {res['peaks']}"
    print("[PASS] (2) Raid / giveaway flood (40 msgs) completely ignored")


def test_3_w_pog_ranks_below_kekw_of_same_size():
    msgs = _baseline()
    # Equal size: 20 users at t=620s sending only W / POG / GG hype
    hype_msgs = ["W", "POG", "POGGERS", "GG", "LET'S GO", "INSANE W"]
    for i in range(20):
        msgs.append(_msg(620.0 + (i % 7) * 0.7, f"UC_HYPE_{i}", hype_msgs[i % len(hype_msgs)]))

    # Even if 2 users laugh alongside W/POG in one case vs pure KEKW at t=1220s (20 users)
    kekw_msgs = ["KEKW", "LMAO 😂", "LULW", "OMEGALUL", "I'M CRYING 😭", "HAHAHA CLIP IT 💀"]
    for i in range(20):
        msgs.append(_msg(1220.0 + (i % 7) * 0.7, f"UC_KEKW_{i}", kekw_msgs[i % len(kekw_msgs)]))

    msgs.sort(key=lambda m: m["t"])
    res_meme = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="medium", preset="meme")
    assert res_meme["peaks"], "Expected KEKW peak in meme preset!"
    assert 1210.0 <= res_meme["peaks"][0]["t"] <= 1235.0, f"KEKW peak must rank #1 in meme preset: {res_meme['peaks']}"
    # Pure W/POG hype-only window must NOT appear in meme preset
    for pk in res_meme["peaks"]:
        assert not (610.0 <= pk["t"] <= 635.0), f"Pure W/POG hype window should be filtered in meme preset: {pk}"

    # Verify highlights preset ranks KEKW vs W/POG when both have laughter seed (22 KEKW > 20 hype)
    res_hl = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="medium", preset="highlights")
    assert len(res_hl["peaks"]) >= 2, f"Expected both peaks in highlights preset: {res_hl['peaks']}"
    kekw_pk = next(p for p in res_hl["peaks"] if 1210 <= p["t"] <= 1235)
    hype_pk = next(p for p in res_hl["peaks"] if 610 <= p["t"] <= 635)
    assert res_meme["peaks"][0]["weighted_chat_score"] > hype_pk["weighted_chat_score"], (
        f"KEKW weighted score ({res_meme['peaks'][0]['weighted_chat_score']}) must beat hype ({hype_pk['weighted_chat_score']})"
    )
    print(
        f"[PASS] (3) 20-user KEKW ranked #1 ({res_meme['peaks'][0]['t']}s, laughers={kekw_pk['laughter_reactors']}); "
        f"pure W/POG dropped in meme preset and weighted lower ({hype_pk['weighted_chat_score']})"
    )


def _write_wav(path: str, samples: np.ndarray, sr: int = 16000) -> None:
    clipped = np.clip(samples, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_4_audio_laughter_and_silence_burst():
    sr = 16000
    dur = 18.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # Multi-formant vocal tone (600 Hz + 1450 Hz + 2200 Hz + light breath) so vocal_ratio & breathy_ratio match human speech
    vocal_carrier = (
        0.50 * np.sin(2 * math.pi * 620.0 * t)
        + 0.35 * np.sin(2 * math.pi * 1480.0 * t)
        + 0.25 * np.sin(2 * math.pi * 2350.0 * t)
    ).astype(np.float32)

    # Envelope:
    # 0.0-6.5s: normal steady speech (~0.10)
    # 6.5-8.2s: comedic silence pause (0.008)
    # 8.2-10.8s: sudden rhythmic 5.5 Hz laughter burst (0.62 amplitude modulated at 5.5 Hz)
    # 10.8-18.0s: calm down back to ~0.07
    env = np.full_like(t, 0.09)
    env[(t >= 6.5) & (t < 8.2)] = 0.006
    laugh_mask = (t >= 8.2) & (t < 10.8)
    pulse = np.maximum(0.05, 0.5 + 0.5 * np.sin(2 * math.pi * 5.5 * (t[laugh_mask] - 8.2)))
    env[laugh_mask] = 0.65 * pulse
    env[t >= 11.2] = 0.07

    rng = np.random.default_rng(42)
    breath = (rng.normal(0.0, 0.02, size=len(t)).astype(np.float32)) * env
    sig = vocal_carrier * env + breath

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_p = tf.name
    try:
        _write_wav(wav_p, sig, sr=sr)
        info = arc_engine.analyze_audio_laughter_and_bursts(wav_p, slice_start=100.0)
        assert info["silence_burst"] is True, f"Failed to detect silence->burst: {info}"
        assert any(107.8 <= bt <= 110.0 for bt in info["silence_burst_times"]), f"Burst time unexpected: {info}"
        assert info["streamer_laughing"] is True, f"Failed to detect rhythmic 5.5Hz vocal laughter: {info}"
        assert info["laughter_peak_t"] is not None and 107.8 <= info["laughter_peak_t"] <= 111.5, f"Laugh peak off: {info}"
        assert info["reaction_fade_t"] is not None and info["reaction_fade_t"] >= 110.5, f"Fade t off: {info}"
        print(
            f"[PASS] (4) Audio DSP detected silence->burst @ {info['silence_burst_times']}, "
            f"streamer_laughing @ {info['laughter_peak_t']}s (fade={info['reaction_fade_t']}s)"
        )
    finally:
        if os.path.isfile(wav_p):
            os.remove(wav_p)


def test_5_joke_centered_clip_boundaries():
    # Setup starts cleanly at 500s, punchline at 517-520s, laugh fades by 523.5s -> should end ~526s (never cutting mid-sentence)
    slice_segs = [
        {"start": 488.0, "end": 494.5, "text": "Earlier we drove down to the pier and parked the truck."},
        {"start": 495.2, "end": 500.0, "text": "Wait, hold on, why did the engine just shut off?"},
        {"start": 500.4, "end": 506.0, "text": "So I told my friend whatever you do, do NOT press the red button."},
        {"start": 506.3, "end": 512.0, "text": "He looks me dead in the eye and slowly reaches out his hand."},
        {"start": 512.4, "end": 516.8, "text": "Bro, why is the whole car catapulting into the ocean right now?!"},
        {"start": 517.2, "end": 521.5, "text": "HAHAHAHA NO WAY THAT ACTUALLY WORKED!"},
        {"start": 522.0, "end": 525.6, "text": "Oh my god, I am literally crying, clip that!"},
        {"start": 526.4, "end": 532.0, "text": "Anyway let's check the chat for the next mission."},
    ]
    audio_info = {"streamer_laughing": True, "laughter_peak_t": 519.0, "reaction_fade_t": 523.2, "silence_burst": True}

    c_s, c_e, ev_t, punch = arc_engine.build_joke_clip_bounds(
        slice_segs,
        punchline_sentence="Bro, why is the whole car catapulting into the ocean right now?!",
        setup_sentence="So I told my friend whatever you do, do NOT press the red button.",
        audio_info=audio_info,
        spike_t=528.0,
        max_len=35.0,
        batch_start=0.0,
        batch_end=1800.0,
        preset="meme",
    )
    dur = c_e - c_s
    assert 12.0 <= dur <= 35.0, f"Auto clip duration {dur}s outside [12, 35]"
    punch_frac = (ev_t - c_s) / dur
    assert 0.35 <= punch_frac <= 0.80, f"Punchline position {punch_frac:.2f} unexpected ({c_s}-{c_e}, punch={ev_t})"
    assert c_e >= 525.0 and c_e <= 527.5, f"Expected end ~2-3s after 523.2s fade, got {c_e}"

    # Verify Select Time acts as a strict MAXIMUM (e.g., max_len=24 -> dur <= 24)
    c_s2, c_e2, _, _ = arc_engine.build_joke_clip_bounds(
        slice_segs,
        punchline_sentence="Bro, why is the whole car catapulting into the ocean right now?!",
        setup_sentence="Earlier we drove down to the pier and parked the truck.",
        audio_info=audio_info,
        spike_t=528.0,
        max_len=24.0,
        batch_start=0.0,
        batch_end=1800.0,
        preset="meme",
    )
    assert (c_e2 - c_s2) <= 24.05, f"Select Time=24 must act as maximum, got {c_e2 - c_s2:.2f}s"
    print(f"[PASS] (5) Joke framing [{c_s}-{c_e}] ({dur:.1f}s, punch_pos={punch_frac:.0%}), max=24s -> {c_e2-c_s2:.1f}s")


def test_6_humor_judge_and_why_line():
    # JSON parser test
    parsed = lhj._extract_json_obj('```json\n{"funny_score": 8, "punchline_sentence": "Test joke!", "funny_type": "joke"}\n```')
    assert parsed and parsed["funny_score"] == 8 and parsed["punchline_sentence"] == "Test joke!"

    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    scorer = arc_engine.MiniLMSemanticScorer(models_dir)
    scorer.load()
    try:
        # Boring donation/promo transcript must score < 6.0 and be rejected
        dono_segs = [
            {"start": 10.0, "end": 14.0, "text": "Thank you so much for the five gifted subs John!"},
            {"start": 14.5, "end": 18.5, "text": "Welcome raiders, remember to use promo code SAVE10 and subscribe."},
        ]
        rej = lhj.judge_with_minilm(dono_segs, chat_laughter_cnt=0, audio_info={"streamer_laughing": False}, minilm=scorer)
        assert rej["funny_score"] < 6.0, f"Donation clip must score < 6.0, got {rej}"

        # Hilarious setup + punchline + laughter + chat must score >= 6.0
        joke_segs = [
            {"start": 100.0, "end": 105.0, "text": "Wait, I swear this bridge holds two whole trucks easily."},
            {"start": 105.4, "end": 110.2, "text": "Bro, why did the entire bridge just fold like a pancake?!"},
            {"start": 110.6, "end": 114.0, "text": "Hahaha no way, I'm dead, oh my god!"},
        ]
        acc = lhj.judge_with_minilm(
            joke_segs,
            chat_laughter_cnt=41,
            audio_info={"streamer_laughing": True, "silence_burst": True, "laughter_peak_t": 111.0},
            minilm=scorer,
        )
        assert acc["funny_score"] >= 6.0, f"Hilarious clip with chat+audio laugh must score >= 6.0, got {acc}"
    finally:
        scorer.unload()

    why = arc_engine.format_why_this_clip(
        "why did the bridge fold like a pancake?!",
        chat_laughter_users=41,
        streamer_laughing=True,
        funny_score=8,
    )
    assert why == "joke: why did the bridge fold like a pancake?! | chat laughter 41 users | streamer laughing | funny score 8/10", f"Unexpected why line: {why}"
    print(f"[PASS] (6) Humor judge rejected dono ({rej['funny_score']}/10), passed joke ({acc['funny_score']}/10); why='{why}'")


def test_7_flask_settings_and_ui_contract():
    import reelvyn_arc as ra

    with tempfile.TemporaryDirectory() as td:
        old_store = ra.CFG_STORE
        ra.CFG_STORE = config_store.ConfigStore(os.path.join(td, "settings.json"))
        try:
            with ra.app.test_client() as cl:
                g0 = cl.get("/api/settings/humor", headers={"Host": "127.0.0.1:5000"})
                assert g0.status_code == 200
                hu0 = g0.get_json()["humor"]
                assert hu0["clip_preset"] == "meme"
                assert hu0["llm_judge_enabled"] is True
                assert hu0["min_funny_score"] == 6

                p1 = cl.post(
                    "/api/settings/humor",
                    json={"clip_preset": "highlights", "llm_judge_enabled": False},
                    headers={"Host": "127.0.0.1:5000"},
                )
                assert p1.status_code == 200
                assert p1.get_json()["humor"]["clip_preset"] == "highlights"
                assert p1.get_json()["humor"]["llm_judge_enabled"] is False

                p_bad = cl.post(
                    "/api/settings/humor",
                    json={"clip_preset": "invalid_preset"},
                    headers={"Host": "127.0.0.1:5000"},
                )
                assert p_bad.status_code == 400

                html = cl.get("/", headers={"Host": "127.0.0.1:5000"}).get_data(as_text=True)
                # Studio prompt box defaults to "funny meme moment"
                assert 'id="clipPrompt" value="funny meme moment"' in html, "Studio #clipPrompt must default to 'funny meme moment'"
                # Preset lives inside Settings (Other Advanced Settings), NOT in Studio hero card
                pos_hero_end = html.index('id="genAlert"')
                pos_adv = html.index('id="advPanel"')
                pos_preset = html.index('id="clipPreset"')
                assert pos_preset > pos_adv and pos_preset > pos_hero_end, "#clipPreset must live inside Settings tab, not Studio!"
        finally:
            ra.CFG_STORE = old_store
    print("[PASS] (7) /api/settings/humor CRUD, default Studio prompt, and Settings-only preset placement verified")


def test_8_cancel_clean_state_and_no_glitch():
    import reelvyn_arc as ra

    with tempfile.TemporaryDirectory() as td:
        old_home = os.environ.get("REELVYN_HOME")
        os.environ["REELVYN_HOME"] = td
        ra.setup_dirs()
        old_s = dict(ra.S)
        try:
            with ra.app.test_client() as cl:
                # 1. Start simulated running job with partial state
                with ra.STATE_LOCK:
                    ra.S.update(
                        state="running",
                        phase="transcript",
                        stage_num=6,
                        stage_name="Transcribing peaks",
                        overall_pct=42.0,
                        eta_sec=55,
                        cur_clip="partial.mp4",
                        clip_pct=37.5,
                        cancel=False,
                        job="JOB_CANCEL_TEST",
                        peaks=[{"i": 1, "t": 120.0, "start": 100.0, "end": 125.0, "score": 70.0, "hits": 5}],
                        peaks_rev=2,
                        chat_peaks=[{"t": 120.0}],
                        chat_status="loading",
                        chat_message="Fetching chat replay... 500 messages",
                        cam_warning="Sample notice",
                        preview=True,
                        clips=[],
                    )

                # 2. /api/cancel immediately exposes cancelling=True & stage_name="Cancelling..."
                rc = cl.post("/api/cancel", json={"job": "JOB_CANCEL_TEST"}, headers={"Host": "127.0.0.1:5000"})
                assert rc.status_code == 200 and rc.get_json().get("cancelling") is True
                st_mid = cl.get("/api/status", headers={"Host": "127.0.0.1:5000"}).get_json()
                assert st_mid["cancelling"] is True, f"Expected cancelling=True in /api/status, got {st_mid}"
                assert st_mid["stage_name"] == "Cancelling..."
                assert st_mid["cur_clip"] == "" and st_mid["eta_sec"] is None

                # 3. set_stage() must be a no-op once S["cancel"] is True
                ra.set_stage("Segment retrieval", 1, 2, "segments", "segments")
                assert ra.S["stage_name"] == "Cancelling...", f"set_stage overwrote cancelled stage: {ra.S['stage_name']}"
                assert ra.S["overall_pct"] == 42.0

                # 4. _apply_cancelled_state(..., clear_partial_analysis=True) resets partial peaks/chat cleanly while preserving exported clips
                exported_mp4 = os.path.join(ra.OUT, "already_exported_clip.mp4")
                with open(exported_mp4, "wb") as f:
                    f.write(b"\x00" * 4096)
                ra.S["clips"] = ["already_exported_clip.mp4"]
                ra._apply_cancelled_state(None, "", "Operation cancelled cleanly.", clear_partial_analysis=True)
                assert ra.S["state"] == "cancelled" and ra.S["cancel"] is False
                assert ra.S["peaks"] == [] and ra.S["chat_peaks"] == []
                assert ra.S["chat_message"] == "" and ra.S["cam_warning"] == ""
                assert ra.S["preview"] is False
                assert ra.S["clips"] == ["already_exported_clip.mp4"], "Verified exported clips must remain after cancel"

                # 5. PAGE JS contains zero-flicker cancel guards
                html = cl.get("/", headers={"Host": "127.0.0.1:5000"}).get_data(as_text=True)
                assert "let pollSeq = 0, appliedPollSeq = 0, activeJobId = '', submitInFlight = false, cancelPendingJob = '';" in html
                assert "const cancelling = !!s.cancelling || (run && !!cancelPendingJob" in html
                assert "$('bC').disabled = !run || cancelling;" in html
        finally:
            ra.S.clear()
            ra.S.update(old_s)
            if old_home is None:
                os.environ.pop("REELVYN_HOME", None)
            else:
                os.environ["REELVYN_HOME"] = old_home
    print("[PASS] (8) Cancel glitch guards: cancelling status, set_stage freeze, partial state cleanup & zero-flicker JS")


if __name__ == "__main__":
    test_1_donation_sub_flood_never_outranks_laughter()
    test_2_raid_flood_ignored()
    test_3_w_pog_ranks_below_kekw_of_same_size()
    test_4_audio_laughter_and_silence_burst()
    test_5_joke_centered_clip_boundaries()
    test_6_humor_judge_and_why_line()
    test_7_flask_settings_and_ui_contract()
    test_8_cancel_clean_state_and_no_glitch()
    print("\nALL MEME / HUMOR UNIT TESTS PASSED (8/8)")
