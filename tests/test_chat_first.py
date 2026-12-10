"""Unit tests for Chat-First noise filtering, peak detection, comment timestamps, framing, and prompt re-ranking."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import arc_engine
import chat_peak_engine as cpe


def _msg(t, author_id, text, author_name="", is_owner=False, is_mod=False, emotes=0, repeated_single_emote=False):
    return {
        "t": float(t),
        "author_id": author_id,
        "author_name": author_name or author_id,
        "is_owner": is_owner,
        "is_mod": is_mod,
        "is_member": False,
        "text": text,
        "emojis": [],
        "emote_count": emotes,
        "repeated_single_emote": repeated_single_emote,
        "paid": False,
    }


def _baseline_chatter(duration=1800.0):
    """Creates gentle baseline chat across the stream (~1-2 msgs every 25s, not clustered)."""
    out = []
    for k, t in enumerate(range(310, int(duration) - 20, 22)):
        out.append(_msg(t, f"calm_user_{k % 25}", "just chilling watching the stream", f"CalmUser{k % 25}"))
    return out


def test_a_single_spammer_ignored():
    msgs = _baseline_chatter()
    # One user sends 200 laughing messages inside 10s
    for i in range(200):
        msgs.append(_msg(600.0 + (i % 10) * 0.04, "UC_SPAMMER_1", "LMAO 😂😂 BRO NO WAY!!!", "SpamKing"))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="high")
    assert len(res["peaks"]) == 0, f"Single spammer created peaks: {res['peaks']}"
    print("[PASS] (a) Single spammer sending 200 msgs did NOT create a peak")


def test_b_bots_mods_streamer_ignored():
    msgs = _baseline_chatter()
    # Nightbot, StreamElements, !command spam, timer bot, moderators, and channel owner at t=700s
    for i in range(25):
        msgs.append(_msg(700.0 + i * 0.2, "UC_NIGHTBOT", "LMAO INSANE CLIP IT 😂", "Nightbot"))
        msgs.append(_msg(701.0 + i * 0.2, "UC_SE", "POGGERS NO WAY W", "StreamElements"))
        msgs.append(_msg(702.0 + i * 0.2, f"UC_CMD_{i}", "!discord LMAO", f"ViewerCmd{i}"))
        msgs.append(_msg(703.0 + i * 0.2, f"UC_MOD_{i}", "LMAO KEKW 😂", f"Mod{i}", is_mod=True))
    msgs.append(_msg(704.0, "UC_OWNER", "OMG WHAT A PLAY LMAO 😂", "StreamerOwner", is_owner=True))
    # Timer repeat account across stream
    for ts in (400.0, 650.0, 704.5, 950.0):
        msgs.append(_msg(ts, "UC_TIMER_BOT", "Check out the merch store at https://example.com LMAO!", "PromoHelper"))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="high")
    assert len(res["peaks"]) == 0, f"Bots/mods/owner created peaks: {res['peaks']}"
    print("[PASS] (b) Bots, !commands, timer-repeats, moderators, and streamer owner ignored")


def test_c_question_answer_burst_ignored():
    msgs = _baseline_chatter()
    # Streamer/mod asks a question, 35 viewers reply "1", "2", "yes"
    msgs.append(_msg(890.0, "UC_OWNER", "Which character next? Type 1 or 2?", "StreamerOwner", is_owner=True))
    answers = ["1", "2", "1", "yes", "2", "1", "no", "2", "1", "yes"]
    for i in range(35):
        msgs.append(_msg(895.0 + (i % 9) * 0.8, f"UC_VOTER_{i}", answers[i % len(answers)], f"Voter{i}"))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="medium")
    assert len(res["peaks"]) == 0, f"Q&A poll burst falsely became a peak: {res['peaks']}"
    print("[PASS] (c) Question-answer / poll burst ('1', '2', 'yes') dropped")


def test_d_real_laugh_burst_top_peak():
    msgs = _baseline_chatter()
    laugh_texts = ["LMAO 😂", "HAHAHA NO WAY", "I'M CRYING 💀", "KEKW BRO WHAT", "LOL DEAD 🤣", "lmao 😂😂"]
    for i in range(30):
        msgs.append(_msg(1100.0 + (i % 10) * 0.6, f"UC_REAL_{i}", laugh_texts[i % len(laugh_texts)], f"RealFan{i}"))
    # Also add a smaller mild hype burst at t=500s (6 users) so real 30-user burst must rank #1
    for i in range(6):
        msgs.append(_msg(500.0 + i * 0.5, f"UC_SMALL_{i}", "POG W", f"SmallFan{i}"))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="medium")
    assert len(res["peaks"]) >= 1, "Failed to detect real 30-user laugh burst!"
    top = res["peaks"][0]
    assert 1095.0 <= top["t"] <= 1115.0, f"Top peak timestamp {top['t']} != ~1105s"
    assert top["distinct_reactors"] >= 28, f"Expected >=28 distinct reactors, got {top['distinct_reactors']}"
    assert top["z_score"] >= 3.0, f"Expected strong z-score, got {top['z_score']}"
    print(f"[PASS] (d) Real 30-user laugh burst ranked #1 (t={top['t']}s, reactors={top['distinct_reactors']}, z={top['z_score']})")


def test_e_first_5min_hello_flood_ignored():
    msgs = _baseline_chatter()
    greets = ["hi", "hello", "first", "gm", "hey!", "yo", "new here", "subbed!", "hi chat"]
    for i in range(55):
        t = 15.0 + (i * 4.5)  # spans 15s .. 260s (< 300s)
        msgs.append(_msg(t, f"UC_EARLY_{i}", greets[i % len(greets)], f"Early{i}"))
    # Intense greeting cluster right at t=120s inside first 5 min
    for i in range(30):
        msgs.append(_msg(120.0 + i * 0.2, f"UC_HI_{i}", "HELLO STREAMER!!! FIRST!", f"HiUser{i}"))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="high", ignore_first_sec=300.0)
    assert len(res["peaks"]) == 0, f"First-5-min hello flood created peaks: {res['peaks']}"
    print("[PASS] (e) First-5-minutes hello/greeting flood completely ignored")


def test_f_copypasta_discounted():
    msgs = _baseline_chatter()
    pasta = "COPYPASTA EVERYBODY PASTE THIS LONG FUNNY MESSAGE RIGHT NOW LMAO 😂"
    for i in range(25):
        msgs.append(_msg(450.0 + i * 0.2, f"UC_PASTA_{i}", pasta, f"Pasta{i}"))
    diverse = ["lmao 😂", "NO WAY BRO", "HAHAHAHA 💀", "KEKW WHAT", "CLIP THAT!!", "I'M DEAD 🤣", "OH NO BRUH", "INSANE W"]
    for i in range(12):
        msgs.append(_msg(1350.0 + i * 0.3, f"UC_DIV_{i}", diverse[i % len(diverse)], f"Div{i}"))
    msgs.sort(key=lambda m: m["t"])
    res = cpe.detect_chat_peaks(msgs, 0.0, 1800.0, sensitivity="medium")
    assert res["peaks"], "Expected diverse reaction peak!"
    assert 1340.0 <= res["peaks"][0]["t"] <= 1365.0, f"Copypasta beat diverse peak: {res['peaks']}"
    print("[PASS] (f) Copypasta mass-paste discounted below genuine diverse reaction peak")


def test_g_comment_timestamps_boost_and_promote():
    cmts = cpe.extract_comment_timestamps_from_list([
        {"text": "18:25 LMAO I cried laughing", "like_count": 240},
        {"text": "06:40 Insane secret ending nobody noticed!", "like_count": 85},
    ], duration=1800.0)
    chat_peaks = [{
        "t": 1100.0, "window_start": 1095.0, "window_end": 1105.0,
        "chat_score": 68.0, "chat_pts": 15.0, "distinct_reactors": 22, "msg_count_win": 22,
        "z_score": 4.2, "spike_mult": 5.5, "reactions": ["LMAO x10"], "comment_likes": 0, "comment_boost": 0.0,
        "origin": "live_chat",
    }]
    merged = cpe.merge_comment_timestamps(chat_peaks, cmts, 0.0, 1800.0)
    boosted = next(p for p in merged if abs(p["t"] - 1100.0) < 5.0)
    promoted = [p for p in merged if abs(p["t"] - 400.0) < 15.0]
    assert boosted["comment_likes"] == 240 and boosted["comment_boost"] > 0.0
    assert len(promoted) == 1 and promoted[0]["origin"] == "comment_timestamp"
    print(f"[PASS] (g) Comment timestamps boosted nearby peak (likes=240, score={boosted['chat_score']}) & promoted standalone t=400s")


def test_h_framing_and_meaning():
    segs = [
        {"start": 562.0, "end": 569.5, "text": "Wait, if I jump off this ramp right now I can skip the whole mission.", "words": []},
        {"start": 570.0, "end": 578.0, "text": "Hold on, why is the helicopter spinning straight toward us right now?", "words": []},
        {"start": 578.8, "end": 586.5, "text": "No way! It literally bounced off the pole and exploded mid-air!", "words": []},
        {"start": 587.2, "end": 595.0, "text": "Oh my god that is the funniest fail I have ever seen in this game.", "words": []},
        {"start": 596.0, "end": 603.0, "text": "Chat is losing their minds right now, wait let me replay that.", "words": []},
    ]
    c_s, c_e, ev_t = arc_engine.build_chat_first_clip_bounds(
        spike_t=598.0, target_len=35.0, slice_segs=segs, batch_start=0.0, batch_end=1800.0, is_chat_spike=True,
    )
    assert c_s < ev_t, f"Clip did not start before event: c_s={c_s}, ev_t={ev_t}"
    assert c_s <= 571.0, f"Clip missed setup before 13s-lagged event: c_s={c_s}"
    assert 12.0 <= (c_e - c_s) <= 60.0, f"Clip duration out of Shorts bounds: {c_e - c_s:.1f}s"
    # End must align to a segment end boundary (never mid-sentence)
    assert any(abs(c_e - (s["end"] + 0.28)) < 0.05 or abs(c_e - s["end"]) < 0.35 for s in segs), f"End {c_e} not snapped cleanly to segment boundary"

    m_good = arc_engine.evaluate_peak_meaning(segs, c_s, c_e)
    assert m_good["passed"] and m_good["meaning_score"] >= 35.0, f"Valid story rejected: {m_good}"

    dead_segs = [{"start": 100.0, "end": 102.0, "text": "no no no oh oh.", "words": []}]
    m_dead = arc_engine.evaluate_peak_meaning(dead_segs, 90.0, 125.0)
    assert not m_dead["passed"], f"Low-speech repetition should be rejected: {m_dead}"
    print(f"[PASS] (h) Setup->Peak->Payoff framing [{c_s}-{c_e}] ({c_e-c_s:.1f}s) & meaning check verified")


def test_i_prompt_rerank():
    p_fail = {
        "i": 1, "t": 200.0, "score": 78.0, "base_score": 78.0, "reason": "chat spike 4.0x",
        "chat_reactions": ["L x14", "RIP x8", "BRUH"],
        "segs": [{"text": "I missed the jump, died at 1 HP and choked the entire tournament fail."}],
    }
    p_win = {
        "i": 2, "t": 900.0, "score": 80.0, "base_score": 80.0, "reason": "chat spike 4.5x",
        "chat_reactions": ["W x20", "POG x12", "GG"],
        "segs": [{"text": "Insane 1v4 clutch victory comeback win at the final second!"}],
    }
    models_dir = r"D:\ReelvynARC\models"
    minilm = arc_engine.MiniLMSemanticScorer(models_dir)
    if not minilm.load():
        minilm = None
    try:
        r_fail = arc_engine.rerank_peaks_with_prompt([p_fail, p_win], "funniest fail", minilm=minilm)
        assert r_fail[0]["t"] == 200.0, f"Expected fail peak #1 for 'funniest fail', got {r_fail}"
        r_win = arc_engine.rerank_peaks_with_prompt([p_fail, p_win], "biggest win clutch", minilm=minilm)
        assert r_win[0]["t"] == 900.0, f"Expected win peak #1 for 'biggest win clutch', got {r_win}"
    finally:
        if minilm is not None:
            minilm.unload()
    print("[PASS] (i) ClipAnything prompt re-ranking prioritized 'funniest fail' & 'biggest win' accurately")


if __name__ == "__main__":
    test_a_single_spammer_ignored()
    test_b_bots_mods_streamer_ignored()
    test_c_question_answer_burst_ignored()
    test_d_real_laugh_burst_top_peak()
    test_e_first_5min_hello_flood_ignored()
    test_f_copypasta_discounted()
    test_g_comment_timestamps_boost_and_promote()
    test_h_framing_and_meaning()
    test_i_prompt_rerank()
    print("\nALL CHAT-FIRST UNIT TESTS PASSED (9/9)")
