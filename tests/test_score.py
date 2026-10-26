from amagi_clipper.score import (
    Clip,
    Sentence,
    build_sentences,
    candidates,
    cut_points,
    rank,
    score_hook,
    score_length,
    score_standalone,
)


def words_from(text, start=0.0, wps=2.5, gap=0.0):
    """Fake word timestamps: evenly spaced words, `gap` seconds of silence before the first one."""
    out, t = [], start + gap
    for w in text.split():
        out.append({"start": round(t, 3), "end": round(t + 0.8 / wps, 3), "word": w})
        t += 1.0 / wps
    return out


def sent(text, start=0.0):
    ws = words_from(text, start)
    return Sentence(ws[0]["start"], ws[-1]["end"], ws)


def test_build_sentences_splits_on_punctuation_and_long_pauses():
    ws = words_from("One two three. Four five six?") + words_from("seven eight", start=10.0)
    s = build_sentences(ws)
    assert [x.text for x in s] == ["One two three.", "Four five six?", "seven eight"]
    assert s[2].start == 10.0


def test_build_sentences_keeps_short_pause_inside_sentence():
    ws = words_from("we went") + words_from("home today.", start=1.0)
    assert len(build_sentences(ws)) == 1


def test_candidates_respect_length_bounds():
    sents = [sent("a b c d e.", start=i * 10.0) for i in range(10)]
    cands = candidates(sents, min_len=15, max_len=35)
    assert cands
    assert all(15 <= c.duration <= 35 for c in cands)
    assert all(c.sentences[0].start == c.start for c in cands)


def test_hook_rewards_question_and_hook_phrase():
    strong, why = score_hook(sent("Why do most clips fail?"))
    weak, _ = score_hook(sent("We talked about some stuff earlier today in the meeting."))
    assert strong > weak
    assert any("question" in r for r in why)
    assert any("'why' framing" in r for r in why)


def test_hook_zero_for_dangling_opener():
    score, why = score_hook(sent("And that was mostly from the newsletter."))
    assert score == 0.0
    assert "'and'" in why[0]


def test_standalone_penalizes_mid_thought_and_backreference():
    clean = Clip(0, 30, [sent("Here is the plan for today.")])
    mid = Clip(0, 30, [sent("So that is the plan for today.")])
    back = Clip(0, 30, [sent("It was the plan for today.")])
    assert score_standalone(clean)[0] == 1.0
    assert score_standalone(mid)[0] < 1.0
    assert score_standalone(back)[0] < 1.0


def test_length_sweet_spot_and_edges():
    assert score_length(40, 20, 75)[0] == 1.0
    assert score_length(20, 20, 75)[0] < 1.0
    assert score_length(75, 20, 75)[0] < score_length(60, 20, 75)[0]


def build_episode():
    """A good self-contained stretch and a weak one, separated by pauses."""
    good = ("Here's the truth nobody tells you about clips. The full episode does not bring new people in. "
            "Short clips do. Nobody commits an hour to a show they have never heard of. "
            "But they will watch forty seconds while they scroll. That is the whole game.")
    weak = ("and so um that was the thing we said before um. it was kind of like you know um the stuff. "
            "and yeah um we did that again later on um. so anyway um that is that I guess um.")
    ws = words_from(weak, start=0.0)
    ws += words_from(good, start=ws[-1]["end"], gap=1.5)
    ws += words_from(weak, start=ws[-1]["end"], gap=1.5)
    return ws


def test_rank_prefers_the_self_contained_stretch():
    ws = build_episode()
    clips = rank(ws, n=1, min_len=10, max_len=40)
    assert len(clips) == 1
    assert clips[0].hook.startswith("Here's the truth")
    assert clips[0].reasons


def test_rank_returns_non_overlapping_clips_best_first():
    ws = build_episode()
    clips = rank(ws, n=5, min_len=5, max_len=40)
    assert [c.score for c in clips] == sorted((c.score for c in clips), reverse=True)
    for a in clips:
        for b in clips:
            if a is not b:
                assert a.end <= b.start or a.start >= b.end


def test_rank_empty_when_recording_too_short():
    assert rank(words_from("Too short to clip."), n=3, min_len=20, max_len=75) == []


def test_rank_rejects_bad_bounds():
    import pytest

    with pytest.raises(ValueError):
        rank([], min_len=30, max_len=10)


def test_cut_points_pad_without_crossing_neighbours():
    c = Clip(10.0, 40.0, [sent("x y z.", start=10.0)], prev_end=9.9, next_start=40.2)
    start, end = cut_points(c, media_end=100.0)
    assert 9.9 < start <= 10.0
    assert 40.0 <= end < 40.2
    c2 = Clip(0.05, 30.0, [sent("x y z.")], prev_end=None, next_start=None)
    assert cut_points(c2, media_end=30.1) == (0.0, 30.1)


def test_ending_penalizes_trailing_reply_question_and_signoff():
    from amagi_clipper.score import score_ending

    good = Clip(0, 30, [sent("Start where the idea starts."), sent("End where it lands.", 5)])
    reply = Clip(0, 30, [sent("Start where the idea starts."), sent("It was.", 5)])
    question = Clip(0, 30, [sent("Start where the idea starts."), sent("So how do you pick them?", 5)])
    outro = Clip(0, 30, [sent("Start where the idea starts."), sent("Thanks for listening, see you soon.", 5)])
    assert score_ending(good)[0] == 1.0
    for bad in (reply, question, outro):
        assert score_ending(bad)[0] < 1.0


def test_intro_line_is_not_a_hook():
    score, why = score_hook(sent("Welcome back to the show, everyone."))
    assert score == 0.0 and "intro" in why[0]
