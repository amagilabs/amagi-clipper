import pytest

from amagi_clipper.captions import ass_time, build_ass, build_srt, chunk_words, hex_to_ass, shift, srt_time


def w(word, start, end):
    return {"word": word, "start": start, "end": end}


WORDS = [w("Why", 0.0, 0.3), w("do", 0.3, 0.5), w("most", 0.5, 0.8), w("clips", 0.8, 1.1), w("fail?", 1.1, 1.5),
         w("Because", 2.0, 2.4), w("they", 2.4, 2.6), w("start", 2.6, 3.0)]


def test_chunk_words_breaks_on_count_and_sentence_end():
    chunks = chunk_words(WORDS, max_words=3, max_chars=40)
    assert [[x["word"] for x in c] for c in chunks] == [["Why", "do", "most"], ["clips", "fail?"], ["Because", "they", "start"]]


def test_chunk_words_breaks_on_length():
    long = [w("extraordinarily", 0, 1), w("complicated", 1, 2)]
    assert len(chunk_words(long, max_words=3, max_chars=16)) == 2


def test_time_formats():
    assert ass_time(3723.456) == "1:02:03.46"
    assert srt_time(3723.456) == "01:02:03,456"
    assert ass_time(-1) == "0:00:00.00"


def test_shift_moves_to_clip_time_and_clamps():
    out = shift([w("a", 10.0, 10.5), w("b", 9.9, 10.1)], 10.0)
    assert out[0]["start"] == 0.0 and out[0]["end"] == 0.5
    assert out[1]["start"] == 0.0


def test_hex_to_ass_is_bgr():
    assert hex_to_ass("#FFD400") == "&H00D4FF"
    with pytest.raises(ValueError):
        hex_to_ass("yellow")


def test_build_ass_highlights_one_word_per_event():
    ass = build_ass(WORDS, 1080, 1920, highlight="#FFD400")
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass
    events = [l for l in ass.splitlines() if l.startswith("Dialogue:")]
    assert len(events) == len(WORDS)
    assert all(e.count("\\c&H00D4FF&") == 1 for e in events)
    assert "WHY" in events[0] and "FAIL?" in ass and "fail?" not in ass
    first_text = events[0].split(",,", 1)[1]
    assert first_text.startswith("0,0,0,,{\\c&H00D4FF&}WHY")


def test_build_ass_keeps_case_and_escapes_braces():
    ass = build_ass([w("{hi}", 0, 0.5)], 720, 1280, upper=False)
    assert "(hi)" in ass and "{hi}" not in ass


def test_build_ass_events_do_not_run_past_clip_end():
    ass = build_ass(WORDS, 1080, 1920, clip_end=2.9)
    last = [l for l in ass.splitlines() if l.startswith("Dialogue:")][-1]
    assert ",0:00:02.90," in last


def test_build_srt_numbered_blocks():
    srt = build_srt(WORDS)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,500\nWhy do most clips fail?\n")
    assert "2\n00:00:02,000 --> 00:00:03,000\nBecause they start" in srt


def test_build_ass_headline_spans_clip():
    ass = build_ass(WORDS, 1080, 1920, clip_end=3.2, headline="Why do most clips fail?")
    head = [l for l in ass.splitlines() if ",Headline," in l and l.startswith("Dialogue:")]
    assert head == ["Dialogue: 1,0:00:00.00,0:00:03.20,Headline,,0,0,0,,Why do most clips fail?"]
    assert "Headline" not in build_ass(WORDS, 1080, 1920).split("[Events]")[1]


def test_build_ass_holds_chunk_through_short_pause():
    # "fail?" ends at 1.5 and "Because" starts at 2.0: the gap is short, so "fail?" stays up until 2.0.
    events = [l for l in build_ass(WORDS, 1080, 1920).splitlines() if l.startswith("Dialogue:")]
    fail = next(e for e in events if "\c&H00D4FF&}FAIL?" in e)
    assert ",0:00:02.00," in fail
    gap = [w("one.", 0.0, 0.5), w("two", 3.0, 3.4)]
    first = [l for l in build_ass(gap, 1080, 1920).splitlines() if l.startswith("Dialogue:")][0]
    assert ",0:00:00.80," in first
