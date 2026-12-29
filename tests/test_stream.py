import numpy as np
import pytest

from qwen_asr_streamkit import Stream, StreamConfig
from qwen_asr_streamkit.decoding import Prompt


class Spy:
    """Record exactly which positions are visible at each LM call."""

    prompt = Prompt((1, 2), (3, 4), frozenset({0, 255}), 2048)
    name = "spy"

    def __init__(self, *hypotheses):
        self.script = iter(hypotheses)
        self.inputs = []
        self.caches = []
        self.prefills = []

    join_audio = staticmethod(np.concatenate)

    def new_cache(self):
        self.caches.append([])
        return self.caches[-1]

    def encode_audio(self, pcm):
        self.inputs.append(pcm.copy())
        return np.array([[100 + len(self.inputs)]])

    def forward(self, cache, head, audio, text):
        if audio is not None:
            self.output = iter(next(self.script))
            cache.extend((*head, *audio[:, 0], *text))
            self.prefills.append(list(cache))
        else:
            assert len(text) == 1
            cache.extend(text)
        return next(self.output, 0)

    def crop(self, cache, length):
        del cache[length:]

    def decode(self, ids):
        return bytes(ids).decode(errors="replace")


def test_audio_insertion_replays_only_stable_text_and_closes_once():
    backend = Spy(b"hi?", b" world!", b".")
    stream = Stream(backend, StreamConfig(rollback_tokens=1))
    assert stream.feed(np.zeros(319)) == []
    first, second = stream.feed(np.zeros(32000 - 319 + 37))
    assert (first.text, first.stable_text) == ("hi?", "hi")
    assert (second.text, second.stable_text) == ("hi world!", "hi world")
    assert second.token_ids[: second.stats.prefix_tokens] == tuple(b"hi")
    assert second.token_ids[second.stats.prefix_tokens :] == tuple(b" world!")
    assert backend.caches == [[1, 2, 101, 102]]
    (final,) = stream.finish()
    assert final.final and final.text == final.stable_text == "hi world."
    assert final.end_ms == pytest.approx(2002.3125)
    assert [len(packet) for packet in backend.inputs] == [16000, 16000, 37]
    assert backend.prefills == [
        [1, 2, 101, 3, 4],
        [1, 2, 101, 102, 3, 4, *b"hi"],
        [1, 2, 101, 102, 103, 3, 4, *b"hi world"],
    ]
    assert stream.finish() == []
    with pytest.raises(RuntimeError):
        stream.feed(np.zeros(1))


def test_provisional_window_is_replaced_and_pcm_is_normalized():
    backend = Spy(b"", b"", b"", b"")
    stream = Stream(backend, StreamConfig(chunk_ms=500, window_chunks=2))
    samples = np.full(24020, -32768, dtype=np.int16)
    for offset in range(0, samples.size, 317):
        stream.feed(samples[offset : offset + 317])
    stream.finish()
    assert [len(x) for x in backend.inputs] == [8000, 16000, 8000, 8020]
    assert all(x.dtype == np.float32 and np.all(x == -1.0) for x in backend.inputs)
    assert backend.prefills == [
        [1, 2, 101, 3, 4],
        [1, 2, 102, 3, 4],
        [1, 2, 102, 103, 3, 4],
        [1, 2, 102, 104, 3, 4],
    ]


def test_exact_boundary_promotes_partial_without_duplicate_inference():
    backend = Spy(b"hello")
    stream = Stream(backend)
    (partial,) = stream.feed(np.zeros(16000))
    (final,) = stream.finish()
    assert not partial.final and final.final
    assert partial.text == final.stable_text == "hello" and final.stats is None
    assert len(backend.inputs) == 1
    assert Stream(Spy()).finish() == []


def test_utf8_prefix_never_splits_character():
    backend = Spy("你好".encode(), "好吗".encode())
    stream = Stream(backend, StreamConfig(rollback_tokens=1))
    first, second = stream.feed(np.zeros(32000))
    assert first.stable_text == "你"
    assert second.text == "你好吗"
    assert second.stats.prefix_tokens == 3


def test_rollover_bounds_cache_and_preserves_segment_and_sample_counts():
    backend = Spy(b"a", b"b", b"d", b"e")
    config = StreamConfig(rollback_tokens=0, segment_ms=2000)
    events = Stream(backend, config)
    result = events.feed(np.zeros(64000))
    assert [e.segment for e in result] == [0, 0, 1, 1]
    assert [e.final for e in result] == [False, True, False, True]
    assert [e.text for e in result] == ["a", "ab", "d", "de"]
    assert [e.stats.cached_audio for e in result] == [0, 1, 0, 1]
    assert len(backend.caches) == 2 and events.finish() == []


def test_interleaved_streams_keep_kv_separate():
    backend = Spy(b"X", b"Y", b"Z")
    a, b = Stream(backend), Stream(backend)
    a.feed(np.zeros(16000))
    b.feed(np.zeros(16000))
    a.feed(np.zeros(16000))
    assert backend.caches == [[1, 2, 101, 103], [1, 2, 102]]


def test_both_eos_ids_and_generation_limit():
    stream = Stream(Spy((255,), b"abcde"), StreamConfig(rollback_tokens=0, max_new_tokens=2))
    empty, capped = stream.feed(np.zeros(32000))
    assert empty.text == "" and not empty.stats.limit_hit
    assert capped.text == "ab" and capped.stats.limit_hit


def test_truncated_byte_does_not_poison_the_next_prefix():
    config = StreamConfig(max_new_tokens=2, rollback_tokens=0)
    stream = Stream(Spy(b"A\xe4", b"B"), config)
    first, second = stream.feed(np.zeros(32000))
    assert first.text == first.stable_text == "A"
    assert second.text == "AB"


def test_failed_step_invalidates_its_cache():
    backend = Spy(b"a")
    backend.prompt = Prompt((1, 2), (3, 4), frozenset({0}), 5)
    stream = Stream(backend)
    with pytest.raises(ValueError, match="context"):
        stream.feed(np.zeros(16000))
    with pytest.raises(RuntimeError, match="closed"):
        stream.feed(np.zeros(16000))


def test_cli_json_and_stdin(monkeypatch, capsys):
    import io
    import json
    from types import SimpleNamespace

    from qwen_asr_streamkit import cli

    audio = io.BytesIO(np.zeros(16023, dtype="<i2").tobytes())
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(buffer=audio))
    monkeypatch.setattr(cli, "load_backend", lambda *a, **kw: Spy(b"hi", b"hi!"))
    cli.run(cli.parser().parse_args(["-", "--json"]))
    output = capsys.readouterr()
    a, b = [json.loads(line) for line in output.out.splitlines()]
    assert a["text"] == "hi" and not a["final"]
    assert b["text"] == "hi!" and b["final"]
    assert b["stats"]["cached_audio"] == 1 and "RTF=" in output.err


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.array([np.nan]), np.array([1], dtype="i4")])
def test_input_validation(bad):
    with pytest.raises(ValueError):
        Stream(Spy()).feed(bad)


@pytest.mark.parametrize(
    "options",
    [
        {"window_chunks": 0},
        {"chunk_ms": 0},
        {"segment_ms": 1200},
        {"rollback_tokens": -1},
        {"window_chunks": 9},
        {"max_new_tokens": 4},
    ],
)
def test_config_validation(options):
    with pytest.raises(ValueError):
        StreamConfig(**options)


def test_rollover_retains_only_overlap_and_emits_each_character_once():
    backend = Spy(b"ab", b"bc", b"cd", b"de", b"ef", b"fg")
    config = StreamConfig(segment_ms=3000, overlap_ms=1000, rollback_tokens=1)
    s = Stream(backend, config)
    events = s.feed(np.zeros(96000)) + s.finish()
    assert [e.text for e in events if e.final] == ["abc", "de", "fg"]
    assert len(backend.inputs) == 6  # no re-encoding of retained PCM
    assert [c[:2] for c in backend.caches] == [[1, 2]] * 3
    # At t=3, "abc" has become stable, "d" is pending. The first 2s produced
    # the provisional "abc", leaving no stable text in the 1s overlap.
    assert backend.prefills[3] == [1, 2, 103, 104, 3, 4]
    assert backend.prefills[5] == [1, 2, 105, 106, 3, 4]
    assert [e.stats.evicted_audio for e in events if e.stats] == [0, 0, 0, 2, 0, 2]
    assert events[-1].end_ms == 6000


def test_rollover_carries_prompt_without_showing_it_again():
    backend = Spy(b"ab", b"cd", b"ef", b"gh")
    config = StreamConfig(segment_ms=3000, overlap_ms=1000, rollback_tokens=0)
    s = Stream(backend, config)
    events = s.feed(np.zeros(48012)) + s.finish()
    assert [e.text for e in events if e.final] == ["abcdef", "gh"]
    assert events[-1].context_tokens == 2
    assert backend.prefills[-1] == [1, 2, 103, 104, 3, 4, *b"ef"]
    assert events[-1].stats.replayed_audio == 1


def test_exact_end_without_rollover_never_loses_unconfirmed_suffix():
    s = Stream(Spy(b"a", b"ab"), StreamConfig(segment_ms=2000, overlap_ms=1000))
    events = s.feed(np.zeros(32000)) + s.finish()
    assert [e.text for e in events if e.final] == ["ab"]


@pytest.mark.parametrize(
    "extra",
    [
        {"overlap_ms": -1},
        {"overlap_ms": 30000},
        {"overlap_ms": 1500},
        {"overlap_ms": 4000, "window_chunks": 4},
    ],
)
def test_invalid_overlap(extra):
    with pytest.raises(ValueError):
        StreamConfig(**extra)


def test_attention_handoff_selects_one_or_two_whole_windows_and_corresponding_text():
    class Tracking(Spy):
        calls = 0

        def audio_attention(self, cache, ids, audio_tokens):
            assert audio_tokens == 4
            self.calls += 1
            # Different acoustic durations for the last six predictions.
            a = np.zeros((1, len(ids), 4))
            a[0, :2, 0] = 1
            if self.calls == 1:
                a[0, -6:, -1] = 1
            else:
                a[0, -6:-3, -2] = 1
                a[0, -3:, -1] = 1
            return a

    backend = Tracking(b"ab", b"cd", b"ef", b"gh", b"ij", b"kl", b"mn", b"op")
    s = Stream(
        backend,
        StreamConfig(segment_ms=4000, overlap_ms=2000, rollback_tokens=0, eviction="attention"),
    )
    results = s.feed(np.zeros(8 * 16000)) + s.finish()
    assert backend.calls == 2
    assert [e.handoff.retained_windows for e in results if e.handoff] == [1, 2]
    assert [e.text for e in results if e.final] == ["abcdefgh", "ijklmn", "op"]
    assert backend.prefills[4] == [1, 2, 104, 105, 3, 4, *b"gh"]
    assert backend.prefills[7] == [1, 2, 106, 107, 108, 3, 4, *b"klmn"]
    assert (
        max(
            e.stats.cached_audio + e.stats.replayed_audio + e.stats.encoded_audio
            for e in results
            if e.stats
        )
        <= 4
    )


def test_bad_eviction_configuration():
    for extra in (
        {"eviction": "unknown"},
        {"attention_coverage": 0},
        {"eviction": "attention", "overlap_ms": 1000},
    ):
        with pytest.raises(ValueError):
            StreamConfig(**extra)
    with pytest.raises(ValueError, match="does not support"):
        Stream(Spy(), StreamConfig(eviction="attention", overlap_ms=2000))


def test_agreement_does_not_commit_an_error_on_first_appearance():
    backend = Spy(b"Xabcd", b"Yabcd", b"Yabcde", b"bcdef")
    s = Stream(backend, StreamConfig(commit_policy="agreement"))
    a, b, c, d = s.feed(np.zeros(64000))
    assert a.text == "Xabcd" and b.text == "Yabcd"
    assert a.stable_text == b.stable_text == ""
    assert c.stable_text == "Ya"
    assert d.text == "Yabcdef" and d.stable_text == "Yab"
    assert s.finish()[0].text == "Yabcdef"


def test_agreement_cannot_commit_inside_a_shared_byte_prefix():
    # 天 and 大 share their first two UTF-8 bytes.
    backend = Spy("明天".encode(), "明大".encode(), "天".encode())
    s = Stream(backend, StreamConfig(commit_policy="agreement", rollback_tokens=0))
    a, b, c = s.feed(np.zeros(3 * 16000))
    assert a.stable_text == ""
    assert b.stable_text == "明"
    assert c.stable_text == "明" and c.text == "明天"
    assert not any(e.stable_text.endswith("\ufffd") for e in (a, b, c))


def test_agreement_starts_fresh_after_hard_and_rolling_segments():
    hard = Stream(
        Spy(b"hello", b"hello", b"hello"),
        StreamConfig(commit_policy="agreement", segment_ms=2000, rollback_tokens=0),
    )
    a, b, c = hard.feed(np.zeros(3 * 16000))
    assert not a.stable_text and b.final and b.text == "hello"
    assert c.stable_text == ""
    assert hard.finish()[0].text == "hello"
    # Keep the last hypothesis mutable through rollover but do not inherit its vote.
    roll = Stream(
        Spy(b"abcd", b"abcdef", b"efgh", b"efgh"),
        StreamConfig(
            commit_policy="agreement", segment_ms=3000, overlap_ms=1000, rollback_tokens=0
        ),
    )
    ev = roll.feed(np.zeros(4 * 16000))
    assert ev[-2].final and ev[-2].text == "abcdef"
    assert not ev[-1].stable_text
    assert ev[-1].context_tokens == 0
    assert ev[-1].stats.prefix_tokens == 0


def test_invalid_commit_policy():
    with pytest.raises(ValueError, match="agreement"):
        StreamConfig(commit_policy="unknown")


def test_preview_does_not_enter_text_prefix_between_commit_ticks():
    backend = Spy(b"Xaa", b"Yb", b"cc", b"de", b"f")
    cfg = StreamConfig(chunk_ms=500, window_chunks=2, commit_ms=1000, rollback_tokens=1)
    stream = Stream(backend, cfg)
    events = stream.feed(np.zeros(40000))
    assert [e.text for e in events] == ["Xaa", "Yb", "Ycc", "Yde", "Ydf"]
    assert [e.stable_text for e in events] == ["", "Y", "Y", "Yd", "Yd"]
    assert [e.stats.prefix_tokens for e in events] == [0, 0, 1, 1, 2]
    (final,) = stream.finish()
    assert final.final and final.stable_text == "Ydf" and final.stats is None


def test_commit_cadence_does_not_delay_final_short_packet_or_hard_boundary():
    backend = Spy(b"X", b"Y", b"Z", b"Q")
    cfg = StreamConfig(chunk_ms=500, commit_ms=1000, rollback_tokens=0, segment_ms=1500)
    stream = Stream(backend, cfg)
    a, b, boundary = stream.feed(np.zeros(24007))
    assert (a.stable_text, b.stable_text) == ("", "Y")
    assert boundary.final and boundary.stable_text == "YZ"
    (end,) = stream.finish()
    assert end.final and end.stable_text == "Q"


def test_commit_clock_uses_new_audio_only_across_overlap():
    backend = Spy(b"a", b"b", b"c", b"d", b"e", b"f")
    cfg = StreamConfig(
        chunk_ms=500, commit_ms=1000, rollback_tokens=0, segment_ms=2000, overlap_ms=500
    )
    stream = Stream(backend, cfg)
    *_, boundary, preview, update = stream.feed(np.zeros(48000))
    assert boundary.final and boundary.stable_text == "bd"
    assert preview.end_ms == 2500 and preview.stable_text == "" and preview.text == "e"
    assert update.end_ms == 3000 and update.stable_text == "f"


@pytest.mark.parametrize("interval", [0, -1000, 250, 750])
def test_invalid_commit_interval(interval):
    with pytest.raises(ValueError, match="commit_ms"):
        StreamConfig(chunk_ms=500, commit_ms=interval)
