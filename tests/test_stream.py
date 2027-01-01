import numpy as np
import pytest

from voxstreamkit import Stream, StreamConfig
from voxstreamkit.decoding import Prompt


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

    from voxstreamkit import cli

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


def test_silence_after_rollover_releases_hidden_context_before_the_next_turn():
    backend = Spy(b"ab", b"cd", b"ef", b"gh", b"new")
    config = StreamConfig(segment_ms=3000, overlap_ms=1000, rollback_tokens=0, silence_ms=1000)
    stream = Stream(backend, config)
    turn = stream.feed(np.ones(48000, dtype=np.float32))
    turn += stream.feed(np.zeros(32000, dtype=np.float32))
    assert [e.text for e in turn if e.final] == ["abcdef", "gh"]
    assert turn[-2].endpoint and turn[-2].context_tokens == 2
    assert turn[-1].idle and turn[-1].end_ms == 5000
    assert len(backend.inputs) == 4
    stream.feed(np.ones(160, dtype=np.float32))
    (tail,) = stream.finish()
    assert tail.text == "new" and tail.context_tokens == 0 and tail.end_ms == 5010
    assert backend.prefills[-1] == [1, 2, 105, 3, 4]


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


@pytest.mark.parametrize("eviction", ["fixed", "attention"])
def test_text_cut_tracks_actual_audio_cut_and_only_changes_hidden_prompt(eviction):
    class Tracking(Spy):
        calls = 0

        def audio_attention(self, cache, ids, audio_tokens):
            self.calls += 1
            assert audio_tokens == 4 and bytes(ids) == b"abcdefgh"
            assert cache == [1, 2, 101, 102, 103, 104]
            return np.stack([np.eye(4)[[0, 1, 1, 2, 2, 3, 3, 3]]] * 2)

    backend = Tracking(b"ab", b"cd", b"ef", b"gh", b"ij")
    stream = Stream(
        backend,
        StreamConfig(
            segment_ms=4000,
            overlap_ms=2000,
            rollback_tokens=0,
            eviction=eviction,
            text_alignment="attention",
        ),
    )
    events = stream.feed(np.zeros(5 * 16000)) + stream.finish()
    assert backend.calls == 1
    assert [e.text for e in events if e.final] == ["abcdefgh", "ij"]
    change = events[4].handoff
    assert change.retained_windows == 2 and change.dropped_text_tokens == 3
    assert change.alignment.audio_cut == 2 and change.alignment.lexical_cut == 4
    assert change.alignment.reason == "attention" and not change.alignment.cached
    assert events[5].context_tokens == 5
    assert events[5].stats.evicted_audio == change.alignment.audio_cut
    assert backend.prefills[-1] == [1, 2, 103, 104, 105, 3, 4, *b"defgh"]


@pytest.mark.parametrize("policy", ["lexical", "attention"])
def test_capped_text_and_disabled_alignment_never_run_probes(policy):
    backend = Spy(b"ab", b"cd", b"ef", b"gh", b"i")

    def unexpected(*args):
        pytest.fail("Unexpected probe")

    backend.audio_attention = unexpected
    cfg = StreamConfig(
        segment_ms=4000,
        overlap_ms=2000,
        rollback_tokens=0,
        max_new_tokens=2 if policy == "attention" else 8,
        text_alignment=policy,
    )
    stream = Stream(backend, cfg)
    events = stream.feed(np.zeros(5 * 16000)) + stream.finish()
    alignment = events[4].handoff.alignment
    if policy == "attention":
        assert alignment.reason == "insufficient_evidence" and alignment.cut == 4
    else:
        assert alignment is None


def test_bad_eviction_configuration():
    for extra in (
        {"eviction": "unknown"},
        {"attention_coverage": 0},
        {"eviction": "attention", "overlap_ms": 1000},
        {"text_alignment": "unknown"},
        {"text_alignment": "attention"},
    ):
        with pytest.raises(ValueError):
            StreamConfig(**extra)
    with pytest.raises(ValueError, match="does not support"):
        Stream(Spy(), StreamConfig(eviction="attention", overlap_ms=2000))
    with pytest.raises(ValueError, match="does not support"):
        Stream(Spy(), StreamConfig(text_alignment="attention", overlap_ms=2000))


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


def test_recycled_kv_slots_swap_without_reusing_stale_prefix():
    backend = Spy(*[b"x"] * 10)
    backend.prefill_audio_kv = lambda c, head, audio: c.extend((*head, *audio[:, 0]))

    def reset(cache):
        cache.clear()
        return cache

    backend.recycle_cache = reset
    cfg = StreamConfig(segment_ms=3000, overlap_ms=1000, fast_rollover=True)
    stream = Stream(backend, cfg)
    for i in range(1, 10):
        events = stream.feed(np.zeros(16000))
        if len(events) > 1:
            assert events[0].handoff.prepared_audio == 1
            assert events[1].stats.replayed_audio == 0
            assert backend.prefills[-1][:6] == [1, 2, 100 + i - 1, 100 + i, 3, 4]
        if i in (3, 5, 7):
            assert stream.prepare_overlap() == 1
    assert len(backend.caches) == 2
    assert backend.caches[0] == []
    assert backend.caches[1] == [1, 2, 107, 108, 109]


class DraftSpy(Spy):
    """Return scripted greedy predictions, including garbage after a mismatch."""

    def __init__(self, *outputs):
        super().__init__(*outputs)
        self.drafts = []
        self.resumed = []

    def verify_draft(self, cache, head, audio, text, draft):
        assert self.caches[-1] is cache
        if audio is None:
            assert not head and len(text) == 1
            cache.extend((*text, *draft))
        else:
            cache.extend((*head, *audio[:, 0], *text, *draft))
            self.output = iter(next(self.script))
        self.drafts.append(draft)
        values = []
        for i in range(len(draft) + 1):
            token = next(self.output, 0)
            values.append(token)
            if i < len(draft) and token != draft[i]:
                values.extend([ord("X")] * (len(draft) - i))
                break
        return tuple(values)

    def forward(self, cache, head, audio, text):
        if audio is None and self.drafts:
            self.resumed.append(tuple(cache))
        return super().forward(cache, head, audio, text)


@pytest.mark.parametrize(
    ("suffix", "accepted"),
    [(b"abcde", 4), (b"abcd", 4), (b"axz", 1), (b"ab", 2), (b"x", 0), (b"", 0)],
)
def test_draft_mismatch_eos_and_cache_rollback(suffix, accepted):
    backend = DraftSpy(b"abcd", suffix)
    cfg = StreamConfig(rollback_tokens=4, draft_tokens=8)
    stream = Stream(backend, cfg)
    first, second = stream.feed(np.zeros(32000))
    assert first.stats.draft_tokens == 0
    assert second.token_ids == tuple(suffix)
    assert (second.stats.draft_tokens, second.stats.accepted_tokens) == (4, accepted)
    if len(suffix) > accepted:
        assert backend.resumed[0] == (1, 2, 101, 102, 3, 4, *suffix[:accepted])
    assert backend.caches == [[1, 2, 101, 102]]
    assert stream.finish()[0].text == suffix.decode()


@pytest.mark.parametrize(
    ("suffix", "retry", "matched"),
    [
        (b"xabcdef", b"bcd", 3),
        (b"axbcdef", b"cde", 3),
        (b"axcdef", b"def", 3),
        (b"axxcdef", b"def", 3),
        (b"axcdyz", b"def", 1),
        (b"axc", b"def", 0),
        (b"axzz", b"", 0),
        (b"abcdef", b"", 0),
    ],
)
def test_corrected_draft_is_reverified_once_under_live_kv(suffix, retry, matched):
    backend = DraftSpy(b"abcdef", suffix)
    backend.continuation_draft_limit = 3
    stream = Stream(backend, StreamConfig(rollback_tokens=6, draft_tokens=8))
    _, event = stream.feed(np.zeros(32000))
    assert event.token_ids == tuple(suffix)
    assert backend.drafts[1:] == ([tuple(retry)] if retry else [])
    assert (event.stats.retry_tokens, event.stats.retry_accepted) == (len(retry), matched)
    if suffix == b"axcdyz":
        # Rejected e and f must be removed before the corrected y is appended.
        assert backend.resumed[-2] == (1, 2, 101, 102, 3, 4, *b"axcd")
    assert backend.caches == [[1, 2, 101, 102]]


def test_retry_reserves_last_prediction_and_obeys_token_limit():
    backend = DraftSpy(b"abcd", b"xabcdefg")
    backend.continuation_draft_limit = 3
    stream = Stream(backend, StreamConfig(rollback_tokens=4, draft_tokens=8, max_new_tokens=5))
    _, event = stream.feed(np.zeros(32000))
    assert event.token_ids == tuple(b"xabcd")
    assert event.stats.retry_tokens == event.stats.retry_accepted == 2 and event.stats.limit_hit
    assert backend.caches == [[1, 2, 101, 102]]


def test_draft_only_replays_unconfirmed_suffix_and_never_crosses_a_handoff():
    backend = DraftSpy(b"abcd", b"cd!", b"a")
    cfg = StreamConfig(rollback_tokens=2, draft_tokens=8, segment_ms=2000, overlap_ms=1000)
    stream = Stream(backend, cfg)
    events = stream.feed(np.zeros(48000))
    assert events[0].stable_text == "ab"
    assert events[1].text == "abcd!"
    assert backend.drafts == [tuple(b"cd")]
    assert events[-1].segment == 1 and events[-1].stats.draft_tokens == 0
    assert events[-1].stats.replayed_audio > 0


@pytest.mark.parametrize(("suffix", "accepted"), [(b"d!?", 2), (b"dx", 1), (b"z", 0), (b"", 0)])
def test_fast_rollover_verifies_only_the_mutable_tail(suffix, accepted):
    model = DraftSpy(b"abcd", b"cd!", suffix)
    cfg = StreamConfig(
        rollback_tokens=2, draft_tokens=8, segment_ms=2000, overlap_ms=1000, fast_rollover=True
    )
    stream = Stream(model, cfg)
    *_, boundary, first = stream.feed(np.zeros(48000))
    assert boundary.final and boundary.text == "abc"
    assert boundary.handoff.prepared_audio == 0
    assert model.drafts == [tuple(b"cd"), tuple(b"d!")]
    assert first.stats.accepted_tokens == accepted and first.stats.replayed_audio == 1
    assert first.text == suffix.decode()
    assert model.caches[-1] == [1, 2, 102, 103]


@pytest.mark.parametrize("prepared", [0, 1, 2])
def test_fast_rollover_rebuilds_a_fresh_prefix_and_replays_only_missing_audio(prepared):
    backend = Spy(b"a", b"b", b"c", b"d", b"e", b"f")
    built = []

    def prefill(cache, head, audio):
        built.append((*head, *audio[:, 0]))
        cache.extend(built[-1])

    backend.prefill_audio_kv = prefill
    cfg = StreamConfig(segment_ms=3000, overlap_ms=2000, fast_rollover=True)
    stream = Stream(backend, cfg)
    stream.feed(np.zeros(16000))
    assert stream.prepare_overlap() == 0
    for i in (1, 2):
        stream.feed(np.zeros(16000))
        if i <= prepared:
            assert stream.prepare_overlap() == 1
            assert stream.prepare_overlap() == 0
    assert built == [(1, 2, 102), (103,)][:prepared]
    assert stream.rollover_due
    handoff, first = stream.feed(np.zeros(16000))
    assert handoff.handoff.prepared_audio == first.stats.cached_audio == prepared
    assert first.stats.replayed_audio == 2 - prepared
    assert first.stats.evicted_audio == 1
    assert backend.prefills[-1][:7] == [1, 2, 102, 103, 104, 3, 4]
    assert stream.prepare_overlap() == 2
    stream.feed(np.zeros(16000))
    assert backend.prefills[-1][:7] == [1, 2, 103, 104, 105, 3, 4]


def test_fast_rollover_requires_fixed_audio_overlap():
    with pytest.raises(ValueError, match="fixed audio"):
        StreamConfig(fast_rollover=True)
    with pytest.raises(ValueError, match="fixed audio"):
        StreamConfig(fast_rollover=True, eviction="attention", overlap_ms=2000)


def test_rollover_rejects_prebuilt_kv_if_the_audio_window_changed():
    from voxstreamkit.decoding import Decoder

    backend = Spy(b"a", b"b", b"c", b"d")
    backend.prefill_audio_kv = lambda cache, head, audio: cache.extend((*head, *audio[:, 0]))
    decoder = Decoder(backend, keep_windows=2)
    for _ in range(2):
        decoder.step(np.zeros(16000), (), 16, seal=True)
    assert decoder.prepare_overlap(2) == 2
    # A later seal shifts the retained windows by one. Lengths alone still match.
    decoder.step(np.zeros(16000), (), 16, seal=True)
    decoder.rollover()
    first = decoder.step(np.zeros(16000), (), 16, seal=True)
    assert first.cached_audio == 0 and first.replayed_audio == 2
    assert backend.prefills[-1] == [1, 2, 102, 103, 104, 3, 4]


def test_draft_caps_proposal_length_and_preserves_token_budget():
    model = DraftSpy(b"abc", b"abc!")
    config = StreamConfig(rollback_tokens=2, commit_ms=2000, draft_tokens=8, max_new_tokens=3)
    first, second = Stream(model, config).feed(np.zeros(32000))
    assert first.stats.limit_hit and second.stats.limit_hit
    assert model.drafts == [tuple(b"ab")]
    assert second.token_ids == tuple(b"abc")
    assert second.stats.generated_tokens == 3 and second.stats.accepted_tokens == 2


def test_draft_falls_back_for_plain_backend_and_preserves_joint_commit_clock():
    cfg = StreamConfig(
        chunk_ms=200, window_chunks=5, commit_ms=1000, draft_tokens=8, rollback_tokens=1
    )
    scripts = [b"hi", b"hi", b"ho", b"how", b"how?"]
    plain = Stream(Spy(*scripts), cfg).feed(np.zeros(16000))
    model = DraftSpy(*scripts)
    verified = Stream(model, cfg).feed(np.zeros(16000))
    assert [x.token_ids for x in verified] == [x.token_ids for x in plain]
    assert [x.stable_text for x in verified] == ["", "", "", "", "how"]
    assert all(x.stats.draft_tokens == 0 for x in plain)
    assert len(model.drafts) == 4
    with pytest.raises(ValueError, match="draft_tokens"):
        StreamConfig(draft_tokens=-1)


@pytest.mark.parametrize("gap_ms", [200, 400, 600, 800, 3800])
def test_idle_gap_restarts_confirmations_without_reusing_padded_audio(echo, gap_ms):
    echo.supports_preview_cache = True

    def encode(pcm, state):
        # The first 200 and 400 ms both pad to 500 ms (seven positions).
        # Capturing a KV prefix on the first preview leaves no query on the second.
        full, tail = divmod(max(8000, len(pcm)), 16000)
        available = 13 * full + (tail // 160 + 7) // 8
        width = available - state.kv_hits
        assert width > 0
        keys = np.zeros((1, 1, width, 2))
        state.attention(0, keys, keys, np.concatenate)
        state.blocks = np.zeros(1)
        return np.full((width, 1), ord("B"))

    echo.encode_incremental = encode
    cfg = StreamConfig(
        chunk_ms=200, window_chunks=20, commit_ms=1000, silence_ms=1000, preview_cache=True
    )
    stream = Stream(echo, cfg)
    for i in range(2):
        gap = stream.feed(np.zeros(16 * gap_ms))
        assert all(e.idle and e.turn_ms == 0 for e in gap)
        voice = stream.feed(np.ones(19200))
        assert [e.turn_ms for e in voice] == [200, 400, 600, 800, 1000, 1200]
        assert [e.stats.cached_encoder_kv for e in voice] == [0, 0, 0, 0, 0, 13]
        pause = stream.feed(np.zeros(16000))
        assert pause[-1].endpoint and pause[-1].segment == i
        assert pause[-1].end_ms == (i + 1) * (gap_ms + 2200)
    assert stream.finish() == []


def test_preview_boundary_finish_recomputes_full_audio_and_never_publishes_draft(echo):
    echo.supports_preview_cache = True

    def encode(pcm, state):
        # Force an obvious wrong preview. The final result must run on fresh history.
        keys = np.zeros((1, 1, 1, 2))
        state.attention(0, keys, keys, np.concatenate)
        state.blocks = np.zeros(1)
        return np.array([[ord("X" if state.kv_hits else "B")]])

    echo.encode_incremental = encode
    cfg = StreamConfig(chunk_ms=200, window_chunks=20, commit_ms=1000, preview_cache=True)
    stream = Stream(echo, cfg)
    events = stream.feed(np.ones(19200))
    assert events[-2].text == "B"
    assert events[-1].text == "X" and events[-1].stats.cached_encoder_kv == 1
    (final,) = stream.finish()
    assert final.end_ms == events[-1].end_ms == 1200
    assert final.final and final.stable_text == final.text == "B"
    assert final.stats.cached_encoder_kv == 0 and stream.finish() == []


def test_sentence_guard_retries_opening_without_rewriting_published_text():
    backend = Spy(b"yes!no..", b"new words")
    s = Stream(backend, StreamConfig(sentence_guard=True, rollback_tokens=2))
    first, second = s.feed(np.zeros(32000))
    assert first.text == "yes!no.." and first.stable_text == "yes!"
    assert first.stats.extra_rollback == 2
    assert second.text == "yes!new words" and second.stable_text == "yes!new wor"
    assert backend.prefills[1][-4:] == list(b"yes!")
    assert s.finish()[0].stable_text == second.text


def test_guard_releases_sentence_after_context_and_on_finish():
    backend = Spy(tuple(map(ord, "你好。开始。")), tuple(map(ord, "再出发。")))
    backend.decode = lambda ids: "".join(map(chr, ids))
    stream = Stream(backend, StreamConfig(sentence_guard=True, rollback_tokens=1))
    first, second = stream.feed(np.zeros(32000))
    assert (first.stable_text, second.stable_text) == ("你好。", "你好。再出发")
    assert stream.finish()[0].text == "你好。再出发。"


@pytest.mark.parametrize("trailing", [0, 400])
def test_zh_numbers_never_change_decoder_tokens_or_publish_partial_digits(trailing):
    backend = Spy("到二零一一".encode(), "一年八月".encode(), "月".encode())
    cfg = StreamConfig(zh_numbers=True, rollback_tokens=3)
    stream = Stream(backend, cfg)
    a, b = stream.feed(np.zeros(32000 + trailing))
    assert a.stable_text == "到"
    assert b.text == "到2011年8月" and b.stable_text == "到2011年"
    assert b.text.startswith(a.stable_text)
    assert backend.decode(b.token_ids) == "到二零一一年八月"
    assert bytes(backend.prefills[1][-12:]).decode() == "到二零一"
    (final,) = stream.finish()
    assert final.stable_text == final.text == b.text
