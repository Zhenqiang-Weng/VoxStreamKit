"""Compare text handoffs at the same audio boundaries on M4, without publishing transcripts."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from itertools import accumulate
from statistics import median

import numpy as np

from qwen_asr_streamkit import Stream, load_backend
from qwen_asr_streamkit.handoff import align_text

from .compare import normalize
from .edges import RADIUS, align, count_near
from .realtime import DATA, ROOT, audio, clips, record

POLICIES = ("lexical", "attention")
LABELED = ("fleurs", "fleurs2", "fleurs3")


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def anchors(model, names):
    """Teacher-forced probe with known cut positions. Does not measure recognition quality."""
    counts = {}
    for source in names:
        if source not in LABELED:
            continue
        previous = None
        for _, pcm, ref in clips(source):
            x = pcm.astype(np.float32) / 32768
            emb = model.join_audio(
                [model.encode_audio(x[i : i + 64000]) for i in range(0, len(x), 64000)]
            )
            tokens = model.encode_text(ref.replace(" ", "") + "。")
            if previous:
                pre, left = previous
                cache = model.new_cache()
                model.forward(
                    cache,
                    model.prompt.before_audio,
                    model.join_audio([left, emb]),
                    model.prompt.after_audio,
                )
                n = len(left) + len(emb)
                model.crop(cache, len(model.prompt.before_audio) + n)
                ids = pre + tokens
                # Use the same attention for all offsets to isolate the split decision.
                query = ids[: len(pre) + 16]
                weights = model.audio_attention(cache, query, n)
                for shift in range(-2, 3):
                    result = align_text(
                        weights,
                        audio_cut=len(left),
                        query_end=len(query),
                        lexical_cut=len(pre) + shift,
                        stable=ids,
                        hidden=0,
                        decode=model.decode,
                    )
                    group = counts.setdefault(shift, Counter())
                    group["pairs"] += 1
                    group["exact"] += int(result.cut == len(pre))
                    group["fallback"] += int(result.reason != "attention")
                    group["abs_error"] += abs(result.cut - len(pre))
            previous = tokens, emb
    return [dict(offset=k, **v) for k, v in sorted(counts.items())]


def live_cuts(model, cfg):
    """Measure actual decoder cut positions with the local, independently scripted speech."""
    lines = (ROOT / "hotwords.tsv").read_text(encoding="utf-8").splitlines()
    refs = [normalize(line.split("\t")[1]) for line in lines]
    recordings = [audio(f"term{i}") for i in range(len(lines))]
    if max(map(len, recordings)) > 64000:
        raise ValueError("Each local sentence must fit into a four-second block")
    output = []
    for start in range(len(lines)):
        order = [(start + i) % len(lines) for i in range(6)]
        # Bring the end of sentence 4 and start of sentence 5 together at 16 s.
        windows = []
        for i, j in enumerate(order):
            pad = 64000 - len(recordings[j])
            windows.append(np.pad(recordings[j], (pad, 0) if i < 4 else (0, pad)))
        stream = Stream(model, replace(cfg, text_alignment="attention"))
        full = stream.feed(np.concatenate(windows))[-1]
        # A new sample triggers rollover. Both proposals use the same transcript.
        (final,) = stream.feed(np.zeros(1, dtype=np.int16))
        decision = final.handoff.alignment
        target = sum(len(refs[i]) for i in order[:4])
        mapping, _ = align("".join(refs[i] for i in order), normalize(full.text))

        errors = []
        for cut in (decision.lexical_cut, decision.cut):
            chars = len(normalize(model.decode(final.token_ids[:cut])))
            errors.append(mapping[chars] - target)

        output.append(
            dict(
                start=start,
                lexical_error=errors[0],
                attention_error=errors[1],
                reason=decision.reason,
            )
        )
    return output


def measure(rows, ref, covered):
    segments = [normalize(r["text"]) for r in rows if r["final"]]
    hypothesis = "".join(segments)
    seams = list(accumulate(map(len, segments)))[:-1]
    result = Counter()
    result["repeats"] = sum(
        any(
            hypothesis[p - k : p] == hypothesis[p : p + k]
            for k in range(2, 7)
            if k <= p and p + k <= len(hypothesis)
        )
        for p in seams
    )
    if ref:
        mapping, errors = align(ref, hypothesis)
        if covered is None:
            # Define the same reference neighborhoods for both policies from lexical output.
            covered = {
                x
                for p in seams
                for x in range(max(0, mapping[p] - RADIUS), min(len(ref), mapping[p] + RADIUS))
            }
        result.update(chars=len(ref), errors=len(errors), nearby=len(covered))
        result.update(count_near(errors, covered))
    return result, covered


def summarize(name, policy, counts, rows):
    handoffs = [r["handoff"] for r in rows if r["handoff"]]
    decisions = [h["alignment"] for h in handoffs if h["alignment"]]
    stats = [r["stats"]["compute_ms"] for r in rows if r["stats"]]
    times = [h["compute_ms"] for h in handoffs]
    # Include the full-window prefill so the cost of capturing Q/K stays visible.
    combined = [
        rows[i - 1]["stats"]["compute_ms"] + r["handoff"]["compute_ms"]
        for i, r in enumerate(rows)
        if r["handoff"]
    ]
    first = [r["stats"]["compute_ms"] for r in rows if r["stats"] and r["stats"]["replayed_audio"]]
    if not times or len(first) != len(times):
        raise ValueError("Expected each handoff to be followed by a replay")
    labeled = bool(counts["chars"])

    def p95(values):
        return round(float(np.percentile(values, 95)), 3)

    return dict(
        source=name,
        policy=policy,
        chars=counts["chars"] or "",
        errors=counts["errors"] if labeled else "",
        cer_pct=round(100 * counts["errors"] / counts["chars"], 3) if labeled else "",
        nearby=counts["nearby"] if labeled else "",
        **{f"near_{op}": counts[op] if labeled else "" for op in "SDI"},
        repeats=counts["repeats"],
        switches=len(times),
        cached=sum(d.get("cached", False) for d in decisions),
        fallback=sum(d["reason"] != "attention" for d in decisions),
        moved=sum(d["cut"] != d["lexical_cut"] for d in decisions),
        switch_p50_ms=round(median(times), 3),
        switch_p95_ms=p95(times),
        full_plus_switch_p95_ms=p95(combined),
        replay_p95_ms=p95(first),
        round_p95_ms=p95(stats),
        rounds=len(stats),
        over_200_ms=sum(t > 200 for t in stats),
    )


def score(directory, names):
    output = []
    all_rows = {k: [] for k in POLICIES}
    totals = {k: Counter() for k in POLICIES}
    for name in names:
        ref = normalize((DATA / f"{name}.txt").read_text()) if name in LABELED else ""
        covered = baseline = None
        for policy in POLICIES:
            trace = json.loads((directory / f"{name}-{policy}.json").read_text())
            rows = trace.pop("rows")
            if trace["config"].pop("text_alignment") != policy:
                raise ValueError("Unexpected alignment policy")
            signature = (trace, [r["end_ms"] for r in rows if r["handoff"]], rows[-1]["end_ms"])
            if baseline is not None and signature != baseline:
                raise ValueError("Paired settings or audio windows differ")
            baseline = signature
            counts, covered = measure(rows, ref, covered)
            output.append(summarize(name, policy, counts, rows))
            totals[policy].update(counts)
            all_rows[policy].extend(rows)
    for policy in POLICIES:
        output.append(summarize("total", policy, totals[policy], all_rows[policy]))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-ASR-0.6B-mlx-int8")
    parser.add_argument("--tag", default="alignment")
    parser.add_argument("--inputs", nargs="+", choices=(*LABELED, "lecture"), default=LABELED)
    parser.add_argument("--paced", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--anchors", action="store_true")
    mode.add_argument("--live-cuts", action="store_true")
    args = parser.parse_args()
    directory = DATA / "timing" / args.tag
    target = ROOT / "results" / args.tag
    if not args.score_only:
        model = load_backend(
            args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_compact=True
        )
        if args.anchors:
            results = anchors(model, args.inputs)
            if not results:
                parser.error("Anchors require at least one labeled recording")
            write(target / "anchors.csv", results)
            return
        from qwen_asr_streamkit.server import DEFAULT_CONFIG

        directory.mkdir(parents=True, exist_ok=True)
        cfg = replace(DEFAULT_CONFIG, preview_cache=True)
        if args.live_cuts:
            write(target / "live-cuts.csv", live_cuts(model, cfg))
            return
        warm = audio("fleurs")[: 25 * 16000]
        Stream(model, replace(cfg, text_alignment="attention")).feed(warm)
        for index, name in enumerate(args.inputs):
            samples = audio(name)
            for policy in POLICIES[:: -1 if index % 2 else 1]:
                path = directory / f"{name}-{policy}.json"
                record(model, samples, replace(cfg, text_alignment=policy), path, args.paced)
    write(target / "metrics.csv", score(directory, args.inputs))


if __name__ == "__main__":
    main()
