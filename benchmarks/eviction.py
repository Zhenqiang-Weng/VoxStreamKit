"""Compare attention-selected contiguous audio suffixes with the fixed overlap."""

import argparse
import json
from dataclasses import replace

import numpy as np

from qwen_asr_streamkit import StreamConfig, load_backend

if __package__:
    from .compare import accuracy, distance, normalize
    from .realtime import DATA, audio, play, record
    from .score_realtime import ROOT, aggregate, summarize_one, write_csv
else:
    from compare import accuracy, distance, normalize
    from realtime import DATA, audio, play, record
    from score_realtime import ROOT, aggregate, summarize_one, write_csv


def score(name, policy, log, reference, baseline, switches):
    rows = log["rows"]
    text = normalize("".join(r["text"] for r in rows if r["final"]))
    updates = [r for r in rows if r["stats"]]
    config = log["config"]
    width = config["chunk_ms"] * config["window_chunks"]
    transitions = []
    for i, r in enumerate(rows):
        if r["final"] and i < len(rows) - 1:
            info = r.get("handoff")
            # Early fixed traces predate the optional handoff event metadata.
            replay = rows[i + 1]["stats"]["replayed_audio"]
            keep = info["retained_windows"] if info else config["overlap_ms"] // width
            if replay != keep * 52:
                raise AssertionError("Replayed audio does not match 4s handoff decision")
            transitions.append(
                dict(
                    source=name,
                    policy=policy,
                    end_ms=r["end_ms"],
                    retained_ms=keep * width,
                    replayed=replay,
                    reason=info["reason"] if info else "fixed",
                    attention_mass=json.dumps([round(v, 5) for v in info["window_mass"]])
                    if info
                    else "[]",
                    call_ms=round(r["ready_ms"] - r["sent_ms"], 3),
                )
            )
    switches.extend(transitions)
    costs = [r["call_ms"] for r in transitions]
    slots = [
        r["stats"]["cached_audio"] + r["stats"]["encoded_audio"] + r["stats"]["replayed_audio"]
        for r in updates
    ]
    if max(slots) > 312:
        raise AssertionError("Exceeded 24 s audio budget")
    metrics = dict(
        source=name,
        policy=policy,
        chunk_ms=config["chunk_ms"],
        paced=log["paced"],
        steps=len(updates),
        duration_s=round(rows[-1]["end_ms"] / 1000, 3),
        switches=len(costs),
        short=sum(t["retained_ms"] < config["overlap_ms"] for t in transitions),
        handoff_p50_ms=round(float(np.median(costs)), 2) if costs else None,
        handoff_max_ms=max(costs, default=None),
        mean_audio=round(float(np.mean(slots)), 2),
        max_audio=max(slots),
        replayed=sum(t["replayed"] for t in transitions),
        rtf=round(
            (sum(r["stats"]["compute_ms"] for r in updates) + sum(costs)) / rows[-1]["end_ms"], 4
        ),
        cap_hits=sum(r["stats"]["limit_hit"] for r in updates),
        errors=accuracy(reference, text)["errors"] if reference else None,
        cer=accuracy(reference, text)["cer"] if reference else None,
        diff_to_fixed=distance(baseline, text) if baseline is not None else 0,
    )
    return metrics, text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B-hf")
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--resume", action="store_true", help="Reuse completed, matching traces")
    p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("--lecture-seconds", type=int, default=90)
    p.add_argument("--tag", default="attention")
    args = p.parse_args()
    dest = ROOT / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    traces = DATA / "timing" / args.tag
    traces.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        model = load_backend(args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128)
        print("Loaded", model.name, flush=True)
    results, switches = [], []
    for name, chunk, paced in [("fleurs", 500, False), ("lecture", 200, True)]:
        samples = audio(name)
        ref = None
        if name == "lecture":
            samples = samples[: args.lecture_seconds * 16000]
        else:
            ref = (DATA / "fleurs.txt").read_text(encoding="utf-8")
        base = StreamConfig(
            chunk_ms=chunk, window_chunks=4000 // chunk, segment_ms=24000, overlap_ms=8000
        )
        baseline = None
        for policy in ("fixed", "attention"):
            config = (
                replace(base, eviction=policy, attention_coverage=args.coverage)
                if policy == "attention"
                else base
            )
            path = traces / f"{name}-{policy}-{chunk}.json"
            if policy == "fixed" and paced:
                path = DATA / "timing" / "fixed" / f"{name}-{chunk}.json"
            elif not args.score_only and not (args.resume and path.exists()):
                play_stream(model, config, samples, path, paced)
            log = json.loads(path.read_text(encoding="utf-8"))
            config_values = dict(log["config"])
            config_values["hotwords"] = tuple(config_values.get("hotwords", ()))
            if (
                log["rows"][-1]["end_ms"] != len(samples) / 16
                or log["paced"] != paced
                or StreamConfig(**config_values) != config
                or log["model"] != "mlx/metal/int8"
            ):
                raise ValueError("Mismatched run. Check timing, duration, chunk and policy.")
            row, text = score(name, policy, log, ref, baseline, switches)
            if baseline is None:
                baseline = text
            if paced and policy == "attention":
                source, steps, chars = summarize_one(name, log, None, None)
                metric = aggregate([source], steps, chars)
                (dest / f"{name}.json").write_text(json.dumps([metric], indent=2) + "\n")
                write_csv(dest / f"{name}-updates.csv", steps)
                write_csv(dest / f"{name}-characters.csv", chars)
            results.append(row)
            write_csv(dest / "summary.csv", results)
            write_csv(dest / "handoffs.csv", switches)
            print(row, flush=True)


def play_stream(model, config, samples, path, paced):
    from qwen_asr_streamkit import Stream

    play(Stream(model, config), samples[:80000], paced=False)
    record(model, samples, config, path, paced)


if __name__ == "__main__":
    main()
