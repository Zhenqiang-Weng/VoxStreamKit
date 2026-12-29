"""Compare CER on paired recordings, keeping separate and continuous streams apart."""

import json
from statistics import median

from qwen_asr_streamkit import StreamConfig

if __package__:
    from .compare import distance, normalize
    from .realtime import DATA, clips
    from .score_realtime import ROOT, write_csv
else:
    from compare import distance, normalize
    from realtime import DATA, clips
    from score_realtime import ROOT, write_csv

TRACES = DATA / "timing"
SETTINGS = {
    # preview period, commitment period override, prefix rule, overlap rule
    "base1000": (1000, None, "rollback", "fixed"),
    "base500": (500, None, "rollback", "fixed"),
    "base200": (200, None, "rollback", "fixed"),
    "agree500": (500, None, "agreement", "fixed"),
    "split500": (500, 1000, "rollback", "fixed"),
    "split200": (200, 1000, "rollback", "fixed"),
    "attn500": (500, None, "rollback", "attention"),
    "agree_attn500": (500, None, "agreement", "attention"),
    "split_attn500": (500, 1000, "rollback", "attention"),
    "both_attn500": (500, 1000, "agreement", "attention"),
}


def read(path, policy):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    if (
        not rows
        or not rows[-1]["final"]
        or any(r["stats"] and r["stats"]["limit_hit"] for r in rows)
    ):
        raise ValueError(f"Truncated trace: {path}")
    chunk, interval, rule, eviction = SETTINGS[policy]
    expected = StreamConfig(
        chunk_ms=chunk,
        window_chunks=4000 // chunk,
        segment_ms=24000,
        overlap_ms=8000,
        commit_ms=interval,
        commit_policy=rule,
        eviction=eviction,
    )
    cfg = data["config"]
    cfg["hotwords"] = tuple(cfg.get("hotwords", ()))
    if StreamConfig(**cfg) != expected or data["model"] != "mlx/metal/int8":
        raise ValueError(f"Unexpected experiment settings: {path}")
    text = normalize("".join(r["text"] for r in rows if r["final"]))
    first = next((r["end_ms"] for r in rows if normalize(r["stable"])), None)
    handoffs = [r["handoff"] for r in rows if r.get("handoff")]
    reuse = dict(
        handoffs=len(handoffs),
        retained_4s=sum(h["retained_windows"] == 1 for h in handoffs),
        replayed_audio=sum(r["stats"]["replayed_audio"] for r in rows if r["stats"]),
    )
    return text, first, rows[-1]["end_ms"], reuse


def evaluate(name, ref, paths):
    ref = normalize(ref)
    values = {tag: read(path, tag) for tag, path in paths.items()}
    if len({v[2] for v in values.values()}) != 1:
        raise ValueError("Audio durations differ")
    results = []
    for policy, (hyp, first, duration, reuse) in values.items():
        errors = distance(ref, hyp)
        results.append(
            dict(
                source=name,
                policy=policy,
                duration_ms=duration,
                reference=len(ref),
                errors=errors,
                cer=round(100 * errors / len(ref), 3),
                edits_vs_500=distance(values["base500"][0], hyp),
                edits_vs_1000=distance(values["base1000"][0], hyp),
                first_commit_audio_ms=first,
                **reuse,
            )
        )
    return results, values


def main():
    target = ROOT / "commit"
    target.mkdir(parents=True, exist_ok=True)
    profiles = ["base1000", "base500", "agree500", "agree_attn500", "split_attn500", "both_attn500"]
    continuous = []
    for source in ("fleurs", "fleurs2"):
        paths = {tag: TRACES / "commit" / f"{source}-{tag}.json" for tag in profiles}
        reference = (DATA / f"{source}.txt").read_text(encoding="utf-8")
        paths["split500"] = TRACES / "cadence" / f"{source}-500.json"
        paths["attn500"] = (
            TRACES / "attention" / "fleurs-attention-500.json"
            if source == "fleurs"
            else TRACES / "commit" / "fleurs2-attn500.json"
        )
        rows, values = evaluate(source, reference, paths)
        if source == "fleurs":
            old = DATA / "fleurs-rolling24.hyp"
            if old.exists() and normalize(old.read_text(encoding="utf-8")) != values["base1000"][0]:
                raise ValueError("1000 ms baseline changed")
            old500 = read(TRACES / "attention" / "fleurs-fixed-500.json", "base500")[0]
            if old500 != values["base500"][0]:
                raise ValueError("500 ms baseline changed")
        continuous.extend(rows)
    write_csv(target / "continuous.csv", continuous)
    separate = []
    for name, _, ref in clips():
        paths = {f"base{k}": TRACES / "fixed" / f"{name}-{k}.json" for k in (1000, 500, 200)}
        paths["agree500"] = TRACES / "commit" / f"{name}.json"
        paths["split500"] = TRACES / "cadence" / f"{name}-500.json"
        rows, _ = evaluate(name, ref, paths)
        separate.extend(rows)
    write_csv(target / "independent.csv", separate)
    all_rows = []
    for corpus, records in [("independent", separate), ("continuous", continuous)]:
        for policy in dict.fromkeys(r["policy"] for r in records):
            current = [r for r in records if r["policy"] == policy]
            baseline = {r["source"]: r for r in records if r["policy"] == "base500"}
            errors = sum(r["errors"] for r in current)
            n = sum(r["reference"] for r in current)
            lag = [
                r["first_commit_audio_ms"] - baseline[r["source"]]["first_commit_audio_ms"]
                for r in current
                if r["first_commit_audio_ms"] is not None
                and baseline[r["source"]]["first_commit_audio_ms"] is not None
            ]
            all_rows.append(
                dict(
                    corpus=corpus,
                    policy=policy,
                    reference=n,
                    errors=errors,
                    cer=round(errors / n * 100, 3),
                    edits_vs_1000=sum(r["edits_vs_1000"] for r in current),
                    replayed_audio=sum(r["replayed_audio"] for r in current),
                    first_commit_audio_delta_ms_median=median(lag) if lag else None,
                    first_commit_audio_delta_ms_max=max(lag, default=None),
                )
            )
    write_csv(target / "aggregate.csv", all_rows)
    for r in all_rows:
        print(r["corpus"], r["policy"], r["errors"], r["cer"])


if __name__ == "__main__":
    main()
