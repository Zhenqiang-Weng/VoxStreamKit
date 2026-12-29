"""Paired regressions on two continuous FLEURS streams and the original short clips."""

import argparse
import json
from dataclasses import replace

from qwen_asr_streamkit import Stream, StreamConfig, load_backend

if __package__:
    from .realtime import DATA, audio, clips, play, record
else:
    from realtime import DATA, audio, clips, play, record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B-hf")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    model = load_backend(args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128)
    target = DATA / "timing" / "commit"
    cadence = DATA / "timing" / "cadence"
    for directory in (target, cadence):
        directory.mkdir(parents=True, exist_ok=True)
    base = StreamConfig(chunk_ms=500, window_chunks=8, segment_ms=24000, overlap_ms=8000)
    agree = replace(base, commit_policy="agreement")
    slow = replace(base, chunk_ms=1000, window_chunks=4)
    split = replace(base, commit_ms=1000)
    play(Stream(model, base), audio("narration")[:80000], paced=False)

    def run_case(name, pcm, cfg, *, directory=target, paced=False):
        path = directory / f"{name}.json"
        if args.resume and path.exists():
            old = json.loads(path.read_text())
            prev = old["config"]
            prev["hotwords"] = tuple(prev.get("hotwords", ()))
            if (
                StreamConfig(**prev) == cfg
                and old["rows"][-1]["end_ms"] == len(pcm) / 16
                and old["model"] == model.name
                and old["paced"] == paced
            ):
                return
        record(model, pcm, cfg, path, paced)

    for name, pcm, _ in clips():
        run_case(name, pcm, agree)
    sources = {name: audio(name) for name in ("fleurs", "fleurs2")}
    for tag, config in [
        ("agree500", agree),
        ("base1000", slow),
        ("base500", base),
        ("agree_attn500", replace(agree, eviction="attention")),
        ("split_attn500", replace(split, eviction="attention")),
        ("both_attn500", replace(split, commit_policy="agreement", eviction="attention")),
    ]:
        for source, pcm in sources.items():
            run_case(f"{source}-{tag}", pcm, config)
    for source, pcm in sources.items():
        run_case(f"{source}-500", pcm, split, directory=cadence)
    # The original eviction experiment already measured the first stream.
    run_case("fleurs2-attn500", sources["fleurs2"], replace(base, eviction="attention"))
    for name, pcm, _ in clips():
        run_case(f"{name}-500", pcm, split, directory=cadence, paced=True)


if __name__ == "__main__":
    main()
