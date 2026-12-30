"""Replay without pacing to inspect proposals locally. Never use this replay for latency."""

import argparse
import hashlib
import json
from pathlib import Path

from qwen_asr_streamkit import load_backend

if __package__:
    from .realtime import audio, play
    from .strategy import FUSION_OUT, FUSIONS, REVIEW_INPUTS, WEIGHT_HASH, new_stream, settings
else:
    from realtime import audio, play
    from strategy import FUSION_OUT, FUSIONS, REVIEW_INPUTS, WEIGHT_HASH, new_stream, settings


def audit(model, source, policy, directory):
    """Compare the entire displayed sequence to its paced run before showing any proposals."""
    log = json.loads((directory / f"{source}-{policy}.json").read_text())
    pcm = audio(source)
    if (
        not log["paced"]
        or log["pcm_sha256"] != hashlib.sha256(pcm).hexdigest()
        or log["meta"]["model_sha256"] != WEIGHT_HASH
        or log["model"] != model.name
        or log["config"] != json.loads(json.dumps(settings(policy)))
    ):
        raise ValueError("Incompatible paced run")
    stream = new_stream(model, policy)
    decisions = []

    def observe(event):
        if event.stats and event.stats.fusion.proposed and not event.final:
            d = stream.last_fusion_decision
            if d is None:
                raise ValueError("Missing proposal on live update")
            decisions.append((event.end_ms, d, event.stats.fusion.changed))

    events = play(stream, pcm, paced=False, observe=observe)
    for (e, *_), r in zip(events, log["rows"], strict=True):
        if (e.end_ms, e.segment, e.text, e.stable_text, e.final) != (
            r["end_ms"],
            r["segment"],
            r["text"],
            r["stable"],
            r["final"],
        ):
            raise ValueError(f"Transcript mismatch at {e.end_ms} ms")
        if e.stats:
            ref = r["stats"]["fusion"]
            if any(
                getattr(e.stats.fusion, key) != ref[key]
                for key in ("proposed", "changed", "matched")
            ):
                raise ValueError(f"Proposal mismatch at {e.end_ms} ms")
    return len(events), decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=FUSIONS)
    p.add_argument("--inputs", nargs="+", choices=REVIEW_INPUTS, default=["fleurs"])
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-hf"))
    p.add_argument("--directory", type=Path, default=FUSION_OUT)
    args = p.parse_args()
    with (args.model / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHT_HASH:
            raise ValueError("Unexpected checkpoint")
    model = load_backend(args.model, backend="mlx", language="zh", mlx_bits=8, mlx_cache_mib=128)
    for source in args.inputs:
        count, decisions = audit(model, source, args.policy, args.directory)
        print(
            source,
            count,
            "events matched. Live proposals (ms, token pair, gain, right delta, applied)",
        )
        for end, d, changed in decisions:
            print(
                end,
                repr(model.decode((d.original,))),
                repr(model.decode((d.alternate,))),
                round(d.log_gain, 3),
                None if d.right_delta is None else round(d.right_delta, 3),
                changed,
            )


if __name__ == "__main__":
    main()
