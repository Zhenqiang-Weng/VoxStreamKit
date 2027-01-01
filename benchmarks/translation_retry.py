"""Paired M4 replay. Force the same incorrect tokens in the real first-pass KV."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, time_ns
from unittest.mock import patch

from voxstreamkit import translation as mt

CASES = (
    (
        "明天上午九点在二楼开会。",
        "The meeting will take place at 9 o’clock this morning, on the second floor.",
    ),
    ("后天下午两点十五分见。", "See you at 2:15 pm tomorrow afternoon."),
    ("明天下午三点半开会。", "The meeting is at 3:30 am tomorrow."),
    ("请把十二份材料送到三楼。", "Please take twenty copies to the third floor."),
    ("价格不是十五元，是五十元。", "The price is 15 yuan, not 50."),
    ("温度降到了零下三点五度。", "The temperature dropped to 3.5 degrees."),
    ("折扣从百分之十五变成百分之五十。", "The discount changed from 5% to 50%."),
    ("我没有取消订单。", "I cancelled the order."),
    ("他还没到。", "He has arrived."),
    ("请不要在下午五点前付款。", "Please pay before 5 pm."),
    ("明天不需要到办公室。", "Go to the office tomorrow."),
    ("请在十号前支付百分之二十五的定金。", "Please pay 25% of the deposit by the 10th."),
)


def replay(path, index, local):
    import mlx.core as mx

    source, wrong = CASES[index]
    decoder = mt._m4_decoder(path)
    tokenizer = mt._load(path)[1]
    injected = tokenizer.encode(wrong, add_special_tokens=False)
    row = dict(case=index + 1, local=local, prefix=0, reused=0, steps=0, rows=0, full=False)
    generate, repair, step = decoder.generate, decoder.repair, decoder.step
    start = None

    def first(prompt, draft, eos, cancelled, **kwargs):
        nonlocal start
        if start is not None:
            row["full"] = True
            return generate(prompt, draft, eos, cancelled, **kwargs)
        if not local:
            kwargs.pop("retain", None)
        forced = iter(injected + [next(iter(eos))] * 2)

        def force(tokens, cache):
            # Run the normal autoregressive step, including all KV writes.
            # Replace only the sampled ID and drain Metal before timing repair.
            mx.eval(step(tokens, cache))
            return mx.array([next(forced)])

        with patch.object(decoder, "step", force):
            result = generate(prompt, draft, eos, cancelled, **kwargs)
        assert result == injected
        mx.synchronize()
        start = perf_counter()
        return result

    def trace(cache, size, output, boundary, *args, **options):
        assert output == injected
        row["prefix"] = boundary
        row["reused"] = size + boundary - 1

        def count(tokens, cache, **kwargs):
            if not row["steps"]:
                assert all(layer.offset == row["reused"] for layer in cache)
            row["steps"] += 1
            row["rows"] += tokens.size
            return step(tokens, cache, **kwargs)

        with patch.object(decoder, "step", count):
            return repair(cache, size, output, boundary, *args, **options)

    with patch.object(decoder, "generate", first), patch.object(decoder, "repair", trace):
        result = mt._translate(path, "zh", "en", source, 0, True, "")
        row["ms"] = round((perf_counter() - start) * 1000, 3)
        mx.synchronize()
    row.update(source=source, injected=wrong, translation=result)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/HY-MT1.5-1.8B-4bit"))
    parser.add_argument("--rounds", type=int, default=5)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--playback", action="store_true", help="JSON lines for retry_playback.cjs")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected at least one round")
    mt._translate(args.model, "zh", "en", "你好。", 0, True, "")
    before = perf_counter()
    mt._warmup_repairs(args.model)
    warmup_ms = round((perf_counter() - before) * 1000, 2)
    if args.playback:
        print(json.dumps({"cases": len(CASES), "warmup_ms": warmup_ms}), flush=True)
        for line in sys.stdin:
            index = int(line)
            if not 0 <= index < len(CASES):
                raise ValueError("Invalid case index")
            row = replay(args.model, index, True)
            row["returned_at"] = time_ns() / 1e6
            print(json.dumps(row, ensure_ascii=False), flush=True)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as log:
        for repeat in range(args.rounds):
            for i in range(len(CASES)):
                order = (False, True) if (repeat + i) % 2 == 0 else (True, False)
                for local in order:
                    row = replay(args.model, i, local)
                    row["round"] = repeat + 1
                    print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                    if local:
                        print(
                            i + 1,
                            row["translation"],
                            row["steps"],
                            row["full"],
                            row["ms"],
                            flush=True,
                        )


if __name__ == "__main__":
    main()
