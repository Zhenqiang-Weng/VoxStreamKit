"""Run two ten-minute, four-lane M4 WebSocket tests with identical input clocks."""

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError

from . import soak
from .api_streams import health
from .compare import distance


@contextmanager
def service(
    model,
    policy,
    log,
    *,
    fast_rollover=False,
    trace_latency=False,
    trace_gc=False,
    m4_experimental=False,
    m4_ring=False,
    latency_guard=None,
    mlx_wired_mib=0,
):
    # Always own a fresh child, never reuse or shut down a developer's live server.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    argv = [
        sys.executable,
        "-m",
        "benchmarks.gc_probe" if trace_gc else "qwen_asr_streamkit",
        "serve",
        "--port",
        str(port),
        "--backend",
        "mlx",
        "--model",
        str(model),
        "--mlx-bits",
        "8",
        "--m4-compact",
        "--preview-cache",
        "--batch-wait-ms",
        "1",
        "--max-batch-size",
        "4",
        "--text-alignment",
        policy,
    ]
    if fast_rollover:
        argv.append("--fast-rollover")
    if m4_experimental:
        argv.append("--m4-experimental")
    if m4_ring:
        argv.append("--m4-ring")
    if trace_latency:
        argv.append("--trace-latency")
    if latency_guard:
        argv.extend(["--latency-guard", latency_guard])
    if mlx_wired_mib:
        argv.extend(["--mlx-wired-mib", str(mlx_wired_mib)])
    with log.open("w") as output:
        proc = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    status = health(url)
                except (URLError, TimeoutError):
                    time.sleep(0.25)
                    continue
                if (
                    status["text_alignment"] != policy
                    or not status["backend"].endswith("+compact")
                    or status["fast_rollover"] != fast_rollover
                    or status.get("m4_experimental", False) != m4_experimental
                    or status.get("m4_ring", False) != m4_ring
                    or status["trace_latency"] != trace_latency
                    or status["guard_policy"] != latency_guard
                    or status["mlx_wired_mib"] != mlx_wired_mib
                ):
                    raise ValueError(f"Unexpected configuration: {status}")
                yield url, proc.pid
                return
            raise RuntimeError(f"Server failed to start, inspect {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-mlx-int8"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for policy in ("lexical", "attention"):
        print(f"Starting {policy}", flush=True)
        with service(args.model, policy, args.out / f"{policy}.log") as (url, pid):
            run = argparse.Namespace(url=url, pid=pid, seed=args.seed, out=args.out / policy)
            results[policy] = asyncio.run(soak.run(run, fixed_clock=True))
    # Compare normalized transcripts in memory. Persist only counts and clock metadata.
    left, right = results.values()
    if left.keys() != right.keys():
        raise ValueError("Unpaired sessions")
    changes = []
    for lane, ordinal in sorted(left):
        a, b = left[lane, ordinal], right[lane, ordinal]
        if a[:2] != b[:2]:
            raise ValueError("Mismatched clips or references")
        changes.append(
            dict(lane=lane, ordinal=ordinal, chars=len(a[1]), edits=distance(a[2], b[2]))
        )
    soak.write_rows(args.out / "paired.csv", changes)
    print(json.dumps({"paired": len(changes), "edits": sum(r["edits"] for r in changes)}))


if __name__ == "__main__":
    main()
