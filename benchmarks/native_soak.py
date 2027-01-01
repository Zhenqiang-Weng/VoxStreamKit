"""Run a private native ASR server with the same four-lane clock as rollover_soak."""

import argparse
import asyncio
import json
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError

from . import soak
from .api_streams import health
from .score_alignment_soak import analyze

MODEL = Path("models/Qwen3-ASR-0.6B-mlx-int8")
BINARY = Path("build/native-full/vox-serve")


@contextmanager
def service(
    log: Path,
    *,
    binary=BINARY,
    model=MODEL,
    wired_mib=1536,
    sessions=8,
    batch_size=4,
    wait_ms=1,
    extra=(),
    m4=True,
):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(binary.resolve()),
        "--model",
        str(model.resolve()),
        *(["--m4"] if m4 else []),
        "--port",
        str(port),
        "--mlx-wired-mib",
        str(wired_mib),
        "--max-sessions",
        str(sessions),
        "--max-batch-size",
        str(batch_size),
        "--batch-wait-ms",
        str(wait_ms),
        *extra,
    ]
    with log.open("w") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    status = health(url)
                except (URLError, TimeoutError):
                    time.sleep(0.1)
                    continue
                expected = dict(
                    asr_model_instances=1,
                    active_sessions=0,
                    max_sessions=sessions,
                    max_batch_size=batch_size,
                    batch_wait_ms=wait_ms,
                    mlx_wired_mib=wired_mib,
                    m4_ring=m4,
                    preview_cache=True,
                    fast_rollover=True,
                    chunk_ms=200,
                    commit_ms=1000,
                    text_alignment="lexical",
                )
                if any(status.get(key) != val for key, val in expected.items()):
                    raise ValueError(f"Unexpected native service settings: {status}")
                yield url, proc.pid
                return
            raise RuntimeError(f"Native server failed to start, inspect {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
            if proc.returncode:
                raise RuntimeError(f"Native service exited with {proc.returncode}, inspect {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--mlx-wired-mib", type=int, default=1536)
    parser.add_argument("--trace-latency", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with service(
        args.out / "service.log",
        binary=args.binary,
        model=args.model,
        wired_mib=args.mlx_wired_mib,
        extra=("--trace-latency",) if args.trace_latency else (),
    ) as (url, pid):
        run = argparse.Namespace(url=url, pid=pid, seed=args.seed, out=args.out)
        asyncio.run(soak.run(run, fixed_clock=True))
    stats, _, _, _ = analyze(args.out, "lexical")
    print(json.dumps([stats["overall"], stats["handoff"]], indent=2))


if __name__ == "__main__":
    main()
