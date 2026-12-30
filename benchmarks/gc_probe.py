"""Measure server GC on the same monotonic clock as the local WebSocket clients."""

import gc
from time import perf_counter


def extract(folder, epoch):
    from .soak import SECONDS, save

    records = []
    for line in (folder / "service.log").read_text().splitlines():
        if line.startswith("gc_pause "):
            _, start, stop, gen = line.split()
            begin = (float(start) - epoch) * 1000
            if 0 <= begin < SECONDS * 1000:
                records.append(
                    dict(
                        start_ms=round(begin, 4),
                        duration_ms=round((float(stop) - float(start)) * 1000, 4),
                        generation=int(gen),
                    )
                )
    save(folder / "gc_pauses.json", records)


if __name__ == "__main__":
    from qwen_asr_streamkit.cli import main

    def on_gc(phase, info):
        global start
        now = perf_counter()
        if phase == "start":
            start = now
        elif now - start >= 0.001:
            print("gc_pause", start, now, info["generation"], flush=True)

    gc.callbacks.append(on_gc)
    try:
        main()
    finally:
        gc.callbacks.remove(on_gc)
