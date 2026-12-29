import argparse
import json
import os
import signal
import sys
import threading
import wave
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .backends import load_backend
from .inputs import mic_packets, pcm_packets, wav_packets
from .stream import SAMPLE_RATE, Event, Stream, StreamConfig


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Local streaming ASR with Qwen3-ASR-0.6B-hf (mono 16 kHz PCM16)"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("input", nargs="?", help="WAV file, or - for stdin raw s16le")
    source.add_argument("--mic", action="store_true", help="listen to the default microphone")
    p.add_argument(
        "--model",
        default=os.getenv("QWEN_ASR_STREAMKIT_MODEL")
        or os.getenv("ASR2STREAM_MODEL", "models/Qwen3-ASR-0.6B-hf"),
    )
    p.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--mlx-bits", type=int, choices=[4, 8], help="quantize the MLX decoder in RAM")
    p.add_argument("--mlx-cache-mib", type=int, default=128, help="MLX free buffer pool in MiB")
    p.add_argument("--language", default="zh", help="zh, en, yue, ja or an English language name")
    p.add_argument("--context", default="", help="optional hotwords / background")
    p.add_argument("--chunk-ms", type=int, default=StreamConfig.chunk_ms)
    p.add_argument("--window-chunks", type=int, default=StreamConfig.window_chunks)
    p.add_argument("--rollback-tokens", type=int, default=StreamConfig.rollback_tokens)
    p.add_argument(
        "--commit-ms",
        type=int,
        help="check for new stable text every N ms of audio (default: every chunk)",
    )
    p.add_argument(
        "--commit-policy",
        choices=["rollback", "agreement"],
        default="rollback",
        help="agreement also requires two matching prefixes before committing text",
    )
    p.add_argument("--max-new-tokens", type=int, default=StreamConfig.max_new_tokens)
    p.add_argument(
        "--overlap-ms", type=int, default=0, help="retain this much audio at each segment rollover"
    )
    p.add_argument("--segment-ms", type=int, default=StreamConfig.segment_ms)
    p.add_argument("--eviction", choices=["fixed", "attention"], default="fixed")
    p.add_argument(
        "--attention-coverage",
        type=float,
        default=0.90,
        help="target recent attention mass within the overlap budget",
    )
    p.add_argument(
        "--encoder-cache",
        choices=["off", "exact", "block"],
        default="exact",
        help="block is experimental and changes the encoder attention mask",
    )
    p.add_argument(
        "--text-kv",
        choices=["replay", "shift"],
        default="replay",
        help="shift is approximate and can change the transcript",
    )
    p.add_argument(
        "--text-refresh",
        type=int,
        default=8,
        help="recompute this many trailing prefix IDs in shift mode",
    )
    p.add_argument("--rescore", action="store_true", help="cache sparse posteriors and adjust tail")
    p.add_argument(
        "--hotword", action="append", default=[], help="repeat for each phrase, enables rescoring"
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--history-weight", type=float, default=0.25)
    p.add_argument("--hotword-bonus", type=float, default=1.5)
    p.add_argument("--profile", action="store_true", help="synchronize and time audio and prefill")
    p.add_argument("--json", action="store_true", help="one JSON event per line")
    p.add_argument("--warmup", action="store_true", help="prime the model before reading audio")
    return p


def run(args: argparse.Namespace) -> None:
    config = StreamConfig(
        chunk_ms=args.chunk_ms,
        window_chunks=args.window_chunks,
        rollback_tokens=args.rollback_tokens,
        commit_ms=args.commit_ms,
        commit_policy=args.commit_policy,
        max_new_tokens=args.max_new_tokens,
        segment_ms=args.segment_ms,
        overlap_ms=args.overlap_ms,
        eviction=args.eviction,
        attention_coverage=args.attention_coverage,
        encoder_cache=args.encoder_cache,
        text_kv=args.text_kv,
        text_refresh=args.text_refresh,
        profile=args.profile,
        rescore=args.rescore,
        hotwords=tuple(args.hotword),
        top_k=args.top_k,
        history_weight=args.history_weight,
        hotword_bonus=args.hotword_bonus,
    )
    if args.mic:
        stop = threading.Event()
        packets = mic_packets(stop)
    elif args.input == "-":
        packets = pcm_packets(sys.stdin.buffer)
    else:
        if not Path(args.input).is_file():
            raise FileNotFoundError(args.input)
        packets = wav_packets(Path(args.input))
    start = perf_counter()
    backend = load_backend(
        args.model,
        backend=args.backend,
        device=args.device,
        mlx_bits=args.mlx_bits,
        mlx_cache_mib=args.mlx_cache_mib,
        language=args.language,
        context=args.context,
    )
    if args.warmup or args.mic:
        silence = np.zeros(config.chunk_ms * SAMPLE_RATE // 1000, dtype=np.float32)
        Stream(backend, config).feed(silence)
    print(f"{backend.name} ready in {perf_counter() - start:.2f}s", file=sys.stderr)
    stream = Stream(backend, config)
    total_ms = 0.0
    audio_ms = 0.0

    def emit(event: Event) -> None:
        nonlocal total_ms, audio_ms
        audio_ms = event.end_ms
        if event.stats:
            total_ms += event.stats.compute_ms
            if event.stats.limit_hit:
                print("Token limit reached. Output may be truncated.", file=sys.stderr)
        if event.revision and event.stats is None:
            total_ms += event.revision.compute_ms
        if event.handoff:
            total_ms += event.handoff.compute_ms
        if args.json:
            print(json.dumps(asdict(event), ensure_ascii=False), flush=True)
        else:
            status = "final" if event.final else "partial"
            print(f"[{event.segment} {event.end_ms / 1000:.2f}s {status}] {event.text}", flush=True)

    if args.mic:
        previous = signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        for packet in packets:
            for event in stream.feed(packet):
                emit(event)
    finally:
        if args.mic:
            signal.signal(signal.SIGINT, previous)
        packets.close()
    for event in stream.finish():
        emit(event)
    if audio_ms:
        print(f"audio={audio_ms / 1000:.2f}s RTF={total_ms / audio_ms:.3f}", file=sys.stderr)


def main() -> None:
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, RuntimeError, OSError, wave.Error, EOFError) as exc:
        p.error(str(exc))
