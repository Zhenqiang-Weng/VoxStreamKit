"""Measure one insertion at a time, holding text, old audio and decoder weights fixed."""

import csv
from dataclasses import replace

import numpy as np

from qwen_asr_streamkit.decoding import Decoder


def probe(model, audio, path, refresh=8):
    import mlx.core as mx

    def relative(a, b):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        return mx.sqrt(mx.sum((a - b) ** 2) / mx.maximum(mx.sum(b * b), 1e-8))

    pcm = audio.astype(np.float32) / 32768
    decoder = Decoder(model)
    tail = model.prompt.after_audio
    prefix = ()
    rows, points = [], []
    # Every four seconds freeze a reference prefix, append one second of audio,
    # then restore the original audio KV before advancing the next four seconds.
    for end in range(64000, min(len(pcm) - 16000 + 1, 80 * 16000 + 1), 64000):
        step = decoder.step(pcm[end - 64000 : end], prefix, 64, seal=True)
        prefix = (prefix + step.tokens)[:-4]
        while prefix and model.decode(prefix).endswith("\ufffd"):
            prefix = prefix[:-1]
        reuse = len(prefix) - refresh
        if reuse < 1 or step.limit_hit:
            continue
        cache = decoder.cache
        pos = len(model.prompt.before_audio) + decoder.cached_audio
        model.forward(cache, (), None, tail + prefix)
        old = model.snapshot(cache, pos + len(tail), prefix)
        model.crop(cache, pos)
        extra = model.encode_audio(pcm[end : end + 16000])
        expected = model.forward(cache, (), extra, tail + prefix)
        new = model.snapshot(cache, old.start + extra.shape[0], prefix)
        model.crop(cache, pos)
        delta = new.start - old.start
        diffs = []
        for (k, v), (k2, v2) in zip(old.layers, new.layers, strict=True):
            k, v, k2, v2 = (x[..., :reuse, :] for x in (k, v, k2, v2))
            diffs.append(
                mx.stack(
                    [relative(k, k2), relative(model.shift_keys(k, delta), k2), relative(v, v2)]
                )
            )
        for i, (raw, rotated, values) in enumerate(np.array(mx.stack(diffs))):
            rows.append([end // 16000, reuse, i, raw, rotated, values])
        # Setting the old location to the new position suppresses the phase adjustment.
        raw_id = model.shifted_prefill(
            cache, extra, replace(old, start=new.start), reuse, prefix[reuse:]
        )
        model.crop(cache, pos)
        shifted_id = model.shifted_prefill(cache, extra, old, reuse, prefix[reuse:])
        model.crop(cache, pos)
        points.append([end // 16000, len(prefix), reuse, delta, expected, raw_id, shifted_id])
    for suffix, header, data in [
        (
            "layers",
            ["at_s", "reused", "layer", "raw_key_rel", "shifted_key_rel", "value_rel"],
            rows,
        ),
        ("next", ["at_s", "prefix", "reused", "delta", "expected", "raw", "shifted"], points),
    ]:
        with path.with_name(path.name + "-" + suffix + ".csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data)
    print(
        "KV probe",
        path.name,
        len(points),
        "raw/shifted mismatches",
        sum(p[-2] != p[-3] for p in points),
        sum(p[-1] != p[-3] for p in points),
        flush=True,
    )
