"""Shared FP32 Nano graph for unpadded, single-speaker ONNX requests."""

import ctypes
import logging
import sys

import numpy as np

_LOG = logging.getLogger(__name__)


class ResidentDecoder:
    """One set of packed linear weights for prompt, text and incremental audio."""

    def __init__(self, directory, load):
        table = directory / "voxstreamkit_embeddings.f32"
        if table.stat().st_size != 32768 * 768 * 4:
            raise ValueError("Unexpected Nano embedding file size")
        self.table = np.memmap(table, mode="c", dtype="<f4", shape=(32768, 768))
        self.pinned_bytes = 0
        self.table.flags.writeable = False
        names = {"model.transformer.wte.weight": self.table[:16384]}
        for index, part in enumerate(np.split(self.table[16384:], 16)):
            names[f"model.audio_embeddings.{index}.weight"] = part
        self.embeddings = {"core." + key: v for key, v in names.items()}
        self.local = {k: v for k, v in names.items() if k != "model.audio_embeddings.15.weight"}
        self.decoder = load(directory / "voxstreamkit_global.onnx")
        self.past = [x.name for x in self.decoder.get_inputs() if x.name.startswith("past_")]
        if len(self.past) != 24:
            raise ValueError("Expected 12 key/value pairs for MOSS Nano")
        self.empty = [np.empty((1, 0, 12, 64), np.float32)] * len(self.past)
        self.hits = self.misses = 0

    def pin(self):
        # Only the dedicated, bounded, file-backed mapping is locked. No
        # process-wide locks or changes to the host's memory policy.
        if sys.platform == "darwin":
            self._libc = ctypes.CDLL(None, use_errno=True)
            if (
                self._libc.mlock(
                    ctypes.c_void_p(self.table.ctypes.data), ctypes.c_size_t(self.table.nbytes)
                )
                == 0
            ):
                self.pinned_bytes = self.table.nbytes
            else:
                _LOG.warning("Nano tables remain pageable (mlock errno %d)", ctypes.get_errno())

    def close(self):
        if self.pinned_bytes:
            self._libc.munlock(
                ctypes.c_void_p(self.table.ctypes.data), ctypes.c_size_t(self.pinned_bytes)
            )
            self.pinned_bytes = 0

    def forward(self, ids, kv):
        n, offset = ids.shape[1], kv[0].shape[1]
        positions = np.arange(offset, offset + n, dtype=np.int64)[None, :]
        # A single new token sees every cached key and its own. A text
        # block must also mask future rows inside that block.
        blocked = np.zeros((1, 1, n, offset + n), dtype=np.bool_)
        if n > 1:
            blocked[0, 0, :, offset:] = np.arange(n) > np.arange(n)[:, None]
        return self.decoder.run(
            None,
            {
                **self.embeddings,
                **dict(zip(self.past, kv, strict=True)),
                "input_ids": ids,
                "positions": positions,
                "blocked": blocked,
            },
        )

    def prefill(self, rows, text_start, cache):
        # Keep the row alignment of the dense matrix kernels. The residual
        # prompt rows run with the new text. Never cache a text or generated row.
        end = text_start // 16 * 16
        if not end:
            return self.forward(rows, self.empty)
        if cache:
            self.hits += 1
        else:
            _, *prefix = self.forward(rows[:, :end], self.empty)
            cache.extend(prefix)
            self.misses += 1
        return self.forward(rows[:, end:], cache)
