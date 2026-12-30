from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DynamicCache, Qwen3ASRForConditionalGeneration

from ..decoding import Ids, TextKV, batch_predictions
from ..encoder import EncoderCache
from ..rescore import LogProbs
from ..stream import SAMPLE_RATE
from .qwen import QwenBase


def _top_rows(scores, k):
    values, ids = torch.topk(scores.float().log_softmax(-1), k)
    return tuple(
        tuple(sorted(zip(tokens, lp, strict=True), key=lambda pair: (-pair[1], pair[0])))
        for tokens, lp in zip(ids.tolist(), values.tolist(), strict=True)
    )


class TorchBackend(QwenBase):
    def __init__(self, path: Path, language: str, context: str, device: str):
        super().__init__(path, language, context)
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch installation")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable in this PyTorch installation")
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.name = f"torch/{device}/{self.dtype}".replace("torch.", "")
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.extractor = processor.feature_extractor
        self.model = (
            Qwen3ASRForConditionalGeneration.from_pretrained(
                path, dtype=self.dtype, local_files_only=True
            )
            .to(self.device)
            .eval()
        )

    @staticmethod
    def join_audio(parts):
        return torch.cat(parts)

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.model.config.text_config)

    @torch.inference_mode()
    def _features(self, pcm):
        return self.extractor(
            pcm,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

    @torch.inference_mode()
    def encode_audio(self, pcm: np.ndarray) -> torch.Tensor:
        inputs = self._features(pcm)
        return self.model.get_audio_features(
            input_features=inputs.input_features.to(self.device, self.dtype),
            input_features_mask=inputs.attention_mask.to(self.device),
            return_dict=True,
        ).pooler_output

    @torch.inference_mode()
    def _embeddings(self, head, audio, text):
        ids = torch.tensor(head + text, device=self.device, dtype=torch.long)
        embeddings = self.model.get_input_embeddings()(ids)
        if audio is not None:
            n = len(head)
            embeddings = torch.cat((embeddings[:n], audio, embeddings[n:]))
        return embeddings.unsqueeze(0)

    @torch.inference_mode()
    def forward_batch(self, requests):
        """One LM pass, with independent causal histories and absolute token positions."""
        lengths = [r.cache.get_seq_length() for r in requests]
        past = max(lengths)
        merged = self.new_cache()
        if past:
            longest = requests[lengths.index(past)]
            for i, layer in enumerate(merged.layers):

                def stack(name, index=i):
                    template = getattr(longest.cache.layers[index], name)
                    return torch.cat(
                        [
                            F.pad(getattr(r.cache.layers[index], name), (0, 0, past - n, 0))
                            if n
                            else torch.zeros_like(template)
                            for r, n in zip(requests, lengths, strict=True)
                        ]
                    )

                layer.update(stack("keys"), stack("values"))
        parts = [self._embeddings(r.head, r.audio, r.text + r.draft)[0] for r in requests]
        sizes = [len(x) for x in parts]
        x = torch.nn.utils.rnn.pad_sequence(parts, batch_first=True)
        offsets = torch.tensor(lengths, device=self.device)[:, None]
        columns = torch.arange(past + x.shape[1], device=self.device)[None]
        mask = (columns >= past - offsets) & (
            columns < past + torch.tensor(sizes, device=self.device)[:, None]
        )
        positions = offsets + torch.arange(x.shape[1], device=self.device)[None]
        out = self.model.model(
            inputs_embeds=x,
            attention_mask=mask,
            position_ids=positions,
            cache=merged,
            use_cache=True,
            return_dict=True,
        )
        rows = torch.cat(
            [
                out.last_hidden_state[i, n - r.predictions : n]
                for i, (r, n) in enumerate(zip(requests, sizes, strict=True))
            ]
        )
        scores = self.model.lm_head(rows)
        for i, (r, n) in enumerate(zip(requests, sizes, strict=True)):
            for target, layer in zip(r.cache.layers, merged.layers, strict=True):
                target.update(
                    layer.keys[i : i + 1, :, past : past + n],
                    layer.values[i : i + 1, :, past : past + n],
                )
        return batch_predictions(requests, scores, lambda s: s.argmax(dim=-1).tolist(), _top_rows)

    @torch.inference_mode()
    def audio_attention(self, cache, ids: Ids, audio_tokens: int) -> np.ndarray:
        """Reconstruct a few causal QK rows only when retiring the old cache."""
        from transformers.masking_utils import create_causal_mask
        from transformers.models.qwen3.modeling_qwen3 import rotate_half

        lm = self.model.model.language_model
        head = len(self.prompt.before_audio)
        offset = head + audio_tokens
        if cache.get_seq_length() != offset:
            raise ValueError("Expected an audio-only prefix before the attention probe")
        tokens = self.prompt.after_audio + ids[:-1]
        count = min(len(ids), 32)
        end = offset + len(tokens)
        x = self._embeddings((), None, tokens)
        positions = torch.arange(offset, end, device=self.device)[None]
        rope = lm.rotary_emb(x, positions)
        cos, sin = (p[:, None, -count:] for p in rope)
        mask = create_causal_mask(
            config=lm.config,
            inputs_embeds=x,
            attention_mask=None,
            cache=cache,
            position_ids=positions,
        )
        future = torch.arange(end, device=self.device)[None] > positions[0, -count:, None]
        sample = {len(lm.layers) // 2, 2 * len(lm.layers) // 3}
        parts = []
        for i in range(max(sample) + 1):
            layer = lm.layers[i]
            prev = x
            x = layer(
                x,
                attention_mask=mask,
                position_ids=positions,
                cache=cache,
                use_cache=True,
                position_embeddings=rope,
            )
            if i not in sample:
                continue
            attn = layer.self_attn
            q = attn.q_proj(layer.input_layernorm(prev[:, -count:]))
            q = attn.q_norm(q.reshape(1, count, -1, attn.head_dim)).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = cache.layers[i].keys.repeat_interleave(attn.num_key_value_groups, dim=1)
            scores = (q @ k.transpose(-1, -2)).float() * attn.scaling
            prob = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
            parts.append(prob[0, :, :, head:offset])
        return torch.cat(parts, dim=0).cpu().numpy()

    @torch.inference_mode()
    def verify_draft(self, cache, head, audio, text, draft, *, top_k=0):
        out = self.model(
            inputs_embeds=self._embeddings(head, audio, text + draft),
            cache=cache,
            use_cache=True,
            logits_to_keep=len(draft) + 1,
        )
        if top_k:
            return _top_rows(out.logits[0], top_k)
        return tuple(out.logits[0].argmax(dim=-1).tolist())

    def _branches(self, cache, offset, paths, anchor=()):
        fork = self.new_cache()
        for layer, old in zip(fork.layers, cache.layers, strict=True):
            layer.update(
                old.keys[:, :, :offset].expand(len(paths), -1, -1, -1),
                old.values[:, :, :offset].expand(len(paths), -1, -1, -1),
            )
        ids = torch.tensor([p + anchor[:-1] for p in paths], device=self.device)
        return self.model(
            inputs_embeds=self.model.get_input_embeddings()(ids),
            cache=fork,
            use_cache=True,
            logits_to_keep=max(1, len(anchor)),
        ).logits

    @torch.inference_mode()
    def branch_next(self, cache, offset, paths, width):
        return _top_rows(self._branches(cache, offset, paths)[:, -1], width)

    @torch.inference_mode()
    def branch_score(self, cache, offset, paths, anchor):
        scores = self._branches(cache, offset, paths, anchor).float().log_softmax(-1)
        ids = torch.tensor(anchor, device=self.device)[None, :, None].expand(len(paths), -1, -1)
        return scores.gather(-1, ids).sum((1, 2)).tolist()

    @torch.inference_mode()
    def forward(
        self, cache: DynamicCache, head: Ids, audio: torch.Tensor | None, text: Ids, *, top_k=0
    ) -> int | LogProbs:
        out = self.model(
            inputs_embeds=self._embeddings(head, audio, text),
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        if top_k:
            return _top_rows(out.logits[:, -1], top_k)[0]
        return int(out.logits[0, -1].argmax().item())

    @torch.inference_mode()
    def crop(self, cache: DynamicCache, length: int) -> None:
        if length != cache.get_seq_length():
            cache.crop(length - cache.get_seq_length())
        if cache.get_seq_length() != length:
            raise RuntimeError("Unexpected Qwen cache length after crop")

    def sync_audio(self, audio):
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _conv(self, blocks):
        tower = self.model.model.audio_tower
        x = torch.from_numpy(blocks).unsqueeze(1).to(self.device, self.dtype)
        for conv in (tower.conv2d1, tower.conv2d2, tower.conv2d3):
            x = F.gelu(conv(x))
        x = tower.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        return x + tower.positional_embedding.positional_embedding[: x.shape[1]].to(x.dtype)

    @staticmethod
    def _block_attention(layer, index, x, state):
        attn = layer.self_attn
        h = layer.self_attn_layer_norm(x)
        q, k, v = (
            proj(h).reshape(1, len(h), attn.num_heads, -1).transpose(1, 2)
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
        )
        k, v = state.attention(index, k, v, torch.cat)
        h = F.scaled_dot_product_attention(q, k, v, scale=attn.scaling)
        x = x + attn.out_proj(h.transpose(1, 2).reshape_as(x))
        h = layer.final_layer_norm(x)
        x = x + layer.fc2(layer.activation_fn(layer.fc1(h)))
        if x.dtype == torch.float16:
            bound = torch.finfo(x.dtype).max - 1000
            x = x.clamp(-bound, bound)
        return x

    @torch.inference_mode()
    def encode_incremental(self, pcm: np.ndarray, state: EncoderCache) -> torch.Tensor:
        tower = self.model.model.audio_tower
        block = tower.n_window * 2
        # Keep the native feature extractor here, including its STFT edge handling.
        inputs = self._features(pcm)
        frames = int(inputs.attention_mask.sum().item())
        blocks = inputs.input_features[0].unfold(1, block, block).transpose(0, 1).numpy()
        cnn = state.convolution(blocks, self._conv, torch.cat)
        whole, tail = divmod(frames, block)
        n = whole * cnn.shape[1] + (tail + 7) // 8
        x = cnn.flatten(0, 1)[:n]
        if state.mode == "block":
            for i, layer in enumerate(tower.layers):
                x = self._block_attention(layer, i, x, state)
        else:
            # Fully bidirectional within this window; even the old queries change.
            lengths = torch.tensor([0, n], device=self.device, dtype=torch.int32)
            for layer in tower.layers:
                x = layer(x, cu_seqlens=lengths, max_seqlen=n)[0]
        return self.model.model.multi_modal_projector(tower.ln_post(x))

    @torch.inference_mode()
    def snapshot(self, cache: DynamicCache, start: int, ids: Ids) -> TextKV:
        end = start + len(ids)
        if cache.get_seq_length() != end:
            raise ValueError("Text positions and torch cache disagree")
        layers = [
            (c.keys[..., start:end, :].clone(), c.values[..., start:end, :].clone())
            for c in cache.layers
        ]
        return TextKV(start, ids, layers)

    @torch.inference_mode()
    def shift_keys(self, keys: torch.Tensor, delta: int) -> torch.Tensor:
        theta = self.model.model.language_model.rotary_emb.inv_freq.float() * delta
        x, y = keys.float().chunk(2, dim=-1)
        c, s = theta.cos(), theta.sin()
        return torch.cat((x * c - y * s, y * c + x * s), dim=-1).to(keys.dtype)

    @torch.inference_mode()
    def shifted_prefill(
        self, cache, audio, past: TextKV, reuse: int, suffix: Ids, *, top_k=0
    ) -> int | LogProbs:
        self.model.model(
            inputs_embeds=self._embeddings((), audio, self.prompt.after_audio),
            cache=cache,
            use_cache=True,
        )
        delta = cache.get_seq_length() - past.start
        for layer, (k, v) in zip(cache.layers, past.layers, strict=True):
            layer.update(self.shift_keys(k[..., :reuse, :], delta), v[..., :reuse, :])
        return self.forward(cache, (), None, suffix, top_k=top_k)
