"""M4 translation decoder. No source or target KV survives a request."""

import mlx.core as mx
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

from .mlx_m4 import pack_projections


class M4Translator:
    def __init__(self, model):
        name = mx.device_info()["device_name"]
        if name != "Apple M4" and not name.startswith("Apple M4 "):
            raise ValueError(f"--m4-translation requires Apple M4, found {name}")
        args = model.args
        if (
            args.model_type != "hunyuan_v1_dense"
            or not args.tie_word_embeddings
            or args.attention_bias
            or not args.use_qk_norm
        ):
            raise ValueError("Unsupported translation decoder layout")
        self.model = model.model
        self.projections = []
        for layer in model.layers:
            a, m = layer.self_attn, layer.mlp
            projections = (a.q_proj, a.k_proj, a.v_proj, m.gate_proj, m.up_proj)
            if any(
                getattr(p, "bits", None) != 4 or (p.group_size, p.mode) != (64, "affine")
                for p in projections
            ):
                raise ValueError("--m4-translation requires affine INT4, group size 64")
            # Join quantized rows in place of five separate dispatches. Keep
            # each layer's original scales and zero points, with no requantizing.
            qkv = pack_projections(*projections[:3])
            gate_up = pack_projections(*projections[3:])
            mx.eval(qkv, gate_up, a.parameters(), m.parameters())
            self.projections.append((qkv, gate_up))

    def warmup_repairs(self):
        """Compile the masked decode and short verification graphs before serving."""
        # Exercise nonzero offsets with disposable inputs. No request or
        # generated translation is retained after the model becomes ready.
        cache = [KVCache() for _ in self.model.layers]
        mx.eval(self.step(mx.zeros((16,), dtype=mx.int32), cache))
        for size in (1, 2, 3, 6):
            mx.eval(self.step(mx.zeros((size,), dtype=mx.int32), cache, reject=0))

    def step(self, tokens, cache, *, reject=None):
        x = self.model.embed_tokens(tokens[None, :])
        n = tokens.size
        mask = create_attention_mask(x, cache[0])
        for layer, (qkv, gate_up), kv in zip(
            self.model.layers, self.projections, cache, strict=True
        ):
            a = layer.self_attn
            # The translation model applies its scaled RoPE *before* QK norm.
            # Its grouped heads, frequencies and norm epsilon differ from ASR.
            packed = qkv(layer.input_layernorm(x)).reshape(1, n, -1, a.head_dim)
            q, k, v = mx.split(packed, [a.n_heads, a.n_heads + a.n_kv_heads], axis=2)
            q = a.query_layernorm(a.rope(q.transpose(0, 2, 1, 3), offset=kv.offset))
            k = a.key_layernorm(a.rope(k.transpose(0, 2, 1, 3), offset=kv.offset))
            k, v = kv.update_and_fetch(k, v.transpose(0, 2, 1, 3))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask=mask)
            x = x + a.o_proj(out.transpose(0, 2, 1, 3).reshape(1, n, -1))
            gate, up = mx.split(gate_up(layer.post_attention_layernorm(x)), 2, axis=-1)
            x = x + layer.mlp.down_proj(swiglu(gate, up))
        h = self.model.norm(x)
        logits = self.model.embed_tokens.as_linear(h)[0]
        if reject is not None:
            # Only at the first divergent token. Plain greedy decoding from
            # the exact same prefix would otherwise reproduce the error.
            logits[0, reject] = -float("inf")
        return mx.argmax(logits, axis=-1)

    def _prefill(self, tokens, cache, checkpoint):
        if checkpoint is None:
            self.model(tokens, cache=cache)
            return True
        # Keep every row and the original KV boundaries. Split by depth,
        # not by tokens, so attention and quantized matmul shapes stay fixed.
        hidden = self.model.embed_tokens(tokens)
        mask = create_attention_mask(hidden, cache[0])
        for index, (layer, kv) in enumerate(zip(self.model.layers, cache, strict=True)):
            if index and index % 8 == 0:
                # MLX is lazy. Materialize this group before checking ASR
                # so the entire prefill cannot enter the Metal queue at once.
                mx.eval(hidden)
                if checkpoint():
                    return False
            hidden = layer(hidden, mask, kv)
        # The caller uses only the layer caches, not the last hidden state.
        return True

    def generate(
        self, prompt, draft, eos, cancelled, limit=192, *, prefill_checkpoint=None, retain=None
    ):
        cache = [KVCache() for _ in self.model.layers]
        output = []
        # Keep the assistant marker as a single decode step, matching the
        # reference prefill boundary even with low precision accumulators.
        if not self._prefill(mx.array(prompt[:-1])[None], cache, prefill_checkpoint):
            return None
        token = self.step(mx.array(prompt[-1:]), cache)
        mx.async_eval(token)
        while len(output) < min(len(draft), limit - 1):
            if cancelled():
                return None
            first = token.item()
            if first in eos or first != draft[len(output)]:
                break
            # The first ID already matches. Each row predicts the next ID.
            start = len(output)
            block = draft[start : min(start + 6, limit - 1)]
            predicted = self.step(mx.array(block), cache)
            ids = predicted.tolist()
            accepted = 1
            for candidate, actual in zip(block[1:], ids[:-1], strict=True):
                if actual in eos or candidate != actual:
                    break
                accepted += 1
            output.extend(block[:accepted])
            token = predicted[accepted - 1 : accepted]
            if accepted < len(block):
                for kv in cache:
                    kv.trim(len(block) - accepted)
                break
        # Keep one step in flight while the host tests the previous EOS.
        while len(output) < limit:
            if cancelled():
                return None
            following = self.step(token, cache)
            mx.async_eval(following)
            index = token.item()
            if index in eos:
                if retain is not None:
                    retain(len(prompt), output, cache, prompt[-1])
                return output
            output.append(index)
            token = following
        raise RuntimeError("Translation exceeded token budget")

    def repair(
        self,
        cache,
        prompt_size,
        output,
        start,
        eos,
        cancelled,
        accept,
        limit=8,
        *,
        prompt_token=None,
        draft=(),
    ):
        """Consume one request's KV in place. Never attach KV from the old suffix."""
        if not 0 <= start < len(output) or not cache or prompt_size < 1:
            return ""
        if start == 0 and prompt_token is None:
            return ""
        # The pipelined last step can have written EOS. Use actual layer
        # offsets, and replay the last correct token to recover its logits.
        keep = prompt_size + start - 1
        if any(layer.offset < prompt_size + len(output) for layer in cache):
            return ""
        for layer in cache:
            layer.trim(layer.offset - keep)
        # A leading edit still has the entire original source and instructions.
        # Replay their last ID, never a token from the rejected answer.
        token = output[start - 1] if start else prompt_token
        replacement = []
        budget = min(limit, 192 - start)
        while len(replacement) < budget:
            if cancelled():
                return None
            rejected = output[start] if not replacement else None
            # As in generate(), cap verification at six rows so ASR can
            # interrupt between blocks. Only the first logit row is masked.
            block = [token]
            if not replacement:
                block.extend(draft[: min(6, budget) - 1])
            predicted = self.step(mx.array(block), cache, reject=rejected).tolist()
            for i, token in enumerate(predicted, 1):
                if token in eos:
                    return ""
                replacement.append(token)
                result = accept(replacement)
                if result:
                    return result
                if i < len(block) and token != block[i]:
                    # Rows after the mismatch saw a token the model rejected.
                    for layer in cache:
                        layer.trim(len(block) - i)
                    break
        return ""
