// Web Audio's playbackRate would shift the voice's pitch. Instead, shorten
// the waveform at similar periods and use the same splice for both channels.
export const MAX_TEMPO = 1.90;

// Split/coalesce arbitrary HTTP fragments into ~80 ms windows, leaving the
// last partial window intact. Measure transport TTFT before this step.
export class PCMWindows {
  *push({data, frames, rate, channels}) {
    const size = Math.max(1, Math.round(rate * 0.08));
    const stride = 2 * channels;
    for (let i = 0; i < frames;) {
      this.bytes ??= new Uint8Array(size * stride);
      this.format ??= {channels, rate};
      this.used ??= 0;
      const n = Math.min(size - this.used, frames - i);
      this.bytes.set(new Uint8Array(data.buffer, data.byteOffset + i * stride, n * stride), this.used * stride);
      this.used += n;
      i += n;
      if (this.used === size) yield this.take();
    }
  }

  take() {
    if (!this.used) return;
    const block = {...this.format, frames:this.used, data:new DataView(this.bytes.buffer, 0, this.used * 2 * this.format.channels)};
    this.used = 0;
    this.bytes = null;
    return block;
  }
}

// Search ~one pitch period around the requested skip. Normalized similarity
// penalizes mismatched energy. The small distance penalty keeps silence on time.
function match(input, channels, at, overlap, desired, maxSkip, rate) {
  const radius = Math.round(rate * 0.005);
  const lo = Math.max(0, desired - radius);
  const hi = Math.min(maxSkip, desired + radius);
  const stride = Math.max(1, Math.round(rate / 8000));
  let best = desired, score = -Infinity;
  for (let skip = lo; skip <= hi; skip += Math.max(1, Math.round(rate / 24000))) {
    let dot = 0, power = 0;
    for (let i = 0; i < overlap; i += stride) {
      const a = input[(at + i) * channels], b = input[(at + skip + i) * channels];
      dot += a * b;
      power += a * a + b * b;
    }
    const similarity = (2 * dot + 1) / (power + 1) - 0.05 * ((skip - desired) / radius) ** 2;
    if (similarity > score) {
      best = skip;
      score = similarity;
    }
  }
  return best;
}

export class Tempo {
  debt = 0;
  quiet = 0;
  silence = 0;
  trimmed = 0;

  // Preserve a minimum pause. Only trim sustained near-silence
  // when behind, with both a peak and an RMS check across all channels.
  compact(block, behind, pause = 0.18) {
    const {frames, data, channels, rate} = block;
    const input = new Int16Array(data.buffer, data.byteOffset, frames * channels);
    const hop = Math.max(1, Math.round(rate * 0.02));
    let out = 0;
    for (let i = 0; i < frames; i += hop) {
      const n = Math.min(hop, frames - i);
      const chunk = input.subarray(i * channels, (i + n) * channels);
      let energy = 0, peak = 0;
      for (let j = 0; j < chunk.length; j++) {
        energy += chunk[j] * chunk[j];
        peak = Math.max(peak, Math.abs(chunk[j]));
      }
      this.quiet = peak < 160 && energy < chunk.length * 42 ** 2 ? this.quiet + n : 0;
      if (this.quiet) this.silence += n / rate;
      if (behind && this.quiet - n >= rate * pause) {
        this.trimmed += n / rate;
        continue;
      }
      if (out !== i) input.set(chunk, out * channels);
      out += n;
    }
    if (out === frames) return block;
    return {...block, frames:out, data:new DataView(data.buffer, data.byteOffset, out * channels * 2)};
  }

  process(block, speed) {
    const {data, frames, channels, rate} = block;
    if (speed <= 1 || rate < 8000 || frames < rate * 0.03) return block;
    const input = new Int16Array(data.buffer, data.byteOffset, frames * channels);
    const output = new Int16Array(input.length);
    // A fast window still needs four matching opportunities per 80 ms.
    const fast = speed > 1.65;
    const overlap = Math.round(rate * (fast ? 0.008 : 0.009));
    const hop = Math.round(rate * (fast ? 0.0095 : 0.012));
    const target = frames / Math.min(speed, MAX_TEMPO);
    const wanted = Math.max(0, frames - target + this.debt);
    const cuts = Math.max(1, Math.floor((target - 1) / hop));
    let removed = 0, out = 0;
    function copy(n) {
      const start = (out + removed) * channels;
      output.set(input.subarray(start, start + n * channels), out * channels);
      out += n;
    }
    for (let cut = 1; cut <= cuts; cut++) {
      copy(hop - overlap);
      const at = out + removed;
      const limit = Math.min(fast ? Math.round(rate * 0.015) : hop, frames - at - overlap - 1);
      const desired = Math.min(limit, Math.max(0, Math.round(wanted * cut / cuts - removed)));
      const skip = match(input, channels, at, overlap, desired, limit, rate);
      for (let i = 0; i < overlap; i++) {
        const t = i / (overlap - 1);
        for (let c = 0; c < channels; c++) {
          const j = (at + i) * channels + c;
          output[(out + i) * channels + c] = Math.round(input[j] * (1 - t) + input[j + skip * channels] * t);
        }
      }
      removed += skip;
      out += overlap;
      if (out + removed + hop >= frames) break;
    }
    copy(frames - out - removed);
    // Carry fractional samples and pitch alignment error into the next window.
    this.debt = Math.max(-overlap, Math.min(overlap, wanted - removed));
    return {...block, frames:out, data:new DataView(output.buffer, 0, out * channels * 2)};
  }
}
