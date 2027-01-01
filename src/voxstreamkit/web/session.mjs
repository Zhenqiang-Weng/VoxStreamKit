// One stream. All wall times below are on the browser's performance.now() clock.
export const RATE = 16000;
export const PACKET = RATE / 50;

// ASR "done" only closes the input. A pending translation can enqueue speech
// after the player goes idle, and a target change can start more translation.
export async function waitForOutput({signal, state}, translation, speech) {
  while (!signal.aborted) {
    const pending = translation.busy ? translation : speech.busy ? speech : null;
    if (!pending) return;
    state(pending === translation ? "正在完成翻译" : "正在播完译文");
    await new Promise(resolve => {
      const wake = () => {
        pending.onIdle = null;
        signal.removeEventListener("abort", wake);
        resolve();
      };
      pending.onIdle = wake;
      signal.addEventListener("abort", wake, {once:true});
    });
  }
}

export class Results {
  constructor(mode, threshold = -48) {
    this.mode = mode;
    this.threshold = 10 ** (threshold / 20);
    this.rounds = [];
    this.total = 0;
    this.sent = new Map();
    this.samples = 0;
    this.lastVoiceEnd = null;
    this.first = null;
    this.firstConfirmed = null;
    this.onset = null;
    this.candidate = null;
    this.finalText = "";
    this.stable = "";
    this.draft = "";
    this.segment = 0;
    this.duration = 0;
    this.limited = false;
  }

  get uploaded() { return this.mode === "file"; }
  get confirmed() { return this.finalText + this.stable; }
  get quietMs() {
    return this.lastVoiceEnd == null ? 0 : (this.samples - this.lastVoiceEnd) * 1000 / RATE;
  }

  packet(samples, capturedAt, sentAt) {
    let power = 0;
    for (const value of samples) power += value * value;
    const rms = Math.sqrt(power / samples.length) / 32768;
    if (!this.onset) {
      if (rms < this.threshold) this.candidate = null;
      else if (this.candidate) {
        // A very fast reply may already have arrived after the first loud frame.
        this.onset = this.candidate;
        this.first = this.onset.first;
        this.firstConfirmed = this.onset.firstConfirmed;
      } else {
        this.candidate = {
          at: capturedAt, offset: this.samples * 1000 / RATE, first: null, firstConfirmed: null,
        };
      }
    }
    this.samples += samples.length;
    if (rms >= this.threshold) this.lastVoiceEnd = this.samples;
    this.sent.set(this.samples, sentAt);
    return rms;
  }

  update(event, now) {
    if (event.type === "ready") {
      this.previous = now;
      this.commit = event.commit_ms;
      return;
    }
    if (event.type === "error") throw new Error(event.detail);
    this.limited ||= event.limit_hit;
    if (event.type === "done") {
      this.duration = event.duration_ms;
      return;
    }
    if (!["partial", "final"].includes(event.type) || event.segment !== this.segment) {
      throw new Error("收到不连续的转写结果，请重新识别。");
    }
    const final = event.type === "final";
    const end = event.end_ms;
    if (event.idle) {
      for (const key of this.sent.keys()) {
        if (key > end * RATE / 1000) break;
        this.sent.delete(key);
      }
      return;
    }
    this.duration = end;
    const voice = this.onset ?? this.candidate;
    const origin = this.uploaded ? this.requestAt : voice?.at;
    // Ignore text guessed over leading silence, even if it arrived after speech began.
    if (origin != null && (this.uploaded || end > voice.offset) && now >= origin) {
      const times = this.uploaded || this.onset ? this : this.candidate;
      if (/[\p{L}\p{N}]/u.test(event.text)) times.first ??= now - origin;
      if (/[\p{L}\p{N}]/u.test(event.stable_text)) times.firstConfirmed ??= now - origin;
    }
    if (final) {
      this.finalText += event.text;
      this.segment++;
      this.stable = this.draft = "";
    } else {
      this.stable = event.stable_text;
      this.draft = event.text.slice(this.stable.length);
    }
    // A final event may only promote an earlier preview, with no inference at all.
    if (event.compute_ms == null) return;
    const sample = Math.round(end * RATE / 1000);
    const base = this.uploaded ? this.previous : this.sent.get(sample);
    const phase = final ? "定稿" : (event.turn_ms ?? end) % this.commit === 0 ? "确认检查" : "预览";
    this.rounds.push({
      index: this.rounds.length + 1, end, phase, compute: event.compute_ms,
      lag: base == null ? null : now - base,
    });
    this.total += event.compute_ms;
    this.previous = now;
    // A finish can decode the same end position again. Keep that timestamp.
    for (const key of this.sent.keys()) {
      if (key >= sample) break;
      this.sent.delete(key);
    }
  }
}

export async function* sse(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) return;
      buffer = (buffer + value).replaceAll("\r\n", "\n");
      let split;
      while ((split = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        const data = frame.split("\n").filter(x => x.startsWith("data:"))
          .map(x => x.slice(5).trimStart()).join("\n");
        if (data) yield JSON.parse(data);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export function pcm16(buffer) {
  const channels = Array.from({length: buffer.numberOfChannels}, (_, i) => buffer.getChannelData(i));
  const pcm = new Int16Array(buffer.length);
  for (let i = 0; i < pcm.length; ++i) {
    let sample = 0;
    for (const channel of channels) sample += channel[i];
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(sample * 32768 / channels.length)));
  }
  return pcm;
}

export function wav(pcm) {
  const bytes = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(bytes);
  const label = (offset, name) => new Uint8Array(bytes, offset, name.length).set(new TextEncoder().encode(name));
  label(0, "RIFF");
  view.setUint32(4, 36 + pcm.byteLength, true);
  label(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true);
  view.setUint32(28, RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  label(36, "data");
  view.setUint32(40, pcm.byteLength, true);
  for (let i = 0; i < pcm.length; ++i) view.setInt16(44 + 2 * i, pcm[i], true);
  return new Blob([bytes], {type: "audio/wav"});
}
