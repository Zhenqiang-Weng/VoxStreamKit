import {MAX_TEMPO, PCMWindows, Tempo} from "./tempo.mjs";
import {routeOutput} from "./devices.mjs";

// Fetch boundaries are not PCM frame boundaries. Preserve split samples/channels.
export async function* readPCM(response) {
  if (!response.ok || response.headers.get("X-Audio-Encoding") !== "pcm_s16le") {
    throw new Error("Speech request failed");
  }
  const rate = Number(response.headers.get("X-Sample-Rate"));
  const channels = Number(response.headers.get("X-Channels"));
  if (!Number.isInteger(rate) || rate <= 0 || ![1, 2].includes(channels)) {
    throw new Error("Unsupported PCM format");
  }
  const reader = response.body.getReader();
  let rest = new Uint8Array(), received = false;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      let bytes = value;
      if (rest.length) {
        bytes = new Uint8Array(rest.length + value.length);
        bytes.set(rest);
        bytes.set(value, rest.length);
      }
      const frames = Math.floor(bytes.length / (2 * channels));
      rest = bytes.slice(frames * 2 * channels);
      if (frames) {
        received = true;
        yield {data:new DataView(bytes.buffer, bytes.byteOffset, frames * 2 * channels), rate, channels, frames};
      }
    }
    if (rest.length || !received) throw new Error("Empty or truncated PCM");
  } finally {
    await reader.cancel().catch(() => {});
  }
}

// A starting estimate only. Once the next phrase arrives, its actual wait and
// the audio already generated drive the controller instead.
export function targetTempo(job, waiting, buffered) {
  const demand = job.estimate / Math.max(2, job.interval);
  const pressure = Math.max(0, buffered - 0.8) * 0.30;
  const catchUp = waiting ? MAX_TEMPO : 1 + 0.55 * job.wait + Math.max(0, demand - 1);
  const longPhrase = 1 + Math.max(0, job.estimate - 2.5) * 0.24;
  // A long opening may arrive in bursts. Even if the second phrase is
  // ready, avoid draining the initial reserve at full catch-up speed.
  const limit = job.opening ? 1.60 : MAX_TEMPO;
  return Math.min(limit, Math.max(1 + pressure, catchUp, longPhrase));
}

// Map remaining playback time to soft word / character targets. Avoid
// shortening short factual phrases with little redundant information.
function speechUnits(text, language) {
  return ["zh", "ja", "ko"].includes(language)
    ? text.match(/[\p{L}\p{N}]/gu)?.length ?? 0
    : text.match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu)?.length ?? 0;
}

export function speechPlan(text, language, ahead, nextReady = false, firstPacketMs = 200,
    pace = 0, secondsPerUnit) {
  const cjk = text.match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/gu)?.length ?? 0;
  const words = text.match(/[\p{Script=Latin}\p{N}]+/gu)?.length ?? 0;
  const size = cjk + 1.8 * words;
  const detail = /[0-9A-Z《》]|[零一二三四五六七八九十百千万亿两]+[个次台条枚份位种秒分时年月日]|不是|不能|不可|没有|不要|不得|并不|从未|禁止/u;
  if (size < 8 || (size < 16 && detail.test(text))) return;
  // Avoid rewriting near the deadline just because a fixed startup estimate
  // is too generous for the current voice. Bound the effect of a slow packet.
  const projected = size / 7;
  const reserveMs = Math.round(Math.min(350, Math.max(100, firstPacketMs)));
  const chars = ["zh", "ja", "ko"].includes(language);
  // Forecast the next clause from confirmed input, not from how often the
  // translator happens to finish. The current voice's effective seconds per
  // unit include the existing tempo policy. Never change speed to meet a plan.
  if (pace > 0 && cjk >= 8) {
    const cost = secondsPerUnit ?? (chars ? 0.125 : 0.24);
    const next = nextReady ? 1.5 : Math.min(3.5, Math.max(1.6, 11 / pace));
    const available = Math.max(1.1, next + 0.35 - Math.max(ahead, reserveMs / 1000));
    const normal = size * (chars ? 1.55 : 0.79) * cost;
    if (normal > available || ahead + reserveMs / 1000 >= 2) {
      const floor = Math.ceil(size * (chars ? 0.65 : 0.30));
      const ceiling = Math.ceil(size * (chars ? 1.08 : 0.50));
      const budget = Math.min(96, ceiling, Math.max(4, floor, Math.floor(available / cost)));
      return {budget, backlogMs:Math.round(1000 * ahead), reserveMs, nextReady,
        targetMs:Math.round(1000 * available), unitMs:Math.round(1000 * cost)};
    }
  }
  if (ahead * 1000 + reserveMs < 2000 && (!nextReady || projected <= 2)) return;
  const freeSeconds = Math.max(1.5, (nextReady ? 2 : 3.4) - ahead);
  const floor = Math.ceil(size * (chars ? 0.8 : 0.42));
  const ceiling = Math.ceil(size * (chars ? 1.4 : 0.65));
  const budget = Math.min(96, ceiling, Math.max(floor, Math.round(freeSeconds * (chars ? 8 : 4))));
  // A tight target on short CJK clauses can introduce ambiguity instead of
  // saving any audio. Keep the ordinary translation unless a turn follows.
  if (chars && size < 16 && budget < cjk && !nextReady) return;
  return {budget, backlogMs:Math.round(1000 * ahead), reserveMs, nextReady};
}

// Spoken punctuation only. A dangling ellipsis can make the synthesizer
// hesitate or continue generating noise after the last word.
export function spokenText(text, language) {
  // Japanese sentence endings must not depend on whether MT used a
  // length target. A Latin period can elicit a second utterance.
  const period = language === "zh" || (language === "ja" && text.trim().endsWith("。")) ? "。" : ".";
  return text.trim().replace(/[’‘]/gu, "'").replace(/[“”]/gu, '"')
    .replace(/(?:…+|\.{3,}|[,，、。])$/u, period).replace(/…+/gu, ", ");
}

function voiceKey(language, speaker) {
  return language + "/" + (speaker || 0);
}

function speechJob(span, natural) {
  const cps = {zh:4.5, ja:5.5, ko:6}[span.language] ?? 12.5;
  const estimate = Array.from(span.text).length / cps;
  return {span, natural, estimate, pending:[], ready:0, consumed:0, played:0, tempo:new Tempo()};
}

// The normal-speed path estimates queue occupancy, never a text limit. Only
// completed PCM from this session contributes to a voice/language profile.
export class VoiceDurations {
  constructor() { this.profiles = new Map(); }

  predict({language, speaker, text}) {
    const key = voiceKey(language, speaker);
    const units = Math.max(1, speechUnits(text, language));
    const pauses = 1 + (text.trim().slice(0,-1).match(/[，,。.!?！？、;；]+/gu)?.length ?? 0);
    const rate = {zh:0.22, ja:0.20, ko:0.18}[language] ?? 0.34;
    const {unit, pause, n} = this.profiles.get(key) ?? {unit:rate, pause:0.18, n:0};
    return {key, units, pauses, unit, pause, n, seconds:units * unit + pauses * pause};
  }

  observe(span, seconds, silence) {
    const p = this.predict(span);
    if (p.units < 2 || !(seconds > silence && silence >= 0)) return;
    const voiced = (seconds - silence) / p.units;
    // A single very long hesitation shouldn't dominate the next sentence.
    const gain = 1 / Math.min(5, p.n + 2);
    this.profiles.set(p.key, {
      unit:p.unit + gain * (Math.max(0.04, Math.min(1, voiced)) - p.unit),
      pause:p.pause + gain * (Math.min(1.5, silence / p.pauses) - p.pause),
      n:p.n + 1,
    });
  }
}

// Keep handles out of playback records. Match by source position, not by
// which voice is current when a translation eventually returns.
export class VoiceTurns {
  constructor() {
    this.turns = [];
    this.handles = new Map();
  }

  update({source_start:start, index, voice}) {
    if (index && voice) this.handles.set(index, voice);
    while (this.turns.length && this.turns.at(-1).start >= start) this.turns.pop();
    this.turns.push({start, index});
    if (this.turns.length > 128) this.turns.shift();
  }

  mark(span) {
    const mid = (span.start + span.end) / 2;
    const match = this.turns.findLast(t => t.start <= mid);
    return match ? {...span, speaker:match.index} : span;
  }
}

export class SpeechPlayer {
  constructor(report = () => {}, {natural = true} = {}) {
    this.report = report;
    this.natural = natural;
    this.volume = 1;
    this.sink = "";
    this.listeners = new Set();
    this.nodes = new Set();
    this.onClock = new Set();
    this.parallel = 1;
    this.reset();
  }

  async enable() {
    const context = this.context ??= new AudioContext();
    try {
      await context.resume();
      if (this.context !== context) return;
      await routeOutput(context, this.sink);
      if (this.context !== context) return;
      if (!this.output) {
        this.output = context.createGain();
        this.output.gain.value = this.volume;
        this.output.connect(context.destination);
        this.updateReference();
      }
    } catch (error) {
      if (context === this.context) this.disable();
      throw error;
    }
  }

  watchOutput(listener) {
    this.listeners.add(listener);
    const off = () => {
      this.listeners.delete(listener);
      if (!this.listeners.size) this.closeReference();
    };
    try {
      if (this.tap) listener(this.tap.stream);
      else this.updateReference();
      return off;
    } catch (error) {
      off();
      throw error;
    }
  }

  updateReference() {
    if (!this.output || !this.listeners.size || this.tap) return;
    this.tap = this.context.createMediaStreamDestination();
    this.output.connect(this.tap);
    for (const f of this.listeners) f(this.tap.stream);
  }

  closeReference() {
    if (!this.tap) return;
    this.output.disconnect(this.tap);
    for (const track of this.tap.stream.getTracks()) track.stop();
    this.tap = null;
    for (const f of this.listeners) {
      try { f(null); } catch { /* A failing consumer cannot retain playback. */ }
    }
  }

  async setOutput(id) {
    if (this.context) await routeOutput(this.context, id);
    this.sink = id;
  }

  setVolume(value) {
    this.volume = Math.max(0, Math.min(1, value));
    this.output?.gain.setTargetAtTime(this.volume, this.context.currentTime, 0.012);
  }

  setNatural(natural) {
    if (this.natural === natural) return;
    this.prepared?.cancel();
    this.natural = natural;
    this.firstPackets = [];
    this.previous = null;
  }

  async pause(paused) {
    const context = this.context;
    if (!context || paused === !!this.paused) return;
    // Stop the output clock alone. Capture uses its own AudioContext.
    if (paused) await context.suspend();
    else await context.resume();
    if (context !== this.context) return;
    this.paused = paused;
    if (!paused) this.pump();
  }

  disable() {
    this.reset();
    this.paused = false;
    this.closeReference();
    this.context?.close().catch(() => {});
    this.output = null;
    this.context = null;
  }

  reset() {
    this.prepared?.cancel();
    clearTimeout(this.timer);
    this.timer = null;
    for (const job of this.queue ?? []) {
      job.cancel?.();
      job.report("cancel", {pending:Math.max(0, job.ready), trimmed:job.tempo.trimmed});
    }
    for (const node of this.nodes) node.stop();
    this.nodes.clear();
    this.onClock.clear();
    this.queue = [];
    this.durations = new VoiceDurations();
    this.inputEnded = false;
    this.voiceCosts = new Map();
    this.voices = new VoiceTurns();
    this.firstPackets = [];
    this.playbackId = crypto.getRandomValues(new Uint32Array(4)).join("-");
    this.previous = null;
    this.firstPhrase = true;
    this.speed = 1;
    this.until = 0;
    this.onIdle?.();
  }

  // Only an all-adaptive FIFO may retranslate phrases waiting to start.
  switchLanguage() {
    this.prepared?.cancel();
    if (this.natural || [...this.onClock, ...this.queue].some(job => job.natural)) {
      // Already translated sentences stay in their original language and
      // voice, even if they have not reached the audio clock yet.
      const keep = [...this.onClock].find(j => j.until > (this.context?.currentTime ?? 0));
      return {keep:keep?.span.start, keepQueue:true};
    }
    clearTimeout(this.timer);
    this.timer = null;
    const now = this.context?.currentTime ?? 0;
    let keep, resume;
    for (const job of new Set([...this.onClock, ...this.queue])) {
      if (job.begin <= now) {
        if (job.until > now || this.queue.includes(job)) keep = job;
        continue;
      }
      resume = Math.min(resume ?? Infinity, job.span.start);
      // Cancelling an unheard first phrase must not consume the opening
      // buffer policy, even if the old translation was too short to need it.
      if (job.first) this.firstPhrase = true;
      job.cancel?.();
      job.report("cancel", {pending:Math.max(0, job.ready), trimmed:job.tempo.trimmed});
      for (const node of job.nodes ?? []) {
        node.stop();
        this.nodes.delete(node);
      }
      this.onClock.delete(job);
    }
    this.queue = this.queue.filter(job => job === keep);
    this.until = keep?.until ?? 0;
    this.firstPackets = [];
    this.previous = null;
    if (!keep) this.speed = 1;
    this.pump();
    return {keep:keep?.span.start, resume};
  }

  get running() { return this.queue.length > 0; }
  // The synthesis slot is freed before the final audio node has played.
  get busy() { return this.running || this.nodes.size > 0; }
  get lead() { return Math.max(0, this.until - (this.context?.currentTime ?? 0)); }

  get playback() {
    const now = this.context?.currentTime ?? 0;
    const jobs = new Set([...this.onClock, ...this.queue]);
    const playing = [...this.onClock].find(j => j.begin <= now && j.until > now);
    let buffered = this.lead;
    for (const job of this.queue) buffered += Math.max(0, job.ready);
    return {playing:playing?.span, count:jobs.size, buffered, remaining:this.remaining};
  }

  get remaining() {
    let seconds = this.lead;
    for (const job of this.queue) {
      const estimate = job.done ? 0 : this.durations.predict(job.span).seconds - job.consumed;
      seconds += Math.max(0, job.ready, estimate);
    }
    return seconds;
  }

  finishInput() {
    // Start outstanding synthesis while the stream's voice handles can
    // still be used. Keep a bounded tail cache even on very long streams.
    this.inputEnded = true;
    this.pump();
  }

  get packetP95() {
    if (this.firstPackets.length < 4) return 200;
    const values = [...this.firstPackets].sort((a,b) => a-b);
    const pos = 0.95 * (values.length - 1), i = Math.floor(pos);
    return values[i] + (values[i+1] - values[i]) * (pos-i);
  }

  plan(text, language, nextReady, pace, range) {
    if (!this.context || this.natural) return;
    // The lead is already on the audio clock. Count the remaining raw
    // samples once, including audio the synthesizer has yet to deliver.
    let ahead = this.lead;
    for (const job of this.queue) {
      const estimate = job.natural && !job.done ? this.durations.predict(job.span).seconds : job.estimate;
      const remaining = job.done ? job.ready : Math.max(job.ready, estimate - job.consumed);
      ahead += remaining / (job.natural ? 1 : Math.max(1.4, this.speed));
    }
    const speaker = range && this.voices.mark(range).speaker;
    return speechPlan(text, language, ahead, nextReady, this.packetP95, pace,
      this.voiceCosts.get(voiceKey(language, speaker)));
  }

  // A speculative leader never enters the FIFO or the audio clock. Spend
  // only an idle synthesis slot and keep at most three seconds of unverified PCM.
  prepare(span, signal, question = false) {
    if (!this.context || signal.aborted || this.queue.length || this.prepared) return;
    const job = speechJob(span, this.natural);
    if (!question && job.estimate < 5) return;
    const controller = new AbortController();
    const cancel = () => {
      controller.abort();
      if (this.prepared === job) this.prepared = null;
    };
    signal.addEventListener("abort", cancel, {once:true});
    const events = [];
    Object.assign(job, {started:true, cancel, events, report:(phase, extra) => {
      if (phase === "error") return cancel();
      events.push({phase, at:performance.now(), ...extra});
    }});
    this.prepared = job;
    this.synthesize(job, controller.signal);
  }

  enqueue(span) {
    if (!this.context) return;
    const meta = {...span, committed:performance.now()};
    const report = (phase, extra) => this.report({...meta, phase, at:performance.now(), ...extra});
    const interval = this.previous == null ? 3 : (meta.committed - this.previous) / 1000;
    this.previous = meta.committed;
    const staged = this.prepared;
    const match = staged && staged.span.end === (span.preparedEnd ?? span.end) &&
      ["start","language","text","speaker"].every(k => staged.span[k] === span[k]) &&
      !!staged.span.plan === !!span.plan;
    if (staged && !match) staged.cancel();
    this.prepared = null;
    const job = match ? staged : speechJob(span, this.natural);
    const first = this.firstPhrase;
    this.firstPhrase = false;
    Object.assign(job, {span, report, interval, committed:meta.committed,
      first, opening:first && job.estimate >= 4.5});
    this.queue.push(job);
    if (this.natural) {
      const p = this.durations.predict(span);
      report("queued", {natural:true, predicted:p.seconds, pause:p.pause * p.pauses,
        observations:p.n, remaining:this.remaining});
    } else report("queued");
    if (match) {
      if (job.done) job.cancel = null;
      if (this.natural && !job.fallback && job.finishedSeconds != null) {
        this.durations.observe(span, job.finishedSeconds, job.tempo.silence);
      }
      job.warm = job.ready >= 0.56;
      if (job.packetMs != null) this.recordPacket(job.packetMs);
      for (const event of job.events) {
        report(event.phase, {...event, receivedAt:event.at, at:meta.committed});
      }
      delete job.events;
    }
    this.pump();
  }

  // Natural playback consumes exactly one second of PCM per second. On a
  // healthy stream, eight 80 ms windows plus 32 ms on the audio clock
  // cover a 660 ms stall and one 10 ms scheduling tick.
  // For short turns, replace the fixed clock lead with real buffered PCM.
  prime(head, natural) {
    const now = performance.now();
    const idle = natural && !this.lead;
    if (!head.opening && !idle) return true;
    const fast = natural && (head.maxPacketGap ?? 0) <= 45;
    const reserve = head.opening ? (fast ? 0.64 : 0.96) : this.until ? 0.24 : 0.32;
    // For a short turn the final 20 ms are scheduled on the audio clock.
    // Bound the wait if delivery slows or stops entirely.
    head.deadline ??= head.opening ? head.committed + 600 : now + (this.until ? 120 : 200);
    if (!head.done && head.ready < reserve - 1e-6 && now < head.deadline) {
      this.timer ??= setTimeout(() => {
        this.timer = null;
        this.pump();
      }, Math.max(1, head.deadline - now));
      return false;
    }
    clearTimeout(this.timer);
    this.timer = null;
    head.warm = !head.opening || head.ready >= 0.56;
    if (head.opening && fast && !head.done && head.ready < 0.66) head.startDelay = 0.032;
    if (head.opening) head.report("buffered", {reserve:head.ready});
    return true;
  }

  pump() {
    while (this.queue.length && !this.paused) {
      const head = this.queue[0];
      const natural = head.natural ?? this.natural;
      if (!head.scheduled && head.pending.length && !this.prime(head, natural)) break;
      while (head.pending.length && this.lead < (head.opening ? 0.72 : 0.45)) {
        const block = head.pending.shift();
        head.wait ??= (performance.now() - head.committed) / 1000 + this.lead;
        const thin = !head.done && this.lead + head.ready < (head.opening ? 0.72 : 0.28);
        const target = natural || thin ? 1 : targetTempo(head, this.queue.length > 1, this.lead + head.ready);
        // Avoid sudden tempo changes between adjacent windows.
        if (natural) this.speed = 1;
        else this.speed += Math.max(thin ? -0.12 : -0.045, Math.min(0.085, target - this.speed));
        head.ready -= block.frames / block.rate;
        head.consumed += block.frames / block.rate;
        const voiced = natural ? block : head.tempo.compact(block,
          target > 1.12 && this.lead + head.ready > 0.2, target > 1.65 ? 0.12 : 0.18);
        if (!voiced.frames) continue;
        const output = natural ? block : head.tempo.process(voiced, this.speed);
        const lead = this.schedule({...output, source:head.span.start, rawFrames:voiced.frames,
          speed:this.speed, warm:head.warm && !head.scheduled});
        head.played += output.frames / output.rate;
        if (!head.scheduled) head.report("scheduled", {lead, speed:this.speed});
        head.scheduled = true;
      }
      if (head.pending.length) {
        this.timer ??= setTimeout(() => {
          this.timer = null;
          this.pump();
        }, 60);
        break;
      }
      if (!head.done) break;
      const {language, text} = head.span;
      const units = speechUnits(text, language);
      // Ignore very short utterances whose opening/ending silence dominates.
      if (!natural && !head.fallback && units >= 4 && head.played > 0) {
        const base = ["zh", "ja", "ko"].includes(language) ? 0.125 : 0.24;
        const observed = Math.max(base * 0.6, Math.min(base * 1.6, head.played / units));
        const key = voiceKey(language, head.span.speaker);
        const old = this.voiceCosts.get(key) ?? base;
        this.voiceCosts.set(key, 0.75 * old + 0.25 * observed);
      }
      head.report("drained", {lead:this.lead * 1000, played:head.played, trimmed:head.tempo.trimmed,
        ...(natural && {silence:head.tempo.silence})});
      this.queue.shift();
    }
    // Completed audio is cheap to hold. It must not occupy a synthesis slot
    // while playing. Bound speculative work by buffered seconds and job count.
    let buffered = this.lead, active = 0;
    const limit = this.queue[0]?.natural ? (this.inputEnded ? 48 : 12) : this.parallel + 1;
    for (const job of this.queue.slice(0, limit)) {
      if (active >= this.parallel) break;
      if (job !== this.queue[0] && !job.started) {
        // Cache a few utterances ahead. Limit decoded PCM, leaving later
        // sentences as text when a continuous source outruns the listener.
        const horizon = !job.natural ? 7 : this.inputEnded ? 90 :
          Math.min(24, Math.max(8, 3 * this.durations.predict(job.span).seconds));
        if (buffered >= horizon) break;
        if (this.queue[0].scheduled && !this.queue[0].done &&
            buffered < (this.queue[0].opening ? 0.64 : 0.25)) break;
        if (active && job !== this.queue[1] && !this.queue[0].done) break;
      }
      buffered += job.ready;
      if (job.done) continue;
      active++;
      if (job.started) continue;
      job.started = true;
      const controller = new AbortController();
      job.cancel = () => controller.abort();
      this.synthesize(job, controller.signal);
    }
    if (!this.busy) this.onIdle?.();
  }

  recordPacket(ms) {
    this.firstPackets.push(ms);
    if (this.firstPackets.length > 16) this.firstPackets.shift();
  }

  async synthesize(job, signal) {
    const {span} = job;
    try {
      job.report("start");
      const requested = performance.now();
      const voice = this.voices.handles.get(span.speaker);
      const request = voice => fetch("./v1/audio/speech", {
        method:"POST", headers:{"Content-Type":"application/json"}, signal,
        body:JSON.stringify({text:spokenText(span.text, span.language), language:span.language,
          playback_id:this.playbackId, voice}),
      });
      let response = await request(voice);
      // A pause can outlive the server's private voice handle. Retry only
      // a rejected handle, before any audio has been emitted for this job.
      if (voice && response.status === 422 && (await response.json())?.detail === "Unknown voice") {
        if (signal.aborted) return;
        job.report("fallback");
        if (this.voices.handles.get(span.speaker) === voice) this.voices.handles.delete(span.speaker);
        response = await request();
      }
      job.fallback = !!span.speaker && response.headers.get("X-Voice-Source") !== "live";
      const windows = new PCMWindows();
      const add = block => {
        if (signal.aborted) return;
        if (job.events && job.ready + block.frames / block.rate > 3.001) return job.cancel();
        // With trimming disabled this just counts low-energy samples.
        if (job.natural) job.tempo.compact(block, false);
        job.pending.push(block);
        job.ready += block.frames / block.rate;
        if (this.queue[0] === job) this.pump();
      };
      let seconds = 0, packets = 0, lastPacket;
      job.maxPacketGap = 0;
      for await (const block of readPCM(response)) {
        if (signal.aborted) return;
        const received = performance.now();
        if (lastPacket != null) job.maxPacketGap = Math.max(job.maxPacketGap, received - lastPacket);
        lastPacket = received;
        if (!packets++) {
          // Admission delay belongs to the previous queue estimate. Measure
          // only request to first PCM and discard old voices on reset.
          job.packetMs = performance.now() - requested;
          if (!job.events) this.recordPacket(job.packetMs);
          job.report("first", span.speaker ? {liveVoice:response.headers.get("X-Voice-Source") === "live"} : {});
        }
        seconds += block.frames / block.rate;
        for (const window of windows.push(block)) add(window);
      }
      if (signal.aborted) return;
      const last = windows.take();
      if (last) add(last);
      if (!signal.aborted) {
        if (job.natural && !job.fallback) {
          if (job.events) job.finishedSeconds = seconds;
          else this.durations.observe(span, seconds, job.tempo.silence);
        }
        job.report("end", {seconds, packets, maxPacketGap:job.maxPacketGap});
      }
    } catch {
      if (!signal.aborted) job.report("error");
    } finally {
      if (!signal.aborted) {
        job.done = true;
        if (!job.events) job.cancel = null;
        if (!job.events) this.pump();
      }
    }
  }

  schedule({data, frames, channels, rate, warm}) {
    const context = this.context;
    const buffer = context.createBuffer(channels, frames, rate);
    for (let c = 0; c < channels; c++) {
      const output = buffer.getChannelData(c);
      for (let i = 0; i < frames; i++) output[i] = data.getInt16(2 * (i * channels + c), true) / 32768;
    }
    const node = context.createBufferSource();
    node.buffer = buffer;
    node.connect(this.output ?? context.destination);
    const job = this.queue[0];
    this.nodes.add(node);
    this.onClock.add(job);
    (job.nodes ??= new Set()).add(node);
    node.onended = () => {
      node.onended = null;
      node.disconnect?.();
      this.nodes.delete(node);
      job.nodes.delete(node);
      if (!job.nodes.size) this.onClock.delete(job);
      if (!this.busy) this.onIdle?.();
    };
    const now = context.currentTime;
    const delay = warm ? (job.startDelay ?? 0.02) : this.until ? 0.14 : 0.22;
    const start = this.until > now ? this.until : now + delay;
    node.start(start);
    this.until = start + buffer.duration;
    job.begin ??= start;
    job.until = this.until;
    return 1000 * (start - now);
  }
}
