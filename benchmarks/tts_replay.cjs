// Real-time replay of the WebSocket demo. Requires Chrome and playwright-core.
// node benchmarks/tts_replay.cjs source.wav output_dir [tts_model_root] [threads]
// Set VOX_BENCH_ENGLISH_ONLY=1 to replay the identical input without a language switch.
// VOX_BENCH_PAIRS=N runs N alternating switch/English pairs with one resident server.
// VOX_BENCH_RUNS=N repeats the selected route N times on the same resident server.
// VOX_BENCH_ROUTE=ja,8000:en changes the language 8 seconds into a short recording.
// VOX_BENCH_EXACT_INPUT=1 verifies canonical mono 16 kHz PCM16 against the wire.
// VOX_BENCH_TTS_LOW_MEMORY=1 enables the optional MOSS ONNX memory savings.
// VOX_BENCH_MT_SCHEDULING=1 enables the experimental M4 translation scheduler.
// VOX_BENCH_SPEAKER_MODEL=... enables matching using only incoming PCM.
// VOX_BENCH_PLAYBACK=natural (default) or adaptive selects the UI policy.
const fs = require("node:fs");
const {createHash} = require("node:crypto");
const path = require("node:path");
const assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const {createInterface} = require("node:readline");
const {setTimeout:delay} = require("node:timers/promises");
const {chromium} = require("playwright-core");

const [input, dir, model, threads = "1"] = process.argv.slice(2);
// Chrome's signed-16 WAV decoder divides positive samples by 32767. Encoding
// x / 32768 as an exact IEEE float prevents a one-unit drift at high levels.
// Leave arbitrary WAV containers and the production decoder unchanged.
function exactSample(file) {
  const wav = fs.readFileSync(file);
  assert(wav.length > 44 && wav.length % 2 === 0);
  assert.equal(wav.toString("ascii", 0, 4), "RIFF");
  assert.equal(wav.toString("ascii", 8, 16), "WAVEfmt ");
  assert.equal(wav.readUInt32LE(16), 16);
  assert.equal(wav.readUInt16LE(20), 1);
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt32LE(24), 16000);
  assert.equal(wav.readUInt16LE(34), 16);
  assert.equal(wav.toString("ascii", 36, 40), "data");
  assert.equal(wav.readUInt32LE(40), wav.length - 44);
  const pcm = wav.subarray(44);
  const body = Buffer.alloc(44 + 2 * pcm.length);
  wav.copy(body, 0, 0, 44);
  body.writeUInt32LE(body.length - 8, 4);
  body.writeUInt16LE(3, 20);
  body.writeUInt32LE(64000, 28);
  body.writeUInt16LE(4, 32);
  body.writeUInt16LE(32, 34);
  body.writeUInt32LE(body.length - 44, 40);
  for (let i = 0; i < pcm.length; i += 2) body.writeFloatLE(pcm.readInt16LE(i) / 32768, 44 + 2 * i);
  return {body, sha256:createHash("sha256").update(pcm).digest("hex")};
}
const exact = process.env.VOX_BENCH_EXACT_INPUT === "1" ? exactSample(input) : null;
const port = process.env.VOX_BENCH_PORT || "8036", url = "http://127.0.0.1:" + port;
const health = () => fetch(url + "/health").then(r => r.json());
const pairs = Number(process.env.VOX_BENCH_PAIRS || 0);
assert(Number.isSafeInteger(pairs) && pairs >= 0);
const runs = Number(process.env.VOX_BENCH_RUNS || 1);
assert(Number.isSafeInteger(runs) && runs >= 1 && !(pairs && runs > 1));
const route = process.env.VOX_BENCH_ROUTE || "en,60000:ja,120000:en";
const [initial, ...changes] = route.split(",");
const schedule = {};
for (const change of changes) {
  const [at, language] = change.split(":");
  assert(Number(at) > 0 && Number(at) % 20 === 0 && language);
  schedule[Number(at)] = language;
}
const args = [
  "serve", "--port", port, "--model", "models/Qwen3-ASR-0.6B-mlx-int8",
  "--translation-model", "models/HY-MT1.5-1.8B-4bit", "--m4-translation",
  "--backend", "mlx", "--m4-ring", "--latency-guard", "adaptive", "--preview-cache",
  "--fast-rollover", "--mlx-wired-mib", "1536", "--batch-wait-ms", "1", "--trace-latency",
];
if (model) args.push("--tts-model", model, "--tts-threads", threads);
const speakerModel = process.env.VOX_BENCH_SPEAKER_MODEL;
const playback = process.env.VOX_BENCH_PLAYBACK || "natural";
assert(["natural","adaptive"].includes(playback));
if (speakerModel) {
  assert(model, "Live voices need a TTS model");
  args.push("--tts-speaker-model", speakerModel);
}
const experimental = process.env.VOX_BENCH_MT_SCHEDULING === "1";
if (experimental) args.push("--experimental-mt-scheduling");
const lowMemory = process.env.VOX_BENCH_TTS_LOW_MEMORY === "1";
if (lowMemory) {
  assert(model, "Low-memory speech needs a TTS model");
  args.push("--tts-low-memory");
}

async function instrument(changesAt) {
  const {Results} = await import("./demo/session.mjs");
  const {SpeechPlayer} = await import("./demo/speech.mjs");
  const {LiveTranslation} = await import("./demo/translation.mjs");
  const $ = id => document.getElementById(id);
  const run = window.run = {
    rounds:[], switches:[], speech:[], blocks:[], mt:[], packets:0, done:false,
    initial:$("target").value, states:[],
  };
  const now = () => performance.now();
  // Capture the exact binary payloads sent to ASR. Hash only after playback,
  // outside the timed portion, so a replay can prove its source track matches.
  const sentPcm = [];
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function(data) {
    const result = send.call(this, data);
    if (data instanceof Int16Array && new URL(this.url).pathname === "/v1/audio/stream") {
      sentPcm.push(data.slice());
    }
    return result;
  };
  window.inputDigest = async () => {
    const bytes = await new Blob(sentPcm).arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const sha256 = Array.from(new Uint8Array(digest), v => v.toString(16).padStart(2, "0")).join("");
    return {packets:sentPcm.length, samples:bytes.byteLength / 2, sha256};
  };
  // Observe the UI at the actual transition, even if the next poll is a
  // second later and an early "done" would no longer be visible then.
  new MutationObserver(() => {
    const label = $("state").textContent;
    const event = {label, at:now(), translation:$("translationStatus").textContent,
      queued:window.player?.queue.length ?? 0, nodes:window.player?.nodes.size ?? 0};
    run.states.push(event);
    if (label === "转写完成") run.completed = event;
  }).observe($("state"), {childList:true});
  run.forecasts = [];
  LiveTranslation.prototype.onForecast = (phase, start, end) => {
    run.forecasts.push({phase, start, end, at:now()});
  };
  const originalFetch = window.fetch;
  window.fetch = async (url, options) => {
    if (!String(url).endsWith("/text/translations")) return originalFetch(url, options);
    const entry = {at:now(), ...JSON.parse(options.body)};
    run.mt.push(entry);
    try {
      const res = await originalFetch(url, options);
      entry.status = res.status;
      return res;
    } catch (e) {
      entry.status = e.name;
      throw e;
    } finally {
      entry.end = now();
    }
  };

  const due = new Map();
  const packet = Results.prototype.packet, update = Results.prototype.update;
  Results.prototype.packet = function(samples, captured, sent) {
    const rms = packet.call(this, samples, captured, sent);
    run.start ??= captured;
    run.packets++;
    const end = this.samples / 16;
    due.set(end, captured + samples.length / 16);
    run.elapsed = end;
    const target = changesAt[end];
    if (target) {
      run.switches.push({at:now(), end, target});
      $("target").value = target;
      $("target").dispatchEvent(new Event("change"));
    }
    return rms;
  };
  Results.prototype.update = function(event, at) {
    const ret = update.call(this, event, at);
    if (event.speaker) {
      const {index, start_ms, source_start, compute_ms} = event.speaker;
      (run.speakers ??= []).push({index, start_ms, source_start, compute_ms, end:event.end_ms, at});
    }
    if (this.onset) run.onset ??= this.onset.at;
    if (event.compute_ms != null) {
      run.rounds.push({end:event.end_ms, at, due:due.get(event.end_ms), compute:event.compute_ms, timing:event.timing, final:event.type === "final",
        stable:this.confirmed, preview:this.draft, segment:event.segment});
    }
    if (event.type === "done") {
      run.done = true;
      run.inputDone = at;
      run.final = this.confirmed;
      run.firstWord = this.first;
    }
    return ret;
  };
  const enable = SpeechPlayer.prototype.enable;
  let monitor;
  SpeechPlayer.prototype.enable = async function() {
    await enable.call(this);
    // Measure when the render thread actually processes sound. The probe has
    // a silent output and detaches after two consecutive non-silent windows.
    const code = `registerProcessor("first-sound", class extends AudioWorkletProcessor {
      n = 0; energy = 0; previous = false;
      process([channels]) {
        if (this.found) return false;
        if (!channels.length) return true;
        for (let i = 0; i < channels[0].length; i++) {
          let v = 0;
          for (const channel of channels) v += channel[i] / channels.length;
          this.energy += v * v;
          if (++this.n < Math.round(sampleRate / 100)) continue;
          const loud = this.energy / this.n > 10 ** (-48 / 10);
          if (loud && this.previous) {
            this.found = true;
            this.port.postMessage((currentFrame + i + 1 - 2 * this.n) / sampleRate);
            return false;
          }
          this.previous = loud;
          this.n = this.energy = 0;
        }
        return true;
      }
    })`;
    const url = URL.createObjectURL(new Blob([code], {type:"text/javascript"}));
    try { await this.context.audioWorklet.addModule(url); }
    finally { URL.revokeObjectURL(url); }
    monitor = new AudioWorkletNode(this.context, "first-sound");
    monitor.connect(this.context.destination);
    monitor.port.onmessage = e => {
      if (!monitor) return;
      run.render = {detected:now(), onset:now() + (e.data - this.context.currentTime) * 1000};
      monitor.port.onmessage = null;
      monitor.disconnect();
      monitor = null;
    };
  };
  const enqueue = SpeechPlayer.prototype.enqueue;
  const switchLanguage = SpeechPlayer.prototype.switchLanguage;
  if (switchLanguage) SpeechPlayer.prototype.switchLanguage = function() {
    const result = switchLanguage.call(this);
    Object.assign(run.switches.at(-1), result);
    return result;
  };
  const prepare = SpeechPlayer.prototype.prepare;
  run.preparations = [];
  if (prepare) SpeechPlayer.prototype.prepare = function(span, signal, question) {
    const prior = this.prepared;
    const at = now();
    prepare.call(this, span, signal, question);
    if (this.prepared && this.prepared !== prior) {
      run.preparations.push({start:span.start,end:span.end,at,question});
    }
  };
  const schedule = SpeechPlayer.prototype.schedule;
  window.rawBlocks = [];
  SpeechPlayer.prototype.enqueue = function(span) {
    if (!window.player) {
      window.player = this;
      const report = this.report;
      this.report = event => {
        run.speech.push(event);
        report(event);
      };
    }
    (run.commits ??= []).push({...span, at:now()});
    return enqueue.call(this, span);
  };
  SpeechPlayer.prototype.schedule = function(block) {
    const at = now(), lead = schedule.call(this, block);
    const {frames, rate, channels, data, source, speed, rawFrames} = block;
    const node = Array.from(this.nodes).at(-1);
    if (monitor) node.connect(monitor);
    const record = {at, lead, frames, rate, channels, source, speed, rawFrames, warm:!!block.warm};
    record.audioEnd = this.until;
    const clock = this.context;
    node.addEventListener("ended", () => {
      record.ended = now();
      record.endedClock = clock.currentTime;
    });
    run.blocks.push(record);
    window.rawBlocks.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    return lead;
  };
}

async function main() {
  fs.mkdirSync(dir, {recursive:true});
  const serverLog = path.join(dir, "server.log");
  const log = fs.openSync(serverLog, "w");
  const server = spawn(".venv/bin/voxstreamkit", args, {stdio:["ignore", log, log]});
  fs.closeSync(log);
  let browser;
  try {
    let info;
    for (let i = 0; i < 300 && server.exitCode == null; i++) {
      await delay(500);
      try { info = await health(); break; } catch {}
    }
    assert(info && server.exitCode == null, "Local startup failed. Check server.log");
    assert.equal(Boolean(info.tts), Boolean(model));
    assert.equal(Boolean(info.tts?.follow_voice), Boolean(speakerModel));
    assert.equal(info.experimental_mt_scheduling, experimental);
    if (model) {
      assert.equal(info.tts.low_memory, lowMemory);
      const resident = fs.existsSync(path.join(model, "MOSS-TTS-Nano-100M-ONNX", "voxstreamkit_global.onnx"));
      assert.equal(!!info.tts.resident, resident);
      if (resident) assert.equal(info.tts.frame_overlap, Number(threads) > 1);
    }
    assert.equal(info.active_sessions, 0);
    console.log("ready", server.pid, info.tts?.backend || "ASR + MT", new Date());
    browser = await chromium.launch({channel:"chrome", headless:true, args:[
      "--mute-audio", "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
    ]});
    if (pairs || runs > 1) {
      const modes = pairs ? ["switch", "en"] : [process.env.VOX_BENCH_ENGLISH_ONLY === "1" ? "en" : "switch"];
      for (let i = 1; i <= (pairs || runs); i++) {
        for (const mode of modes) {
          const folder = path.join(dir, mode + "-" + i);
          fs.mkdirSync(folder, {recursive:true});
          const offset = fs.statSync(serverLog).size;
          try {
            const state = await health();
            assert.equal(state.active_sessions, 0);
            await replay(browser, server, state, folder, mode === "en");
          } finally {
            fs.writeFileSync(path.join(folder, "server.log"), fs.readFileSync(serverLog).subarray(offset));
          }
        }
      }
    } else await replay(browser, server, info, dir, process.env.VOX_BENCH_ENGLISH_ONLY === "1");
    assert(!fs.readFileSync(serverLog, "utf8").includes("ERROR:"));
  } finally {
    await browser?.close();
    if (server.exitCode == null) server.kill("SIGINT");
  }
}

async function replay(browser, server, info, folder, englishOnly) {
  const file = name => path.join(folder, name);
  const save = (name, obj) => fs.writeFileSync(file(name), JSON.stringify(obj));
  const page = await browser.newPage({viewport:{width:1440,height:900}});
  let sampler;
  try {
    const errors = [];
    page.on("pageerror", e => errors.push(String(e)));
    await page.route("**/demo/sample.wav", r => r.fulfill({
      ...(exact ? {body:exact.body} : {path:input}), contentType:"audio/wav",
    }));
    await page.goto(url);
    await page.waitForSelector("#service[data-state=ok]");
    if (exact) {
      const decoded = await page.evaluate(async () => {
        const {pcm16} = await import("./demo/session.mjs");
        const raw = await (await fetch("./demo/sample.wav")).arrayBuffer();
        const ctx = new OfflineAudioContext(1, 1, 16000);
        const digest = await crypto.subtle.digest("SHA-256", pcm16(await ctx.decodeAudioData(raw)));
        return Array.from(new Uint8Array(digest), v => v.toString(16).padStart(2, "0")).join("");
      });
      assert.equal(decoded, exact.sha256, "Browser failed to decode exact PCM");
      console.log("verified browser input", decoded);
    }
    await page.selectOption("#target", englishOnly ? "en" : initial);
    if (speakerModel) {
      await page.click("#settings");
      await page.selectOption("#followVoice", "1");
      await page.click("#options .primary");
    }
    await page.evaluate(instrument, englishOnly ? {} : schedule);
    if (model) {
      await page.click("#speak");
      await page.waitForSelector('#speak[aria-pressed="true"]');
      await page.selectOption("#playMode", playback);
    }
    const mem = [];
    sampler = spawn(".venv/bin/python", [path.join(__dirname,"tts_memory.py"), server.pid],
      {stdio:["ignore", "pipe", "inherit"]});
    createInterface({input:sampler.stdout}).on("line", line => mem.push(JSON.parse(line)));
    await delay(350);
    assert(mem[0]?.rows.length >= 2, "Check access to macOS process memory counters");
    console.log("initial RSS and footprint (KiB)", mem[0]);
    await page.click("#example");
    // A continuous source can end long before normal-speed playback does.
    const until = Date.now() + 540000;
    while (true) {
      await delay(1000);
      const status = await page.evaluate(() => ({
        time:run.elapsed, n:run.rounds.length, count:run.speech.length,
        status:document.getElementById("translationStatus").textContent,
        state:document.getElementById("state").textContent,
        busy:!!window.player?.running || !!window.player?.nodes.size, done:run.done,
        pending:window.player?.queue.length, last:run.commits?.at(-1)?.end,
        remaining:window.player?.remaining,
        render:run.render && run.render.onset - run.start,
        tail:window.player?.context ? player.until - player.context.currentTime : 0,
      }));
      save("status.json", status);
      if (status.done && status.state === "转写完成") {
        assert.equal(status.status, "已同步");
        assert(!status.busy);
        break;
      }
      if (Date.now() > until || status.state === "转写中断") throw new Error(JSON.stringify(status));
    }
    sampler.kill();
    const run = await page.evaluate(async () => {
      const run = window.run;
      run.epoch = performance.timeOrigin;
      run.translation = document.getElementById("translation").textContent;
      run.inputPcm = await window.inputDigest();
      return run;
    });
    save("run.json", {...run, playback, mem, info, args, errors, serverPid:server.pid, endInfo:await health()});
    assert.equal(run.inputPcm.packets, run.packets);
    assert.equal(run.inputPcm.samples, run.elapsed * 16);
    if (exact) assert.equal(run.inputPcm.sha256, exact.sha256, "ASR input differs from original WAV");
    assert.equal(run.completed.translation, "已同步");
    assert.equal(run.completed.queued + run.completed.nodes, 0);
    assert(run.completed.at >= run.inputDone);
    assert(run.mt.every(m => m.end <= run.completed.at || m.status === "AbortError"));
    if (model) {
      const fd = fs.openSync(file("speech.pcm"), "w");
      try {
        for (let i = 0; i < run.blocks.length; i += 60) {
          const bytes = await page.evaluate(start => {
            let raw = "";
            for (const part of rawBlocks.slice(start, start + 60)) {
              for (let j = 0; j < part.length; j += 8192) {
                raw += String.fromCharCode(...part.subarray(j, j + 8192));
              }
            }
            return btoa(raw);
          }, i);
          fs.writeSync(fd, Buffer.from(bytes, "base64"));
        }
      } finally {
        fs.closeSync(fd);
      }
      const tail = await page.evaluate(() => player.until - player.context.currentTime);
      if (tail > 0) await delay(Math.ceil(1000 * tail) + 200);
    }
    await page.screenshot({path:file("final.png")});
    assert.deepEqual(errors, []);
    const ends = Array.from({length:Math.floor(run.packets/10)}, (_, i) => (i+1)*200);
    if (run.rounds.length > ends.length && run.rounds.at(-1).final) ends.push(run.elapsed);
    assert.deepEqual(run.rounds.map(r => r.end), ends);
    assert(!run.speech.some(e => e.phase === "error"));
    if (model && playback === "natural") {
      assert(run.blocks.every(b => b.speed === 1 && b.frames === b.rawFrames));
      assert(run.mt.every(m => m.speech_budget == null));
      assert(run.speech.every(e => !e.trimmed));
    }
    if (model) assert(run.blocks.length > 0);
    console.log("done", folder, run.packets, run.rounds.length, run.mt.length, run.blocks.length, new Date());
  } finally {
    if (sampler && sampler.exitCode == null && !sampler.killed) sampler.kill();
    await page.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
