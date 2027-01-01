// Measure from a forced translation error through the real browser playback queue.
// Run from the repository root with the local M4 service enabled. See ECHO.md.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {spawn} = require("node:child_process");
const {createInterface} = require("node:readline");
const {chromium} = require("playwright-core");

const [output, repeat = "5", model] = process.argv.slice(2);
const rounds = Number(repeat);
const url = "http://127.0.0.1:" + Number(process.env.VOX_BENCH_PORT ?? 8051);
assert(output && Number.isSafeInteger(rounds) && rounds > 0,
  "Usage: node benchmarks/retry_playback.cjs FILE.jsonl [ROUNDS] [MODEL]");

async function setup(page) {
  await page.goto(url);
  await page.waitForSelector("#service[data-state=ok]", {timeout:15000});
  await page.evaluate(async () => {
    const {SpeechPlayer} = await import("/demo/speech.mjs");
    window.player = new SpeechPlayer(e => {
      if (e.phase === "error") throw Error("TTS failure");
      if (e.phase === "first") row.ttfp = e.at - e.committed;
      if (e.phase === "buffered") row.reserve = e.reserve;
      if (e.phase === "scheduled") {
        row.first = performance.timeOrigin + e.at + e.lead;
        row.lead = e.lead;
      }
      if (e.phase === "end") {
        row.seconds = e.seconds;
        row.maxPacketGap = e.maxPacketGap;
      }
    }, {natural:true});
    const schedule = player.schedule;
    player.schedule = function(block) {
      const lead = schedule.call(this, block);
      const at = this.until - block.frames / block.rate;
      if (block.speed !== 1 || block.frames !== block.rawFrames) throw Error("Tempo or trim changed");
      if (row.until != null) row.gap = Math.max(row.gap, 1000 * (at - row.until));
      row.frames += block.frames;
      row.rate = block.rate;
      row.until = this.until;
      return lead;
    };
    await player.enable();
  });
}

async function play(page, r) {
  const enqueued = await page.evaluate(r => {
    if (player.busy) throw Error("Previous playback still active");
    window.row = {frames:0, gap:0};
    const now = performance.timeOrigin + performance.now();
    player.enqueue({text:r.translation, language:"en", start:0, end:r.source.length});
    return now;
  }, r);
  await page.waitForFunction(() => row.first && !player.busy, null, {timeout:20000});
  Object.assign(r, await page.evaluate(() => row));
  r.handoff_ms = enqueued - r.returned_at;
  r.enqueue_to_start = r.first - enqueued;
  r.repair_to_start = r.first - r.returned_at + r.ms;
  assert(r.handoff_ms >= -2 && r.repair_to_start >= r.ms, "Clock discontinuity");
  assert(Math.abs(r.seconds - r.frames / r.rate) < 0.0001, "Missing PCM");
  fs.appendFileSync(output, JSON.stringify(r) + "\n");
  console.log(r.round, r.case, r.ms, r.repair_to_start.toFixed(1), r.gap.toFixed(2), r.translation);
  return r.repair_to_start;
}

async function main() {
  const health = await fetch(url + "/health");
  assert(health.ok, "Start the local TTS service first");
  fs.mkdirSync(path.dirname(output), {recursive:true});
  fs.writeFileSync(output, "", {flag:"wx"});
  const args = ["-m", "benchmarks.translation_retry", "--playback"];
  if (model) args.push("--model", model);
  const proc = spawn(process.env.PYTHON || "python", args, {stdio:["pipe", "pipe", "inherit"]});
  const exited = new Promise((resolve, reject) => {
    proc.on("error", reject);
    proc.on("exit", resolve);
  });
  const lines = createInterface({input:proc.stdout})[Symbol.asyncIterator]();
  async function receive() {
    const {done, value} = await lines.next();
    assert(!done, "Translation worker exited early");
    return JSON.parse(value);
  }
  let browser;
  const errors = [];
  try {
    const {cases, warmup_ms} = await receive();
    console.log("Repair warmup ms", warmup_ms);
    assert(cases > 0);
    browser = await chromium.launch({channel:"chrome", headless:true, ignoreDefaultArgs:["--mute-audio"],
      args:["--disable-audio-output", "--autoplay-policy=no-user-gesture-required",
        "--disable-background-timer-throttling"]});
    for (let round = 1; round <= rounds; round++) {
      const page = await browser.newPage();
      page.on("pageerror", e => errors.push(e.message));
      await setup(page);
      const times = [];
      for (let index = 0; index < cases; index++) {
        proc.stdin.write(index + "\n");
        const r = await receive();
        assert.equal(r.case, index + 1);
        times.push(await play(page, {...r, round}));
        assert.deepEqual(errors, []);
      }
      times.sort((a,b) => a-b);
      console.log("P95 ms", times[Math.ceil(0.95 * times.length) - 1].toFixed(1));
      await page.evaluate(() => player.disable());
      await page.close();
    }
  } finally {
    proc.stdin.end();
    if (browser) await browser.close();
    assert.equal(await exited, 0, "Translation worker failed");
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
