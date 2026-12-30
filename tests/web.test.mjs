import {test} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {Results, pcm16, sse, wav} from "../src/voxstreamkit/web/session.mjs";
import {LiveTranslation, nextSpan} from "../src/voxstreamkit/web/translation.mjs";

function begin(mode) {
  const session = new Results(mode);
  session.requestAt = 700;
  session.update({type:"ready",commit_ms:1000}, 1000);
  return session;
}

function update(end, text, stable = "", segment = 0, final = false, compute = 42) {
  return {type:final ? "final" : "partial", segment, text, stable_text:stable, end_ms:end, compute_ms:compute};
}

const quiet = new Int16Array(320);
const speech = new Int16Array(320).fill(1000);

test("live latency starts at speech, ignores silence guesses and measures packet lag", () => {
  const run = begin("mic");
  for (let i = 0; i < 20; i++) run.packet(quiet, 1000+i*20, 1020+i*20);
  run.update(update(200,"嗯"), 1250);
  run.packet(speech,1400,1420);
  run.packet(speech,1420,1440);
  run.update(update(400,"嗯。"), 1480);
  assert.equal(run.first, null);
  for (let i = 2; i < 10; i++) run.packet(speech, 1400+i*20, 1420+i*20);
  run.update(update(600,"你好"), 1664);
  assert.equal(run.first,264);
  assert.equal(run.rounds[2].lag,64);
  assert.equal(run.firstConfirmed,null);
  assert.equal(run.sent.size,1);
  run.update(update(1000,"你好！","你"),2050);
  assert.equal(run.firstConfirmed,650);
  assert.equal(run.rounds[3].phase,"确认检查");
});

test("an isolated loud frame cannot start the timer, a second one confirms a fast reply", () => {
  const run = begin("example");
  run.packet(speech,1180,1200);
  run.update(update(200,"嗯"),1210);
  run.packet(quiet,1200,1220);
  assert.equal(run.first,null);
  for (let i=0; i<8; i++) run.packet(quiet,1220+i*20,1240+i*20);
  run.packet(speech,1380,1400);
  run.update(update(400,"这"),1410);
  assert.equal(run.first,null);
  run.packet(speech,1400,1420);
  assert.equal(run.first,30);
});

test("SSE includes upload time, replaces drafts and counts only inference rounds", () => {
  const run = begin("file");
  run.update(update(200,"…"),1010);
  run.update(update(400,"哈啰","哈"),1063);
  run.update(update(600,"哈喽","哈"),1080);
  assert.equal(run.first,363);
  assert.equal(run.rounds[1].lag,53);
  assert.equal(run.draft,"喽");
  run.update(update(600,"哈喽","哈喽",0,true,null),1090);
  run.update(update(680,"世界","世界",1,true,14),1100);
  run.update({type:"done",duration_ms:680},1105);
  assert.equal(run.confirmed,"哈喽世界");
  assert.equal(run.draft,"");
  assert.equal(run.rounds.length,4);
  assert.equal(run.total,140);
  assert.throws(()=>run.update({type:"error",detail:"busy"},1110),/busy/);
});

test("SSE accepts split UTF-8, CRLF and multiple events in one read", async () => {
  const body = new TextEncoder().encode('event: partial\r\ndata: {"text":"语音"}\r\n\r\ndata: {"type":"done"}\n\n');
  for (const step of [1, 5, body.length]) {
    const stream = new ReadableStream({start(controller) {
      for (let i=0;i<body.length;i+=step) controller.enqueue(body.slice(i,i+step));
      controller.close();
    }});
    const output = [];
    for await (const event of sse(stream)) output.push(event);
    assert.deepEqual(output,[{text:"语音"},{type:"done"}]);
  }
});

test("file conversion mixes channels and writes a mono PCM16LE WAV", async () => {
  const pcm = pcm16({length:3, numberOfChannels:2, getChannelData:i=>[[1,1,-1],[1,-1,-1]][i]});
  const view = new DataView(await wav(pcm).arrayBuffer());
  assert.equal(view.byteLength,50);
  assert.equal(view.getUint16(22,true),1);
  assert.equal(view.getUint32(24,true),16000);
  assert.equal(view.getUint32(40,true),6);
  assert.deepEqual([44,46,48].map(i=>view.getInt16(i,true)),[32767,0,-32768]);
});

test("microphone batches 128-frame blocks into 20 ms packets and flushes the tail", () => {
  const output = [];
  let capture;
  const context = {
    AudioWorkletProcessor:class {port={postMessage:msg=>output.push(msg)}},
    registerProcessor:(_,Processor)=>{capture=new Processor()},
    currentFrame:0, sampleRate:16000,
  };
  const file = new URL("../src/voxstreamkit/web/capture.js",import.meta.url);
  runInNewContext(readFileSync(file,"utf8"),context);
  for (let i=0;i<6;i++) {
    context.currentFrame=i*128;
    capture.process([[new Float32Array(128).fill(.5)]]);
  }
  capture.port.onmessage();
  assert.deepEqual(output.slice(0,3).map(x=>x.pcm.length),[320,320,128]);
  assert.deepEqual(output.slice(0,3).map(x=>x.start),[0,.02,.04]);
  assert.equal(output[2].pcm[127],16384);
  assert.equal(output[3].finished,true);
  assert.equal(capture.process([]),false);
});

test("translation follows confirmations and never retranslates completed sentences", async () => {
  const results = begin("mic"), requests = [];
  const mt = new LiveTranslation(() => {}, async text => { requests.push(text); return text; });
  mt.reset("en");
  for (const [i, event] of [
    update(200,"预览"), update(1000,"你好。草","你好。"), update(1200,"你好。改","你好。"),
    update(2000,"你好。新预览","你好。新"), update(2400,"你好。新句！","",0,true,null),
    update(2600,"继续","继续",1), {type:"done",duration_ms:2600},
  ].entries()) {
    results.update(event, 1100 + i*200);
    await mt.update(results.confirmed, event.type === "done");
  }
  assert.deepEqual(requests, ["你好。","新句！","继续"]);
  assert.equal(mt.text, "你好。 新句！ 继续");
  assert.equal(results.rounds.length, 5);
});

test("slow translation coalesces pending updates and drains the final suffix", async () => {
  const requests = [], states = [];
  let release;
  const mt = new LiveTranslation(state => states.push(state), text => {
    requests.push(text);
    if (requests.length === 1) return new Promise(resolve => { release = resolve; });
    return text;
  });
  mt.reset("ja");
  const first = mt.update("今天是个");
  mt.update("今天是个好");
  mt.update("今天是个好日子。后");
  mt.update("今天是个好日子。后天见！", true);
  assert.deepEqual(requests, ["今天是个"]);
  release("旧");
  await first;
  assert.deepEqual(requests, ["今天是个","今天是个好日子。","后天见！"]);
  assert.equal(states.at(-1).text, "今天是个好日子。后天见！");
  assert.equal(states.at(-1).pending, false);
});

test("switching language, clearing or revising the source invalidates late replies", async () => {
  const pending = [], states = [];
  const mt = new LiveTranslation(state => states.push(state), (text, lang, signal) =>
    new Promise(resolve => pending.push({text, lang, signal, resolve})));
  mt.reset("en");
  const original = mt.update("原来的旧文");
  mt.reset("fr");
  const switched = mt.update("原来的旧文");
  const revised = mt.update("修订的新文");
  assert.equal(pending[2].lang, "fr");
  assert.equal(pending[0].signal.aborted && pending[1].signal.aborted, true);
  pending[2].resolve("Nouveau");
  pending[1].resolve("Ancien");
  pending[0].resolve("Old");
  await Promise.all([original,switched,revised]);
  assert.equal(states.at(-1).text, "Nouveau");
  const last = mt.update("修订的新文本");
  mt.reset("");
  pending[3].resolve("Ancien");
  await last;
  await mt.update("禁用");
  assert.equal(states.at(-1).text, "");
  assert.equal(pending.length, 4);
});

test("a translation error preserves the prefix and retry only requests the missing span", async () => {
  const requests = [], states = [];
  const mt = new LiveTranslation(state => states.push(state), text => {
    requests.push(text);
    if (requests.length === 2) throw new Error("busy");
    return text;
  });
  mt.reset("zh");
  await mt.update("第一句。第二句。");
  assert.equal(states.at(-1).failed,true);
  assert.equal(mt.text,"第一句。");
  await mt.run();
  assert.equal(mt.text,"第一句。第二句。");
  assert.deepEqual(requests,["第一句。","第二句。","第二句。"]);
});

test("spans keep decimal numbers intact and bound unpunctuated Unicode input", () => {
  assert.equal(nextSpan("Pi is 3.14. Next").span, "Pi is 3.14.");
  const long = "𠮷".repeat(400);
  assert.deepEqual(nextSpan(long), {span:"𠮷".repeat(96),sealed:true});
  assert.equal(nextSpan("测试".repeat(24)+"，还在继续").span, "测试".repeat(24)+"，");
});

test("short fragments wait for context, final flush always translates even one character", async () => {
  const states = [], calls = [];
  const mt = new LiveTranslation(state => states.push(state), async text => {
    calls.push(text);
    return text;
  });
  mt.reset("en");
  await mt.update("這並");
  assert.equal(states.at(-1).waiting, true);
  await mt.update("這並不是");
  assert.equal(states.at(-1).draft, true);
  await mt.update("這並不是", true);
  assert.ok(!states.at(-1).draft);
  mt.reset();
  await mt.update("好");
  await mt.update("好", true);
  mt.reset();
  await mt.update("好！");
  assert.deepEqual(calls, ["這並不是","好","好！"]);
});

test("a switch starts at the tail, yields between history requests and restores source order", async () => {
  const states = [], calls = [];
  let release;
  const mt = new LiveTranslation(s => states.push(s), (text, lang) => {
    calls.push([lang, text]);
    if (text === "第二。" && lang === "ja") return new Promise(r => {release = r});
    return lang + text;
  });
  mt.reset("en");
  await mt.update("第一。第二。");
  const run = mt.switchTarget("ja", "第一。第二。第三。", false);
  await Promise.resolve();
  assert.deepEqual(calls.slice(2), [["ja", "第三。"], ["ja", "第二。"]]);
  assert.equal(states.at(-1).text, "ja第三。");
  assert.equal(states.at(-1).history, 2);
  assert.equal(states.at(-1).pending, false);
  mt.update("第一。第二。第三。第四。", true);
  release("ja第二。");
  await run;
  assert.deepEqual(calls.slice(-2), [["ja", "第四。"], ["ja", "第一。"]]);
  assert.equal(mt.text, "ja第一。ja第二。ja第三。ja第四。");
  assert.equal(states.at(-1).history, 0);
  await mt.switchTarget("en");
  assert.deepEqual(calls.slice(6), [["en", "第四。"], ["en", "第三。"]]);
  assert.equal(mt.text, "en第一。 en第二。 en第三。 en第四。");
  assert.ok(states.some(s => s.text === "en第一。 en第二。\n…\nen第四。"));
  await mt.switchTarget("ja");
  assert.equal(calls.length, 8);
  mt.reset("ja");
  await mt.update("第一。");
  assert.equal(calls.length, 9);
});

test("a late background completion cannot change languages or survive a correction", async () => {
  const calls = [];
  let release, oldSignal;
  const mt = new LiveTranslation(() => {}, (text, lang, signal) => {
    calls.push([lang, text]);
    if (lang === "fr" && text === "原文。" && !oldSignal) {
      oldSignal = signal;
      return new Promise(r => {release = r});
    }
    return lang + text;
  });
  const old = mt.switchTarget("fr", "原文。原稿。好", false);
  await Promise.resolve();
  assert.deepEqual(calls, [["fr", "原稿。"], ["fr", "原文。"]]);
  await mt.switchTarget("en");
  assert.equal(oldSignal.aborted, true);
  release("错误");
  await old;
  await mt.update("原文。改了。", true);
  assert.equal(mt.text, "en原文。 en改了。");
  assert.deepEqual(calls.slice(2), [["en", "原稿。"], ["en", "原文。"], ["en", "改了。"]]);
  await mt.switchTarget("fr");
  assert.equal(mt.text, "fr原文。 fr改了。");
});

test("only unfinished revisions can reuse a draft and final rechecks the same source", async () => {
  const calls = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft) => {
    calls.push({text, lang, draft});
    return draft ? "猜测" : lang + text;
  });
  mt.useDrafts = true;
  mt.reset("en");
  await mt.update("今年的天");
  await mt.update("今年的天气");
  assert.equal(calls.at(-1).draft, "en今年的天");
  assert.equal(mt.text, "猜测");
  await mt.update("今年的天气", true);
  assert.equal(calls.at(-1).draft, undefined);
  assert.equal(mt.text, "en今年的天气");
  await mt.switchTarget("ja", "今年的天气很好", false);
  assert.equal(calls.at(-1).draft, undefined);
  await mt.update("今年的天气很好。");
  assert.equal(calls.at(-1).draft, undefined);
  assert.equal(mt.text, "ja今年的天气很好。");
});

test("backfill errors do not block live updates and only holes are retried", async () => {
  const calls = [], states = [];
  const mt = new LiveTranslation(state => states.push(state), text => {
    calls.push(text);
    if (text === "老句。" && calls.length === 2) throw new Error("failed");
    return text;
  });
  await mt.switchTarget("ja", "老句。新句。", false);
  assert.equal(states.at(-1).failed, true);
  assert.equal(states.at(-1).history, 1);
  await mt.update("老句。新句。又一行。");
  assert.deepEqual(calls, ["新句。","老句。","又一行。","老句。"]);
  assert.equal(mt.text, "老句。新句。又一行。");
  assert.equal(states.at(-1).failed, false);
});
