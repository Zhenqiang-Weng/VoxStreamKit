import {test} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {Results, pcm16, sse, waitForOutput, wav} from "../src/voxstreamkit/web/session.mjs";
import {LiveTranslation, nextSpan} from "../src/voxstreamkit/web/translation.mjs";
import {readPCM, SpeechPlayer, speechPlan, spokenText, targetTempo} from "../src/voxstreamkit/web/speech.mjs";
import {MAX_TEMPO, PCMWindows, Tempo} from "../src/voxstreamkit/web/tempo.mjs";
import {openCapture} from "../src/voxstreamkit/web/capture.mjs";
import {constraints, dbfs, routeOutput} from "../src/voxstreamkit/web/devices.mjs";

function adaptivePlayer(report) {
  return new SpeechPlayer(report, {natural:false});
}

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
  context.currentFrame+=128;
  capture.process([[]], [[new Float32Array(128)]]);
  capture.port.onmessage();
  assert.deepEqual(output.slice(0,3).map(x=>x.pcm.length),[320,320,256]);
  assert.deepEqual(output.slice(0,3).map(x=>x.start),[0,.02,.04]);
  assert.equal(output[2].pcm[127],16384);
  assert.ok(output[2].pcm.slice(128).every(v=>v===0));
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

test("speech commits each new closed sentence once, excluding drafts and backfill", async () => {
  const spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft) => draft ? "draft" : lang + text);
  mt.onCommit = span => spoken.push(span.text);
  mt.useDrafts = true;
  mt.reset("en");
  await mt.update("第一句话");
  await mt.update("第一句话的后半段");
  assert.deepEqual(spoken, []);
  await mt.update("第一句话的后半段。第二句。第三");
  await mt.switchTarget("ja");
  await mt.update("第一句话的后半段。第二句。第三句话");
  await mt.update("第一句话的后半段。第二句。第三句话结尾");
  mt.publish();
  assert.deepEqual(spoken, ["en第一句话的后半段。", "en第二句。"]);
  await mt.update(mt.source, true);
  await mt.switchTarget("en");
  assert.deepEqual(spoken, ["en第一句话的后半段。", "en第二句。", "ja第三句话结尾"]);
});

function pcmResponse(parts) {
  return new Response(new ReadableStream({start(controller) {
    for (const part of parts) controller.enqueue(new Uint8Array(part));
    controller.close();
  }}), {headers:{"X-Channels":"2", "X-Sample-Rate":"48000", "X-Audio-Encoding":"pcm_s16le"}});
}

test("only speech mode seals confirmed clauses early and never reads a draft or history", async () => {
  const first = "我们讨论注意力机制，";
  const second = "人们会优先关注醒目的红色杯子，";
  const third = "然后再看书";
  assert.equal(nextSpan(first).sealed, false);
  assert.equal(nextSpan("啊，", true, true).sealed, false);
  assert.equal(nextSpan("这是包含数字的一个长例子，", true).sealed, true);
  assert.equal(nextSpan("The figure is more than 1,000 people", true, true).sealed, false);
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft) => draft ? "draft" : lang + text);
  const spoken = [];
  mt.onCommit = span => spoken.push(span);
  mt.spoken = mt.useDrafts = true;
  mt.reset("en");
  await mt.update("我们讨论注意");
  await mt.update(first.slice(0, -1));
  assert.deepEqual(spoken, []);
  await mt.update(first);
  assert.equal(spoken[0].text, "en" + first);
  await mt.update(first + second + third);
  await mt.switchTarget("ja");
  await mt.update(mt.source, true);
  await mt.switchTarget("en");
  assert.deepEqual(spoken.map(s => s.text), ["en" + first, "en" + second, "ja" + third]);
  assert.equal(spoken.map(s => mt.source.slice(s.start, s.end)).join(""), mt.source);
});

test("packet windows retain every channel and flush a partial final frame group", () => {
  const windows = new PCMWindows();
  const pcm = Int16Array.from({length:2800}, (_, i) => i);
  const blocks = [];
  for (const [start, frames] of [[0, 50], [50, 1350]]) {
    const data = new DataView(pcm.buffer, start * 4, frames * 4);
    blocks.push(...windows.push({data, rate:8000, channels:2, frames}));
  }
  blocks.push(windows.take());
  assert.equal(windows.take(), undefined);
  assert.deepEqual(blocks.map(b => b.frames), [640, 640, 120]);
  assert.deepEqual(blocks.flatMap(b => [...new Int16Array(b.data.buffer, 0, b.frames * 2)]), [...pcm]);
});

test("an open dependent clause waits for its object and TTS punctuation keeps words and numbers", () => {
  const stem = "这种本能的行为也会被叫做啊，";
  assert.equal(nextSpan(stem, true).sealed, false);
  assert.equal(nextSpan(stem + "不随意注意。", true).sealed, true);
  assert.equal(spokenText("It’s 3.5, not 5…", "en"), "It's 3.5, not 5.");
  assert.equal(spokenText("なぜですか？", "ja"), "なぜですか？");
  assert.equal(spokenText("それでも、", "ja"), "それでも.");
  assert.equal(spokenText("それでも。", "ja"), "それでも。");
});

test("a late response for a longer caption cannot seal a shorter speech clause", async () => {
  const spoken = [];
  let release;
  const mt = new LiveTranslation(() => {}, text => {
    if (!release) return new Promise(resolve => {release = resolve;});
    return text;
  });
  mt.onCommit = span => spoken.push(span.text);
  mt.reset("en");
  const prefix = "这里先说第一部分，";
  const old = mt.update(prefix + "下面再讲");
  mt.spoken = true;
  mt.update(prefix + "下面再讲第二部分。");
  release("old");
  await old;
  assert.deepEqual(spoken, [prefix, "下面再讲第二部分。"]);
});

test("speech coalesces small draft updates and seals immediately when the clause closes", async () => {
  const calls = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft) => {
    calls.push([text, draft]);
    return text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.reset("en");
  await mt.update("先描述当天");
  await mt.update("先描述当天的天气");
  await mt.update("先描述当天的天气，");
  assert.deepEqual(calls, [["先描述当天", undefined], ["先描述当天的天气，", undefined]]);
});

test("active speech coalesces drafts but cannot delay a question or suppress the final phrase", async () => {
  const calls = [], spoken = [];
  const mt = new LiveTranslation(() => {}, text => { calls.push(text); return text; });
  mt.spoken = mt.useDrafts = true;
  mt.speechBusy = () => true;
  mt.onCommit = span => spoken.push(span.text);
  mt.reset("en");
  await mt.update("我们一起去看看");
  assert.deepEqual(calls, []);
  const body = "我们一起去看看图书馆里的那本书";
  await mt.update(body);
  await mt.update(body+"写了哪些内容");
  assert.deepEqual(calls, [body]);
  const full = body+"写了哪些内容。";
  await mt.update(full+"为什么？然后");
  assert.deepEqual(spoken, [full,"为什么？"]);
  assert.deepEqual(calls, [body,full,"为什么？"]);
  await mt.update(mt.source, true);
  assert.deepEqual(spoken, [full,"为什么？","然后"]);
});

test("paced history yields to live speech and a reset cancels delayed work", async () => {
  const calls = [], spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang) => {
    calls.push(text);
    return lang + text;
  });
  mt.spoken = true;
  mt.onCommit = s => spoken.push(s.text);
  await mt.switchTarget("ja", "旧句。当前句。", false);
  assert.deepEqual(calls, ["当前句。"]);
  assert.ok(mt.historyTimer);
  await mt.update("旧句。当前句。新句。");
  assert.deepEqual(calls, ["当前句。", "新句。"]);
  assert.deepEqual(spoken, ["ja新句。"]);
  await mt.update(mt.source, true);
  assert.equal(mt.text, "ja旧句。ja当前句。ja新句。");
  assert.deepEqual(spoken, ["ja新句。"]);
  mt.reset();
  assert.equal(mt.historyTimer, null);
});

test("history waits for the playback queue, but live commits and the final flush do not", async () => {
  const calls = [], spoken = [];
  const mt = new LiveTranslation(() => {}, text => {calls.push(text); return text;});
  mt.spoken = mt.useDrafts = true;
  mt.speechBusy = () => true;
  mt.onCommit = span => spoken.push(span.text);
  await mt.switchTarget("ja", "旧句。近句。");
  mt.historyAfter = 0;
  await mt.run();
  assert.deepEqual(calls, ["近句。"]);
  await mt.update(mt.source+"为什么？");
  assert.deepEqual(calls, ["近句。","为什么？"]);
  await mt.update(mt.source,true);
  assert.deepEqual(calls, ["近句。","为什么？","旧句。"]);
  assert.deepEqual(spoken, ["为什么？"]);
  mt.reset();
});

test("a live translation gets one exact sealed pair and never a draft or a backfill", async () => {
  const calls = [], spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context) => {
    calls.push({text, lang, context});
    return lang + text;
  });
  mt.onCommit = s => spoken.push(s);
  mt.spoken = mt.useDrafts = true;
  mt.reset("en");
  await mt.update("啊，先看这个杯子啊，");
  await mt.update(mt.source + "它是红色");
  await mt.update(mt.source + "的。");
  assert.equal(calls[0].context, undefined);
  assert.deepEqual(calls.at(-1).context, {text:"先看这个杯子，", translation:"en先看这个杯子，"});
  assert.equal(spoken[0].start, 0);
  assert.equal(spoken[0].end, "啊，先看这个杯子啊，".length);
  assert.equal(spoken[1].start, spoken[0].end);
  await mt.switchTarget("ja");
  await mt.update(mt.source + "然后看书。");
  assert.equal(calls.at(-1).context, undefined);
  await mt.update(mt.source + "这本很厚。");
  assert.deepEqual(calls.at(-1).context, {text:"然后看书。", translation:"ja然后看书。"});
  mt.reset();
});

test("caption-only context uses the unmodified source, and a correction drops the old pair", async () => {
  const calls = [];
  const mt = new LiveTranslation(() => {}, (text, language, signal, draft, context) => {
    calls.push({text, context});
    return "translated " + text;
  });
  mt.useContext = true;
  mt.reset("en");
  await mt.update("啊，第一句。第二句。");
  assert.deepEqual(calls.at(-1).context, {text:"啊，第一句。", translation:"translated 啊，第一句。"});
  await mt.update("修正了。另起一句。");
  assert.equal(calls.find(c => c.text === "另起一句。").context, undefined);
  await mt.update("修正了。另起一句。接着。再接着。");
  assert.equal(calls.at(-1).context.text, "接着。");
});

test("speech keeps source offsets and meaning when removing an isolated hesitation", async () => {
  const mt = new LiveTranslation(() => {}, text => text);
  mt.spoken = true;
  const spoken = [];
  mt.onCommit = s => spoken.push(s);
  mt.reset("en");
  await mt.update("就是说，不能拿走这三个杯子。嗯？", true);
  assert.deepEqual(spoken.map(s => s.text), ["不能拿走这三个杯子。", "嗯？"]);
  assert.equal(spoken.at(-1).end, mt.source.length);
});

test("a verified forecast for a long clause is private until punctuation and source match", async () => {
  const prefix = "我想在复杂的环境下找到", preview = "很值得关注的地方。";
  const calls = [], spoken = [], events = [];
  const mt = new LiveTranslation(() => {}, (text, target, signal, draft) => {
    calls.push([text, draft]);
    return "tr " + text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.onForecast = event => events.push(event);
  mt.onCommit = span => spoken.push(span.text);
  mt.reset("en");
  await mt.update(prefix);
  mt.update(prefix, false, preview);
  assert.equal(calls.length, 1);
  mt.update(prefix, false, preview + "后文");
  await Promise.resolve();
  assert.deepEqual(calls.at(-1), [prefix + preview, undefined]);
  assert.equal(mt.text, "tr " + prefix);
  assert.deepEqual(spoken, []);
  await mt.update(prefix + preview.slice(0, 3));
  await mt.update(prefix + preview);
  await mt.update(prefix + preview, true);
  assert.deepEqual(spoken, ["tr " + prefix + preview]);
  assert.deepEqual(events, ["start", "hit"]);
  assert.equal(calls.length, 2);
});

test("two matching previews can pretranslate a shorter clause awaiting only punctuation", async () => {
  const body = "我们今天可以一起去参观这座图书馆";
  const events = [], spoken = [], preparations = [];
  const mt = new LiveTranslation(() => {}, text => "tr " + text);
  mt.spoken = mt.useDrafts = true;
  mt.onForecast = event => events.push(event);
  mt.onCommit = span => spoken.push(span.text);
  mt.onPrepare = span => preparations.push(span);
  mt.reset("en");
  await mt.update(body.slice(0, 7), false, body.slice(7) + "，后文");
  assert.deepEqual(events, []);
  await mt.update(body, false, "，后文");
  assert.deepEqual(events, ["start"]);
  assert.deepEqual(spoken, []);
  assert.equal(preparations[0].text, "tr " + body + "，");
  await mt.update(body + "，");
  assert.deepEqual(events, ["start", "hit"]);
  assert.deepEqual(spoken, ["tr " + body + "，"]);
});

test("a forecast is discarded if the context no longer matches at confirmation", async () => {
  const last = "他们买了一个红杯子。", body = "他们今天可以一起去参观这座图书馆";
  const events = [], spoken = [];
  const mt = new LiveTranslation(() => {}, (text, target, signal, draft, context) =>
    (context?.translation ?? "") + text);
  mt.spoken = mt.useDrafts = true;
  mt.onForecast = event => events.push(event);
  mt.onCommit = span => spoken.push(span.text);
  mt.reset("en");
  await mt.update(last + body, false, "，");
  await mt.update(last + body, false, "，");
  await mt.update(last + body, false, "，");
  assert.deepEqual(events, ["start"]);
  mt.spans[0].replies.get("en").text = "updated";
  await mt.update(last + body + "，");
  assert.deepEqual(events, ["start"]);
  assert.deepEqual(spoken, [last, "updated" + body + "，"]);
});

test("predicting a joined connective never drops a confirmed comma", async () => {
  const prefix = "我们接下来仔细研究的就是说", end = "这几个例子，";
  for (const comma of ["", "，"]) {
    const spoken = [], events = [];
    const mt = new LiveTranslation(() => {}, text => text);
    mt.spoken = mt.useDrafts = true;
    mt.onForecast = phase => events.push(phase);
    mt.onCommit = span => spoken.push(span);
    mt.reset("en");
    await mt.update(prefix);
    await mt.update(prefix, false, "，"+end+"然后");
    await mt.update(prefix, false, "，"+end+"然后再");
    assert.deepEqual(events, ["start"]);
    const confirmed = prefix+comma+end;
    await mt.update(confirmed);
    assert.deepEqual(events, comma ? ["start"] : ["start","hit"]);
    assert.deepEqual(spoken.map(s => [s.text,s.end]), [[confirmed,confirmed.length]]);
  }
});

test("a hesitation or two matching following characters can support early translation", async () => {
  for (const [prefix,tail] of [["请大家先看这一张图片","啊，"],["我们今天一起去看看","图书馆里新增的作品，"]]) {
    const spoken = [], events = [];
    const mt = new LiveTranslation(() => {}, text => text);
    mt.spoken = mt.useDrafts = true;
    mt.onForecast = phase => events.push(phase);
    mt.onCommit = span => spoken.push(span);
    mt.reset("en");
    await mt.update(prefix);
    await mt.update(prefix, false, tail+"然后");
    await mt.update(prefix, false, tail+"然后再");
    assert.deepEqual(events, ["start"]);
    assert.deepEqual(spoken, []);
    await mt.update(prefix+tail);
    assert.deepEqual(events, ["start","hit"]);
    assert.equal(spoken[0].end, prefix.length+tail.length);
  }
});

test("verified speech uses the forecast's playback target without resubmitting after the queue drains", async () => {
  const body = "我们今天可以一起去参观这座图书馆";
  const calls = [], spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context, budget) => {
    calls.push({text, budget});
    return text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.planSpeech = () => speechPlan(body, "en", 2.1);
  mt.onCommit = span => spoken.push(span);
  mt.reset("en");
  await mt.update(body, false, "，下文");
  await mt.update(body, false, "，下文");
  assert.equal(calls[0].budget, undefined);
  assert.ok(calls[1].budget > 0);
  mt.planSpeech = () => undefined;
  await mt.update(body + "，");
  assert.equal(calls.length, 2);
  assert.equal(spoken[0].plan.budget, calls[1].budget);
  assert.equal(spoken[0].plan.backlogMs, 2100);
});

test("a stale forecast cannot replace a corrected ending or cross a language boundary", async () => {
  const prefix = "我们现在看到的是其中一个", preview = "容易分辨的红色杯子。";
  const spoken = [], pending = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal) => {
    if (text.endsWith(preview)) return new Promise(resolve => pending.push({signal, resolve}));
    return lang + text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.onCommit = span => spoken.push(span.text);
  for (const action of ["correct", "switch", "reset"]) {
    mt.reset("en");
    await mt.update(prefix);
    mt.update(prefix, false, preview);
    mt.update(prefix, false, preview);
    if (action === "correct") await mt.update(prefix + "容易分辨的蓝色杯子。");
    if (action === "switch") await mt.switchTarget("ja");
    if (action === "reset") mt.reset();
    assert.ok(pending.at(-1).signal.aborted);
    pending.at(-1).resolve("stale");
    await Promise.resolve();
    assert.ok(!mt.text.includes("stale"));
  }
  assert.deepEqual(spoken, ["en" + prefix + "容易分辨的蓝色杯子。"]);
});

test("failed early translation is retried normally when its source becomes confirmed", async () => {
  const prefix = "我们现在看到的是其中一个", preview = "容易分辨的红色杯子。";
  const spoken = [];
  let attempts = 0;
  const mt = new LiveTranslation(() => {}, text => {
    if (text.endsWith(preview) && !attempts++) throw new Error("temporary");
    return "ok";
  });
  mt.spoken = mt.useDrafts = true;
  mt.onCommit = span => spoken.push(span.text);
  mt.reset("en");
  await mt.update(prefix);
  mt.update(prefix, false, preview);
  mt.update(prefix, false, preview);
  await mt.update(prefix + preview);
  assert.deepEqual(spoken, ["ok"]);
  assert.equal(attempts, 2);
});

test("a confirmed phrase preempts outstanding history without replaying it", async () => {
  let finish, oldSignal;
  const spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal) => {
    if (text === "很久以前。" && !finish) {
      oldSignal = signal;
      return new Promise(resolve => {finish = resolve;});
    }
    return lang + text;
  });
  mt.spoken = true;
  mt.onCommit = s => spoken.push(s.text);
  await mt.switchTarget("en", "很久以前。上一句。", false);
  mt.historyAfter = 0;
  const old = mt.run();
  await mt.update(mt.source + "最新一句。");
  assert.ok(oldSignal.aborted);
  finish("过期结果");
  await old;
  await mt.update(mt.source, true);
  assert.deepEqual(spoken, ["en最新一句。"]);
  assert.equal(mt.text, "en很久以前。 en上一句。 en最新一句。");
  mt.reset();
});

test("pause compression preserves short pauses, quiet consonants and channel peaks", () => {
  const tempo = new Tempo();
  const window = () => ({rate:8000, channels:2, frames:640, data:new DataView(new ArrayBuffer(640 * 4))});
  for (let i = 0; i < 2; i++) assert.equal(tempo.compact(window(), true).frames, 640);
  assert.equal(tempo.compact(window(), true).frames, 160);
  const transient = window();
  transient.data.setInt16(160 * 4 + 2, -200, true);
  const next = tempo.compact(transient, true);
  assert.equal(next.frames, 480);
  assert.equal(next.data.getInt16(2, true), -200);
  assert.equal(tempo.trimmed, 0.08);
  for (let i = 0; i < 4; i++) assert.equal(tempo.compact(window(), false).frames, 640);
});

test("overlap-add accelerates the clock without transposing a stereo tone", () => {
  const tempo = new Tempo();
  const rate = 48000, frames = 3840, frequency = 220;
  const samples = [];
  for (let i = 0; i < 15; i++) {
    const pcm = new Int16Array(frames * 2);
    for (let j = 0; j < frames; j++) {
      pcm[2 * j] = 24000 * Math.sin(2 * Math.PI * (i * frames + j) * frequency / rate);
      pcm[2 * j + 1] = -pcm[2 * j];
    }
    const block = {data:new DataView(pcm.buffer), frames, rate, channels:2};
    assert.equal(tempo.process(block, 1), block);
    const out = tempo.process(block, MAX_TEMPO);
    for (let n = 0; n < out.frames; n++) {
      const left = out.data.getInt16(4 * n, true);
      assert.ok(Math.abs(left + out.data.getInt16(4 * n + 2, true)) <= 1);
      samples.push(left);
    }
    assert.equal(samples.at(-1), pcm.at(-2));
  }
  const periods = samples.filter((v, i) => v >= 0 && samples[i - 1] < 0).length;
  assert.ok(Math.abs(frequency - periods * rate / samples.length) < 3);
  assert.ok(Math.abs(MAX_TEMPO - 15 * frames / samples.length) < 0.03);
});

test("length planning counts each outstanding sample once without changing tempo", () => {
  const source = "我们今天一起去参观学校刚刚建成的图书馆。";
  const p = adaptivePlayer();
  p.context = {currentTime:1};
  p.until = 1.45;
  p.speed = 1.5;
  assert.equal(p.plan(source, "en", false), undefined);
  assert.ok(p.plan(source, "ja", true).budget > p.plan(source, "en", true).budget);
  p.queue = [
    {done:true, estimate:8, consumed:2, ready:0.6},
    {done:false, estimate:2.7, consumed:1.2, ready:1},
  ];
  const plan = p.plan(source, "en", false);
  assert.equal(plan.backlogMs, 1850);
  assert.ok(p.plan(source, "ja", false).budget >= speechPlan(source, "ja", 4).budget);
  assert.ok(speechPlan("我们今天一起去参观图书馆。", "ja", 1.8).budget >
    speechPlan("我们今天一起去参观图书馆。", "ja", 4).budget);
  assert.equal(speechPlan("为什么？", "ja", 4), undefined);
  const short = "明天去前面的图书馆里找这本书。";
  assert.equal(speechPlan(short, "ja", 1.85, false, 250), undefined);
  assert.equal(speechPlan(short, "ja", 2.1, false, 250), undefined);
  assert.ok(speechPlan(short, "ja", 2.1, true, 250).budget > 0);
  assert.equal(speechPlan("这一部分还有很多内容需要仔细阅读。","en",0), undefined);
  for (const s of ["不要把耗时降低一半。","这台 M4 的性能不错。","请保留《演讲》这本书。","报价是 750 欧元。","每次只用一个过滤器。"]) {
    assert.equal(speechPlan(s,"en",3,true), undefined);
  }
  assert.equal(p.speed, 1.5);
  assert.equal(MAX_TEMPO, 1.90);
});

test("per-voice packet latency bounds when a short clause starts to need a budget", () => {
  const p = adaptivePlayer();
  p.context = {currentTime:0};
  p.until = 1.76;
  const text = "我们今天一起去参观图书馆。";
  assert.equal(p.plan(text, "en", false), undefined);
  p.firstPackets = [300, 100, 200, 100];
  assert.equal(Math.round(p.packetP95), 285);
  assert.equal(p.plan(text, "en", false).reserveMs, 285);
  assert.equal(speechPlan(text,"en",1.5,false,900), undefined);
  assert.equal(speechPlan(text,"en",1.96,false,20).reserveMs, 100);
  p.reset();
  assert.equal(p.packetP95, 200);
  assert.equal(p.plan(text, "en", false), undefined);
});

test("only a live speech clause gets a budget, never drafts or translated history", async () => {
  const calls = [], spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context, budget) => {
    calls.push([text, lang, budget]);
    return "new " + text;
  });
  mt.planSpeech = (text, lang, nextReady) => ({budget:nextReady ? 6 : 9});
  mt.spoken = true;
  mt.onCommit = event => spoken.push(event);
  mt.reset("en");
  await mt.update("大家一起");
  assert.equal(calls.at(-1)[2], undefined);
  await mt.update("大家一起去图书馆。", false, "为什么？");
  assert.equal(calls.at(-1)[2], 6);
  assert.equal(spoken[0].plan.budget, 6);
  await mt.switchTarget("ja", mt.source, true);
  assert.equal(calls.at(-1)[2], undefined);
  assert.equal(spoken.length, 1);
  mt.spoken = false;
  mt.reset("en");
  await mt.update("大家一起去博物馆。", true);
  assert.equal(calls.at(-1)[2], undefined);
});

test("a short question displaces a stale preview but cannot authorize speculative speech", async t => {
  const calls = [], events = [], blocks = [];
  const player = new SpeechPlayer(e => events.push(e));
  player.context = {currentTime:0};
  player.schedule = b => { blocks.push(b); return 20; };
  t.mock.method(globalThis, "fetch", async (url, {body}) => {
    calls.push(JSON.parse(body).text);
    return pcmResponse([new Uint8Array(15360*8).fill(12)]);
  });
  const mt = new LiveTranslation(() => {}, text => text);
  mt.spoken = mt.useDrafts = true;
  mt.planSpeech = (s, lang, ready) => ready ? {budget:10} : undefined;
  mt.onPrepare = (...args) => player.prepare(...args);
  mt.onCommit = span => player.enqueue(span);
  mt.reset("en");
  const stem = "我们现在一起看看这个例子", body = "里面有三个杯子";
  await mt.update(stem);
  for (const preview of ["里面有三个。","里面有三个。",body+"。",body+"，为什么？"]) {
    await mt.update(stem, false, preview);
  }
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(player.running, false);
  assert.equal(events.length, 0);
  assert.equal(blocks.length, 0);
  assert.deepEqual(calls, [stem+body+"."]);
  await mt.update(stem+body+"。为什么？");
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, [stem+body+".", "为什么？"]);
  assert.equal(blocks[0].warm, true);
  assert.deepEqual([...new Set(blocks.map(b=>b.source))], [0, (stem+body+"。").length]);
  const first = events.find(e=>e.phase==="first");
  assert.ok(first.receivedAt <= first.committed && first.at === first.committed);
  assert.equal(first.plan.budget, 10);
});

test("three identical short tails can pretranslate but only confirmed words can be spoken", async () => {
  for (const corrected of [false, true]) {
    const calls = [], commits = [];
    const mt = new LiveTranslation(() => {}, (text, lang, signal) => {
      calls.push({text, signal});
      return text;
    });
    mt.spoken = mt.useDrafts = true;
    mt.experimentalScheduling = true;
    mt.planSpeech = () => ({budget:8});
    mt.onCommit = span => commits.push(span);
    mt.reset("en");
    const stem = "我们今天一起去参观新建的", tail = "图书馆。";
    await mt.update(stem);
    await mt.update(stem, false, tail);
    await mt.update(stem, false, "博物馆。");
    for (let i = 0; i < 2; i++) await mt.update(stem, false, tail);
    assert.equal(calls.length, 1);
    await mt.update(stem, false, tail);
    assert.equal(calls[1].text, stem + tail);
    assert.equal(mt.text, stem);
    assert.equal(commits.length, 0);
    const actual = stem + (corrected ? "体育馆。" : tail);
    await mt.update(actual, true);
    assert.deepEqual(commits.map(c => c.text), [actual]);
    assert.equal(calls.length, corrected ? 3 : 2);
    assert.equal(calls[1].signal.aborted, corrected);
  }
});

test("a comma wobble cannot restart a pending long-tail translation", async () => {
  const stem = "我们计划在今天下午一起", tail = "参观新博物馆";
  const calls = [], commits = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal) => {
    calls.push({text, signal});
    return text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.experimentalScheduling = true;
  mt.planSpeech = () => ({budget:8});
  mt.onCommit = span => commits.push(span);
  mt.reset("en");
  await mt.update(stem);
  for (let i = 0; i < 2; i++) await mt.update(stem, false, tail + "。");
  assert.equal(calls[1].text, stem + tail + "。");
  await mt.update(stem, false, tail + "，随后");
  await mt.update(stem, false, tail + "，随后再");
  assert.equal(calls.length, 2);
  assert.equal(calls[1].signal.aborted, false);
  assert.equal(commits.length, 0);
  await mt.update(stem + tail + "。", true);
  assert.equal(calls.length, 2);
  assert.deepEqual(commits.map(c => c.text), [stem + tail + "。"]);
});

test("a question forecast can serve a statement only at the same actual budget", async () => {
  const stem = "接下来我们再去看看图书馆里面", tail = "新买回来的书。";
  for (const [experimental, budget] of [[false, 8], [true, 8], [true, 10]]) {
    const calls = [], commits = [];
    const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context, size) => {
      calls.push({text, signal, size});
      return "translated " + size;
    });
    mt.spoken = mt.useDrafts = true;
    mt.experimentalScheduling = experimental;
    mt.planSpeech = (text, lang, nextReady) => ({budget:nextReady ? 8 : budget, nextReady});
    mt.onCommit = span => commits.push(span);
    mt.reset("en");
    await mt.update(stem);
    for (let i = 0; i < 2; i++) await mt.update(stem, false, tail);
    assert.equal(calls[1].size, 8);
    await mt.update(stem + tail, true);
    const reuse = experimental && budget === 8;
    assert.equal(calls.length, reuse ? 2 : 3);
    assert.equal(calls[1].signal.aborted, !reuse);
    assert.deepEqual(commits[0].plan, {budget, nextReady:false});
    assert.equal(commits[0].text, "translated " + budget);
  }
});

test("a longer stable preview only uses its handoff budget with evidence of a question", async () => {
  const stem = "我们现在一起看看这个例子里", body = "面有三个杯子";
  for (const question of [true, false]) {
    const calls = [], prepared = [], committed = [];
    const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context, budget) => {
      calls.push({text, signal, budget});
      return budget ? "compact" : "regular";
    });
    mt.spoken = mt.useDrafts = true;
    mt.onPrepare = (span, signal, ready) => prepared.push({span, signal, ready});
    mt.planSpeech = (text, lang, ready) => ready ? {budget:9} : undefined;
    mt.onCommit = span => committed.push(span);
    mt.reset("en");
    await mt.update(stem);
    for (const ending of ["面有三个。","面有三个。",body+"。",body+"。"]) {
      await mt.update(stem, false, ending);
    }
    assert.equal(calls.length, 3);
    assert.ok(calls[1].signal.aborted);
    assert.equal(calls[2].budget, 9);
    assert.equal(prepared.length, 0);
    if (question) {
      await mt.update(stem, false, body+"，为什么？");
      await mt.update(stem, false, body+"。为什么？");
      assert.equal(calls.length, 3);
      assert.equal(prepared.length, 1);
      assert.equal(prepared[0].ready, true);
      assert.equal(prepared[0].signal, calls[2].signal);
    }
    assert.equal(committed.length, 0);
    await mt.update(stem+body+"。"+(question ? "为什么？" : ""));
    assert.equal(committed[0].text, question ? "compact" : "regular");
    assert.equal(calls[2].signal.aborted, !question);
    assert.equal(calls.length, 4);
  }
});

test("a premature period may be replaced once before the short question arrives", async () => {
  const calls = [], prepared = [], spoken = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context, budget) => {
    calls.push({text, signal, budget});
    return text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.onPrepare = span => prepared.push(span);
  mt.onCommit = span => spoken.push(span);
  mt.planSpeech = (text, language, ready) => ready ? {budget:10} : undefined;
  const prefix = "接下来我们再去看看图书馆里面", body = "新买回来的书";
  mt.reset("en");
  await mt.update(prefix);
  for (const tail of [body, body+"本", body+"本架"]) {
    await mt.update(prefix, false, tail+"。");
    await mt.update(prefix, false, tail+"。");
  }
  assert.equal(calls.length, 3);
  assert.equal(calls[1].budget, 10);
  assert.equal(calls[2].text, prefix+body+"本。");
  assert.equal(calls[1].signal.aborted, true);
  assert.equal(prepared.length, 0);
  await mt.update(prefix, false, body+"本。");
  await mt.update(prefix, false, body+"本，为什么？");
  assert.equal(prepared.length, 1);
  assert.equal(spoken.length, 0);
  await mt.update(prefix+body+"本。为什么？");
  assert.deepEqual(spoken.map(c => c.text), [prefix+body+"本。", "为什么？"]);
});

test("the comma before an emerging question reuses one compact request and never speaks the preview", async () => {
  const body = "原定傍晚从东站出发的最后一班地铁已经停运", tail = "了";
  for (const question of [true, false]) {
    const calls = [], commits = [];
    const mt = new LiveTranslation(() => {}, (text, lang, signal, draft, context, budget) => {
      calls.push({text, budget, signal});
      return budget ? "compact" : "regular";
    });
    mt.spoken = mt.useDrafts = true;
    mt.planSpeech = (text, lang, next) => next ? {budget:8} : undefined;
    mt.onCommit = s => commits.push(s);
    mt.reset("en");
    await mt.update(body, false, tail + "。");
    await mt.update(body, false, tail + "，还有");
    await mt.update(body, false, tail + "，还有车");
    if (question) await mt.update(body, false, tail + "，还有车吗？");
    assert.equal(commits.length, 0);
    assert.equal(calls.filter(c => c.budget).length, 1);
    await mt.update(body + tail + "，还有", false, question ? "车吗？" : "其他安排。");
    assert.equal(commits[0].text, question ? "compact" : "regular");
    assert.equal(calls.find(c => c.budget).signal.aborted, !question);
  }
});

test("an agreed short question releases only the confirmed body and carries the actual separator", async () => {
  const body = "明天下午我们可以一起去参观新建的图书馆";
  for (const separator of ["。", "，", ""]) {
    const spoken = [];
    const mt = new LiveTranslation(() => {}, text => "tr " + text);
    mt.spoken = mt.useDrafts = true;
    mt.onCommit = s => spoken.push(s);
    mt.reset("en");
    await mt.update(body, false, "，什么时候？");
    await mt.update(body, false, "，几点去？");
    assert.deepEqual(spoken, []);
    await mt.update(body, false, "。几点去？");
    // Retain the comma from the verified forecast as a prosody hint for MT.
    assert.deepEqual(spoken.map(s => [s.start, s.end, s.text]), [[0, body.length, "tr " + body + "，"]]);
    await mt.update(body + separator, false, "几点走？");
    await mt.update(body + separator + "几点走？", true);
    assert.equal(spoken.length, 2);
    assert.equal(spoken[1].text, "tr 几点走？");
    assert.equal(spoken[1].start, body.length);
    assert.equal(spoken[1].end, mt.source.length);
    assert.equal(mt.spans.map(s => s.span).join(""), mt.source);
  }
});

test("a confirmed comma permits a shorter closing clause but a sentence boundary does not", async () => {
  const first = "早上送来的那一批水果", second = "有一部分还没完全成熟";
  for (const mark of ["，", "。"]) {
    const commits = [];
    const mt = new LiveTranslation(() => {}, text => text);
    mt.spoken = mt.useDrafts = true;
    mt.onCommit = s => commits.push(s);
    mt.reset("en");
    await mt.update(first + mark);
    const body = first + mark + second;
    for (let i = 0; i < 2; i++) await mt.update(body, false, "，怎么办？");
    assert.equal(commits.length, mark === "，" ? 2 : 1);
    await mt.update(body + "，怎么办？", true);
    assert.equal(commits.length, 3);
    assert.equal(commits[2].text, "怎么办？");
    assert.equal(commits[1].end, commits[2].start);
  }
});

test("Japanese handoffs translate a complete statement and invalidate an unfinished comma forecast", async () => {
  const body = "昨天寄来的设备上没有贴可以核对的标签";
  const commits = [], requests = [];
  const mt = new LiveTranslation(() => {}, (text, lang, signal) => {
    requests.push({text, signal});
    return text;
  });
  mt.spoken = mt.useDrafts = true;
  mt.onCommit = c => commits.push(c);
  mt.reset("ja");
  const prefix = body.slice(0, -2);
  for (let i = 0; i < 2; i++) await mt.update(prefix, false, body.slice(-2)+"，谁来查？");
  await mt.update(body, false, "，谁来查？");
  await mt.update(body + "，谁来查？", true);
  assert.ok(requests.find(r => r.text === body + "，").signal.aborted);
  assert.deepEqual(commits.map(c => c.text), [body + "。", "谁来查？"]);
  assert.equal(commits[0].end, body.length);
});

test("an unverified ending, dangling connector or caption-only session cannot release speech", async () => {
  const body = "明天下午我们可以一起去参观新建的图书馆";
  for (const [confirmed, preview, spoken] of [
    [body, "新馆，几点去？", true], [body, "，开馆了。", true],
    [body + "但是", "，几点去？", true], [body, "，几点去？", false],
  ]) {
    const commits = [];
    const mt = new LiveTranslation(() => {}, text => text);
    mt.spoken = spoken;
    mt.useDrafts = true;
    mt.onCommit = s => commits.push(s);
    mt.reset("en");
    await mt.update(confirmed, false, preview);
    await mt.update(confirmed, false, preview);
    assert.deepEqual(commits, []);
  }
});

test("an early body can reuse verified prepared audio across a punctuation change and reset before the question", async t => {
  const body = "明天下午我们可以一起去参观新建的图书馆";
  const calls = [], events = [];
  const player = new SpeechPlayer(event => events.push(event));
  player.context = {currentTime:0};
  player.schedule = () => 20;
  t.mock.method(globalThis, "fetch", async (url, {body}) => {
    calls.push(JSON.parse(body).text);
    return pcmResponse([new Uint8Array(15360*8).fill(12)]);
  });
  const mt = new LiveTranslation(() => {}, (text, lang) => lang + text);
  mt.spoken = mt.useDrafts = true;
  mt.onCommit = s => player.enqueue(s);
  mt.onPrepare = (...args) => player.prepare(...args);
  mt.onReset = () => player.reset();
  mt.reset("en");
  const prefix = body.slice(0, -3);
  for (let i = 0; i < 2; i++) await mt.update(prefix, false, body.slice(-3)+"。几点去？");
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(player.prepared);
  assert.equal(events.length, 0);
  await mt.update(body, false, "，几点去？");
  assert.equal(calls.length, 1);
  const first = events.find(e => e.phase === "first");
  assert.ok(first.receivedAt <= first.committed && first.end === body.length);
  await mt.switchTarget("ja");
  await mt.update(body+"，几点去？", true);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ["en"+body+".", "ja几点去？"]);
  assert.deepEqual(events.filter(e=>e.phase==="scheduled").map(e=>e.start), [0,body.length]);
});

test("a mismatched, failed, oversized or cancelled speculative buffer never plays", async t => {
  const calls = [], heard = [];
  const p = new SpeechPlayer();
  p.context = {currentTime:0};
  p.schedule = b => {heard.push(b.source); return 140;};
  const span = {text:"A long phrase.", language:"en", start:0, end:30};
  t.mock.method(globalThis, "fetch", async (url, {signal}) => {
    calls.push(signal);
    if (calls.length === 1) throw new Error("dropped");
    return pcmResponse([new Uint8Array(15360*(calls.length===2 ? 38 : 1))]);
  });
  for (const reason of ["failed", "oversized", "reset", "source", "mismatch"]) {
    const controller = new AbortController();
    p.prepare(span, controller.signal, true);
    await new Promise(resolve => setImmediate(resolve));
    if (reason==="reset") p.reset();
    if (reason==="source") controller.abort();
    if (reason==="mismatch") {
      p.enqueue({...span,start:1});
      await new Promise(resolve => setImmediate(resolve));
    }
    assert.equal(p.prepared, null);
  }
  assert.ok(calls.slice(0,5).every(s=>s.aborted));
  assert.deepEqual(heard,[1]);
});

test("pressure increases tempo and the player binds only a short horizon, flushing the rest on reset", async t => {
  const job = {estimate:2, interval:3, wait:0};
  assert.equal(targetTempo(job, false, 0), 1);
  assert.equal(targetTempo(job, true, 0), MAX_TEMPO);
  assert.equal(targetTempo({...job, opening:true}, true, 0), 1.60);
  assert.ok(targetTempo(job, false, 3) > 1);
  const events = [];
  const p = adaptivePlayer(e => events.push(e));
  p.context = {currentTime:0};
  p.schedule = b => {
    const lead = p.lead;
    p.until += b.frames / b.rate;
    return 1000 * lead;
  };
  t.mock.method(globalThis, "fetch", async () => pcmResponse([new Uint8Array(48000 * 4)]));
  p.enqueue({language:"en", text:"test"});
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(p.lead >= 0.45 && p.lead <= 0.53);
  assert.ok(p.running && p.queue[0].done && p.timer);
  p.reset();
  assert.equal(p.running, false);
  assert.equal(p.timer, null);
  assert.ok(events.find(e => e.phase === "cancel").pending > 0.45);
});

test("split stereo samples survive arbitrary HTTP boundaries and truncation is detected", async () => {
  const frames = [];
  for await (const block of readPCM(pcmResponse([[1], [2, 3, 4, 5], [6], [7, 8]]))) {
    assert.equal(block.rate, 48000);
    assert.equal(block.frames, 1);
    frames.push(block.data.getInt16(0, true), block.data.getInt16(2, true));
  }
  assert.deepEqual(frames, [513, 1027, 1541, 2055]);
  await assert.rejects(readPCM(pcmResponse([[1, 2]])).next(), /truncated/);
});

function audioClock() {
  return {
    currentTime:0, scheduled:[],
    async close() { this.state = "closed"; },
    createBuffer(channels, frames, rate) {
      return {duration:frames/rate, getChannelData:()=>new Float32Array(frames)};
    },
    createBufferSource() {
      const node = {
        connect(){}, start(at){this.at = at;}, stop(){this.stopped = true;},
      };
      this.scheduled.push(node);
      return node;
    },
  };
}

test("input done waits for pending translation, synthesis, and the last audible node", async t => {
  const phases = [], requests = [], p = new SpeechPlayer();
  const ctx = p.context = audioClock();
  const mt = new LiveTranslation(() => {}, text => new Promise(resolve => requests.push({text, resolve})));
  mt.spoken = true;
  mt.onCommit = span => p.enqueue(span);
  const streams = [];
  t.mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({
    start(controller) { streams.push(controller); },
  }), {headers:{"X-Channels":"2","X-Sample-Rate":"48000","X-Audio-Encoding":"pcm_s16le"}}));
  const step = () => new Promise(resolve => setImmediate(resolve));
  await mt.reset("en");
  mt.update("第一句。");
  mt.update("第一句。最后一句", true);
  const job = {signal:new AbortController().signal, state:label => phases.push(label)};
  const done = waitForOutput(job, mt, p).then(() => phases.push("done"));
  assert.deepEqual(phases, ["正在完成翻译"]);
  requests[0].resolve("First.");
  await step();
  assert.equal(requests[1].text, "最后一句");
  requests[1].resolve("Last.");
  await step();
  assert.equal(phases.at(-1), "正在播完译文");
  for (const i of [0,1]) {
    streams[i].enqueue(new Uint8Array(15360).fill(12));
    streams[i].close();
    await step();
  }
  assert.ok(!p.running && p.busy);
  assert.equal(ctx.scheduled.length, 2);
  ctx.scheduled[0].onended();
  await step();
  assert.equal(phases.at(-1), "正在播完译文");
  ctx.scheduled[1].onended();
  await done;
  assert.deepEqual(phases, ["正在完成翻译", "正在播完译文", "done"]);
  assert.ok(!p.busy && !mt.busy);
});

test("final history is translated immediately and only the live ending is spoken", async () => {
  const mt = new LiveTranslation(()=>{}, text => "en " + text);
  const p = new SpeechPlayer(), spoken = [];
  mt.spoken = true;
  mt.onCommit = span => spoken.push(span.text);
  await mt.switchTarget("en", "旧句。最新句。尾", false);
  assert.ok(mt.historyTimer);
  mt.update(mt.source, true);
  await waitForOutput({signal:new AbortController().signal, state:()=>{}}, mt, p);
  assert.equal(mt.text, "en 旧句。 en 最新句。 en 尾");
  assert.deepEqual(spoken, ["en 尾"]);
  assert.equal(mt.historyTimer, null);
});

test("cancelling while waiting for speech detaches the waiter without blocking another session", async () => {
  const p = new SpeechPlayer(), mt = new LiveTranslation(()=>{});
  p.context = audioClock();
  p.synthesize = () => {};
  p.enqueue({text:"Pending.", language:"en", start:0});
  const controller = new AbortController();
  const wait = waitForOutput({signal:controller.signal, state:()=>{}}, mt, p);
  assert.ok(p.onIdle);
  controller.abort();
  await wait;
  assert.equal(p.onIdle, null);
  p.reset();
  await waitForOutput({signal:new AbortController().signal, state:assert.fail}, mt, p);
});

test("a language switch during the tail waits for the replacement translation", async () => {
  let release;
  const mt = new LiveTranslation(()=>{}, (text, target) => target === "ja"
    ? new Promise(resolve => { release = resolve; }) : "Last.");
  const p = adaptivePlayer(), phases = [];
  p.context = audioClock();
  p.synthesize = () => {};
  mt.spoken = true;
  mt.onCommit = span => p.enqueue(span);
  mt.onLanguageChange = () => p.switchLanguage();
  await mt.reset("en");
  await mt.update("最后一句", true);
  const done = waitForOutput({signal:new AbortController().signal, state:s => phases.push(s)}, mt, p);
  const switched = mt.switchTarget("ja");
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(phases, ["正在播完译文", "正在完成翻译"]);
  release("最後の一文。");
  await switched;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(phases.at(-1), "正在播完译文");
  assert.equal(p.queue[0].span.language, "ja");
  p.disable();
  await done;
  assert.equal(p.busy, false);
});

test("long opening holds a bounded reserve, including early EOF and a stalled producer", async t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  let send;
  const block = new Uint8Array(15360).fill(12);
  t.mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({
    start(controller){ send = controller; controller.enqueue(block); },
  }), {headers:{"X-Channels":"2", "X-Sample-Rate":"48000", "X-Audio-Encoding":"pcm_s16le"}}));
  for (const mode of ["ready", "adaptive", "jitter", "eof", "slow"]) {
    const events = [], p = new SpeechPlayer(e => events.push(e), {natural:mode !== "adaptive"});
    const ctx = p.context = audioClock();
    p.enqueue({text:"A sufficiently long first sentence to need a reserve at startup.", start:0, language:"en"});
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(ctx.scheduled.length, 0);
    assert.ok(p.timer);
    if (mode === "jitter") p.queue[0].maxPacketGap = 55;
    if (["ready","adaptive","jitter"].includes(mode)) for (let i = 1; i < 12; ++i) send.enqueue(block);
    if (mode === "eof") send.close();
    if (mode === "slow") {
      now += 610;
      p.pump();
    }
    await new Promise(resolve => setImmediate(resolve));
    assert.ok(ctx.scheduled.length > 0);
    const buffered = events.filter(e => e.phase === "buffered");
    assert.equal(buffered.length, 1);
    const reserve = {ready:640, adaptive:960, jitter:960, eof:80, slow:80};
    if (mode === "ready") assert.equal(ctx.scheduled[0].at, 0.032);
    assert.equal(Math.round(buffered[0].reserve * 1000), reserve[mode]);
    if (mode !== "eof") send.close();
    p.reset();
    assert.equal(p.timer, null);
  }
});

test("short natural turns start on buffered PCM, a bounded stall, or EOF", t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  for (const mode of ["first", "later", "stalled", "eof", "continuous"]) {
    const p = new SpeechPlayer(), ctx = p.context = audioClock();
    p.synthesize = () => {};
    ctx.currentTime = 2;
    if (mode !== "first") p.until = mode === "continuous" ? 2.1 : 1;
    p.enqueue({text:"Thank you.", language:"en", start:0});
    const head = p.queue[0];
    const block = {frames:3840, channels:2, rate:48000, data:new DataView(new ArrayBuffer(15360))};
    const add = () => {
      head.pending.push(block);
      head.ready += 0.08;
      p.pump();
    };
    add();
    if (mode !== "continuous") {
      assert.equal(ctx.scheduled.length, 0);
      assert.ok(p.timer);
    }
    if (mode === "eof") head.done = true;
    if (mode === "stalled") {
      now += 120;
      ctx.currentTime += 0.12;
    }
    if (mode === "first" || mode === "later") {
      if (mode === "first") add();
      add();
      assert.equal(ctx.scheduled.length, 0);
      add();
    }
    p.pump();
    assert.equal(ctx.scheduled[0].at, mode === "continuous" ? 2.1 : ctx.currentTime + 0.02);
    assert.equal(p.timer, null);
    assert.equal(p.speed, 1);
    p.reset();
  }
});

test("the long opening absorbs a 660 ms delivery stall without speeding through its reserve", t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  function replay(after, interval, opening, tick = 5, natural = false) {
    now = 0;
    const p = natural ? new SpeechPlayer() : adaptivePlayer(), ctx = p.context = audioClock();
    p.synthesize = () => {};
    p.enqueue({text:"A long opening sentence, immediately followed by a short question.", language:"en", start:0});
    const head = p.queue[0];
    assert.equal(head.opening, true);
    head.opening = opening;
    const data = new DataView(new Uint8Array(15360).fill(8).buffer);
    // One 80 ms codec frame per interval, except at the measured stall.
    // Drive both the packet and timer paths on a deterministic audio clock.
    let i = 0;
    for (; now < 10000 && p.running; now += tick) {
      ctx.currentTime = now/1000;
      if (i < 94 && now >= interval*i + (i >= after ? 660 - interval : 0)) {
        head.pending.push({frames:3840, channels:2, rate:48000, data});
        head.ready += 0.08;
        head.done = ++i === 94;
      }
      p.pump();
      if (opening) assert.ok(p.speed <= 1.60);
      if (natural) assert.equal(p.speed, 1);
    }
    p.reset();
    const nodes = ctx.scheduled;
    assert.equal(nodes.length, 94);
    return Math.max(...nodes.slice(1).map((b, j) => b.at - nodes[j].at - nodes[j].buffer.duration));
  }
  for (const after of [21, 46]) assert.ok(replay(after, 55, false) > 0.4);
  for (const after of [3, 8, 9, 12, 21, 46, 74]) {
    for (const interval of [20, 30, 45, 55]) {
      for (const tick of [5, 10]) {
        assert.ok(replay(after, interval, true, tick, true) < 0.001,
          `natural playback, stall at packet ${after}, interval ${interval} ms, timer step ${tick} ms`);
      }
    }
  }
  for (const after of [3, 12, 21, 46, 74]) {
    for (const interval of [42, 48, 55, 60]) {
      for (const tick of [5, 10]) {
        assert.ok(replay(after, interval, true, tick) < 0.001,
          `stall at packet ${after}, interval ${interval} ms, timer step ${tick} ms`);
      }
    }
  }
});

test("switching before the first audible frame preserves the opening reserve for the new voice", () => {
  const p = adaptivePlayer();
  const ctx = p.context = audioClock();
  p.synthesize = () => {};
  const span = {start:42, text:"Short.", language:"en"};
  const frame = {frames:3840, channels:2, rate:48000, data:new DataView(new ArrayBuffer(15360))};
  p.enqueue(span);
  Object.assign(p.queue[0], {pending:[frame], ready:0.08, done:true});
  p.pump();
  assert.ok(ctx.scheduled[0].at > ctx.currentTime);
  assert.deepEqual(p.switchLanguage(), {keep:undefined, resume:42});
  assert.ok(ctx.scheduled[0].stopped);
  const long = {...span, language:"ja", text:"明日の朝一番のバスは公園の南側の入り口から出発する予定です。"};
  p.enqueue(long);
  Object.assign(p.queue[0], {pending:[frame], ready:0.08});
  p.pump();
  assert.equal(ctx.scheduled.length, 1);
  assert.ok(p.timer);
  assert.deepEqual(p.switchLanguage(), {keep:undefined, resume:42});
  assert.equal(p.timer, null);
  p.enqueue({...long, language:"zh"});
  assert.ok(p.queue[0].opening);
  p.reset();
});

test("target switch finishes the audible sentence and retargets a fully scheduled future sentence", async t => {
  const p = adaptivePlayer(), mt = new LiveTranslation(()=>{}, (text, lang) => lang + text);
  const ctx = p.context = audioClock();
  const requested = [], changes = [];
  t.mock.method(globalThis, "fetch", async (url, {body}) => {
    requested.push(JSON.parse(body).language);
    return pcmResponse([new Uint8Array(15360).fill(8)]);
  });
  mt.spoken = true;
  mt.onCommit = s => p.enqueue(s);
  mt.onReset = () => p.reset();
  mt.onLanguageChange = () => {
    const result = p.switchLanguage();
    changes.push(result);
    return result;
  };
  mt.reset("en");
  await mt.update("首句。后句。", true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(p.queue.length, 0);
  const [first, future] = ctx.scheduled;
  ctx.currentTime = first.at + 0.03;
  const switching = mt.switchTarget("ja");
  await mt.switchTarget("ja");
  await switching;
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(changes, [{keep:0,resume:3}]);
  assert.deepEqual(requested, ["en","en","ja"]);
  assert.ok(!first.stopped && future.stopped);
  assert.equal(ctx.scheduled[2].at, first.at + first.buffer.duration);
  mt.reset();
  assert.ok(first.stopped && ctx.scheduled[2].stopped);
  assert.equal(p.onClock.size, 0);
});

test("rapid switches preserve streaming synthesis and discard unplayed prefetch", async t => {
  const p = adaptivePlayer(), calls = [];
  const ctx = p.context = audioClock();
  p.parallel = 2;
  const block = new Uint8Array(15360).fill(8);
  t.mock.method(globalThis, "fetch", async (url, {signal}) => new Response(new ReadableStream({
    start(stream) { calls.push({signal,stream}); stream.enqueue(block); },
  }), {headers:{"X-Channels":"2", "X-Sample-Rate":"48000", "X-Audio-Encoding":"pcm_s16le"}}));
  p.enqueue({start:20, end:24, text:"First.", language:"en"});
  p.enqueue({start:24, end:28, text:"Second.", language:"en"});
  await new Promise(resolve => setImmediate(resolve));
  ctx.currentTime = ctx.scheduled[0].at + 0.01;
  assert.deepEqual(p.switchLanguage(), {keep:20, resume:24});
  assert.deepEqual(p.switchLanguage(), {keep:20, resume:undefined});
  assert.ok(!calls[0].signal.aborted && calls[1].signal.aborted);
  calls[0].stream.enqueue(block);
  for (const {stream} of calls) stream.close();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ctx.scheduled.length, 2);
  assert.equal(ctx.scheduled[1].at, ctx.scheduled[0].at + ctx.scheduled[0].buffer.duration);
  assert.equal(p.running, false);
  p.reset();
});

test("language reset aborts queued synthesis and stops old scheduled audio", async t => {
  let resolveOld, oldSignal, stopped = 0;
  const calls = [], events = [];
  t.mock.method(globalThis, "fetch", async (url, {body, signal}) => {
    calls.push(JSON.parse(body).text);
    if (calls.length === 1) {
      oldSignal = signal;
      await new Promise(resolve => {resolveOld = resolve});
    }
    return pcmResponse([[1, 2, 3, 4]]);
  });
  const p = new SpeechPlayer(e => events.push(e));
  p.context = {};
  p.schedule = () => 0;
  p.nodes.add({stop(){ stopped++; }});
  p.enqueue({text:"one", language:"en"});
  p.enqueue({text:"two", language:"en"});
  p.reset();
  assert(oldSignal.aborted);
  assert.equal(stopped, 1);
  p.enqueue({text:"三", language:"ja"});
  resolveOld();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ["one", "三"]);
  assert.deepEqual(events.filter(e => e.phase === "first").map(e => e.text), ["三"]);
  assert.equal(p.running, false);
});

test("buffered audio frees the synthesis slot and drains in order as the audio clock advances", async t => {
  const events = [], order = [], calls = [];
  const p = adaptivePlayer(e => events.push(e));
  p.context = {currentTime:0};
  p.schedule = block => {
    order.push(block.source);
    const lead = p.lead;
    p.until = p.context.currentTime + lead + block.frames / block.rate;
    return lead * 1000;
  };
  t.mock.method(globalThis, "fetch", async (url, {body}) => {
    calls.push(JSON.parse(body).text);
    return pcmResponse([new Uint8Array(48000 * 4).fill(8)]);
  });
  for (const start of [0, 1, 2]) p.enqueue({language:"en", text:String(start), start});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ["0", "1"]);
  assert.ok(order.every(i => i === 0));
  for (let i = 0; i < 40 && p.running; i++) {
    p.context.currentTime += 0.1;
    p.pump();
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.equal(p.running, false);
  assert.deepEqual([...new Set(order)], [0, 1, 2]);
  assert.deepEqual(order, [...order].sort());
  assert.deepEqual(events.filter(e => e.phase === "drained").map(e => e.text), ["0", "1", "2"]);
  p.reset();
});

test("a short question waits for synthesis headroom while the leader is playing", async () => {
  const requests = [];
  const p = new SpeechPlayer();
  p.context = {currentTime:0};
  p.parallel = 2;
  p.synthesize = job => requests.push(job.span.start);
  p.enqueue({text:"This is the long sentence.", language:"en", start:0});
  const head = p.queue[0];
  head.scheduled = true;
  p.until = 0.15;
  p.enqueue({text:"Why?", language:"en", start:25});
  assert.deepEqual(requests, [0]);
  head.ready = 0.4;
  p.pump();
  p.pump();
  assert.deepEqual(requests, [0,25]);
  p.reset();
});

test("prefetch admits one future sentence and plays responses in source order", async t => {
  const requests = [], playback = [], events = [];
  let release;
  t.mock.method(globalThis, "fetch", async (url, {body}) => {
    const n = Number(JSON.parse(body).text);
    requests.push(n);
    if (n === 1) await new Promise(resolve => {release = resolve});
    return pcmResponse([[n, 0, n, 0]]);
  });
  const p = new SpeechPlayer(e => events.push(e));
  p.context = {};
  p.parallel = 2;
  p.schedule = ({data}) => playback.push(data.getInt16(0, true));
  for (const text of ["1", "2", "3"]) p.enqueue({text, language:"en"});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests, [1, 2]);
  assert.deepEqual(playback, []);
  assert.equal(events.find(e => e.phase === "first").text, "2");
  release();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(playback, [1, 2, 3]);
  assert.deepEqual(events.filter(e => e.phase === "scheduled").map(e => e.text), ["1", "2", "3"]);
  assert.equal(p.running, false);
});

test("fast confirmed input plans before a queue builds and learns each voice separately", () => {
  const player = adaptivePlayer();
  player.context = {currentTime:10};
  const text = "计划从下周开始给大家开放新的图书馆。";
  assert.equal(player.plan(text, "en", false, 0), undefined);
  const quick = player.plan(text, "en", false, 6);
  assert.equal(quick.backlogMs, 0);
  assert.ok(quick.targetMs < 2200);
  assert.equal(quick.unitMs, 240);
  const job = {span:{text:"Tomorrow we will travel together.", language:"en"},
    done:true, pending:[], played:2.1, ready:0, report:()=>{}, tempo:new Tempo()};
  player.queue.push(job);
  player.pump();
  const adjusted = player.plan(text, "en", false, 6);
  assert.ok(adjusted.unitMs > quick.unitMs);
  assert.ok(adjusted.budget < quick.budget);
  assert.equal(player.plan(text, "ja", false, 6).unitMs, 125);
  player.voices.update({source_start:0,index:1});
  player.voices.update({source_start:20,index:2});
  player.queue.push({...job, span:{...job.span, speaker:1}});
  player.pump();
  assert.equal(player.plan(text, "en", false, 6, {start:0,end:20}).unitMs, adjusted.unitMs);
  assert.equal(player.plan(text, "en", false, 6, {start:20,end:40}).unitMs, 240);
  assert.equal(player.speed, 1);
  assert.equal(MAX_TEMPO, 1.9);
  player.reset();
  assert.equal(player.plan(text, "en", false, 6).unitMs, 240);
});

test("duration plans retain short facts and never ask for fewer than four units", () => {
  for (const phrase of ["不要反复开关电源。", "最迟在17点前赶到。", "现在需要关闭 M4 吗？"]) {
    assert.equal(speechPlan(phrase, "en", 6, true, 200, 7), undefined);
  }
  const plan = speechPlan("我们下周可以一起讨论。", "en", 7, true, 270, 8, .36);
  assert.ok(plan.budget >= 4);
  assert.equal(plan.targetMs, 1100);
  assert.equal(plan.backlogMs, 7000);
});

test("a repeated boundary releases only confirmed words and carries the next separator once", async () => {
  const mt = new LiveTranslation(()=>{}, t => "read " + t);
  const out = [];
  mt.spoken = mt.useDrafts = true;
  mt.planSpeech = () => undefined;
  mt.onCommit = c => out.push(c);
  mt.reset("en");
  const first = "火车将在十分钟以后到站", second = "请大家检查自己的随身物品";
  await mt.update(first.slice(0,-2), false, "到站。请大家");
  assert.equal(out.length, 0);
  await mt.update(first, false, "。请大家检查");
  assert.equal(out.length, 1);
  assert.equal(out[0].end, first.length);
  assert.equal(out[0].text, "read " + first + "。");
  assert.equal(out[0].handoff, "。");
  await mt.update(first + "，" + second, false, "。谢谢");
  await mt.update(first + "，" + second, false, "。谢谢大家");
  assert.equal(out[1].start, out[0].end);
  assert.equal(out[1].end, first.length + second.length + 1);
  assert.equal(out[1].text, "read " + second + "。");
  const final = first + "，" + second + "。谢谢大家。";
  await mt.update(final, true);
  assert.equal(out[2].start, out[1].end);
  assert.equal(out[2].end, final.length);
  assert.equal(out[2].text, "read 谢谢大家。");
  assert.equal(out.length, 3);
});

test("semantic release rejects unstable successors, incomplete words and unconfirmed conditions", async () => {
  for (const [body, a, b] of [
    ["这座图书馆已经重新开放了", "。明天", "。后天"],
    ["这座图书馆已经重新开放了", "。", "。"],
    ["这座图书馆已经重新开放了", "。大家", "，大家"],
    ["如果这座图书馆重新开放了", "，我们", "，我们"],
    ["请认真阅读上周发给大家的", "。科学", "。科学"],
    ["接下来需要手动确认百分之", "，现在", "，现在"],
  ]) {
    const mt = new LiveTranslation(()=>{}, t => t), out = [];
    mt.spoken = mt.useDrafts = true;
    mt.planSpeech = () => undefined;
    mt.onCommit = c => out.push(c);
    mt.reset("en");
    await mt.update(body, false, a);
    await mt.update(body, false, b);
    assert.deepEqual(out, []);
  }
  assert.equal(nextSpan("在新车到达之前，我们先休息。",true).span, "在新车到达之前，");
  assert.equal(nextSpan("在新车到达之前，我们先休息。").span, "在新车到达之前，我们先休息。");
});

test("short semantic endings need a complete preceding clause and a repeated full stop", async () => {
  const lead = "先将设备接到房间里的插座上，", end = "再按下开关";
  for (const [prefix, mark, expected] of [[lead,"。",true],[lead,"，",false],["","。",false]]) {
    const mt = new LiveTranslation(()=>{}, t=>t), out = [];
    mt.spoken = mt.useDrafts = true;
    mt.planSpeech = () => undefined;
    mt.onCommit = c=>out.push(c);
    mt.reset("en");
    await mt.update(prefix);
    await mt.update(prefix+end, false, mark+"接着");
    await mt.update(prefix+end, false, mark+"接着测试");
    assert.equal(out.some(x=>x.text===end+"。"),expected);
  }
});

test("speaker changes attach to source spans, even for late translations", () => {
  const player = new SpeechPlayer();
  player.voices.update({index:1, source_start:0, voice:"private-A"});
  player.voices.update({index:0, source_start:21});
  assert.equal(player.voices.mark({start:14,end:21}).speaker, 1);
  assert.equal(player.voices.mark({start:20,end:27}).speaker, 0);
  player.voices.update({index:2, source_start:21, voice:"private-B"});
  const old = player.voices.mark({start:14,end:21});
  assert.equal(old.speaker, 1);
  assert.equal(player.voices.mark({start:20,end:27}).speaker, 2);
  assert.equal(JSON.stringify(old).includes("private"), false);
  player.switchLanguage();
  assert.equal(player.voices.handles.get(1), "private-A");
  player.reset();
  assert.equal(player.voices.handles.size, 0);
  assert.equal(player.voices.mark({start:21,end:30}).speaker, undefined);
});

test("normal playback preserves PCM, pauses, order, prior targets and released audio", async t => {
  const received = [], blocks = [], reports = [];
  const p = new SpeechPlayer(e => reports.push(e));
  const clock = p.context = audioClock();
  clock.resume = async () => { clock.state = "running"; };
  clock.suspend = async () => { clock.state = "suspended"; };
  p.parallel = 2;
  // Half a second of low energy must be retained inside each utterance.
  const samples = new Int16Array(48000 * 2);
  samples.fill(1000, 0, 23040);
  samples.fill(500, 71040);
  const bytes = new Uint8Array(samples.buffer);
  t.mock.method(globalThis, "fetch", async (url, {body}) => {
    received.push(JSON.parse(body).text);
    return pcmResponse([bytes.slice(0,7), bytes.slice(7)]);
  });
  const schedule = p.schedule.bind(p);
  p.schedule = block => {
    assert.equal(block.speed, 1);
    blocks.push(new Uint8Array(block.data.buffer, block.data.byteOffset, block.data.byteLength));
    return schedule(block);
  };
  assert.equal(p.plan("千万不能漏掉这句话中的任何一个细节。", "ja", true, 9), undefined);
  await p.pause(true);
  p.enqueue({text:"The whole first sentence.", language:"en", start:0, end:9, speaker:1});
  p.enqueue({text:"The whole second sentence.", language:"en", start:9, end:19, speaker:1});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(p.nodes.size, 0);
  assert.ok(p.playback.buffered >= 1 && p.playback.count === 2);
  assert.equal(p.switchLanguage().keepQueue, true);
  p.enqueue({text:"次の文です。", language:"ja", start:19, end:29, speaker:1});
  assert.equal(p.queue.length, 3);
  await p.pause(false);
  for (let i = 0; i < 50 && p.queue.length; i++) {
    await new Promise(resolve => setImmediate(resolve));
    clock.currentTime += 0.10;
    p.pump();
  }
  assert.equal(p.queue.length, 0);
  assert.deepEqual(received, ["The whole first sentence.", "The whole second sentence.", "次の文です。"]);
  assert.deepEqual(Buffer.concat(blocks), Buffer.concat([bytes, bytes, bytes]));
  const drained = reports.filter(e => e.phase === "drained");
  assert.deepEqual(drained.map(e => e.start), [0,9,19]);
  assert.ok(drained.every(e => e.trimmed === 0 && Math.abs(e.silence - 0.5) < 1e-4));
  for (const node of clock.scheduled) node.onended();
  assert.equal(p.nodes.size + p.onClock.size, 0);
  p.reset();
});

test("a paused FIFO can outlive a voice handle without losing or replaying a phrase", async t => {
  const events = [], requests = [];
  const p = new SpeechPlayer(e=>events.push(e.phase));
  const clock = p.context = audioClock();
  p.voices.update({index:1, source_start:0, voice:"expired"});
  t.mock.method(globalThis, "fetch", async (_,options) => {
    const {voice,text} = JSON.parse(options.body);
    requests.push([voice, text]);
    if (voice) return Response.json({detail:"Unknown voice"}, {status:422});
    return pcmResponse([new Uint8Array(16000).fill(42)]);
  });
  const span = {language:"en", text:"First phrase.", speaker:1, start:0, end:4};
  p.enqueue(span);
  p.enqueue({...span, text:"Second phrase.", start:4, end:8});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests, [
    ["expired","First phrase."], [undefined,"First phrase."], [undefined,"Second phrase."],
  ]);
  assert.equal(events.filter(x=>x==="fallback").length, 1);
  assert.equal(events.filter(x=>x==="scheduled").length, 2);
  assert.equal(p.durations.predict(span).n, 0);
  for (const node of clock.scheduled) node.onended();
  assert.equal(p.busy, false);
});

test("duration and quiet time are private to the speaker, language and session", () => {
  const p = new SpeechPlayer();
  const s = {language:"ja", speaker:1, text:"こんにちは、皆さん。"};
  const first = p.durations.predict(s);
  p.durations.observe(s, 5, 1.4);
  const second = p.durations.predict(s);
  assert.ok(second.seconds > first.seconds && second.pause > first.pause && second.n === 1);
  assert.equal(p.durations.predict({...s, speaker:2}).n, 0);
  assert.equal(p.durations.predict({...s, language:"en"}).n, 0);
  assert.equal(p.switchLanguage().keepQueue, true);
  assert.equal(p.durations.predict(s).n, 1);
  p.reset();
  assert.deepEqual(p.durations.predict(s), first);
});

test("switching to full speech refreshes an open draft and never repeats a committed sentence", async () => {
  const spoken = [], ranges = [];
  const mt = new LiveTranslation(()=>{}, async text=>text);
  mt.spoken = true;
  mt.fullSpeech = false;
  mt.planSpeech = (text, language, ready, pace, range) => { ranges.push(range); };
  mt.onCommit = span => spoken.push(span.text);
  await mt.reset("en");
  const text = "你好。嗯，我们现在开始";
  await mt.update(text);
  assert.equal(mt.spans.at(-1).replies.get("en").text, "我们现在开始");
  await mt.setFullSpeech(true);
  await mt.update(text, false, "", true);
  assert.deepEqual(spoken, ["你好。", "嗯，我们现在开始"]);
  assert.deepEqual(ranges[0], {start:0,end:3});
});

test("a silence endpoint commits even one unpunctuated character without finalizing the session", async () => {
  const spoken = [], requests = [];
  const mt = new LiveTranslation(()=>{}, (text, target, signal, draft, context, budget) => {
    requests.push({text, budget});
    return "say " + text;
  });
  mt.spoken = mt.fullSpeech = mt.useDrafts = true;
  mt.planSpeech = () => undefined;
  mt.onCommit = span => spoken.push(span);
  await mt.reset("en");
  await mt.update("好");
  assert.equal(spoken.length, 0);
  await mt.update("好", false, "", true);
  await mt.update("好", false, "", true);
  await mt.update("好啊，我再说一遍", false, "", true);
  await mt.update("好啊，我再说一遍", true);
  assert.deepEqual(spoken.map(x => x.text), ["say 好", "say 啊，我再说一遍"]);
  assert.deepEqual(spoken.map(x => x.start), [0, 1]);
  assert.ok(requests.every(x => x.budget === undefined));
});

test("after silence the confirmation clock resets while timestamps stay continuous", () => {
  const s = begin("mic");
  s.update({...update(800,""), idle:true, turn_ms:0}, 1820);
  s.update({...update(1000,"你"), turn_ms:200}, 2040);
  s.update({...update(1800,"你好","你"), turn_ms:1000}, 2840);
  assert.deepEqual(s.rounds.map(r=>[r.end,r.phase]), [[1000,"预览"], [1800,"确认检查"]]);
});

test("idle acknowledgements release input timestamps but add no inference rounds", () => {
  const s = begin("mic");
  for (let i=1;i<=600;i++) {
    s.packet(quiet, 20*i, 20*i);
    s.update({type:"partial", segment:0, end_ms:i*20, idle:true}, 20*i+1);
  }
  assert.equal(s.rounds.length, 0);
  assert.equal(s.sent.size, 0);
  assert.equal(s.confirmed, "");
});

test("capture and echo adapters can be replaced independently, including a late reference", async () => {
  const resources = [];
  const context = {createMediaStreamSource(stream) {
    assert.equal(stream.name, "speaker");
    return node("reference");
  }};
  const node = id => ({context, id, connect(){}, disconnect(){resources.push(id);}});
  let listener;
  const playback = {watchOutput(f) { listener=f; return ()=>{listener=null;}; }};
  const control = new AbortController();
  const refs = [];
  const pipeline = await openCapture({context, signal:control.signal, playback,
    pickup:({settings})=>{
      assert.equal(settings.echo, false);
      return {node:node("mic"), close:()=>resources.push("release mic")};
    },
    echo:({input, reference})=>{
      assert.equal(input.id,"mic");
      reference(n=>refs.push(n?.id));
      return {node:node("clean"), close:()=>resources.push("release echo")};
    },
  });
  assert.equal(pipeline.node.id,"clean");
  listener({name:"speaker"});
  listener(null);
  assert.deepEqual(refs, ["reference",undefined]);
  control.abort();
  pipeline.close();
  assert.equal(listener,null);
  assert.deepEqual(resources, ["reference","clean","release echo","mic","release mic"]);
});

test("native echo setting, opt out, failed adapters and late permission release the device", async () => {
  const context = {};
  const controller = new AbortController(), signal = controller.signal;
  const seen = [];
  let closed = 0;
  function pickup({settings}) {
    seen.push(settings.echo);
    return {node:{context,connect(){},disconnect(){}}, close:()=>closed++};
  }
  const opts = {signal,context,pickup};
  (await openCapture(opts)).close();
  (await openCapture({...opts, settings:{echo:false}, echo:()=>assert.fail()})).close();
  await assert.rejects(openCapture({...opts, echo:()=>{throw new Error("invalid pipeline");}}));
  let finish;
  const pending = openCapture({...opts, pickup:settings=>new Promise(resolve=>{
    finish=()=>resolve(pickup(settings));
  })});
  controller.abort();
  finish();
  await assert.rejects(pending, {name:"AbortError"});
  assert.equal(closed,4);
  assert.deepEqual(seen,[true,false,false,true]);
});

test("output reference exists only while subscribed and is detached on disable", () => {
  const p = new SpeechPlayer();
  let stops = 0, connections=0;
  p.context = {close:async()=>{}, createMediaStreamDestination:()=>({
    stream:{getTracks:()=>[{stop:()=>stops++}]}
  })};
  p.output = {connect:()=>connections++, disconnect:()=>connections--};
  const ref = [];
  const release = p.watchOutput(x=>ref.push(x));
  const second = p.watchOutput(()=>{});
  assert.equal(connections,1);
  second();
  p.disable();
  assert.equal(ref.at(-1),null);
  release();
  assert.equal(stops,1);
  assert.equal(connections,0);
});

test("audio devices use explicit user selections and fail on an unavailable output", async () => {
  assert.deepEqual(constraints({deviceId:"usb",echo:false,denoise:true,gain:false}),{
    audio:{deviceId:{exact:"usb"},channelCount:1,echoCancellation:false,noiseSuppression:true,autoGainControl:false}
  });
  assert.equal(dbfs(0.1),-20);
  assert.equal(dbfs(0),-100);
  await routeOutput({}, "");
  await assert.rejects(routeOutput({}, "headphones"));
  const changes = [];
  await routeOutput({sinkId:"external",setSinkId:async id=>changes.push(id)}, "");
  assert.deepEqual(changes,[""]);
});

test("changing playout policy only affects the next submission and speed returns to 1x", async t => {
  const p = new SpeechPlayer();
  const ctx = p.context = audioClock();
  p.parallel = 2;
  const speeds = [];
  const enqueueBlock = p.schedule.bind(p);
  p.schedule = b => {
    speeds.push([b.source,b.speed]);
    return enqueueBlock(b);
  };
  const bytes = new Uint8Array(new Int16Array(48000*2).fill(512).buffer);
  t.mock.method(globalThis, "fetch", async () => pcmResponse([bytes]));
  const phrase = {text:"The meeting was postponed until next Thursday afternoon.",language:"en"};
  p.enqueue({...phrase,start:0,end:15});
  p.setNatural(false);
  assert.ok(p.plan("如果入场证件过期，请及时更换。","ja",true,8));
  p.enqueue({...phrase,start:15,end:32});
  p.setNatural(true);
  p.enqueue({...phrase,start:32,end:61});
  assert.deepEqual(p.queue.map(j=>j.natural),[true,false,true]);
  assert.equal(p.plan("如果入场证件过期，请及时更换。","ja",true,8),undefined);
  for (let i=0;i<55 && p.queue.length;i++) {
    await new Promise(resolve=>setImmediate(resolve));
    ctx.currentTime+=.11;
    p.pump();
  }
  assert.deepEqual([...new Set(speeds.map(([source])=>source))],[0,15,32]);
  assert.ok(speeds.filter(([source])=>source!==15).every(([,v])=>v===1));
  assert.ok(speeds.some(([source,v])=>source===15 && v>1));
  p.reset();
});


test("a short answer during silence only reuses an exact private translation", async () => {
  const calls = [], spoken = [], prepared = [], events = [];
  const mt = new LiveTranslation(() => {}, text => { calls.push(text); return "en " + text; });
  mt.spoken = mt.fullSpeech = mt.useDrafts = mt.experimentalScheduling = true;
  mt.onPrepare = s => prepared.push(s.text);
  mt.onCommit = s => spoken.push(s.text);
  mt.onForecast = event => events.push(event);
  mt.reset("en");
  const start = "明天的", tail = "会议几点开始？";
  for (const quiet of [0, 180, 300]) await mt.update(start, false, tail, false, quiet);
  assert.deepEqual(calls, []);
  for (const quiet of [500, 700, 900]) await mt.update(start, false, tail, false, quiet);
  assert.deepEqual(calls, [start + tail]);
  assert.deepEqual(spoken, []);
  assert.deepEqual(prepared, []);
  assert.equal(mt.text, "");
  await mt.update(start + tail, false, "", true);
  assert.deepEqual(events, ["start", "hit"]);
  assert.deepEqual(calls, [start + tail]);
  assert.deepEqual(spoken, ["en " + start + tail]);
});

test("short-answer predictions require a pause, natural playback and a stable preview", async () => {
  for (const option of ["fullSpeech", "experimentalScheduling", "busy", "enabled"]) {
    const calls = [], spoken = [], aborted = [];
    const mt = new LiveTranslation(() => {}, (text, target, signal) => {
      calls.push(text);
      signal.addEventListener("abort", () => aborted.push(text));
      return text;
    });
    mt.spoken = mt.useDrafts = true;
    mt.fullSpeech = option !== "fullSpeech";
    mt.experimentalScheduling = option !== "experimentalScheduling";
    mt.speechBusy = () => option === "busy";
    mt.onCommit = s => spoken.push(s.text);
    mt.reset("en");
    const start = "明天上午", tail = "九点在二楼开会。";
    await mt.update(start);
    calls.length = 0;
    for (const p of [tail, "九点，在二楼开会。", tail, tail]) {
      await mt.update(start, false, p, false, 500);
    }
    assert.deepEqual(calls, []);
    await mt.update(start, false, tail, false, 700);
    const expected = option === "enabled" ? [start + tail] : [];
    assert.deepEqual(calls, expected);
    await mt.update(start, false, "十点在二楼开会。", false, 900);
    assert.deepEqual(aborted, expected);
    assert.deepEqual(spoken, []);
    await mt.update(start + "十点在二楼开会。", false, "", true);
    assert.deepEqual(spoken, [start + "十点在二楼开会。"]);
  }
});

test("pause duration follows audio samples and resets on speech", () => {
  const r = new Results("mic");
  const frame = new Int16Array(320);
  r.packet(frame, 0, 0);
  assert.equal(r.quietMs, 0);
  r.packet(frame.fill(1000), 0, 0);
  frame.fill(0);
  for (let i = 0; i < 16; i++) r.packet(frame, 0, 0);
  assert.equal(r.quietMs, 320);
  r.packet(frame.fill(1000), 0, 0);
  assert.equal(r.quietMs, 0);
});
