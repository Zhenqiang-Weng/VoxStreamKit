import {test} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {Results, pcm16, sse, wav} from "../src/qwen_asr_streamkit/web/session.mjs";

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
  const file = new URL("../src/qwen_asr_streamkit/web/capture.js",import.meta.url);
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
