// Chrome native AEC, with a reproducible delayed acoustic path or a real speaker and mic.
// Usage and measurement boundaries: benchmarks/TTS.md. No raw microphone audio is saved.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {execFileSync} = require("node:child_process");
const {chromium} = require("playwright-core");

const [mode, directory] = process.argv.slice(2);
const port = Number(process.env.VOX_BENCH_PORT ?? 8051);
const url = "http://127.0.0.1:" + port;
const rate = 48000;
const prompts = [
  ["Junhao", "明天的会议几点开始？"],
  ["Yuewen", "明天上午九点，在二楼开会。"],
  ["Junhao", "请问需要带身份证吗？"],
  ["Yuewen", "需要，请带上身份证和工作证。"],
  ["Junhao", "结束后我们一起吃午饭吧。"],
  ["Yuewen", "好，我们十二点在门口见。"],
];

const file = name => path.join(directory, name);
const save = (name, value) => fs.writeFileSync(file(name), JSON.stringify(value, null, 2)+"\n");
const read = name => JSON.parse(fs.readFileSync(file(name)));
const ms = n => Math.round(1000*n/rate);
const samples = t => Math.round(t*rate/1000);

function mono(bytes, channels) {
  assert([1,2].includes(channels));
  const data = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length/2);
  const pcm = new Float32Array(data.length/channels);
  for (let i=0;i<data.length;i++) pcm[Math.floor(i/channels)] += data[i]/32768/channels;
  return pcm;
}

function writeWave(name, pcm) {
  const audio = Buffer.alloc(44+2*pcm.length);
  audio.write("RIFF"); audio.writeUInt32LE(audio.length-8,4);
  audio.write("WAVEfmt ",8); audio.writeUInt32LE(16,16);
  audio.writeUInt16LE(1,20); audio.writeUInt16LE(1,22);
  audio.writeUInt32LE(rate,24); audio.writeUInt32LE(rate*2,28);
  audio.writeUInt16LE(2,32); audio.writeUInt16LE(16,34);
  audio.write("data",36); audio.writeUInt32LE(audio.length-44,40);
  for (let i=0;i<pcm.length;i++) {
    audio.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(pcm[i]*32768))),44+2*i);
  }
  fs.writeFileSync(file(name), audio);
}
function wave(name) {
  const b = fs.readFileSync(file(name));
  assert(b.toString("ascii",8,16)==="WAVEfmt " && b.readUInt32LE(24)===rate &&
    b.readUInt16LE(22)===1 && b.readUInt16LE(34)===16 && b.toString("ascii",36,40)==="data");
  return mono(b.subarray(44),1);
}
function normalize(data, rms) {
  let power = 0, peak = 0;
  for (const x of data) {power += x*x; peak=Math.max(peak,Math.abs(x));}
  assert(peak>0.01,"Empty stimulus");
  const gain = Math.min(.94/peak,rms/Math.sqrt(power/data.length));
  return data.map(x=>x*gain);
}

async function sources() {
  for (const [i,[voice,text]] of prompts.entries()) {
    const result=await fetch(url+"/v1/audio/speech", {method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify({voice,text,language:"zh"})});
    assert(result.ok && Number(result.headers.get("X-Sample-Rate"))===rate);
    const audio=mono(Buffer.from(await result.arrayBuffer()),Number(result.headers.get("X-Channels")));
    console.log("turn",i+1,voice,ms(audio.length),"ms");
    writeWave("near-"+i+".wav",normalize(audio,0.085));
  }
}

async function main(){
  if (mode==="devices") {
    console.log(physicalStatus());
    return;
  }
  assert(directory && ["sources","live","simulate","physical"].includes(mode),
    "Usage: node benchmarks/echo_replay.cjs devices | sources|live|simulate|physical OUTPUT_DIR");
  fs.mkdirSync(directory,{recursive:true});
  if (mode==="sources") return sources();
  if (mode==="live") return liveRun();
  return compare(mode==="physical");
}

async function openTest({physical=false,mic}={}) {
  // Muting the whole page can mute the AEC reference too. Disable the device
  // output after rendering for software tests, and never change system volume.
  const args = ["--autoplay-policy=no-user-gesture-required","--disable-background-timer-throttling"];
  if (!physical) args.push("--disable-audio-output","--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream");
  if (mic) args.push("--use-file-for-fake-audio-capture="+path.resolve(file(mic))+"%noloop");
  const browser=await chromium.launch({channel:"chrome",headless:true,ignoreDefaultArgs:["--mute-audio"],args});
  try {
    const page=await browser.newPage();
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    if (physical) await page.context().grantPermissions(["microphone"],{origin:url});
    await page.route("**/stimuli/*.wav",route=>route.fulfill({
      path:file(path.basename(new URL(route.request().url()).pathname)), contentType:"audio/wav"}));
    await page.goto(url);
    await page.waitForSelector("#service[data-state=ok]",{timeout:12000});
    return {page,errors,browser};
  } catch(e) {await browser.close(); throw e;}
}

// Clean near end. Collect the translated output from the normal live UI,
// without loading another speaker's input until the prior FIFO is empty.
async function liveRun() {
  const {page,errors,browser}=await openTest();
  try {
    await page.selectOption("#target","en");
    await page.evaluate(async count=>{
      const {plugins}=await import("/demo/audio-plugins.mjs");
      const {SpeechPlayer}=await import("/demo/speech.mjs");
      const {Results}=await import("/demo/session.mjs");
      const now=()=>performance.now();
      window.trials=[];
      window.rendered=[];
      let active;
      const enable=SpeechPlayer.prototype.enable, enqueue=SpeechPlayer.prototype.enqueue,
        schedule=SpeechPlayer.prototype.schedule, update=Results.prototype.update,
        packet=Results.prototype.packet;
      SpeechPlayer.prototype.enable=async function() {
        window.player=this;
        await enable.call(this);
      };
      Results.prototype.packet=function(pcm,at,sent) {
        const level=packet.call(this,pcm,at,sent);
        if(active && level>=10**(-54/20)) active.lastVoice=at+pcm.length/16;
        return level;
      };
      Results.prototype.update=function(e,at) {
        const result=update.call(this,e,at);
        if(e.type==="ready" && (e.silence_ms!==1000 || e.chunk_ms!==200 || e.commit_ms!==1000))
          throw Error("Expected the default microphone cadence");
        if (active && !e.idle && e.compute_ms!=null) {
          active.rounds.push(this.rounds.at(-1).lag);
          active.stable.push({at,count:this.confirmed.length});
        }
        if (active && e.endpoint) {
          active.endpoints.push({at,text:e.text,confirmed:this.confirmed.length});
        }
        return result;
      };
      SpeechPlayer.prototype.enqueue=function(span) {
        active.phrases.push({source:span.start,end:span.end,translation:span.text,at:now()});
        return enqueue.call(this,span);
      };
      SpeechPlayer.prototype.schedule=function(block) {
        const lead=schedule.call(this,block);
        const phrase=active.phrases.find(p=>p.source===block.source);
        const start=this.until-block.frames/block.rate;
        phrase.first ??= now()+lead;
        phrase.clockStart ??= start;
        phrase.clockEnd=this.until;
        if(block.rate!==48000 || block.channels!==2 || block.frames!==block.rawFrames || block.speed!==1)
          throw Error("Expected stereo 48 kHz at original speed");
        const v=block.data;
        rendered[active.index].push({clock:start,bytes:new Uint8Array(v.buffer,v.byteOffset,v.byteLength).slice()});
        return lead;
      };
      const raw=await Promise.all(Array.from({length:count},(_,i)=>fetch("/stimuli/near-"+i+".wav").then(r=>r.arrayBuffer())));
      plugins.pickup=async ({context})=>{
        const node=context.createGain();
        const clips=await Promise.all(raw.map(x=>context.decodeAudioData(x)));
        window.say=i=>{
          const src=context.createBufferSource();
          src.buffer=clips[i];
          src.connect(node);
          active={index:i,at:now(),duration:src.buffer.duration*1000,rounds:[],stable:[],endpoints:[],phrases:[],
            peakBuffer:0,peakCount:0,startBuffer:player.playback.buffered};
          trials.push(active);
          rendered.push([]);
          src.start();
        };
        const id=setInterval(()=>{
          if(!active) return;
          const {buffered,count}=player.playback;
          active.peakBuffer=Math.max(buffered,active.peakBuffer);
          active.peakCount=Math.max(count,active.peakCount);
        },20);
        return {node,close(){clearInterval(id)}};
      };
    },prompts.length);
    await page.click("#speak");
    await page.waitForSelector("#playMode");
    assert.equal(await page.inputValue("#playMode"),"natural");
    await page.click("#record");
    await page.waitForFunction(()=>document.querySelector("#state").textContent==="录音中");
    for (let i=0;i<prompts.length;i++) {
      await page.evaluate(i=>say(i),i);
      await page.waitForFunction(()=>{
        const t=trials.at(-1);
        return performance.now()>t.at+t.duration && t.endpoints.length &&
          t.phrases.at(-1)?.end===t.endpoints.at(-1).confirmed && !player.busy;
      },null,{timeout:30000});
      const item=await page.evaluate(()=>{
        const t=trials.at(-1);
        t.done=performance.now();
        t.endBuffer=player.playback.buffered;
        return t;
      });
      console.log("live",i+1,item.endpoints.map(e=>e.text),item.phrases.length,Math.round(item.done-item.lastVoice));
      await page.waitForTimeout(260);
    }
    await page.click("#stop");
    await page.waitForFunction(()=>document.querySelector("#state").textContent==="转写完成");
    const live=await page.evaluate(()=>({trials,retained:player.queue.length+player.nodes.size+player.onClock.size,
      warning:document.querySelector("#error").textContent}));
    assert.deepEqual(errors,[]);
    assert(!live.warning && !live.retained);
    for(const t of live.trials) {
      const clip=await page.evaluate(i=>{
        const frames=rendered[i];
        let s="";
        const base=frames[0].clock;
        for(const frame of frames) {
          const offset=Math.round((frame.clock-base)*48000)*4;
          if(offset<s.length) throw Error("overlapping output");
          s+="\0".repeat(offset-s.length);
          for(let k=0;k<frame.bytes.length;k+=8192) s+=String.fromCharCode(...frame.bytes.subarray(k,k+8192));
        }
        return btoa(s);
      },t.index);
      writeWave("far-"+t.index+".wav",mono(Buffer.from(clip,"base64"),2));
    }
    save("live.json",live);
  } finally {await browser.close();}
}

// Replay the very same translated PCM and input file for all AEC settings.
// Silence before/after each render separates endpoint decisions on the input clock.
function fixture(physical) {
  const {trials}=read("live.json");
  assert(trials.length===prompts.length);
  const near=trials.map(t=>wave("near-"+t.index+".wav"));
  const far=trials.map(t=>wave("far-"+t.index+".wav"));
  let next=1000;
  const turns=trials.map((t,i)=>{
    const start=next, stop=start+ms(near[i].length);
    const render=stop+1700, end=render+ms(far[i].length);
    next=end+1850;
    return {i,start,stop,render,end,next,source:prompts[i][1],translation:t.phrases.map(p=>p.translation).join(" ")};
  });
  const render=new Float32Array(samples(next)), input=render.slice();
  for (const t of turns) {
    input.set(near[t.i],samples(t.start));
    render.set(far[t.i],samples(t.render));
  }
  writeWave("reference.wav",render);
  if (physical) writeWave("near.wav",input);
  else {
    // One direct path and two early reflections. Noise is seeded for exact A/B input.
    let seed=82313;
    const taps=[[90,0.22],[103,0.072],[127,-0.035]];
    for(const [delay,gain] of taps) {
      const d=samples(delay);
      for(let i=d;i<input.length;i++) input[i]+=render[i-d]*gain;
    }
    for(let i=0;i<input.length;i++){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      input[i]+=(seed/2147483648-1)*0.0007;
    }
    writeWave("microphone.wav",input);
  }
  return {turns,total:next};
}

function physicalStatus() {
  if(process.platform!=="darwin") throw Error("This preflight requires macOS");
  const profile=JSON.parse(execFileSync("system_profiler",["SPAudioDataType","-json"],{encoding:"utf8"}));
  const devices=profile.SPAudioDataType.flatMap(x=>x._items??[]);
  const current=key=>devices.find(d=>d[key]==="spaudio_yes");
  const mic=current("coreaudio_default_audio_input_device");
  const out=current("coreaudio_default_audio_output_device");
  const volume=execFileSync("osascript",["-e","get volume settings"],{encoding:"utf8"});
  const summary={input:mic?._name,output:out?._name,volume:Number(volume.match(/output volume:(\d+)/)?.[1]),
    muted:!volume.includes("output muted:false")};
  if(!mic || !out || /virtual|blackhole|loopback|soundflower/i.test(JSON.stringify(mic)) ||
    !/built.?in/i.test(out.coreaudio_device_transport??"") || summary.muted || !summary.volume)
    throw Error("Require a real default microphone and unmuted built-in speakers. Detected "+JSON.stringify(summary));
  return summary;
}

async function capture(spec,policy,physical) {
  const hw=physical ? physicalStatus():null;
  const {page,browser,errors}=await openTest({physical,mic:physical?null:"microphone.wav"});
  try {
    await page.selectOption("#target","");
    await page.evaluate(async ({policy,physical,total})=>{
      const {browserPickup}=await import("/demo/capture.mjs");
      const {plugins}=await import("/demo/audio-plugins.mjs");
      const {Results}=await import("/demo/session.mjs");
      const set=(id,v)=>{document.getElementById(id).checked=v;};
      set("echo",policy!=="off");
      set("denoise",policy==="default");
      set("autoGain",policy==="default");
      const report=window.report={policy,physical,levels:[],events:[],total};
      const play=new AudioContext();
      await play.resume();
      const data=async name=>(await fetch("/stimuli/"+name+".wav")).arrayBuffer();
      const reference=play.createBufferSource();
      reference.buffer=await play.decodeAudioData(await data("reference"));
      const gain=play.createGain();
      gain.gain.value=physical ? 0.32 : 1;
      reference.connect(gain).connect(play.destination);
      reference.onended=()=>{report.ended=true;};
      const stop=()=>play.close();
      const update=Results.prototype.update,packet=Results.prototype.packet;
      let begin;
      Results.prototype.packet=function(pcm,start,sent) {
        const rms=packet.call(this,pcm,start,sent);
        report.first ??= start-begin;
        report.levels.push(rms*rms);
        return rms;
      };
      Results.prototype.update=function(e,at){
        const result=update.call(this,e,at);
        if(e.type==="ready") report.ready=[e.chunk_ms,e.commit_ms,e.silence_ms,e.silence_db];
        if(e.type==="done") report.done=e.duration_ms;
        if(!e.idle && e.text!==undefined) report.events.push({
          t:e.end_ms+report.first,at:at-begin,segment:e.segment,text:e.text,stable:e.stable_text,
          final:e.final,endpoint:e.endpoint,lag:e.compute_ms==null ? null : this.rounds.at(-1).lag
        });
        return result;
      };
      const near=physical ? await data("near") : null;
      plugins.pickup=async opts=>{
        const {context}=opts;
        const source=physical ? context.createBufferSource():null;
        if(source) source.buffer=await context.decodeAudioData(near);
        const stage=await browserPickup(opts);
        try {
          const s=stage.track.getSettings();
          const virtual=/blackhole|loopback|soundflower|virtual|fake|模拟/i.test(stage.track.label);
          if(physical===virtual || (physical && !stage.track.label))
            throw Error("Unexpected microphone route");
          report.track={echo:s.echoCancellation,noise:s.noiseSuppression,autoGain:s.autoGainControl,
            sampleRate:s.sampleRate,simulated:virtual};
          if(s.echoCancellation!==(policy!=="off")) throw Error("AEC setting not applied");
          const node=context.createGain();
          stage.node.connect(node);
          // On a real device only the echo is acoustic. The two synthetic
          // near-end voices are injected after AEC, not sent to the speaker.
          if(source) source.connect(node);
          begin=performance.now();
          reference.start();
          source?.start();
          window.finishProbe=stop;
          return {node,track:stage.track,close(){stage.node.disconnect();stage.close();}};
        } catch(e) {stage.close();throw e;}
      };
    },{policy,physical,total:spec.total});
    await page.click("#record");
    await page.waitForFunction(()=>report.ended || document.querySelector("#error").textContent,
      null,{timeout:spec.total+12000});
    assert(await page.evaluate(()=>report.ended),await page.textContent("#error"));
    await page.waitForTimeout(240);
    await page.click("#stop");
    await page.waitForFunction(()=>document.querySelector("#state").textContent==="转写完成");
    const r=await page.evaluate(async()=>{await finishProbe();return report;});
    assert.deepEqual(errors,[]);
    assert.deepEqual(r.ready,[200,1000,1000,-48]);
    assert(Math.abs(r.done-spec.total)<1300,"Incomplete recording");
    return {...r,hw};
  } finally {await browser.close();}
}

function summarize(spec,r) {
  const norm=s=>s.toLowerCase().replace(/[^\p{L}\p{N}]/gu,"");
  const db=values=>10*Math.log10(1e-12+values.reduce((x,y)=>x+y,0)/values.length);
  const byTime=(lo,hi)=>r.levels.slice(Math.max(0,Math.round((lo-r.first)/20)),Math.round((hi-r.first)/20));
  const items=spec.turns.map(t=>{
    const input=r.events.filter(e=>e.t>=t.start && e.t<t.render);
    const output=r.events.filter(e=>e.t>=t.render && e.t<t.next);
    const last=input.filter(e=>e.endpoint);
    const overlap=output.some(e=>/[a-z]{3}/i.test(e.text) &&
      e.text.toLowerCase().match(/[a-z]{3,}/g).some(token=>t.translation.toLowerCase().includes(token)));
    const words=output.some(e=>norm(e.text));
    const active=byTime(t.render+90,t.end+90);
    return {i:t.i,sourceClean:norm(last.map(e=>e.text).join(""))===norm(t.source),
      sourceEndpoints:last.length,sourceEndMs:last.length?last.at(-1).at-t.stop:null,
      nearDb:db(byTime(t.start,t.stop)),echoDb:db(active),aboveGateMs:active.filter(p=>p>=10**-4.8).length*20,
      anyText:words,englishOverlap:overlap,committed:output.some(e=>!!norm(e.stable)),
      finalText:output.some(e=>e.final && !!norm(e.text)),extraEndpoint:output.some(e=>e.endpoint)};
  });
  const count=k=>items.filter(t=>t[k]).length;
  return {policy:r.policy,physical:r.physical,track:r.track,turns:items.length,
    sourceClean:count("sourceClean"),anyText:count("anyText"),committed:count("committed"),
    finalText:count("finalText"),extraEndpoint:count("extraEndpoint"),
    englishOverlap:count("englishOverlap"),
    echoDb:db(spec.turns.flatMap(t=>byTime(t.render+90,t.end+90))),items};
}

async function compare(physical) {
  if(physical) physicalStatus();
  const spec=fixture(physical);
  const prefix=physical?"physical":"simulated";
  save(prefix+"-timeline.json",spec);
  for(const policy of ["off","on","default"]) {
    console.log(prefix,policy,spec.total+" ms",new Date().toISOString());
    const data=await capture(spec,policy,physical);
    const result=summarize(spec,data);
    // Do not save room audio, device identifiers or incidental room transcripts.
    if(!physical) save(prefix+"-"+policy+"-events.json",data);
    save(prefix+"-"+policy+".json",result);
    const {items,...metrics}=result;
    console.log(metrics);
  }
}

if (require.main===module) main().catch(error => {console.error(error.message); process.exitCode=1;});
