import {PACKET, RATE, pcm16, sse, wav} from "./session.mjs";
import {browserPickup, openCapture} from "./capture.mjs";

async function problem(response) {
  if (response.status === 503) return new Error("识别服务繁忙，请稍后再试。");
  if (response.status === 413) return new Error("转换后的文件超过服务端限制，请分段上传。");
  return new Error("请求失败（HTTP " + response.status + "），请检查音频格式和服务状态。");
}

export async function upload(job, file, limit) {
  const {signal, results, update, state} = job;
  if (!file.size) throw new Error("音频文件为空。");
  if (file.size > 128 * 1024 ** 2) throw new Error("文件超过 128 MiB，请分段上传。");
  state("正在解码");
  const decoder = new OfflineAudioContext(1, 1, RATE);
  const audio = await decoder.decodeAudioData(await file.arrayBuffer());
  signal.throwIfAborted();
  if (audio.length * 2 + 44 > limit) {
    throw new Error("转换后超过服务端限制，请将音频分成不超过 " +
      Math.floor((limit - 44) / (RATE * 2)) + " 秒的片段。");
  }
  const form = new FormData();
  form.set("file", wav(pcm16(audio)), "audio.wav");
  form.set("stream", "true");
  if (job.fusion) form.set("fusion_rounds", job.fusion);
  job.length = audio.duration * 1000;
  state("正在上传");
  results.requestAt = performance.now();
  const response = await fetch("./v1/audio/transcriptions", {method:"POST", body:form, signal});
  if (!response.ok) throw await problem(response);
  if (!response.headers.get("content-type")?.startsWith("text/event-stream")) {
    throw new Error("当前服务不支持 SSE，请升级到 VoxStreamKit v0.3.0 或更高版本。");
  }
  for await (const event of sse(response.body)) {
    signal.throwIfAborted();
    update(event);
    if (event.type === "ready") state("正在转写", "live");
    if (event.type === "done") return;
  }
  throw new Error("响应提前结束，已保留确认文字。");
}

export async function live(job) {
  const {signal, results, state, update} = job;
  const mic = results.mode === "mic";
  const native = !job.plugins?.pickup || job.plugins.pickup === browserPickup;
  if (mic && ((native && !navigator.mediaDevices?.getUserMedia) || !window.AudioWorkletNode)) {
    throw new Error("麦克风需要支持音频采集的浏览器，请使用 localhost、127.0.0.1 或 HTTPS。");
  }
  // Start the audio context inside the click gesture, before any network requests.
  const context = new AudioContext({sampleRate:RATE});
  let media, sample, ws, source, capture, timer, deadline;
  const release = () => {
    clearTimeout(timer);
    clearTimeout(deadline);
    media?.close();
    if (capture) { capture.port.close(); capture.disconnect(); }
    source?.disconnect();
    if (context.state !== "closed") context.close().catch(() => {});
    if (ws && ws.readyState < WebSocket.CLOSING) ws.close();
  };
  signal.addEventListener("abort", release, {once:true});
  try {
    await context.resume();
    signal.throwIfAborted();
    if (context.sampleRate !== RATE) throw new Error("此浏览器不支持 16 kHz 采集，请切换浏览器。");
    if (mic) {
      state("等待麦克风授权");
      await context.audioWorklet.addModule("./demo/capture.js");
      signal.throwIfAborted();
      media = await openCapture({...job.plugins, context, signal, settings:job.microphone, playback:job.playback});
    } else {
      state("加载示例");
      const response = await fetch("./demo/sample.wav", {signal});
      if (!response.ok) throw new Error("示例音频不可用，请上传本地文件。");
      sample = await context.decodeAudioData(await response.arrayBuffer());
      job.length = sample.duration * 1000;
    }
    signal.throwIfAborted();
    state("连接中");
    const url = new URL("./v1/audio/stream", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    if (job.fusion) url.searchParams.set("fusion_rounds", job.fusion);
    if (job.followVoice) url.searchParams.set("follow_voice", "1");
    if (mic && job.silenceMs) {
      url.searchParams.set("silence_ms", job.silenceMs);
      url.searchParams.set("silence_db", job.silenceDb);
    }
    ws = new WebSocket(url);
    await new Promise((resolve, reject) => {
      let finishing = false;
      const fail = message => reject(new Error(message));
      const timeout = () => {
        clearTimeout(deadline);
        deadline = setTimeout(() => fail("长时间未收到服务响应，请检查连接。"), 30000);
      };
      timeout();
      signal.addEventListener("abort", () => reject(signal.reason), {once:true});
      ws.onerror = () => fail("无法连接 WebSocket，请检查识别服务。");
      ws.onclose = () => fail("连接提前断开，已保留确认文字。");
      const send = (pcm, startAt) => {
        if (signal.aborted || finishing || ws.readyState !== WebSocket.OPEN) return;
        if (ws.bufferedAmount > RATE * 10 || results.sent.size > 300) {
          fail("音频积压超过 5 秒，请稍后重试。");
          return;
        }
        const rms = results.packet(pcm, startAt, performance.now());
        ws.send(pcm);
        job.input(rms);
      };
      const finish = () => {
        if (signal.aborted || finishing || ws.readyState !== WebSocket.OPEN) return;
        finishing = true;
        clearTimeout(timer);
        media?.close();
        source.disconnect();
        if (context.state !== "closed") context.suspend().catch(() => {});
        state("正在定稿");
        timeout();
        ws.send(JSON.stringify({type:"finish"}));
      };
      function record() {
        capture = new AudioWorkletNode(context, "streamkit-capture", {
          channelCount:1, channelCountMode:"explicit", outputChannelCount:[1],
        });
        capture.port.onmessage = ({data}) => {
          if (data.finished) finish();
          else send(data.pcm, performance.now() - 1000 * (context.currentTime - data.start));
        };
        capture.onprocessorerror = () => fail("麦克风音频处理失败。");
        source = media.node;
        source.connect(capture).connect(context.destination);
        const stop = () => {
          if (finishing || signal.aborted) return;
          state("正在收尾");
          capture.port.postMessage("flush");
        };
        if (media.track) {
          media.track.onended = stop;
          if (media.track.readyState === "ended") return stop();
        }
        job.stop = stop;
        state("录音中", "live");
      }
      function play() {
        const pcm = pcm16(sample);
        source = context.createBufferSource();
        source.buffer = sample;
        source.connect(context.destination);
        const start = context.currentTime;
        let pos = 0;
        // Follow the local playback clock, including a short final packet.
        function sendDue(stop = false, ended = false) {
          if (signal.aborted || finishing) return;
          // The audio clock can start late or pause. Sample both clocks together
          // so opening the output device isn't counted as recognition latency.
          const elapsed = context.currentTime - start;
          const epoch = performance.now() - elapsed * 1000;
          const limit = ended ? pcm.length : Math.min(pcm.length, Math.floor(elapsed * RATE));
          while (pos + PACKET <= limit || (stop && pos < limit)) {
            const end = Math.min(limit, pos + PACKET);
            send(pcm.subarray(pos, end), epoch + pos * 1000 / RATE);
            pos = end;
          }
          if (stop) finish();
          else timer = setTimeout(sendDue, 10);
        }
        source.onended = () => sendDue(true, true);
        source.start(start);
        job.stop = () => { sendDue(true); source.stop(); };
        state("示例播放中", "live");
        sendDue();
      }
      ws.onmessage = ({data}) => {
        if (signal.aborted) return;
        try {
          const event = JSON.parse(data);
          timeout();
          update(event);
          if (event.type === "ready") mic ? record() : play();
          if (event.type === "done") resolve();
        } catch (error) { reject(error); }
      };
    });
  } finally {
    signal.removeEventListener("abort", release);
    release();
  }
}
