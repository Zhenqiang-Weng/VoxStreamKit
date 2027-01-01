// Device choices are local to this page. Never send labels or IDs to the service.
export function constraints({deviceId = "", echo = true, denoise = true, gain = true} = {}) {
  return {audio:{channelCount:1, echoCancellation:echo, noiseSuppression:denoise,
    autoGainControl:gain, ...(deviceId && {deviceId:{exact:deviceId}})}};
}

export async function microphone(signal, input) {
  signal.throwIfAborted();
  const stream = await navigator.mediaDevices.getUserMedia(constraints(input));
  if (signal.aborted) {
    for (const track of stream.getTracks()) track.stop();
    signal.throwIfAborted();
  }
  return stream;
}

export async function routeOutput(context, id = "") {
  if ((context.sinkId || "") === id) return;
  if (!context.setSinkId) throw new Error("当前浏览器只能使用系统默认输出。");
  await context.setSinkId(id);
}

export function dbfs(rms) {
  return Math.round(20 * Math.log10(Math.min(1, Math.max(0.00001, rms))));
}

// Do not connect the microphone to a destination. Stop even if the dialog
// closes before the permission prompt resolves, or a device goes away.
export async function checkInput(signal, input, ready, level, ended) {
  signal.throwIfAborted();
  const context = new AudioContext();
  let source, media, timer;
  const close = () => {
    clearInterval(timer);
    source?.disconnect();
    media?.getTracks().forEach(t => t.stop());
    context.close().catch(() => {});
  };
  signal.addEventListener("abort", close, {once:true});
  try {
    await context.resume();
    media = await microphone(signal, input);
    if (signal.aborted) {
      media.getTracks().forEach(t => t.stop());
      return;
    }
    const track = media.getAudioTracks()[0];
    track.addEventListener("ended", ended, {once:true, signal});
    const analyser = context.createAnalyser();
    analyser.fftSize = 2048;
    const frames = new Float32Array(analyser.fftSize);
    source = context.createMediaStreamSource(media);
    source.connect(analyser);
    timer = setInterval(() => {
      analyser.getFloatTimeDomainData(frames);
      let sum = 0;
      for (const f of frames) sum += f * f;
      level(dbfs(Math.sqrt(sum / frames.length)));
    }, 80);
    ready(track.getSettings());
  } catch (error) {
    if (!signal.aborted) {
      signal.removeEventListener("abort", close);
      close();
      throw error;
    }
  }
}

// Play a quiet 300 ms device check only on an explicit click.
export async function checkOutput(signal, sink, volume) {
  signal.throwIfAborted();
  const context = new AudioContext();
  const close = () => context.close().catch(() => {});
  signal.addEventListener("abort", close, {once:true});
  try {
    await context.resume();
    await routeOutput(context, sink);
    signal.throwIfAborted();
    const tone = context.createOscillator();
    const gain = context.createGain();
    const start = context.currentTime + 0.03;
    tone.frequency.value = 500;
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(0.06 * volume, start + 0.025);
    gain.gain.setValueAtTime(0.06 * volume, start + 0.25);
    gain.gain.linearRampToValueAtTime(0, start + 0.30);
    tone.connect(gain).connect(context.destination);
    await new Promise(resolve => {
      tone.onended = resolve;
      signal.addEventListener("abort", resolve, {once:true});
      tone.start(start);
      tone.stop(start + 0.31);
    });
  } finally {
    signal.removeEventListener("abort", close);
    if (!signal.aborted) await close();
  }
}
