import {microphone} from "./devices.mjs";

// Both plugins run in the input AudioContext. Downstream code sees only
// one AudioNode; the worklet and the WebSocket transport stay unchanged.
export async function browserPickup({context, signal, settings}) {
  const stream = await microphone(signal, settings);
  const close = () => stream.getTracks().forEach(track => track.stop());
  try {
    return {node:context.createMediaStreamSource(stream), track:stream.getAudioTracks()[0], close};
  } catch (error) {
    close();
    throw error;
  }
}

// The native AEC runs on the device track. It requires no render tap.
export const browserEcho = ({input}) => ({node:input});

export async function openCapture({
  context, signal, settings = {}, playback,
  pickup = browserPickup, echo = browserEcho,
}) {
  const cleanup = [];
  let closed = false;
  function close() {
    if (closed) return;
    closed = true;
    signal.removeEventListener("abort", close);
    for (const release of cleanup.reverse()) {
      try { release(); } catch { /* One plugin must not keep the microphone open. */ }
    }
  }
  function own(release) {
    if (closed) release();
    else cleanup.push(release);
  }
  function register(stage) {
    own(() => {
      try { stage?.node?.disconnect(); } finally { stage?.close?.(); }
    });
    signal.throwIfAborted();
    if (!stage?.node?.connect || stage.node.context !== context) {
      throw new TypeError("音频插件需要返回当前采集上下文的 AudioNode");
    }
  }
  signal.throwIfAborted();
  signal.addEventListener("abort", close, {once:true});
  try {
    const enabled = settings.echo !== false && !!echo;
    const raw = await pickup({context, signal, settings:{...settings,
      echo:enabled && echo === browserEcho}});
    register(raw);
    const reference = listen => {
      // Adapt the playout clock/rate through a MediaStream, never by wiring
      // a playback node directly to a node in another AudioContext.
      if (!playback || closed) return () => {};
      let prior;
      const off = playback.watchOutput(stream => {
        prior?.disconnect();
        prior = stream ? context.createMediaStreamSource(stream) : null;
        listen(prior);
      });
      let active = true;
      const release = () => {
        if (!active) return;
        active = false;
        off();
        prior?.disconnect();
      };
      own(release);
      return release;
    };
    let output = raw;
    if (enabled && echo !== browserEcho) {
      output = await echo({context, input:raw.node, signal, reference});
      register(output);
    }
    return {node:output.node, track:raw.track, close};
  } catch (error) {
    close();
    throw error;
  }
}
