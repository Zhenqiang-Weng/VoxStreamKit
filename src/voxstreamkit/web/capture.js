// The AudioContext resamples to 16 kHz. The processor only batches and quantizes.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Int16Array(320);
    this.used = 0;
    this.port.onmessage = () => {
      this.stopped = true;
      if (this.used) this.flush();
      this.port.postMessage({finished: true});
    };
  }
  flush() {
    const pcm = this.buffer.slice(0, this.used);
    this.port.postMessage({pcm, start: this.start}, [pcm.buffer]);
    this.used = 0;
  }
  process(inputs, outputs) {
    if (this.stopped) return false;
    // A push-to-talk source can have zero active channels between turns.
    // Keep the PCM clock moving with the worklet's silent output quantum.
    const audio = inputs[0][0] ?? outputs[0][0];
    if (audio) {
      for (let i = 0; i < audio.length; ++i) {
        if (!this.used) this.start = (currentFrame + i) / sampleRate;
        this.buffer[this.used++] = Math.max(-32768, Math.min(32767, Math.round(audio[i] * 32768)));
        if (this.used === this.buffer.length) this.flush();
      }
    }
    // Output stays silent. Never monitor the microphone through the speakers.
    return true;
  }
}
registerProcessor("streamkit-capture", Capture);
