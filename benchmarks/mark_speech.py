"""Optional offline clock reference. No VAD output is passed to ASR."""

import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .realtime import DATA, clips
else:
    from realtime import DATA, clips


def bounds(probabilities):
    # Require at least 96 ms in speech. Backdate to the first frame of the run.
    active = np.asarray(probabilities) >= 0.5
    hits = np.flatnonzero(np.convolve(active.astype(int), np.ones(3), mode="valid") == 3)
    if not hits.size:
        raise ValueError("No 96 ms speech interval")
    return int(hits[0]) * 32, int(hits[-1] + 3) * 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["fleurs", "fleurs2", "fleurs3"], default="fleurs")
    args = parser.parse_args()
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    net = ort.InferenceSession(
        str(DATA / ".venv" / "silero_vad" / "data" / "silero_vad.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    target = Path(__file__).parent / "results" / "realtime"
    target.mkdir(parents=True, exist_ok=True)
    file = "speech.csv" if args.source == "fleurs" else f"speech-{args.source}.csv"
    with (target / file).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["source", "duration_ms", "voice_start_ms", "voice_end_ms"])
        for name, pcm, _ in clips(args.source):
            state = np.zeros((2, 1, 128), np.float32)
            padded = np.pad(pcm.astype(np.float32) / 32768, (64, -len(pcm) % 512))
            probs = []
            for i in range(0, len(pcm), 512):
                frame = padded[None, i : i + 576]
                prob, state = net.run(None, {"input": frame, "sr": np.array(16000), "state": state})
                probs.append(prob.item())
            start, end = bounds(probs)
            writer.writerow([name, len(pcm) / 16, start, min(end, len(pcm) / 16)])


if __name__ == "__main__":
    main()
