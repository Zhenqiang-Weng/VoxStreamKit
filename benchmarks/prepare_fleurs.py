"""Build one of three fixed Mandarin streams from FLEURS test clips."""

import argparse
import io
import struct
import tarfile
import wave
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

BASE = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    "70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/"
)
ROOT = Path(__file__).parent / "data"


def fetch(name, path, limit):
    if not path.exists():
        request = Request(BASE + name, headers={"Range": f"bytes=0-{limit - 1}"})
        with urlopen(request, timeout=90) as response:
            path.write_bytes(response.read(limit))


def pcm16(blob):
    # Read little-endian IEEE float mono WAVs without introducing a scipy dependency.
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("Expected WAV input")
    offset = 12
    while offset + 8 <= len(blob):
        tag, size = struct.unpack_from("<4sI", blob, offset)
        offset += 8
        if tag == b"fmt " and struct.unpack_from("<HHIIHH", blob, offset) != (
            3,
            1,
            16000,
            64000,
            4,
            32,
        ):
            raise ValueError("Expected 16 kHz mono float32")
        if tag == b"data":
            samples = np.frombuffer(blob, dtype="<f4", count=size // 4, offset=offset)
            return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
        offset += size + size % 2
    raise ValueError("Missing WAV data")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", type=Path, default=ROOT / "test.tsv")
    p.add_argument("--archive", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--second", action="store_true", help="Use test clips 17 to 32 for validation"
    )
    group.add_argument("--third", action="store_true", help="Next 16 previously unseen sentences")
    args = p.parse_args()
    stem = "fleurs3" if args.third else "fleurs2" if args.second else "fleurs"
    skip = 32 if args.third else 16 if args.second else 0
    archive_path = args.archive or ROOT / (
        "fleurs-test-32m.tar.gz" if args.third else "test-prefix.tar.gz"
    )
    ROOT.mkdir(exist_ok=True)
    fetch("test.tsv", args.tsv, 1024 * 1024)
    fetch("audio/test.tar.gz", archive_path, (32 if args.third else 16) * 1024 * 1024)
    labels = {}
    for row in args.tsv.read_text(encoding="utf-8").splitlines():
        fields = row.split("\t")
        labels[fields[1]] = fields
    refs, clips, manifest = [], [], []
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(archive_path.read_bytes()), mode="r|gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            name = Path(item.name).name
            fields = labels[name]
            key = "".join(c for c in fields[3].casefold() if c.isalnum())
            if skip:
                seen.add(key)
                skip -= 1
                continue
            if args.third and key in seen:
                continue
            seen.add(key)
            clip = pcm16(archive.extractfile(item).read())
            if clip.size != int(fields[5]):
                raise ValueError(f"Incorrect frame count for {name}")
            clips.append(clip)
            refs.append(fields[3])
            manifest.append(f"{name}\t{clip.size}")
            if len(clips) == 16:
                break
    if len(clips) != 16:
        raise ValueError("Expected 16 utterances")
    with wave.open(str(ROOT / f"{stem}.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(np.concatenate(clips).tobytes())
    (ROOT / f"{stem}.txt").write_text("\n".join(refs) + "\n", encoding="utf-8")
    (ROOT.parent / f"{stem}-clips.tsv").write_text("\n".join(manifest) + "\n")
    print(len(clips), "clips,", sum(c.size for c in clips) / 16000, "seconds")


if __name__ == "__main__":
    main()
