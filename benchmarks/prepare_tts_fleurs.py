"""Prepare a repeatable 24-clip real Mandarin test with independent references."""

import argparse
import hashlib
import json
import random
import tarfile
import wave
from pathlib import Path

from benchmarks.prepare_fleurs import ROOT, fetch, pcm16
from benchmarks.prepare_tts_questions import RATE, assemble


def select(labels, archive_path, seed):
    # Exclude *all* speakers reading scripts used in the three ASR fixtures.
    previous = {
        labels[line.split()[0]][0]
        for path in ROOT.parent.glob("fleurs*-clips.tsv")
        for line in path.read_text().splitlines()
    }
    pool = []
    with tarfile.open(archive_path, mode="r|gz") as archive:
        count = 0
        for entry in archive:
            if not entry.isfile():
                continue
            fields = labels[Path(entry.name).name]
            if (
                fields[0] not in previous
                and 4 * RATE <= int(fields[5]) < 8.5 * RATE
                and not any(c.isascii() and c.isalpha() for c in fields[3])
            ):
                pcm = pcm16(archive.extractfile(entry).read())
                if len(pcm) != int(fields[5]):
                    raise ValueError(f"Frame count mismatch for {fields[1]}")
                pool.append((fields, pcm.tobytes()))
            count += 1
            if count == 320:
                break
    rng = random.Random(seed)
    for _ in range(100_000):
        sample = rng.sample(pool, 24)
        if len({f[0] for f, _ in sample}) < 24:
            continue
        groups = [sample[i : i + 8] for i in range(0, 24, 8)]
        if all(53 * RATE <= sum(len(b) // 2 for _, b in group) <= 56.75 * RATE for group in groups):
            return groups
    raise ValueError("No 24 distinct recordings fit the three minutes")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=20261231)
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True)
    tsv = ROOT / "test.tsv"
    archive = ROOT / "fleurs-test-192m.tar.gz"
    fetch("test.tsv", tsv, 1024 * 1024)
    fetch("audio/test.tar.gz", archive, 192 * 1024 * 1024)
    labels = {f[1]: f for f in (r.split("\t") for r in tsv.read_text().splitlines())}
    groups = select(labels, archive, args.seed)
    data, manifest = assemble([[(f[2], b) for f, b in group] for group in groups])
    for record, (fields, pcm) in zip(manifest, sum(groups, []), strict=True):
        del record["topic"]
        record.update(
            filename=fields[1],
            script_id=fields[0],
            reference=fields[3],
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out / "source.wav"), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        w.writeframes(data)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (out / "reference.txt").write_text("".join(r["reference"] + "\n" for r in manifest))
    print("Seed", args.seed, "PCM SHA-256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
