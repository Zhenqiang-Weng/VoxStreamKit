"""Recreate the small local, homophone-heavy speech fixture on macOS."""

import subprocess
from pathlib import Path

root = Path(__file__).parent
(root / "data").mkdir(exist_ok=True)
for i, line in enumerate((root / "hotwords.tsv").read_text(encoding="utf-8").splitlines()):
    _, sentence = line.split("\t")
    subprocess.run(
        [
            "say",
            "-v",
            "Tingting",
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "-o",
            str(root / "data" / f"term{i}.wav"),
            sentence,
        ],
        check=True,
    )
