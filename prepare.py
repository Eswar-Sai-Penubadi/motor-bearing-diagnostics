"""Rebuild feature table from original, checksum-verified Paderborn RARs."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from src.signals import ROOT, features, read_mat


def prepare(raw):
    index = pd.read_csv(ROOT / "data/sources.csv")
    (ROOT / "data/examples").mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in index.itertuples():
        archive = raw / (rec.bearing + ".rar")
        with archive.open("rb") as fh:
            if hashlib.file_digest(fh, "md5").hexdigest() != rec.md5:
                raise ValueError(f"Archive mismatch {archive}")
        print("Verified", rec.bearing, flush=True)
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(["bsdtar", "-xf", str(archive), "-C", temp], check=True)
            files = sorted(Path(temp).rglob("*.mat"))
            if len(files) != 80:
                raise ValueError(
                    f"Expected 80 recordings for {rec.bearing}, got {len(files)}"
                )
            for path in files:
                c, v, speed = read_mat(path)
                point, bearing, repeat = path.stem.rsplit("_", 2)
                if bearing != rec.bearing:
                    raise ValueError(f"Unexpected bearing in {path.name}")
                rows.append(
                    dict(
                        record=path.stem,
                        bearing=bearing,
                        point=point,
                        split=rec.split,
                        condition=rec.condition,
                        rpm=speed,
                        **features(c, v, speed),
                    )
                )
                if int(repeat) == 1:
                    np.savez_compressed(
                        ROOT / "data/examples" / f"{path.stem}.npz",
                        current=c.astype("float32"),
                        vibration=v.astype("float32"),
                        rpm=speed,
                    )

    df = pd.DataFrame(rows)
    if (
        not df.record.is_unique
        or not df.groupby(["bearing", "point"]).size().eq(20).all()
    ):
        raise ValueError("Unexpected repetition counts")
    df.to_csv(ROOT / "data/features.csv", index=False)
    print(df.groupby(["split", "condition"]).size())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    prepare(cli.parse_args().raw)
