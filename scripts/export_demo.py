"""Refresh the standalone viewer after running the study."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    data = pd.read_csv(ROOT / "reports/predictions.csv")
    rows = data.to_json(orient="records", double_precision=8).replace("<", r"\u003c")
    template = (ROOT / "scripts/demo.template.html").read_text(encoding="utf-8")
    (ROOT / "Demo.html").write_text(
        template.replace("__DATA__", rows), encoding="utf-8"
    )
