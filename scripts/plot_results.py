"""Draw held-out confusion matrices directly from the per-record predictions."""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "reports/predictions.csv").open(encoding="utf-8") as source:
    counts = Counter(
        (row["model"], row["condition"], row["predicted"])
        for row in csv.DictReader(source)
    )
labels = ["Healthy", "Inner race", "Outer race"]
parts = [
    """<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="354" viewBox="0 0 1000 354" role="img" aria-labelledby="title">
<title id="title">XGBoost and envelope-assisted predictions on the same 240 test recordings</title>
<rect width="1000" height="354" rx="16" fill="#f2f6fa"/>
<g font-family="Arial, sans-serif" fill="#142e46">
<text x="30" y="40" font-size="22" font-weight="bold">Which faults changed classification?</text>
<text x="30" y="66" font-size="16" fill="#48647b">Rows show the true condition. Columns show the prediction.</text>
<rect x="710" y="30" width="15" height="15" rx="3" fill="#007668"/><text x="733" y="44" font-size="17">Correct</text>
<rect x="828" y="30" width="15" height="15" rx="3" fill="#f6c9b9"/><text x="851" y="44" font-size="17">Incorrect</text>
<path d="M500 95V326" stroke="#c6d5e1"/>"""
]
for k, model in enumerate(["XGBoost", "XGBoost + envelope"]):
    left = 30 + 490 * k
    correct = sum(counts[model, label, label] for label in labels)
    total = sum(counts[model, t, p] for t in labels for p in labels)
    parts.append(
        f'<text x="{left}" y="114" font-weight="bold" font-size="21">{model}</text><text x="{left + 436}" y="114" font-size="19" fill="#007668" font-weight="bold" text-anchor="end">{correct / total:.2%}</text>'
    )
    for j, label in enumerate(labels):
        parts.append(
            f'<text x="{left + 166 + 109 * j}" y="151" text-anchor="middle" font-size="16">{label}</text>'
        )
    for i, truth in enumerate(labels):
        y = 164 + 55 * i
        parts.append(f'<text x="{left}" y="{y + 31}" font-size="17">{truth}</text>')
        for j, pred in enumerate(labels):
            n = counts[model, truth, pred]
            x = left + 114 + 109 * j
            colour, ink = (
                ("#007668", "#fff")
                if i == j
                else (("#f6c9b9", "#7d2c15") if n else ("#e1eaf1", "#567088"))
            )
            parts.append(
                f'<rect x="{x}" y="{y}" width="104" height="50" rx="6" fill="{colour}"/><text x="{x + 52}" y="{y + 33}" fill="{ink}" text-anchor="middle" font-size="22" font-weight="bold">{n}</text>'
            )
parts.append("</g></svg>")
(ROOT / "docs/diagnostics.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")
