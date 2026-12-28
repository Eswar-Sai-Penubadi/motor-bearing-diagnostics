import numpy as np
import pandas as pd
from src.models import explain, fit, split
from src.signals import LABELS, ROOT

if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/features.csv")
    models, scores, pred, cols = fit(df, write=True)
    print(scores.to_string(index=False))
    print(pd.crosstab([pred.model, pred.condition], pred.predicted))
    _, te, _ = split(df)
    a = explain(models["XGBoost"], te[cols])
    pd.DataFrame(
        np.abs(a[:, :, :-1]).mean(axis=0).T, index=cols, columns=LABELS
    ).to_csv(ROOT / "reports/mean_absolute_shap.csv")
