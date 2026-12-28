"""Fixed model comparison, with physical bearing as the split unit."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from xgboost import DMatrix, XGBClassifier

from .signals import LABELS, ROOT


def split(df):
    tr, te = (df.loc[df.split == s].copy() for s in ("train", "test"))
    if set(tr.bearing) & set(te.bearing) or not df.record.is_unique:
        raise ValueError("Repeated recording or physical bearing across splits")
    if len(tr) + len(te) != len(df) or any(
        set(d.condition) != set(LABELS) for d in (tr, te)
    ):
        raise ValueError("Incomplete split")
    cols = [c for c in df if c.startswith(("current_", "vibration_", "envelope_"))]
    return tr, te, cols


def classify(p):
    # Screening rule for review, never used as a shutdown command.
    risk = 1 - p[0]
    return (
        "Priority inspection"
        if risk >= 0.80
        else ("Review signal" if risk >= 0.35 else "Routine monitoring")
    )


def locate(x, p):
    # Screen with XGBoost, then compare 1st order envelope peaks for flagged bearings.
    return np.where(
        p.argmax(axis=1) == 0,
        0,
        np.where(x.envelope_inner_1x > x.envelope_outer_1x, 1, 2),
    )


def fit(df, write=False):
    tr, te, cols = split(df)
    x = tr[cols]
    y = tr.condition.map(LABELS.index)
    truth = te.condition.map(LABELS.index)
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.065,
            subsample=0.85,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=2,
            eval_metric="mlogloss",
        ),
    }
    scores = []
    result = []
    probabilities = {}
    for name in [*models, "XGBoost + envelope"]:
        if name in models:
            model = models[name]
            model.fit(x, y)
            prob = model.predict_proba(te[cols])
            probabilities[name] = prob
            pred = prob.argmax(axis=1)
        else:
            prob = probabilities["XGBoost"]
            pred = locate(te[cols], prob)
        rows = te[["record", "point", "bearing", "condition"]].copy()
        rows["model"] = name
        rows["predicted"] = [LABELS[i] for i in pred]
        rows["fault_score"] = 1 - prob[:, 0]
        rows["action"] = [classify(p) for p in prob]
        rows["missed_fault"] = (truth != 0) & (pred == 0)
        result.append(rows)
        scores.append(
            dict(
                model=name,
                accuracy=accuracy_score(truth, pred),
                macro_F1=f1_score(truth, pred, average="macro"),
                fault_recall=recall_score(truth != 0, pred != 0),
                missed_faults=rows.missed_fault.sum(),
                healthy_false_alarms=int(((truth == 0) & (pred != 0)).sum()),
            )
        )
        if write:
            cm = confusion_matrix(truth, pred, labels=[0, 1, 2])
            pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
                ROOT / "reports" / (name.replace(" ", "_") + "_matrix.csv")
            )
    scores = pd.DataFrame(scores)
    result = pd.concat(result, ignore_index=True)
    if write:
        scores.to_csv(ROOT / "reports/metrics.csv", index=False)
        result.to_csv(ROOT / "reports/predictions.csv", index=False)
        result.loc[result.missed_fault].to_csv(
            ROOT / "reports/missed_faults.csv", index=False
        )
        models["XGBoost"].save_model(ROOT / "models/xgboost.json")
        import joblib

        joblib.dump(
            models["Random Forest"], ROOT / "models/random_forest.joblib", compress=3
        )
    return models, scores, result, cols


def explain(model, x):
    """XGBoost's native TreeSHAP. Sum plus bias equals class margin."""
    return model.get_booster().predict(
        DMatrix(x), pred_contribs=True, strict_shape=True
    )
