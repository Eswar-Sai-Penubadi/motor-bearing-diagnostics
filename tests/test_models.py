import unittest

import numpy as np
import pandas as pd
from src.models import classify, explain, fit, locate, split
from src.signals import FS, LABELS, ROOT, N, features, spectrum
from xgboost import XGBClassifier


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(ROOT / "data/features.csv")
        cls.tr, cls.te, cls.cols = split(cls.df)
        cls.m = XGBClassifier()
        cls.m.load_model(ROOT / "models/xgboost.json")

    def test_split(self):
        self.assertEqual((len(self.tr), len(self.te)), (480, 240))
        self.assertEqual(self.df.bearing.nunique(), 9)
        self.assertEqual(len(self.cols), 27)
        self.assertTrue(self.df.groupby(["bearing", "point"]).size().eq(20).all())
        self.assertFalse(set(self.te.bearing) & set(self.tr.bearing))
        self.assertTrue(np.isfinite(self.df[self.cols]).all().all())
        altered = self.df.copy()
        altered.loc[0, "bearing"] = self.te.bearing.iloc[0]
        with self.assertRaises(ValueError):
            split(altered)

    def test_replay(self):
        path = next((ROOT / "data/examples").glob("*_KI04_1.npz"), None)
        if path is None:
            self.skipTest("Run prepare.py with the original data for signal replay")
        arr = np.load(path)
        calc = features(arr["current"], arr["vibration"], float(arr["rpm"]))
        stored = self.df.loc[self.df.record == path.stem, self.cols].to_numpy()[0]
        np.testing.assert_allclose(
            [calc[n] for n in self.cols], stored, rtol=2e-4, atol=1e-7
        )

    def test_fft(self):
        t = np.arange(N) / FS
        f, a = spectrum(2 * np.cos(2 * np.pi * 50 * t))
        self.assertAlmostEqual(f[np.argmax(a)], 50)
        self.assertAlmostEqual(max(a), 2, places=5)
        with self.assertRaises(ValueError):
            features(t * 0, t, 1500)

    def test_explanation(self):
        x = self.te[self.cols].iloc[::11]
        a = explain(self.m, x)
        np.testing.assert_allclose(
            a.sum(axis=2), self.m.predict(x, output_margin=True), atol=1e-5
        )

    def test_saved_predictions(self):
        results = pd.read_csv(ROOT / "reports/predictions.csv")
        x = self.te[self.cols]
        p = self.m.predict_proba(x)
        for name, codes in [
            ("XGBoost", p.argmax(axis=1)),
            ("XGBoost + envelope", locate(x, p)),
        ]:
            self.assertEqual(
                results.loc[results.model == name, "predicted"].tolist(),
                [LABELS[i] for i in codes],
            )
        self.assertEqual(classify([0.92, 0.04, 0.04]), "Routine monitoring")
        self.assertEqual(classify([0.04, 0.92, 0.04]), "Priority inspection")

    def test_retrain(self):
        _, score, _, _ = fit(self.df)
        pd.testing.assert_frame_equal(score, pd.read_csv(ROOT / "reports/metrics.csv"))

    def test_envelope_orders(self):
        t = np.arange(N) / FS
        for race, order in [("inner", 4.95), ("outer", 3.05)]:
            signal = (1 + 0.5 * np.cos(2 * np.pi * order * 25 * t)) * np.sin(
                2 * np.pi * 6000 * t
            )
            vector = features(np.cos(2 * np.pi * 50 * t), signal, 1500)
            chosen = locate(pd.DataFrame([vector]), np.array([[0.1, 0.1, 0.8]]))[0]
            self.assertEqual(LABELS[chosen], race.capitalize() + " race")
