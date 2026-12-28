# Bearing diagnosis study

[Project overview](../README.md) · [Test predictions](../reports/predictions.csv) · [Model code](../src/models.py)

## Inspect two predictions

In **Test examples** in the [Streamlit dashboard](../app.py), compare the first recording for each of these bearings.

| Bearing and operating point | What to look for |
| --- | --- |
| KA04 · `N15_M07_F10` | XGBoost assigns an outer-race fault to the inner race. The vibration envelope corrects its location. |
| KI04 · `N09_M07_F10` | At 900 rpm, XGBoost classifies the damaged bearing as healthy. The envelope stage never runs for a healthy prediction. |

Compare the signal bands against healthy training medians at the same operating point. Open **Model evaluation** to compare all three approaches, then inspect the [missed faults](../reports/missed_faults.csv) in the review queue.

## Split by physical bearing

Nine bearings, four operating points and 20 recordings per combination yield **720 recordings**. Each record contributes the first three seconds of synchronized phase current and housing vibration at a nominal 64 kHz. The speed channel supplies the median shaft speed.

| Condition | Training bearings | Held-out bearing |
| --- | --- | --- |
| Healthy | K001, K002 | K003 |
| Inner race | KI01, KI03 | KI04 |
| Outer race | KA01, KA03 | KA04 |

Each class contributes 160 training and 80 test recordings. All recordings from a physical bearing stay in one split. The models receive 27 signal features. Labels, identifiers, split names, operating-point codes and raw RPM are excluded.

The [pilot study](../reports/pilot/) trained on K001, KI01 and KA01 and evaluated on K002, KI03 and KA03. It exposed weak race localization. All six pilot bearings became training data for the final comparison, which held out three fresh bearings.

## From signals to predictions

1. **Extract features.** The [signal code](../src/signals.py) computes RMS, crest factor, Pearson kurtosis, five spectral bands per sensor and upper motor-current sidebands spaced at shaft frequency. A Hann window reduces spectral leakage.
2. **Measure defect frequencies.** A Hilbert transform demodulates the vibration signal after 2–12 kHz bandpass filtering. The algorithm measures peaks within ±5.5% of the first three harmonics of approximate defect orders 3.05 and 4.95. These orders are assumptions for this rig.
3. **Classify the recording.** The [model code](../src/models.py) fits a 300-tree Random Forest and a 100-round XGBoost model. The combined method keeps XGBoost’s healthy predictions. For predicted damage, the stronger normalized first-order envelope peak identifies the race.
4. **Explain and prioritize.** Native TreeSHAP contributions plus the bias reconstruct each raw XGBoost class margin. They explain the classifier alone. A separate review queue ranks recordings by one minus the healthy-class score. Illustrative cutoffs of 0.35 and 0.80 can flag a recording even when healthy is the most likely class.

## Interpreting the results

Three-class accuracy requires the correct race. Damage recall counts either race as a detection when a bearing is damaged. The envelope rule corrects 48 race assignments while leaving recall unchanged at 133/160. Random Forest catches three additional damaged recordings overall.

| [Evaluation](../reports/metrics.csv) | Macro F1 | Healthy false alarms | Missed damage |
| --- | ---: | ---: | ---: |
| Random Forest | 0.670 | 0 / 80 | 24 / 160 |
| XGBoost | 0.657 | 0 / 80 | 27 / 160 |
| XGBoost + envelope | 0.889 | 0 / 80 | 27 / 160 |

The 80 healthy recordings all come from K003. The experiment covers artificial defects on a laboratory rig. Independent validation is needed for natural wear, additional machines and new speeds. The review scores are uncalibrated and cannot estimate failure dates or remaining useful life.

## Reproduce the results

Follow the [environment setup](../README.md#try-the-dashboard), stop Streamlit with Ctrl+C and run these commands from the repository root with the environment active.

```bash
python train.py
python scripts/plot_results.py
python scripts/export_demo.py
python -m unittest discover -s tests -v
```

Training uses the [included feature table](../data/features.csv), writes the [XGBoost model](../models/xgboost.json), saves a local Random Forest model and refreshes the [reports](../reports/). The [tests](../tests/) cover the split, signal processing, retraining, saved predictions, explanations and dashboard controls. The waveform replay test skips when local signal examples are absent.

### Optional waveform replay

1. Download the nine RAR archives listed in [the source manifest](../data/sources.csv) from [Zenodo](https://doi.org/10.5281/zenodo.15845309) into `data/raw/`.
2. Install `bsdtar` with RAR support and allow 1 GB of temporary space.
3. Run `python prepare.py`. The [preparation script](../prepare.py) verifies the published MD5 checksums, processes one archive at a time, rebuilds the feature table and saves 36 local excerpts under `data/examples/`.
4. Repeat the training and test commands above. The replay test now checks the extracted signals. Local MAT uploads also enable waveform and FFT plots.

## Data sources

Christian Lessmeier, J. K. Kimotho, D. Zimmer and W. Sextro (2016). *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification*. PHM Society European Conference. [KAt-DataCenter, Chair of Design and Drive Technology, Paderborn University](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter).

J. van den Hoogen (2025). [Paderborn Bearing Dataset, Zenodo](https://doi.org/10.5281/zenodo.15845309). This project derives features from a subset of the recordings. Raw archives and waveform excerpts remain local. The university lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for its data. Preserve attribution and observe the noncommercial terms.
