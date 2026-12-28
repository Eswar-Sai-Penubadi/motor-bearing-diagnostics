# Motor fault diagnosis and maintenance prioritization

Can a bearing classifier trained on different physical bearings distinguish healthy, inner-race and outer-race conditions? This project compares Random Forest and XGBoost, then uses a vibration-envelope rule to help locate a fault. It uses experimental test-rig measurements. It does not estimate remaining useful life or predict failure dates.

## Main result

The envelope-assisted classifier correctly labelled **213 of 240 recordings (88.75%)** from three unseen bearings. All 27 missed faults occurred at the 900 rpm operating point. There, the classifier detected only 13 of 40 damaged recordings. [Metrics](reports/metrics.csv) · [Missed faults](reports/missed_faults.csv)

## Run locally

For an offline demonstration, download [Demo.html](https://raw.githubusercontent.com/Eswar-Sai-Penubadi/motor-bearing-diagnostics/main/Demo.html) and open the saved file in a browser. It contains the original study results and needs no server.

For the full dashboard, use Python 3.13. The following commands work in a macOS or Linux shell.

```bash
git clone https://github.com/Eswar-Sai-Penubadi/motor-bearing-diagnostics.git
cd motor-bearing-diagnostics
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python export_demo.py
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.port 8572
```

XGBoost on macOS requires the OpenMP runtime (libomp). The included feature table, XGBoost JSON and evaluation reports support training and dashboard use without downloading the original recordings. The dashboard compares frequency-band features with healthy training medians at the same operating point.

### Optional signal replay

To rebuild the features, download the nine RAR files identified in [the manifest](data/sources.csv) from [Zenodo](https://doi.org/10.5281/zenodo.15845309) to `data/raw/`. Install bsdtar with RAR support and allow 1 GB of temporary space. Run `python prepare.py`, then repeat training and testing. This verifies the published checksums, extracts one archive at a time and creates 36 local waveform examples. The signal replay test skips when the examples are absent. Local MAT uploads also enable waveform and FFT plots.

## A 90-second demonstration

1. Open Test examples. Select KA04 at N15_M07_F10. This bearing has an outer-race defect. XGBoost alone labels the first recording as an inner-race fault. The envelope check corrects the location.
2. Compare current and vibration bands, then inspect the contributions to the XGBoost class margin. The separate envelope rule has no SHAP values.
3. Select KI04 at N09_M07_F10. The classifier misses the inner-race defect at the lower speed. Explain why a model score alone cannot establish that a bearing is healthy.
4. In Model evaluation, compare both classifiers and the envelope-assisted result. Filter the maintenance queue to missed faults. Use the offline demo to inspect the results at one operating point.

## Data and split

The study includes 9 bearings × 4 operating points × 20 recordings = 720 labelled examples. Each contributes the first three seconds of synchronized phase current and housing vibration at nominal 64 kHz. Some raw recordings are just short of four seconds. The speed channel supplies the median shaft speed. No overlapping segments enter different splits.

| Condition | Training IDs | Test ID |
| --- | --- | --- |
| Healthy | K001, K002 | K003 |
| Inner race | KI01, KI03 | KI04 |
| Outer race | KA01, KA03 | KA04 |

Each class has 160 training and 80 test recordings. Only the 27 signal features are model inputs. Labels, recording IDs, bearing IDs, split, operating-point codes and raw RPM are excluded. The first pilot used K001, KI01 and KA01 for training and K002, KI03 and KA03 for evaluation. The pilot exposed weak race localization. Its results are in reports/pilot. All six pilot bearings became training data for the final study. Three fresh bearings were reserved for the final evaluation.

## Method

- src/signals.py calculates RMS, crest factor, Pearson kurtosis, five spectral bands per sensor and upper motor-current sidebands spaced at the shaft frequency. A Hann window reduces spectral leakage.
- A 2–12 kHz filtered vibration signal is demodulated with a Hilbert transform. Peak amplitudes are measured near the first three harmonics of approximate defect orders 3.05 and 4.95, with a ±5.5% band. These orders are study assumptions for this test rig.
- src/models.py compares a 300-tree Random Forest and a 100-round XGBoost classifier. The hybrid keeps the healthy decision. For records classified as damaged it assigns the race with the stronger normalized first-order envelope peak. It cannot recover missed faults.
- Native XGBoost TreeSHAP explains raw class margins. Tests check that contributions plus bias reconstruct model margins.
- A separate review queue ranks records using 1 minus the healthy class score. Thresholds of 0.35 and 0.80 are illustrative. A healthy class prediction can still trigger review. Scores have not been calibrated as failure probabilities.

## Results on 240 recordings from three unseen bearings

| Method | Three-class accuracy | Macro F1 | Damage recall | Missed faults / 160 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 69.58% | 0.670 | 85.00% | 24 |
| XGBoost | 68.75% | 0.657 | 83.13% | 27 |
| XGBoost plus envelope | 88.75% | 0.889 | 83.13% | 27 |

The hybrid got 213 of 240 labels correct. It corrected 48 race assignments compared with XGBoost. Random Forest missed three fewer damaged recordings. All three approaches had zero false alarms on the single healthy test bearing. Each test class is represented by only one bearing, so 240 recordings do not constitute 240 independent machines. The laboratory dataset covers artificial defects. Generalization to real wear, new machines and other speeds requires independent validation.

## Files and attribution

- data/raw is the optional local archive directory. data/sources.csv records the original bearing IDs and published MD5 checksums. data/features.csv contains the full feature table. data/examples stores 36 compact excerpts for the dashboard.
- models contains the XGBoost model. Training also generates a local Random Forest file. reports contains per-record predictions, confusion matrices, missed faults, average absolute SHAP contributions and metrics. The dashboard reads the XGBoost JSON and comparison reports.
- Original source: Christian Lessmeier, J. K. Kimotho, D. Zimmer and W. Sextro, “Condition Monitoring of Bearing Damage in Electromechanical Drive Systems Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification”, PHM Society European Conference, 2016. [KAt-DataCenter, Chair of Design and Drive Technology, Paderborn University](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter).
- Download source: J. van den Hoogen (2025), [Paderborn Bearing Dataset, Zenodo](https://doi.org/10.5281/zenodo.15845309). This project uses a subset and derives features and excerpts. The university lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for its data. Keep attribution and use these materials for noncommercial study. The raw archives and signal excerpts are excluded by .gitignore.
