# Motor bearing fault diagnosis

**[Download offline demo](https://github.com/Eswar-Sai-Penubadi/motor-bearing-diagnostics/raw/refs/heads/main/Demo.html)** · [Methodology](docs/methodology.md) · [Predictions](reports/predictions.csv) · [Tests](tests/)

This project uses motor current and housing vibration to distinguish healthy bearings from inner- and outer-race faults. It compares Random Forest and XGBoost with a third approach that uses vibration peaks to locate damage after XGBoost detects it.

On **240 recordings from three unseen bearings**, the vibration check corrected **48 outer-race labels**, raising three-class accuracy from **68.75% to 88.75%**. Both versions missed the same 27 faults.

![Confusion matrices show that the envelope check moves 48 outer-race predictions from the inner-race column to the correct column. Both models miss 20 inner-race and 7 outer-race faults.](docs/diagnostics.svg)

## Where the model struggles

All [27 missed faults](reports/missed_faults.csv) occurred at **900 rpm**. At that operating point, the combined method detected only 13 of 40 damaged recordings. It detected all 120 damaged recordings at the other three operating points. Each test class contains one physical bearing, so the results have limited scope.

| [Test results](reports/metrics.csv) | Three-class accuracy | Damage recall | Missed faults |
| --- | ---: | ---: | ---: |
| Random Forest | 69.58% | 85.00% | 24 / 160 |
| XGBoost | 68.75% | 83.13% | 27 / 160 |
| XGBoost + vibration envelope | 88.75% | 83.13% | 27 / 160 |

## Try the dashboard

**Without Python** — Save [Demo.html](Demo.html) using GitHub’s download button and open it in a browser. Compare models and filter by operating point. Select `N09_M07_F10` to explore the low-speed cases.

**Full dashboard** — Use Python 3.13 on macOS or Linux. On macOS, XGBoost requires OpenMP (`brew install libomp` with Homebrew). The included features, model and reports let you start without downloading raw recordings.

```bash
git clone https://github.com/Eswar-Sai-Penubadi/motor-bearing-diagnostics.git
cd motor-bearing-diagnostics
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8572
```

## Explore the project

| Start here | What to inspect |
| --- | --- |
| [Signals](src/signals.py) · [Feature table](data/features.csv) | 27 features from 720 recordings |
| [Classifiers](src/models.py) · [Training](train.py) | Bearing-level split, model fitting and envelope rule |
| [Dashboard](app.py) · [Reports](reports/) | Class explanations, missed faults and maintenance review queue |
| [Reproduction guide](docs/methodology.md#reproduce-the-results) | Retraining, tests, chart generation and optional waveform replay |

## Data credit

Features derive from the [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) dataset by Lessmeier et al. (2016), accessed through [Zenodo](https://doi.org/10.5281/zenodo.15845309). The source data carry a [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) licence. See the [dataset citation and processing notes](docs/methodology.md#data-sources).
