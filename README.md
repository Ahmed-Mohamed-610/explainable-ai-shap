# Explainable AI · Responsibility Audit

[![Automated verification](https://github.com/Ahmed-Mohamed-610/explainable-ai-shap/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Ahmed-Mohamed-610/explainable-ai-shap/actions/workflows/tests.yml) · [Open live demo](https://ahmed-mohamed-610.github.io/explainable-ai-shap/)

An educational, reproducible analysis by **Ahmed Khater** that extends an AI Platforms coursework lab on tree interpretation and SHAP into a model-comparison and responsible-AI audit.

[Open the audit dashboard source](demo/index.html) · [Aggregate results](results/audit.json) · [Notebook](audit_notebook.ipynb)

![Aggregate model evaluation, SHAP attribution and group metrics](results/audit-overview.svg)

## What the project demonstrates

- A majority baseline, depth-3 decision tree, and two fixed 100-tree random forests, including one that excludes the recorded sex feature.
- Evaluation on the **official UCI Adult test partition** (16,281 rows), separate from the 32,561 training records. Accuracy, balanced accuracy, F1, ROC AUC and Brier score are reported together.
- TreeSHAP global attributions on a deterministic random sample of 800 held-out records. The audit verifies that base values plus attributions reconstruct each evaluated positive-class probability.
- Aggregate demographic comparison: historical label rate, model selection rate, TPR, FPR, and differences across the two categories documented by the benchmark.
- A static, interactive aggregate-report dashboard. No personal prediction form, trained model artifact, or individual-level dataset is included.

## Verified run (seed 42, Python 3.12)

| Model | Accuracy | Balanced acc. | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Majority baseline | 76.38% | 50.00% | 0.000 | 0.500 |
| Shallow tree | 80.44% | 71.51% | 0.569 | 0.789 |
| Forest | **83.35%** | 70.35% | 0.565 | **0.859** |
| Forest without sex | 82.57% | 67.58% | 0.515 | 0.844 |

The forest's strong ROC AUC does not imply that it is appropriate for decisions about people. The shallow tree has higher balanced accuracy and F1 at the chosen threshold. Education level had the greatest mean absolute SHAP contribution in this forest; recorded sex ranked fourth of five. The attribution reconstruction's maximum absolute residual was approximately 3 × 10⁻¹⁵.

Removing recorded sex reduced the benchmark's prediction-rate difference from 18.33 to 8.35 percentage points and its TPR difference from 28.77 to 3.01 points, but did not eliminate disparities. This is a single ablation at a fixed threshold, not a fairness certification, causal finding, or model selection recommendation.

## Reproduce

Python 3.12 in an isolated environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py --download
python -m unittest discover -s tests -v
python build_dashboard.py
```

The first run downloads the public UCI benchmark and verifies its known SHA-256 digest before loading just the selected fields. To use an existing copy of the archive, pass `--archive /path/to/adult.zip`. Generated raw data stays local. The dashboard can be opened from `demo/index.html` in a browser without any API or backend. All reported numbers derive from `results/audit.json`.

## Does overlap in the official split affect the forest?

Of 16,281 test rows, 26 match a training row on all 14 original predictors, excluding the income label. This comparison treats the source's missing-value markers as literal values. Matching attributes cannot establish whether two rows describe one person. The dashboard keeps the official split for comparability.

As a sensitivity check, the same fixed forest was trained on all training rows and scored again after excluding those matches from evaluation. The small changes below apply to this benchmark and model only.

| Evaluation | Rows | Accuracy | Balanced accuracy | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Official test | 16,281 | 83.3487% | 70.3499% | 0.56464 | 0.85854 |
| Unmatched test rows | 16,255 | 83.3467% | 70.3555% | 0.56472 | 0.85839 |

<details>
<summary>Reproduce the overlap check after running the audit with the default archive path</summary>

Run this Python snippet from the repository root.

```python
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from audit import FEATURES, SEED, load_archive, metrics

archive = Path("data/adult.zip")
train, test = load_archive(archive)  # checks the source archive
with ZipFile(archive) as z:
    def keys(name):
        df = pd.read_csv(z.open(name), header=None, comment="|", skipinitialspace=True)
        return pd.MultiIndex.from_frame(df.iloc[:, :14])  # exclude income

    keep = ~keys("adult.test").isin(keys("adult.data"))

model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED, n_jobs=1)
model.fit(train[FEATURES], train.Income)
p = model.predict_proba(test.loc[keep, FEATURES])[:, 1]
print(int(keep.sum()), metrics(test.Income[keep], p))
```

</details>

## Design and limitations

- No hyperparameter search or selection on the test partition. Model settings are inherited from the original lab; the no-sex forest is an added comparison. The fixed threshold is 0.50 for all models.
- These are 1994 US census-derived historical data, not modern or globally representative outcomes. The income threshold is the historical dataset target.
- Recorded sex is represented by two source categories only. These do not represent the full complexity of sex or gender; the analysis does not infer identity.
- SHAP values describe a model's associations under its explanation assumptions. They are not causal effects. The sample-based attribution summary is not a population certainty estimate.
- Overall aggregate metrics obscure error differences. Dropping a sensitive feature can leave proxy relationships intact. No confidence intervals or intersectional audit are included.
- No use in employment, lending, eligibility, financial decision-making, or real-world individual inference.

## Dataset attribution

Barry Becker and Ronny Kohavi (1996), *Adult*, UCI Machine Learning Repository. [DOI: 10.24432/C5XW20](https://doi.org/10.24432/C5XW20). [Dataset and CC BY 4.0 license](https://archive.ics.uci.edu/dataset/2/adult). The archive is fetched at runtime; only derived aggregate results are distributed.
