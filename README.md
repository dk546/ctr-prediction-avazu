# CTR Prediction on Avazu Advertising Data

Notebook-based click-through rate (CTR) modeling on the [Avazu CTR Prediction](https://www.kaggle.com/c/avazu-ctr-prediction) competition data. This repository packages a completed workflow for portfolio review: exploratory analysis, strong baselines, scalable online learning, model comparison, and probability-focused diagnostics.

## Project overview

The work follows an applied machine learning path from data access and chunk-wise exploration through feature preparation, baseline models, tuned SGD logistic regression, Naive Bayes, and a final evaluation that emphasizes **log loss** and **prediction distributions**. The implementation is intentionally centered in a single Jupyter notebook so reviewers can read the narrative, code, and outputs in one place.

**Important:** The notebook was originally developed and executed in **Google Colab**. The checked-in notebook **preserves all outputs** (tables, charts, printed metrics, and timing). Nothing in this repository reruns or alters those results.

## Business problem

Online advertising platforms need reliable estimates of the probability that a user will click a given impression. Better calibrated probabilities support bidding, budget allocation, and offline evaluation. This project practices estimating CTR under **large-scale, high-cardinality categorical data** and **temporal ordering**, using methods that avoid loading the full training file into memory at once.

## Dataset

- **Avazu CTR Prediction** (Kaggle): large log of ad impressions with binary click labels and many categorical attributes (e.g., site, app, device, and time-derived fields).
- Raw competition files (**e.g. `train.gz`**) are **not** committed here because of size, licensing, and the need for a Kaggle account with competition rules accepted.

## Methodology

1. **Data access:** Kaggle-oriented download path (e.g. `kagglehub`) with optional local `DATA_PATH`; authentication via environment token (Colab secrets pattern described in the notebook).
2. **Exploration:** Multi-chunk reads to respect chronological structure and avoid conclusions from a single early slice of the data.
3. **CTR by time:** Exploration of click rate patterns across time-derived features.
4. **Features:** Categorical treatment with hashing / reduced sets where appropriate for online learners and Naive Bayes constraints.
5. **Baselines:** Global CTR; smoothed CTR by `site_id` and `app_id`; comparison discipline so learned models must earn their place.
6. **Models:** SGD-trained logistic regression (with a documented tuning pass) and Multinomial Naive Bayes with settings compatible with non-negative features.
7. **Evaluation:** Held-out later chunks, **log loss** as the primary metric, training vs prediction timing, and visual comparison of log loss and predicted probability distributions.

## Repository structure

```text
ctr-prediction-avazu/
├── README.md                 # This file
├── requirements.txt          # Python dependencies for local rerun
├── pyproject.toml            # Project metadata
├── LICENSE                   # MIT
├── .gitignore
├── notebooks/
│   └── ctr_prediction_avazu_colab.ipynb   # Main artifact (Colab run, outputs retained)
├── reports/
│   └── CTR Prediction.pdf    # Optional exported write-up (add if you use it)
├── figures/
│   └── README.md             # Optional exported charts
├── data/
│   └── README.md             # Where to place Kaggle downloads locally
├── src/
│   └── README.md             # Reserved for future refactors
└── docs/
    └── project_notes.md      # Workflow summary and modeling notes
```

## Models used

| Approach | Role |
|----------|------|
| Global CTR baseline | Constant probability benchmark |
| Smoothed `site_id` CTR baseline | Segment-level shrinkage benchmark |
| Smoothed `app_id` CTR baseline | Segment-level shrinkage benchmark |
| Multinomial Naive Bayes | Generative linear baseline with probability outputs |
| SGD logistic regression | Primary discriminative model with online / mini-batch training |

## Evaluation metric

**Log loss (cross-entropy)** is the primary metric. It penalizes confident wrong predictions heavily, which aligns with using predicted click probabilities in downstream decisions and with diagnosing calibration issues.

## Key results

Exact numbers appear in the **saved tables and plots inside the notebook** (and in `reports/CTR Prediction.pdf` if you include that export). In the preserved run, **tuned SGD logistic regression achieves the lowest log loss** among the compared models in the final summary, while **Naive Bayes scores worse than the simple global CTR baseline**, which the notebook ties to probability behavior (e.g., spread and quantiles) rather than accuracy alone. Baselines remain a useful sanity check: they contextualize whether added complexity buys real generalization on later data.

## How to run the notebook

1. Clone this repository and create a virtual environment (Python 3.10+ recommended).
2. Install dependencies: `pip install -r requirements.txt`
3. Obtain Avazu data from Kaggle (accept competition rules, configure API credentials). Place `train.gz` (or your chosen path) under `data/` or set `DATA_PATH` in the notebook to your file location.
4. Open `notebooks/ctr_prediction_avazu_colab.ipynb` in Jupyter Lab, VS Code, or upload to Colab.
5. **Re-execution is optional:** Viewing the portfolio does not require rerunning cells; outputs are already stored in the notebook.

Colab-only cells (for example `google.colab.userdata` or `!pip install`) can be adapted or skipped when running locally if you already installed requirements and set `KAGGLE_API_TOKEN` (or equivalent) in the environment.

## Notes about data access

- Competition data must be downloaded from **Kaggle** by the reader; it is not bundled in this repo.
- Do **not** commit API secrets. Use environment variables or your platform’s secret store—not hard-coded tokens in shared notebooks.
- Large artifacts (`.csv`, `.zip`, `.gz`, extracted train/test folders) are listed in `.gitignore` under `data/` to reduce accidental commits.

## Skills demonstrated

- Large-tabular CTR framing and leakage-aware **time-ordered** evaluation  
- **Baseline-first** modeling and shrinkage-style segment rates  
- **Online / mini-batch** learning with scikit-learn (`SGDClassifier`, `FeatureHasher`)  
- **Hyperparameter exploration** for SGD before a fuller run  
- **Probabilistic metrics** (log loss) and **distribution-level diagnostics**  
- Clear communication of trade-offs (speed, calibration, model complexity)

## Future improvements

Ideas aligned with the notebook’s own discussion: probability calibration (e.g. Platt or isotonic), richer or explicitly crossed features with collision-aware hashing, alternative linear or tree-based baselines, class imbalance handling if extended to other slices, and refactoring repeated logic into importable modules under `src/` for tests and reuse.

---

**Quick viewing:** If you add `reports/CTR Prediction.pdf`, it provides a static export of the narrative for recruiters who prefer PDF over notebooks.
