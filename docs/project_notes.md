# Project notes — CTR prediction (Avazu)

This document summarizes the workflow and reasoning in `notebooks/ctr_prediction_avazu_colab.ipynb` for readers who want a short narrative before opening the notebook.

## Notebook workflow

1. **Setup and data location:** Installs or assumes scientific Python stack; locates `train.gz` via a configurable `DATA_PATH` or downloads competition files through `kagglehub`, with guidance on Kaggle tokens and rule acceptance.
2. **Chunked loading and exploration:** Reads the compressed training file in pieces to stay memory-safe on the full ~40M-row scale, and explores CTR across multiple chunks so conclusions are not dominated by a single early time window.
3. **Time-aware CTR views:** Derives time-related fields from the `hour` column and studies click rates over those dimensions.
4. **Feature preparation:** Builds categorical representations suitable for hashing-based linear models and for Naive Bayes (including constraints such as non-negative features for `MultinomialNB`).
5. **Baselines:** Implements global CTR and smoothed CTR baselines keyed by `site_id` and `app_id` so later models must beat sensible simple policies.
6. **SGD logistic regression:** Online / mini-batch training with `SGDClassifier` configured for probabilistic outputs compatible with log loss.
7. **Tuning pass:** Explores several SGD hyperparameter combinations on a smaller subset before committing to parameters for a fuller run.
8. **Naive Bayes:** Trains `MultinomialNB` on a reduced, compatible feature set.
9. **Final comparison:** Aggregates log loss, timing, and diagnostic statistics on later held-out chunks.
10. **Diagnostics and plots:** Tables of prediction moments and quantiles; visual log loss comparison; probability distribution plots; written interpretation of Naive Bayes vs baselines.

## Main modeling choices

- **Treat variables as categorical** and use **feature hashing** where appropriate so high-cardinality IDs can be represented without dense one-hot matrices.
- **Respect temporal structure** by evaluating on **later** data chunks after training on earlier ones, reducing optimistic bias from random shuffles.
- **Prioritize log loss** because the deliverable is a **probability estimate**, not only a rank order.
- **Invest computational cost** by recording training and prediction times for fair comparison between baselines and learners.

## Why baselines matter

Segment-agnostic and segment-smoothed CTR baselines encode real business heuristics: “use the overall rate” or “use the rate for this site or app.” If a trained model cannot beat them on out-of-time data, the extra complexity is not justified. The notebook uses this discipline explicitly.

## Why log loss

Log loss (binary cross-entropy) scores the **quality of predicted probabilities** against realized clicks. Unlike accuracy at a fixed threshold, it reflects calibration: pushing probability to 0.99 for a non-click is penalized heavily. That matches CTR estimation in ads systems where expected clicks drive value.

## Probability calibration and diagnostics

The notebook inspects mean, spread, and quantiles of predicted probabilities. Models that are overconfident in the wrong direction can have acceptable ranking metrics yet **terrible log loss**—a pattern discussed in the Naive Bayes vs global baseline comparison. SGD logistic regression, after tuning and feature adjustments, shows stronger log loss in the saved run, which aligns with better-behaved probability mass.

## Suggested future improvements

- Explicit **calibration** passes on validation data (Platt scaling, isotonic regression).  
- **Feature interactions** or higher-dimensional hashing with documented collision trade-offs.  
- **Additional baselines** (e.g. per-campaign or per-device-type rates where cardinality allows).  
- **Modular code** under `src/` with unit tests on small synthetic streams.  
- **Alternative learners** (e.g. tree ensembles on subsampled data) as non-linear references—still compared honestly to baselines and log loss.
