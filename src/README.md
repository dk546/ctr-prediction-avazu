# Source code (`src/`)

This portfolio project is currently **notebook-centric**: preprocessing, feature engineering, training loops, evaluation, and plotting live in `notebooks/ctr_prediction_avazu_colab.ipynb` rather than in importable Python modules.

A natural next step for a larger codebase would be to refactor reusable pieces into this folder—for example:

- Chunked data iterators and schema helpers  
- Reusable baseline estimators (global and smoothed CTR)  
- Shared evaluation utilities (log loss tables, timing, diagnostic summaries)  
- Plotting helpers for log loss comparisons and probability histograms  

That refactor would improve testability and reuse without changing the underlying modeling ideas.
