# Short-Horizon Stock Movement Demo

This repository provides a compact demonstration of an end-to-end
machine learning pipeline for short-horizon time-series classification.

The project emphasizes pipeline structure, feature engineering,
temporal validation, and model interpretability rather than trading
performance.

---

## Purpose

The codebase was adapted as an instructional example for teammates
without prior machine learning experience.

Modeling choices were intentionally kept explicit and modular to make
the full workflow easy to inspect, modify, and explain.

---

## Pipeline Overview

- Market data retrieval from public APIs
- Technical indicator–based feature engineering
- Strict time-based train/validation split
- Class imbalance handling on training data only
- Gradient-boosted tree modeling (XGBoost)
- SHAP-based feature importance analysis

---

## Design Notes

- Precision was prioritized to reduce false-positive signals
- Evaluation focuses on model behavior, not trading returns
- Interpretability is treated as a first-class concern
