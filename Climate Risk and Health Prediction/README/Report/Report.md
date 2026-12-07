# Technical Report: Predictive Modeling of Climate-Sensitive Mortality Risk Using Demographic, Geospatial, and Meteorological Data

## Table of Contents

- [Executive Summary](#executive-summary)
- [1. Problem Statement and Objectives](#1-problem-statement-and-objectives)
- [2. Dataset Overview and Pipeline Architecture](#2-dataset-overview-and-pipeline-architecture)
- [3. Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
  - [3.1 Schema Inspection and Data Integrity Verification](#31-schema-inspection-and-data-integrity-verification)
  - [3.2 Cardinality and Structural Insights](#32-cardinality-and-structural-insights)
  - [3.3 Demographic Distribution Analysis](#33-demographic-distribution-analysis)
  - [3.4 Spatial Distribution Analysis](#34-spatial-distribution-analysis)
- [4. Feature Engineering and Preprocessing](#4-feature-engineering-and-preprocessing)
- [5. Model Architecture, Validation Strategy, and Results](#5-model-architecture-validation-strategy-and-results)
- [6. Key Findings, Limitations, and Future Recommendations](#6-key-findings-limitations-and-future-recommendations)
- [Conclusion](#conclusion)

---

# Executive Summary

Climate variability, manifested through ambient temperature extremes and precipitation anomalies, interacts with demographic vulnerability and geographic location to influence population health outcomes.

This study evaluates a supervised machine-learning pipeline built to classify whether recorded mortality events are climate-sensitive (`is_climate_sensitive`) using demographic, spatial, temporal, and meteorological attributes.

Exploratory inspection of `Train.csv` (N = 3,146) confirmed complete data integrity across all 13 variables. The training file had a reported memory footprint of 556.2 KB and contained zero null entries. It covered 39 unique hierarchical locations and 43 unique coordinate pairs across Eastern Uganda, including Iganga and Mbale City sub-regions.

Visual analysis showed that climate-sensitive mortality is nearly balanced across Male and Female records and exhibits spatial clustering across latitude (approximately 0.5° N to 1.1° N) and longitude (approximately 33.48° E to 34.23° E) bands.

Domain-specific feature engineering through `build_features()` extracted calendar attributes (`year`, `month`, `dayofyear`), cyclical seasonal encodings (`doy_sin`, `doy_cos`, using a 365.25-day period), diurnal thermal range (`temp_range`), and an administrative district feature parsed from raw location strings.

Preprocessing and modeling were encapsulated inside a Scikit-Learn Pipeline (`model`). The pipeline combines a `ColumnTransformer`, using `SimpleImputer(strategy='median')` on 13 numerical features and `OneHotEncoder(handle_unknown='ignore')` on 3 categorical features, with a `RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)`.

Under five-fold stratified cross-validation, the model achieved:

| Evaluation Metric | Validation Result |
|---|---:|
| Out-of-fold (OOF) ROC-AUC | **0.8005** |
| Out-of-fold (OOF) F1-score at a 0.50 threshold | **0.8053** |

---

# 1. Problem Statement and Objectives

Public health surveillance systems increasingly seek to distinguish baseline mortality from deaths attributable to climate-sensitive pathways, such as vector-borne illnesses, waterborne diseases, and heat-related stress.

Given an individual mortality record containing demographic characteristics, administrative location, geographic coordinates, date of death, and daily weather conditions, the primary objective is to predict the binary target `is_climate_sensitive`:

| Target Value | Meaning |
|---|---|
| 1 | Climate-sensitive mortality |
| 0 | Non-climate-sensitive mortality |

## Key Analytical Objectives

1. Audit the raw surveillance data (`Train.csv` and `Test.csv`) for schema consistency, missingness, and spatial-temporal structure.
2. Engineer domain-informed temporal, cyclical, thermal, and administrative features without introducing target leakage.
3. Evaluate out-of-sample discrimination using ROC-AUC.
4. Evaluate classification balance using F1-score.
5. Generate probability predictions for unseen test instances.

---

# 2. Dataset Overview and Pipeline Architecture

The modeling workflow ingests structured tabular records from `Train.csv` (3,146 rows) and applies the same feature transformations to `Test.csv` before inference.

## 2.1 Pipeline Architecture

The workflow is represented below:

```text
[Train.csv / Test.csv]
          |
          v
[build_features(df)]
  |-- Parse deathdate
  |      |-- year
  |      |-- month
  |      `-- dayofyear
  |
  |-- Cyclical encoding
  |      |-- doy_sin
  |      `-- doy_cos
  |
  |-- Thermal range
  |      `-- temp_range
  |
  `-- Location parsing
         `-- district
          |
          v
[Drop raw predictor columns: ID, deathdate, location]
          |
          v
[Separate target: is_climate_sensitive]
          |
          v
[ColumnTransformer]
  |-- Numerical (13 features)
  |      `-- SimpleImputer(strategy='median')
  |
  `-- Categorical (3 features)
         `-- OneHotEncoder(handle_unknown='ignore')
          |
          v
[RandomForestClassifier]
  |-- n_estimators=300
  |-- random_state=42
  `-- n_jobs=-1
          |
          v
[5-fold Stratified Cross-Validation]
          |
          v
[Out-of-Fold Probability Collection]
          |
          v
[Average Test Probabilities]
          |
          v
[submission.csv]
