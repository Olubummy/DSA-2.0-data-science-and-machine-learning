# Predictive Modeling of Climate-Sensitive Mortality Risk

### ## 4. Project Information

| Item | Description |
|---|---|
| Project Title | Predictive Modelling of Climate_Sensitive Mortality Risk  |
| Project Group | Group 174 |
| Course | Data Science and Machine Learning |
| Institution | Incubator Hub |
| Lecturer / Supervisor | Mr Isreal Odeajo |
| Contributors | Olubunmi Adesanmi, Kingsley Pharez Ubongabasi & Olaniyan Damilare Samuel |
| Problem Type | Supervised Binary Classification |


## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Problem Statement and Objectives](#1-problem-statement-and-objectives)
3. [Dataset Overview and Pipeline Architecture](#2-dataset-overview-and-pipeline-architecture)
4. [Exploratory Data Analysis](#3-exploratory-data-analysis-eda)
5. [Feature Engineering and Preprocessing](#4-feature-engineering-and-preprocessing)
6. [Model Architecture, Validation Strategy, and Results](#5-model-architecture-validation-strategy-and-results)
7. [Key Findings, Limitations, and Recommendations](#6-key-findings-limitations-and-future-recommendations)
8. [Conclusion](#conclusion)

---

## Executive Summary

Climate variability, manifested through ambient temperature extremes and precipitation anomalies, interacts with demographic vulnerability and geographic location to influence population health outcomes.

This study evaluates a supervised machine-learning pipeline designed to classify whether recorded mortality events are climate-sensitive (`is_climate_sensitive`) using demographic, spatial, temporal, and meteorological attributes.

Exploratory inspection of `Train.csv` (N = 3,146) confirmed complete data integrity across all 13 variables.

Key dataset characteristics:

- 3,146 records.
- 13 raw columns.
- 39 unique hierarchical locations.
- 43 unique geographic coordinate pairs.
- Zero missing values.
- Memory footprint of 556.2 KB.

The dataset covers Eastern Uganda, including Iganga and Mbale City sub-regions.

Feature engineering extracted calendar attributes, cyclical seasonal encodings, diurnal thermal range, and administrative district information.

A Scikit-Learn Pipeline combined numerical imputation, categorical encoding, and a Random Forest classifier.

### Model Performance

| Evaluation Metric | Score |
|---|---:|
| Out-of-fold ROC-AUC | **0.8005** |
| Out-of-fold F1-score | **0.8053** |

Both metrics were obtained using five-fold stratified cross-validation.

---

## 1. Problem Statement and Objectives

Public health surveillance systems increasingly seek to distinguish baseline mortality from deaths attributable to climate-sensitive pathways, including vector-borne illnesses, waterborne diseases, and heat-related physiological stress.

The primary objective is to predict the binary target:

`is_climate_sensitive`

| Target | Description |
|---|---|
| 1 | Climate-sensitive mortality |
| 0 | Non-climate-sensitive mortality |

### Objectives

1. Audit the raw surveillance datasets for schema consistency, missingness, and spatial-temporal structure.
2. Engineer domain-informed temporal, cyclical, thermal, and administrative features.
3. Prevent target leakage during preprocessing and validation.
4. Evaluate model discrimination using ROC-AUC.
5. Evaluate classification balance using F1-score.
6. Generate probability predictions for unseen test instances.

---

## 2. Dataset Overview and Pipeline Architecture

The workflow ingests `Train.csv` and `Test.csv` and applies consistent feature transformations before model training and inference.

### 2.1 Pipeline Architecture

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
[Drop raw predictor columns]
  |-- ID
  |-- deathdate
  `-- location
          |
          v
[ColumnTransformer]
  |-- Numerical features
  |      `-- SimpleImputer(strategy='median')
  |
  `-- Categorical features
         `-- OneHotEncoder(handle_unknown='ignore')
          |
          v
[RandomForestClassifier]
          |
          v
[5-Fold Stratified Cross-Validation]
          |
          v
[Out-of-Fold Probability Collection]
          |
          v
[Average Test Probabilities]
          |
          v
[submission.csv]
