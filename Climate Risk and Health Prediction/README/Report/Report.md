# Predictive Modeling of Climate-Sensitive Mortality Risk Using Demographic, Geospatial, and Meteorological Data

## Technical Report

---

## Table of Contents

- [Executive Summary](#executive-summary)
- [1. Problem Statement and Objectives](#1-problem-statement-and-objectives)
  - [1.1 Problem Statement](#11-problem-statement)
  - [1.2 Project Objectives](#12-project-objectives)
- [2. Dataset Overview and Pipeline Architecture](#2-dataset-overview-and-pipeline-architecture)
  - [2.1 Dataset Description](#21-dataset-description)
  - [2.2 Modeling Pipeline Architecture](#22-modeling-pipeline-architecture)
- [3. Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
  - [3.1 Schema Inspection and Data Integrity Verification](#31-schema-inspection-and-data-integrity-verification)
  - [3.2 Raw Column Profile and Modeling Disposition](#32-raw-column-profile-and-modeling-disposition)
  - [3.3 Cardinality and Structural Insights](#33-cardinality-and-structural-insights)
  - [3.4 Demographic Distribution Analysis](#34-demographic-distribution-analysis)
  - [3.5 Spatial Distribution Analysis](#35-spatial-distribution-analysis)
- [4. Feature Engineering and Preprocessing](#4-feature-engineering-and-preprocessing)
  - [4.1 Calendar Decomposition](#41-calendar-decomposition)
  - [4.2 Cyclical Seasonal Encoding](#42-cyclical-seasonal-encoding)
  - [4.3 Diurnal Thermal Range](#43-diurnal-thermal-range)
  - [4.4 Administrative District Extraction](#44-administrative-district-extraction)
  - [4.5 Final Modeling Feature Space](#45-final-modeling-feature-space)
  - [4.6 Data Preprocessing](#46-data-preprocessing)
- [5. Model Architecture, Validation Strategy, and Results](#5-model-architecture-validation-strategy-and-results)
  - [5.1 Model Specification](#51-model-specification)
  - [5.2 Validation Strategy](#52-validation-strategy)
  - [5.3 Empirical Validation Performance](#53-empirical-validation-performance)
  - [5.4 Test-Set Prediction and Submission Generation](#54-test-set-prediction-and-submission-generation)
- [6. Key Findings, Limitations, and Future Recommendations](#6-key-findings-limitations-and-future-recommendations)
  - [6.1 Key Analytical Findings](#61-key-analytical-findings)
  - [6.2 Methodological Limitations](#62-methodological-limitations)
  - [6.3 Actionable Recommendations for Future Iterations](#63-actionable-recommendations-for-future-iterations)
- [7. Conclusion](#7-conclusion)

---

# Executive Summary

Climate variability, particularly changes in ambient temperature and precipitation patterns, can interact with demographic vulnerability and geographic conditions to influence population health outcomes.

This project investigates the application of supervised machine learning to classify mortality records according to whether they are identified as climate-sensitive or non-climate-sensitive. The study combines demographic, geospatial, temporal, and meteorological attributes to predict the binary target variable, `is_climate_sensitive`.

The analysis uses a structured mortality surveillance dataset containing **3,146 training records and 13 raw columns**, including 12 predictor attributes and one target variable.

Initial exploratory data analysis (EDA) established that the training dataset contained no missing values across its 13 columns. The dataset covered 39 unique hierarchical location strings and 43 unique latitude-longitude coordinate pairs across Eastern Uganda, including locations associated with Iganga and Mbale City.

The exploratory investigation examined the dataset's structural integrity, variable cardinality, demographic distributions, and geographic patterns. Gender-based analysis showed that climate-sensitive and non-climate-sensitive mortality records were nearly balanced between Male and Female categories. Spatial analysis identified geographic clustering within approximate latitude and longitude ranges of 0.5° N to 1.1° N and 33.48° E to 34.23° E, respectively.

To improve the predictive representation of the raw data, domain-informed feature engineering was implemented through a reusable `build_features()` function. This transformation generated calendar attributes, cyclical seasonal encodings, diurnal temperature range, and an administrative district feature extracted from the raw location strings.

The resulting modeling workflow used a Scikit-Learn `Pipeline` containing a `ColumnTransformer` and a `RandomForestClassifier`. Numerical variables were processed using median imputation, while categorical variables were encoded using `OneHotEncoder(handle_unknown='ignore')`.

The Random Forest model was evaluated using five-fold stratified cross-validation. The preprocessing operations were integrated into the modeling pipeline to ensure that imputation and categorical encoding were fitted independently within each training fold.

### Model Performance Summary

| Evaluation Metric | Validation Method | Result |
|---|---|---:|
| ROC-AUC | Five-fold out-of-fold validation | **0.8005** |
| F1-score | Five-fold out-of-fold validation, threshold = 0.50 | **0.8053** |

The results indicate that the model learned useful predictive patterns from the demographic, geographic, temporal, and meteorological variables.

However, the investigation also identified methodological limitations involving inconsistent administrative location parsing, shared regional daily weather observations, the absence of lagged climate features, and the use of randomly shuffled rather than forward-in-time validation.

Future improvements should prioritize standardized geographic parsing, rolling climate indicators, temporal validation, probability threshold optimization, and comparisons with gradient-boosting algorithms.

---

# 1. Problem Statement and Objectives

## 1.1 Problem Statement

Climate conditions can influence public health through multiple pathways, including heat-related stress, vector-borne diseases, waterborne illnesses, and other environmental health risks.

Public health surveillance systems require reliable analytical approaches for examining mortality patterns and identifying records associated with climate-sensitive conditions.

The primary challenge addressed in this project is the classification of mortality records based on whether they are labeled as climate-sensitive.

Each record contains information relating to:

- Individual demographic characteristics.
- Administrative and geographic location.
- Geographic coordinates.
- Date of death.
- Daily meteorological conditions.

Using these attributes, the project develops a supervised machine-learning model to predict the binary target variable:

`is_climate_sensitive`

The target variable is defined as follows:

| Target Value | Description |
|---|---|
| `1` | Climate-sensitive mortality |
| `0` | Non-climate-sensitive mortality |

The model learns patterns from the labeled training dataset and generates probability predictions for unseen records in the test dataset.

**Analytical interpretation:** The model predicts the supplied climate-sensitivity labels. Its predictions should not independently be interpreted as proof that climate conditions caused an individual death.

## 1.2 Project Objectives

The main objectives of this project are:

1. **Data inspection and integrity verification:** Examine `Train.csv` and `Test.csv` to understand their structures, data types, missingness, and consistency.

2. **Exploratory data analysis:** Investigate demographic, geographic, temporal, and meteorological patterns associated with the target variable.

3. **Feature engineering:** Create meaningful temporal, seasonal, thermal, and administrative features that improve the representation of potentially relevant environmental and demographic relationships.

4. **Data preprocessing:** Develop a consistent preprocessing workflow for numerical and categorical variables.

5. **Model development:** Train a Random Forest classifier using the engineered feature set.

6. **Leakage prevention:** Integrate preprocessing and model training into a Scikit-Learn pipeline so that preprocessing is fitted independently within each cross-validation training fold.

7. **Model evaluation:** Measure predictive performance using ROC-AUC and F1-score under five-fold stratified cross-validation.

8. **Prediction generation:** Generate probabilities for the unseen test dataset and save the resulting predictions to `submission.csv`.

---

# 2. Dataset Overview and Pipeline Architecture

## 2.1 Dataset Description

The project uses two structured CSV files:

| Dataset | Purpose |
|---|---|
| `Train.csv` | Contains demographic, geographic, temporal, and meteorological attributes, together with the target variable |
| `Test.csv` | Contains unseen records for which climate-sensitivity predictions are generated |

The training dataset contains 3,146 observations and 13 raw columns.

### Dataset Summary

| Dataset Property | Reported Result |
|---|---:|
| Total training records | 3,146 |
| Total raw columns | 13 |
| Predictor columns | 12 |
| Target columns | 1 |
| Unique hierarchical locations | 39 |
| Unique latitude-longitude pairs | 43 |
| Missing values | 0 |
| Reported memory footprint | 556.2 KB |

The dataset includes demographic variables, location information, geographic coordinates, dates, and daily meteorological measurements.

The target variable, `is_climate_sensitive`, is separated from the predictor matrix before model training. It is used exclusively as the training label and is not included among the model's input features.

## 2.2 Modeling Pipeline Architecture

The workflow follows a structured machine-learning pipeline, beginning with raw data ingestion and ending with test-set probability predictions.

The principal stages are:

1. Load the training and test datasets.
2. Apply consistent domain-specific feature engineering.
3. Remove identifiers and raw columns that have been transformed or excluded.
4. Separate the target variable from the training predictors.
5. Preprocess numerical and categorical variables.
6. Train a Random Forest classifier.
7. Evaluate the classifier through five-fold stratified cross-validation.
8. Collect out-of-fold predictions.
9. Average test-set probabilities across the five fitted fold models.
10. Export the predictions to `submission.csv`.

### Figure 1: End-to-End Machine-Learning Pipeline

```mermaid
flowchart TD
    A["Train.csv and Test.csv"] --> B["Data Loading and Inspection"]
    B --> C["build_features(df)"]

    C --> D["Calendar Decomposition"]
    C --> E["Cyclical Seasonal Encoding"]
    C --> F["Thermal Range Calculation"]
    C --> G["Administrative Location Parsing"]

    D --> H["Feature Matrix Preparation"]
    E --> H
    F --> H
    G --> H

    H --> I["Drop ID, deathdate and Raw Location"]
    I --> J["Separate Target from Predictors"]

    J --> K["ColumnTransformer"]

    K --> L["Numerical Features"]
    K --> M["Categorical Features"]

    L --> N["Median Imputation"]
    M --> O["One-Hot Encoding"]

    N --> P["Random Forest Classifier"]
    O --> P

    P --> Q["Five-Fold Stratified Cross-Validation"]
    Q --> R["Out-of-Fold Evaluation"]
    Q --> S["Average Test Probabilities"]

    R --> T["ROC-AUC and F1-score"]
    S --> U["submission.csv"]
```

### Pipeline Configuration

| Component | Configuration | Purpose |
|---|---|---|
| Feature engineering | `build_features()` | Creates temporal, seasonal, thermal, and administrative features |
| Numerical preprocessing | `SimpleImputer(strategy='median')` | Handles missing numerical values |
| Categorical preprocessing | `OneHotEncoder(handle_unknown='ignore')` | Converts categorical variables into numerical representations |
| Preprocessing orchestration | `ColumnTransformer` | Applies appropriate transformations to each feature group |
| Classification algorithm | `RandomForestClassifier` | Learns non-linear patterns and feature interactions |
| Validation | `StratifiedKFold` | Evaluates model performance across five stratified folds |
| Prediction aggregation | Mean probability across five models | Produces final test-set probabilities |
| Output | `submission.csv` | Stores predictions for unseen records |

---

# 3. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted to understand the dataset's structure, verify data quality, investigate variable cardinality, and identify demographic and geographic patterns.

The EDA focused on the following areas:

- Dataset structure and data types.
- Missing-value inspection.
- Unique-value distributions.
- Temporal and meteorological relationships.
- Demographic distribution by gender.
- Geographic distribution using latitude and longitude.

## 3.1 Schema Inspection and Data Integrity Verification

The initial inspection involved examining the dataset using:

```python
train.info()
```

and:

```python
train.isnull().sum()
```

The `info()` method provided information about the number of records, columns, data types, and memory usage.

The missing-value inspection established whether any variables contained null entries.

### Table 1: Training Dataset Structure

| Dataset Property | Result |
|---|---|
| Number of records | 3,146 |
| Index range | 0 to 3,145 |
| Number of columns | 13 |
| Numerical data types | 7 `float64` and 1 `int64` |
| String/object data types | 5 |
| Memory footprint | 556.2 KB |
| Total missing values | 0 |

### Missing-Value Assessment

| Variable Group | Number of Columns | Missing Values |
|---|---:|---:|
| Numerical variables | 8 | 0 |
| String/object variables | 5 | 0 |
| **Total** | **13** | **0** |

The training dataset contained no missing values across the reported 13 columns.

Therefore, no preliminary row deletion or missing-value replacement was required during the initial data-integrity inspection.

However, median imputation was retained inside the modeling pipeline as a safeguard against potential missing numerical values during subsequent validation and test-data processing.

## 3.2 Raw Column Profile and Modeling Disposition

The dataset contains 13 raw columns, consisting of 12 predictor attributes and one binary target variable.

The following table summarizes the original variables, their data characteristics, and how each was handled during model development.

### Table 2: Raw Dataset Column Profile

| No. | Column Name | Non-Null Count | Data Type | Unique Values | Modeling Disposition |
|---:|---|---:|---|---:|---|
| 1 | `ID` | 3,146 | String | 3,146 | Dropped |
| 2 | `zone` | 3,146 | String | 2 | Retained as categorical |
| 3 | `gender` | 3,146 | String | 2 | Retained as categorical |
| 4 | `deathdate` | 3,146 | String | 2,210 | Transformed into temporal features; raw column dropped |
| 5 | `age` | 3,146 | `float64` | 109 | Retained as numerical |
| 6 | `avg_temperature` | 3,146 | `float64` | 2,210 | Retained as numerical |
| 7 | `max_temperature` | 3,146 | `float64` | 2,210 | Retained and used to calculate thermal range |
| 8 | `min_temperature` | 3,146 | `float64` | 2,210 | Retained and used to calculate thermal range |
| 9 | `precipitation` | 3,146 | `float64` | 2,181 | Retained as numerical |
| 10 | `latitude` | 3,146 | `float64` | 43 | Retained as numerical |
| 11 | `longitude` | 3,146 | `float64` | 43 | Retained as numerical |
| 12 | `location` | 3,146 | String | 39 | Transformed into `district`; raw column dropped |
| 13 | `is_climate_sensitive` | 3,146 | `int64` | 2 | Target variable; excluded from predictors |

**Key observation:**

The `ID` variable contains a unique identifier for every record. It was excluded from the modeling feature set because it represents record identity rather than a meaningful demographic, environmental, or geographic characteristic.

Similarly, `deathdate` and `location` were transformed into more informative features before being removed from the original predictor matrix.

The target variable was maintained separately to prevent it from entering the feature matrix.

## 3.3 Cardinality and Structural Insights

The `nunique()` method and `train.head()` were used to investigate the uniqueness, structure, and potential relationships among the dataset variables.

This analysis revealed several important characteristics.

### 3.3.1 Exact Temporal-Meteorological Coupling

The following variables each contained 2,210 unique values:

- `deathdate`
- `avg_temperature`
- `max_temperature`
- `min_temperature`

The analysis of the first five records also revealed that two observations occurring on the same date, 2008-02-15, in different locations shared identical meteorological measurements.

The two records were associated with:

| Record | Location |
|---|---|
| `ID_44DC5CE9` | Nawanzu, Iganga, Uganda |
| `ID_33C677BB` | Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda |

Both records reported the following weather measurements:

### Table 3: Shared Meteorological Observations

| Meteorological Variable | Reported Value |
|---|---:|
| Average temperature | 23.315198 |
| Maximum temperature | 28.056889 |
| Minimum temperature | 18.955708 |
| Precipitation | 0.286814 |

This observation suggests that meteorological measurements may be indexed at a regional daily level rather than independently for every individual location.

**Modeling implication:**

When multiple locations share the same daily weather observations, the model has limited information for distinguishing small-scale microclimate differences between those locations.

Therefore, geographic coordinates and administrative location features remain important components of the model's feature space.

### 3.3.2 Variable-Depth Hierarchical Location Strings

The `location` column contains 39 unique administrative location strings.

The strings have different numbers of comma-separated components.

Examples include:

**Three-token location:**

```text
Izimba, Iganga, Uganda
```

**Five-token location:**

```text
Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda
```

This inconsistency in string depth introduces challenges when extracting a standardized administrative level.

The dataset also contains 43 unique latitude-longitude coordinate pairs.

**Modeling implication:**

Administrative location strings require careful normalization before being used as consistent geographic features.

### 3.3.3 Age Granularity

The `age` variable contains 109 unique numerical values.

The observed age values include early-childhood records, such as 1.0 and 2.0 years, and older adult records, including 69.0 years.

Age was retained as a numerical feature because demographic vulnerability may vary across different age groups.

## 3.4 Demographic Distribution Analysis

The demographic investigation focused on the distribution of the target variable across Male and Female records.

A grouped count plot was generated using Seaborn:

```python
sns.countplot(
    data=train,
    x='gender',
    hue='is_climate_sensitive'
)
```

Direct count labels were added to the bars to make the comparison easier to interpret.

### Analytical Objective

The purpose of the analysis was to examine whether climate-sensitive mortality records exhibited an observable gender imbalance.

### Key Observation

The analysis showed that climate-sensitive mortality records (`is_climate_sensitive = 1`) and non-climate-sensitive mortality records (`is_climate_sensitive = 0`) were nearly balanced across Male and Female categories.

This suggests that gender alone does not produce a strong separation between the two target classes in the observed dataset.

### Modeling Implication

Although gender does not demonstrate a sharp univariate relationship with the target, it remains useful to retain it as a categorical feature.

A Random Forest can capture interactions between gender and other variables, including:

- Age.
- Geographic location.
- Urban or rural zone.
- Meteorological conditions.

These combined relationships may provide predictive information that is not visible from gender distribution alone.

## 3.5 Spatial Distribution Analysis

Geographic analysis was conducted using the `latitude` and `longitude` variables.

Two interactive histograms were generated using Plotly Express.

The visualizations compared the distribution of climate-sensitive and non-climate-sensitive records across geographic coordinate ranges.

### 3.5.1 Latitude Distribution

A 40-bin grouped histogram was generated to examine mortality records across latitude values.

The analysis showed that observations were concentrated approximately between:

- 0.5° N
- 1.1° N

These coordinates correspond to the Eastern Uganda geographic coverage represented in the dataset, including locations associated with Iganga and Mbale.

Some latitude intervals displayed noticeable increases in total mortality record counts.

The proportions of climate-sensitive and non-climate-sensitive records also varied across certain geographic clusters.

### 3.5.2 Longitude Distribution

A second 40-bin grouped histogram examined the distribution of mortality records across longitude values.

The approximate longitude range was:

- 33.48° E
- 34.23° E

The distribution showed distinct geographic clusters associated with surveillance locations, including:

| Geographic Area | Approximate Longitude Range |
|---|---|
| Iganga parishes | 33.48° E to 33.55° E |
| Mbale City | Approximately 34.23° E |

The differences in record volume across longitude intervals suggest that mortality observations are not uniformly distributed geographically.

### 3.5.3 Spatial Analysis Interpretation

The latitude and longitude histograms demonstrated geographic heterogeneity across the study area.

Some geographic intervals contained relatively high numbers of observations, while others contained fewer records.

The changing proportions of the two target classes across different coordinate bands suggest that geographic information may contribute useful predictive signals.

### Modeling Implication

The spatial distribution findings support retaining geographic coordinates in the modeling feature set.

Latitude and longitude may allow the Random Forest to identify geographic patterns and potential interactions between location, demographic characteristics, and weather conditions.

**Visualization note:** The analysis described above preserves the findings from the source report. The actual chart images and underlying numerical bin counts should be added separately from the project notebook when available.

---

# 4. Feature Engineering and Preprocessing

Feature engineering was an important part of the modeling workflow.

The objective was to convert the original attributes into more informative representations that could help the model learn temporal, seasonal, thermal, and administrative patterns.

All deterministic feature transformations were encapsulated in a reusable function named `build_features(df)`.

This ensured that the same feature-generation logic was applied to training, validation, and test datasets.

## 4.1 Calendar Decomposition

The original `deathdate` variable was stored as a string.

It was converted into a datetime format using:

```python
pd.to_datetime(df['deathdate'], errors='coerce')
```

The date was then decomposed into three calendar attributes:

| Engineered Feature | Description | Analytical Purpose |
|---|---|---|
| `year` | Calendar year | Captures longer-term temporal patterns |
| `month` | Calendar month | Identifies monthly seasonal variations |
| `dayofyear` | Day number within the year | Represents the position of a date in the annual calendar |

### Why Calendar Decomposition Was Necessary

Weather conditions and environmental exposure can change over time.

Extracting calendar features gives the model access to temporal information that may be associated with seasonal or longer-term mortality patterns.

For example, the `month` feature allows the model to identify differences between months, while `year` may capture changes in mortality patterns across different surveillance periods.

## 4.2 Cyclical Seasonal Encoding

A calendar day-of-year variable introduces a circular relationship.

For example, December 31 and January 1 are consecutive calendar days, but their numerical day-of-year values are far apart.

Using the day-of-year value directly may therefore introduce an artificial numerical distance between dates that are actually close in the annual seasonal cycle.

To address this issue, cyclical encoding was applied using sine and cosine transformations.

The transformations use a leap-year-adjusted period of 365.25 days.

### Mathematical Formulation

The sine transformation is:

\[
\text{doy\_sin} =
\sin\left(
\frac{2\pi \times \text{dayofyear}}{365.25}
\right)
\]

The cosine transformation is:

\[
\text{doy\_cos} =
\cos\left(
\frac{2\pi \times \text{dayofyear}}{365.25}
\right)
\]

### Generated Features

| Feature | Description |
|---|---|
| `doy_sin` | Sine representation of the annual calendar cycle |
| `doy_cos` | Cosine representation of the annual calendar cycle |

### Why Cyclical Encoding Was Used

Together, the sine and cosine features represent the annual cycle as continuous coordinates.

This preserves the relationship between dates near the beginning and end of the calendar year.

It also gives the model a more suitable representation of recurring seasonal patterns than a single linear day-of-year value.

## 4.3 Diurnal Thermal Range

A new feature named `temp_range` was created using the difference between the maximum and minimum recorded daily temperatures.

The mathematical expression is:

\[
\text{temp\_range} =
\text{max\_temperature}
-
\text{min\_temperature}
\]

### Purpose of the Feature

The temperature range represents the difference between the highest and lowest reported temperatures for a given observation.

This feature provides information about daily temperature variation that is not directly represented by average temperature alone.

The thermal range may provide additional information about environmental conditions relevant to climate-sensitive health patterns.

### Feature Engineering Code

```python
df['temp_range'] = (
    df['max_temperature'] -
    df['min_temperature']
)
```

## 4.4 Administrative District Extraction

The original `location` variable contains hierarchical administrative information with inconsistent numbers of comma-separated components.

To reduce the number of fine-grained location categories, an administrative feature named `district` was extracted.

The implemented transformation was:

```python
df['district'] = df['location'].apply(
    lambda x: x.split(',')[-2].strip()
    if len(x.split(',')) > 2
    else x
)
```

### Examples of the Transformation

| Original Location | Extracted District |
|---|---|
| `Izimba, Iganga, Uganda` | `Iganga` |
| `Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda` | `Eastern Region` |

### Intended Purpose

The purpose of this transformation was to consolidate detailed location strings into broader administrative categories.

This was intended to reduce the fragmentation associated with using 39 unique hierarchical location strings directly as categorical variables.

However, the extraction method introduces an important limitation.

For three-token strings, the second-to-last element may represent a district or municipality.

For five-token strings, the same operation may extract a broader regional administrative unit.

Consequently, the resulting `district` feature does not consistently represent the same administrative level across all observations.

This limitation is discussed further in the methodological limitations section.

## 4.5 Final Modeling Feature Space

After feature engineering, the target variable was separated from the predictor matrix.

The following raw variables were excluded from the final predictors:

| Raw Variable | Reason for Exclusion |
|---|---|
| `ID` | Unique record identifier |
| `deathdate` | Replaced by engineered calendar and seasonal features |
| `location` | Replaced by the extracted administrative feature `district` |

The final modeling feature space contained **16 predictors**, consisting of 13 numerical variables and 3 categorical variables.

### 4.5.1 Numerical Features

The numerical feature group contained 13 variables.

| No. | Feature | Description |
|---:|---|---|
| 1 | `age` | Age of the individual |
| 2 | `avg_temperature` | Average daily temperature |
| 3 | `max_temperature` | Maximum daily temperature |
| 4 | `min_temperature` | Minimum daily temperature |
| 5 | `precipitation` | Daily precipitation measurement |
| 6 | `latitude` | Geographic latitude |
| 7 | `longitude` | Geographic longitude |
| 8 | `year` | Calendar year |
| 9 | `month` | Calendar month |
| 10 | `dayofyear` | Day number within the year |
| 11 | `doy_sin` | Sine-based seasonal representation |
| 12 | `doy_cos` | Cosine-based seasonal representation |
| 13 | `temp_range` | Difference between maximum and minimum temperature |

These features were assigned to `num_cols`.

### 4.5.2 Categorical Features

The categorical feature group contained three variables.

| No. | Feature | Description |
|---:|---|---|
| 1 | `zone` | Administrative or geographic zone category |
| 2 | `gender` | Gender category |
| 3 | `district` | Extracted administrative location category |

These variables were assigned to `cat_cols`.

### Final Feature Summary

| Feature Group | Number of Features |
|---|---:|
| Numerical features | 13 |
| Categorical features | 3 |
| **Total predictors** | **16** |
| Target variable | 1 |

The target variable, `is_climate_sensitive`, was kept separate and was not included among the 16 predictors.

## 4.6 Data Preprocessing

The preprocessing workflow was implemented using Scikit-Learn's `ColumnTransformer`.

This allowed numerical and categorical variables to receive different preprocessing operations.

### 4.6.1 Numerical Feature Processing

The numerical variables were processed using:

```python
SimpleImputer(strategy='median')
```

Median imputation replaces missing numerical values with the median value calculated from the available training observations.

Although the initial training dataset contained no missing values, this transformation was retained as a safeguard for consistency and robustness.

### 4.6.2 Categorical Feature Processing

Categorical variables were transformed using:

```python
OneHotEncoder(handle_unknown='ignore')
```

One-hot encoding converts categorical values into numerical indicator variables that can be used by the classification model.

The `handle_unknown='ignore'` argument allows the preprocessing workflow to process categories that were not encountered during fitting.

This is particularly important when processing unseen test records or validation records containing previously unobserved categorical values.

### 4.6.3 Preprocessing Summary

| Feature Type | Preprocessing Method | Purpose |
|---|---|---|
| Numerical | Median imputation | Handles missing numerical values |
| Categorical | One-hot encoding | Converts categories into numerical representations |
| Combined features | ColumnTransformer | Applies the appropriate transformation to each feature group |

The preprocessing operations were integrated into the model pipeline rather than performed independently on the entire dataset before cross-validation.

This approach helps prevent information from validation folds from influencing the preprocessing parameters learned from training folds.

---

# 5. Model Architecture, Validation Strategy, and Results

## 5.1 Model Specification

The project used a Random Forest classifier to predict whether a mortality record was climate-sensitive.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

Each tree learns decision rules from the training data, and the final classification probabilities are aggregated across the ensemble.

### Random Forest Configuration

```python
RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
```

### Table 4: Model Hyperparameters

| Hyperparameter | Value | Description |
|---|---:|---|
| `n_estimators` | 300 | Number of decision trees in the forest |
| `random_state` | 42 | Ensures reproducibility of the configured random process |
| `n_jobs` | -1 | Uses all available processor cores for parallel computation |

### Why Random Forest Was Selected

Random Forest was selected because it can model non-linear relationships and interactions among numerical and categorical predictors.

This is relevant to the project because climate-sensitive mortality patterns may involve combinations of:

- Age and temperature.
- Geographic coordinates and precipitation.
- Seasonal patterns and meteorological conditions.
- Demographic characteristics and administrative location.

The algorithm also provides a suitable baseline for subsequent comparisons with other ensemble learning methods.

## 5.2 Validation Strategy

Model performance was evaluated using five-fold stratified cross-validation.

The validation process used:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

### Cross-Validation Configuration

| Parameter | Configuration |
|---|---|
| Validation method | Stratified K-Fold |
| Number of folds | 5 |
| Shuffling | Enabled |
| Random state | 42 |
| Evaluation observations | 3,146 |

### 5.2.1 Why Stratified Cross-Validation Was Used

Stratified cross-validation distributes observations across the five folds while attempting to preserve the class proportions of the target variable.

This helps ensure that each validation fold contains a representative distribution of climate-sensitive and non-climate-sensitive records.

### 5.2.2 Out-of-Fold Prediction Collection

The validation process collected out-of-fold predicted probabilities for the training observations.

Each observation received a prediction from a model that had not been trained on that observation.

These predictions were stored in:

```python
oof_preds
```

The complete set of out-of-fold predictions was subsequently used to calculate the reported ROC-AUC and F1-score.

### 5.2.3 Leakage Prevention

The numerical imputation and categorical encoding operations were integrated into the Scikit-Learn pipeline.

The preprocessing steps were therefore fitted separately within each training fold.

This prevents the preprocessing parameters from being learned using the corresponding validation fold.

The pipeline can be represented conceptually as:

```python
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ))
])
```

The pipeline ensures that the preprocessing and classification stages are applied together during model fitting and prediction.

**Important distinction:** The described validation process prevents leakage through the imputer and categorical encoder. The deterministic feature-engineering function must also be checked to ensure it does not calculate any feature using information from the target or from future observations.

## 5.3 Empirical Validation Performance

The model was evaluated using two primary classification metrics:

1. ROC-AUC.
2. F1-score.

These metrics provide complementary information about the classifier's predictive performance.

### 5.3.1 ROC-AUC

ROC-AUC measures how well a classifier ranks positive observations above negative observations across different probability thresholds.

The reported out-of-fold ROC-AUC was:

\[
\boxed{\text{ROC-AUC} = 0.8005}
\]

This result indicates that the model demonstrates useful discrimination between climate-sensitive and non-climate-sensitive records.

A ROC-AUC value of 0.5 represents random ranking performance, while a value of 1.0 represents perfect ranking discrimination.

The observed result therefore suggests that the selected combination of demographic, geographic, temporal, and meteorological features contains meaningful predictive information.

### 5.3.2 F1-Score

The F1-score is the harmonic mean of precision and recall.

It is calculated as:

\[
F1 =
2 \times
\frac{\text{Precision} \times \text{Recall}}
{\text{Precision} + \text{Recall}}
\]

The reported out-of-fold F1-score was calculated using a probability threshold of 0.50.

\[
\boxed{F1\text{-score} = 0.8053}
\]

This result indicates that the model achieved a useful balance between precision and recall at the selected classification threshold.

### 5.3.3 Model Performance Summary

### Table 5: Five-Fold Out-of-Fold Validation Results

| Evaluation Metric | Validation Scope | Decision Threshold | Score |
|---|---|---:|---:|
| ROC-AUC | Five-fold OOF validation | Not applicable | **0.8005** |
| F1-score | Five-fold OOF validation | 0.50 | **0.8053** |

### 5.3.4 Interpretation of Results

The results indicate that the Random Forest classifier learned useful patterns from the available features.

The ROC-AUC result demonstrates the model's ability to rank the two target classes across different probability thresholds.

The F1-score provides an indication of the balance between precision and recall at the default 0.50 threshold.

However, a stronger evaluation should also examine:

- Precision.
- Recall.
- Confusion matrix.
- Accuracy.
- Class-specific performance.
- Performance across different probability thresholds.

These additional measures would provide a more detailed understanding of the model's classification errors and practical usefulness.

## 5.4 Test-Set Prediction and Submission Generation

After the cross-validation process, the fitted fold models were used to generate probability predictions for the unseen test dataset.

The prediction probabilities were averaged across the five fitted models.

The aggregation was performed using:

```python
test_preds += model.predict_proba(X_test)[:, 1] / 5
```

### Explanation

The expression:

```python
model.predict_proba(X_test)[:, 1]
```

returns the predicted probability that each test observation belongs to the positive class:

```text
is_climate_sensitive = 1
```

Dividing each model's predicted probability by five and accumulating the results produces the average probability across the five fitted fold models.

Mathematically:

\[
P_{\text{final}} =
\frac{1}{5}
\sum_{k=1}^{5} P_k
\]

Where:

- \(P_{\text{final}}\) represents the final averaged prediction probability.
- \(P_k\) represents the probability generated by the \(k\)-th fitted fold model.
- Five represents the number of cross-validation models.

The resulting test probabilities were saved to:

```text
submission.csv
```

This file contains the predictions generated for the unseen test observations.

---

# 6. Key Findings, Limitations, and Future Recommendations

## 6.1 Key Analytical Findings

The exploratory analysis and model evaluation produced several important findings.

### 6.1.1 Predictive Information Across Multiple Feature Groups

Combining demographic, geographic, temporal, and meteorological information produced an out-of-fold ROC-AUC of 0.8005 and an F1-score of 0.8053.

This suggests that the combined feature space provides useful predictive information for identifying records labeled as climate-sensitive.

The results support investigating multiple dimensions of the data rather than relying on a single demographic or environmental variable.

### 6.1.2 Geographic Heterogeneity

The spatial histograms showed that mortality records were concentrated within specific latitude and longitude intervals across Eastern Uganda.

Different geographic intervals also displayed variations in the proportions of the two target classes.

This observation supports retaining latitude, longitude, and administrative location features in subsequent modeling experiments.

However, the visual distribution alone does not establish that geographic location causes climate-sensitive mortality.

### 6.1.3 Gender Distribution

The grouped gender count plot showed that the two target classes were nearly balanced across Male and Female records.

This indicates that gender alone does not provide a strong visual separation between the target classes.

Nevertheless, gender may contribute to higher-order relationships when combined with age, geographic location, or meteorological variables.

### 6.1.4 Importance of Temporal and Seasonal Features

Calendar decomposition and cyclical encoding provided additional representations of temporal structure.

The engineered features included:

- `year`
- `month`
- `dayofyear`
- `doy_sin`
- `doy_cos`

These features allow the classifier to investigate potential patterns associated with calendar periods and recurring annual seasonality.

### 6.1.5 Robustness of the Preprocessing Pipeline

Integrating the preprocessing stages inside a Scikit-Learn pipeline provides a more controlled validation workflow.

Median imputation and one-hot encoding are fitted within each cross-validation training fold.

Additionally, the use of:

```python
OneHotEncoder(handle_unknown='ignore')
```

allows the pipeline to handle previously unseen categorical values during prediction.

## 6.2 Methodological Limitations

Although the model achieved useful validation results, several limitations were identified.

Understanding these limitations is important when interpreting the reported performance and planning future improvements.

### 6.2.1 Inconsistent Administrative Location Parsing

The existing feature-engineering expression is:

```python
x.split(',')[-2].strip()
```

This extracts the second-to-last component of each comma-separated location string.

However, location strings do not have a consistent number of components.

For example:

| Original Location | Extracted Value | Actual Administrative Level |
|---|---|---|
| `Izimba, Iganga, Uganda` | `Iganga` | District |
| `Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda` | `Eastern Region` | Region |

The resulting feature therefore combines administrative categories from different geographic levels.

This inconsistency may introduce noise into the categorical representation.

**Recommended improvement:**

Normalize the location hierarchy using a consistent extraction rule that identifies the intended municipality or district.

### 6.2.2 Shared Regional Daily Weather Observations

The initial EDA identified different locations with identical meteorological measurements on the same recorded date.

The report also found 2,210 unique values for each of the four date and temperature variables.

This suggests that weather observations may be recorded at a shared regional daily resolution.

As a result, the model may not be able to distinguish microclimate variations between nearby locations that share the same weather measurements.

**Recommended improvement:**

Explore more geographically granular meteorological data where available.

### 6.2.3 Absence of Lagged Climate Features

The current feature set primarily relies on meteorological measurements recorded on the date associated with each mortality record.

However, certain environmental and health pathways may involve exposure over several preceding days or weeks.

For example, rainfall patterns may influence environmental conditions associated with vector-borne or waterborne disease risks over time.

The current model does not explicitly capture these preceding climate conditions.

**Recommended improvement:**

Develop rolling precipitation indicators, temperature anomalies, and other lagged environmental features.

### 6.2.4 Random Versus Temporal Validation

The current validation strategy uses:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

This approach randomly distributes observations across training and validation folds.

Because the `year` variable is included in the feature set, records from the same surveillance year may appear in both training and validation folds.

Consequently, the validation results may not fully represent the model's ability to predict mortality patterns in future years.

**Recommended improvement:**

Evaluate the model using forward-in-time validation or an appropriate year-based holdout.

Possible approaches include:

- Training on earlier years and validating on the final year.
- Using a time-aware cross-validation strategy.
- Using year-based grouping where the available data supports it.

A temporal validation strategy would provide additional evidence about the model's ability to generalize to future surveillance periods.

## 6.3 Actionable Recommendations for Future Iterations

The following improvements are recommended for subsequent versions of the project.

### 6.3.1 Standardize Administrative Location Parsing

The existing district extraction method should be revised to ensure that the same administrative level is represented consistently across records.

The report proposes using:

```python
df['municipality_district'] = df['location'].apply(
    lambda x: x.split(',')[1].strip()
    if len(x.split(',')) > 2
    else x
)
```

This approach would produce the following intended results:

| Original Location | Extracted Value |
|---|---|
| `Izimba, Iganga, Uganda` | `Iganga` |
| `Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda` | `Mbale City` |

This is intended to create a more consistent municipality or district representation.

The extraction rule should be verified against the complete administrative geography of the dataset before being adopted. It assumes that the second comma-separated component consistently identifies the intended administrative level.

### 6.3.2 Engineer Rolling and Lagged Climate Features

Future versions should investigate meteorological conditions over periods preceding each recorded mortality date.

Potential engineered features include:

| Feature | Description | Potential Analytical Value |
|---|---|---|
| `precipitation_7d` | Total precipitation over the preceding 7 days | Represents short-term rainfall exposure |
| `precipitation_14d` | Total precipitation over the preceding 14 days | Captures accumulated rainfall over two weeks |
| `precipitation_30d` | Total precipitation over the preceding 30 days | Represents longer-term rainfall conditions |
| `temperature_anomaly` | Difference between observed temperature and local monthly climatology | Identifies unusually warm or cool conditions |

### Suggested Rolling Feature Engineering

The report recommends sorting unique weather observations by:

- `deathdate`
- `latitude`
- `longitude`

Rolling climate features can then be calculated chronologically.

Conceptually:

\[
P_{7d} =
\sum_{i=0}^{6} \text{Precipitation}_{t-i}
\]

\[
P_{14d} =
\sum_{i=0}^{13} \text{Precipitation}_{t-i}
\]

\[
P_{30d} =
\sum_{i=0}^{29} \text{Precipitation}_{t-i}
\]

Where:

- \(P_{7d}\) represents cumulative precipitation over seven days.
- \(P_{14d}\) represents cumulative precipitation over fourteen days.
- \(P_{30d}\) represents cumulative precipitation over thirty days.
- \(t\) represents the current observation date.

The weather history should be constructed using information available on or before each prediction date. Future observations must not be used when creating historical rolling features.

### Expected Benefit

These additional features may help the model identify environmental exposure patterns that cannot be represented by single-day meteorological measurements alone.

### 6.3.3 Threshold Optimization

The current F1-score was calculated using a probability threshold of 0.50.

However, the default threshold may not produce the best balance between precision and recall for the project.

A threshold optimization experiment should be conducted using out-of-fold predicted probabilities.

The objective is to identify the threshold \(\tau\) that maximizes F1-score:

\[
\tau^* =
\arg\max_{\tau}
F1(\tau)
\]

Where:

- \(\tau^*\) represents the selected probability threshold.
- \(F1(\tau)\) represents the F1-score calculated at a given threshold.

Threshold optimization should be performed using validation predictions rather than the final test-set labels.

### Expected Benefit

This may improve the balance between identifying climate-sensitive records and reducing incorrect positive classifications.

### 6.3.4 Compare Random Forest with Gradient-Boosting Models

The Random Forest model provides a useful baseline.

Future iterations should evaluate whether gradient-boosting algorithms can capture additional non-linear relationships and improve predictive performance.

The following models are recommended:

| Algorithm | Description | Reason for Evaluation |
|---|---|---|
| LightGBM | Gradient-boosting framework using decision trees | Efficient model training and non-linear pattern learning |
| CatBoost | Gradient-boosting algorithm designed to handle categorical variables effectively | Useful for datasets containing categorical features |
| XGBoost | Optimized gradient-boosting framework | Strong baseline for structured tabular prediction tasks |

### Recommended Model Comparison

The next modeling phase should compare:

1. Random Forest.
2. LightGBM.
3. CatBoost.
4. XGBoost.

Each model should be evaluated using a consistent validation strategy and comparable performance metrics.

Potential evaluation metrics include:

- ROC-AUC.
- F1-score.
- Precision.
- Recall.
- Accuracy.
- Confusion matrix.

The strongest candidate can then be considered for probability blending or ensemble development.

### 6.3.5 Introduce Temporal Validation

A forward-in-time validation experiment should be conducted to determine whether the model can generalize to mortality observations from later years.

For example:

- Use earlier years for training.
- Reserve the latest available year for validation.
- Compare the temporal holdout results with the existing randomly shuffled cross-validation results.

The final validation design should account for the number of observations available in each year and preserve a meaningful class distribution where possible.

### Expected Benefit

This experiment will help determine whether the current model captures generalizable climate-sensitive mortality patterns or relies partly on temporal similarities between randomly distributed training and validation records.

---

# 7. Conclusion

This project demonstrates the application of supervised machine learning to classify mortality records labeled as climate-sensitive using demographic, geographic, temporal, and meteorological information.

The workflow began with data inspection and exploratory analysis of 3,146 training records containing 13 raw columns. The initial integrity assessment confirmed that the training dataset contained no missing values.

Exploratory analysis examined the dataset's structure, variable cardinality, demographic distributions, and geographic patterns. The results highlighted spatial heterogeneity across Eastern Uganda and showed that the two target classes were nearly balanced across Male and Female records.

Domain-informed feature engineering was then applied to improve the predictive representation of the dataset. The transformations included calendar decomposition, cyclical seasonal encoding, diurnal temperature range calculation, and administrative location extraction.

The final feature space contained 16 predictors, comprising 13 numerical and 3 categorical features.

A Random Forest classifier with 300 decision trees was developed within a Scikit-Learn pipeline. The pipeline combined median imputation, one-hot encoding, and classification to provide a consistent preprocessing and modeling workflow.

Using five-fold stratified cross-validation, the model achieved:

| Evaluation Metric | Result |
|---|---:|
| Out-of-fold ROC-AUC | **0.8005** |
| Out-of-fold F1-score at 0.50 threshold | **0.8053** |

These results demonstrate that the combined demographic, geographic, temporal, and meteorological features contain useful predictive information for distinguishing between the two mortality labels in the dataset.

Nevertheless, the investigation identified opportunities to improve the reliability and generalizability of the modeling workflow.

The most important areas for further development include:

1. Standardizing administrative location parsing to ensure consistent geographic categories.
2. Introducing rolling precipitation totals and lagged temperature indicators to capture preceding environmental conditions.
3. Implementing forward-in-time validation to evaluate performance on later surveillance periods.
4. Optimizing the classification threshold using out-of-fold predictions.
5. Comparing Random Forest with LightGBM, CatBoost, and XGBoost.
6. Investigating ensemble approaches to determine whether combining multiple models improves predictive performance.

In conclusion, the project establishes a structured baseline for predictive modeling of climate-sensitive mortality labels. The results provide a foundation for further experimentation with climate exposure indicators, geographic information, temporal validation, and advanced ensemble learning techniques.

Future work should focus not only on improving predictive scores but also on ensuring that the model produces reliable results when applied to observations from different locations and future time periods.

---

## Project Output

The modeling workflow produces the following principal output:

| Output File | Description |
|---|---|
| `submission.csv` | Contains the averaged probability predictions for the unseen test dataset |

The project notebook contains the data inspection, exploratory analysis, feature engineering, preprocessing, model training, validation, and prediction-generation workflow.

---

