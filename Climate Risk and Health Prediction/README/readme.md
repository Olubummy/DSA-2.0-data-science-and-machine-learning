# Climate Risk and Health Prediction

**A machine-learning project for classifying supplied mortality records as climate-sensitive or non-climate-sensitive.**

## Group members and contributions

| No. | Group member's full name | Main contribution / responsibility |
|---:|---|---|
| 1 | [Enter full name of member 1] | [Enter actual contribution] |
| 2 | [Enter full name of member 2] | [Enter actual contribution] |
| 3 | [Enter full name of member 3] | [Enter actual contribution] |
| 4 | [Enter full name of member 4] | [Enter actual contribution] |
| 5 | [Enter full name of member 5] | [Enter actual contribution] |

## Project overview

This project explores whether demographic, geographical, temporal and climate-related variables can classify the `is_climate_sensitive` label supplied with a historical mortality dataset. The analysis was implemented in Python using Google Colab and standard data-science libraries.

The workflow order include; **problem understanding → data understanding → data cleaning → EDA and visualization → feature engineering → preprocessing → model development → cross-validation and hyperparameter tuning → evaluation → external prediction**. This order distinguishes checking and correcting the data from exploring patterns in the cleaned dataset and from transformations performed specifically for machine learning.

**Important interpretation boundary:** The model learns to reproduce the dataset-provided label. The work does not establish that climate caused any individual death, predict future deaths among living people, estimate population mortality rates, or demonstrate a clinically validated early-warning system.

## Key results

| Evaluation setting | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Random holdout (630 records) | 74.29% | 72.56% | 81.62% |
| Chronological validation (2019–2020) | 57.48% | 57.55% | 52.87% |
| Chronological evaluation (2021–2022) | 67.47% | 64.12% | 66.10% |
| Expanded training experiment (trained 2007–2020; evaluated 2021–2022) | 59.94% | 60.71% | 65.53% |

The selected model was **Tuned Logistic Regression** with `C=0.1`, `class_weight='balanced'`, `MinMaxScaler`, `OneHotEncoder`, and a 0.50 decision threshold. It was fitted on 2,473 records from 2007–2018 using 13 original predictors.

The chronological evaluation accuracy of 67.47% was 2.53 percentage points below the stated 70% target. The model therefore did **not** demonstrate satisfactory later-period generalisation against that target.

## Dataset summary

| Dataset | Size | Label availability | Use |
|---|---:|---|---|
| `Train (1).csv` | 3,146 rows × 13 original columns | `is_climate_sensitive` available | EDA, training and evaluation |
| `Test.csv` | 1,030 rows × 12 original columns | Target absent | Generate unverified predictions |
| `data_dictionary(1).csv` | 13 variable definitions | N/A | Understand original fields |
| `downloaded_climate_features_data_dictionary.csv` | ID plus 16 feature definitions | Measurements not supplied | Specify possible future environmental enrichment |

The training target distribution was 2,047 Class 1 records (65.07%) and 1,099 Class 0 records (34.93%). The training data covered 2 October 2007 to 13 December 2022 and contained 39 distinct location labels.

### Training target distribution

![Training target distribution](assets/figures/target_distribution.png)

### Records by age group

![Records by age group](assets/figures/records_by_age_group.png)

### Annual record counts

![Annual record counts](assets/figures/annual_record_counts.png)

### Temporal distribution shift

![Temporal distribution shift](assets/figures/temporal_distribution_shift.png)

## Methodology and workflow

The project followed the steps below in the order shown. Initial inspection is part of understanding the data; detailed cleaning checks were completed before EDA.

### 1. Problem understanding

Defined the project as supervised binary classification of the supplied `is_climate_sensitive` target. Class 1 means climate-sensitive and Class 0 means not climate-sensitive. The model reproduces the supplied label; it does not prove that climate caused an individual death.

### 2. Data understanding

Loaded the training file and its data dictionary, checked the number of rows and columns, reviewed field names and data types, identified numerical and categorical variables, inspected the target field and confirmed the dataset period. The training dataset contained 3,146 records and 13 original columns, with 39 distinct location labels.

### 3. Data cleaning and quality assessment

| Cleaning check | Result / action |
|---|---|
| Missing values | No missing values detected; no imputation required |
| Exact duplicate rows | None detected |
| Duplicate IDs | None detected; all 3,146 IDs were unique |
| Data types | Reviewed numerical, categorical and date fields; `deathdate` was parsed as datetime |
| Categorical values | Reviewed gender, zone and location categories |
| Location text | Created a lowercase helper field for consistency checking; excluded it from model predictors |
| Row deletion | No records were removed for missingness or exact duplication |

No claim is made that all possible source-data errors or outliers were corrected. No outlier-removal process was reported. The supplied target-label methodology was also not documented.

### 4. Exploratory Data Analysis (EDA) and visualization

EDA was performed after the cleaning checks. It used counts, percentages, group summaries, monthly and annual summaries, climate means and statistical tests to explore the distribution of the data and relationships with the supplied target.

Key observations included:

- Class 1 represented 2,047 records (65.07%) and Class 0 represented 1,099 records (34.93%).
- Children aged 0–17 accounted for 1,872 records (59.50%); 1,756 of these children were aged 0–5.
- Rural records accounted for 62.68%; peri-urban records accounted for 37.32%.
- June had the highest monthly record count (314), while October had the lowest (205).
- None of the five tested climate-variable mean differences remained statistically significant after Holm correction at the 5% level.

Four key charts were prepared for the report:

| Visualization | Purpose | File |
|---|---|---|
| Target-class distribution | Compare Class 0 and Class 1 counts | `assets/figures/target_distribution.png` |
| Records by age group | Show age-group representation | `assets/figures/records_by_age_group.png` |
| Annual record counts | Show changes in record volume across years | `assets/figures/annual_record_counts.png` |
| Temporal distribution shift | Compare development, validation and evaluation periods | `assets/figures/temporal_distribution_shift.png` |

Additional gender, zone, location, monthly and climate summaries were presented in tables. Dataset proportions must not be interpreted as population mortality rates because population denominators were not available.

### 5. Feature engineering

| Engineered feature | How it was created | Purpose |
|---|---|---|
| `age_group` | Age grouped into five age bands | EDA and alternative feature experiment |
| `year` | Year extracted from `deathdate` | Temporal analysis and predictor |
| `month` | Month extracted from `deathdate` | Seasonal summary and predictor |
| `temperature_range` | `max_temperature - min_temperature` | Derived climate predictor |
| `location_check` | Lowercase version of `location` | Text consistency check; not a model predictor |

The primary model retained exact `age` and did not also include `age_group`, to avoid duplicating the same underlying age information. `age_group` was tested separately during feature ablation.

### 6. Preprocessing: splitting, encoding and scaling

The project used a stratified random split for initial model comparison and a time-ordered split for later-period validation. The categorical predictors `gender`, `zone` and `location` were One-Hot Encoded with `handle_unknown='ignore'`.

**Standardization and normalization were evaluated separately:**

- `StandardScaler` standardizes numerical predictors using the training mean and standard deviation.
- `MinMaxScaler` normalizes numerical predictors into a 0–1 range using training-set minima and maxima.

Both were tested with Logistic Regression. The selected original model used `MinMaxScaler`. Transformations were fitted on the training data and then applied to validation or test data. The original random training matrix contained 10 numerical and 42 one-hot encoded columns after preprocessing.

### 7. Class imbalance handling

The original target had 65.07% Class 1 and 34.93% Class 0. The project addressed this moderate imbalance through stratified splitting, `class_weight='balanced'` in the selected Logistic Regression, balanced accuracy, and class-specific precision and recall. SMOTE and random undersampling were not used.

### 8. Model development and number of algorithms

**Six algorithm types were examined across the project:** five trainable classifiers and one baseline.

| Algorithm | Role |
|---|---|
| Dummy Classifier | Majority-class baseline; not a learned predictive model |
| Logistic Regression | Main linear classifier; standardized and normalized versions compared |
| Decision Tree | Rule-based tree classifier |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential boosted-tree classifier |
| Support Vector Machine (SVM) | Additional classifier used in later chronological comparisons |

The initial random-holdout comparison reported the Dummy baseline and four trained classifiers. SVM was added to later chronological experiments. Therefore, the total across the complete project is six algorithm types, including the baseline.

### 9. Cross-validation and hyperparameter tuning

Two cross-validation approaches were used:

- **Stratified five-fold cross-validation:** Maintained target-class proportions across five folds and averaged validation performance.
- **Expanding chronological cross-validation:** Used four ordered train/validation folds: 2007–2010 to 2011–2012; 2007–2012 to 2013–2014; 2007–2014 to 2015–2016; and 2007–2016 to 2017–2018.

GridSearchCV compared hyperparameter combinations. The stratified search selected Logistic Regression `C=1` with balanced class weights at 71.53% cross-validated balanced accuracy, and Gradient Boosting with learning rate 0.1, maximum depth 3, minimum leaf size 10, 100 estimators and subsample 0.8 at 70.48%. The chronological tuning selected Logistic Regression `C=0.1` with balanced class weights (76.67% mean temporal CV balanced accuracy) and a Gradient Boosting alternative (71.64%).

### 10. Model evaluation

Models were evaluated using accuracy, balanced accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices. In addition to random holdout validation, the selected model was evaluated chronologically on 2019–2020 and 2021–2022 records. Its final reported chronological accuracy was 67.47%, below the 70% target.

### 11. External prediction

The selected pipeline recreated `year`, `month` and `temperature_range` for the separate `Test.csv` file and generated 1,030 predictions. Since the test file has no target column, prediction accuracy could not be measured.

## Model and evaluation details

### Selected model configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| `C` | `0.1` |
| `class_weight` | `balanced` |
| Numerical scaling | `MinMaxScaler` |
| Categorical encoding | `OneHotEncoder` |
| Decision threshold | `0.50` |
| Training period | 2007–2018 |
| Training records | 2,473 |
| Predictor columns | 13 original selected features |

### Chronological evaluation confusion matrix

| Actual class | Predicted Class 0 | Predicted Class 1 | Total |
|---|---:|---:|---:|
| Class 0 | 53 | 93 | 146 |
| Class 1 | 15 | 171 | 186 |
| **Total predicted** | **68** | **264** | **332** |

The model correctly classified 224 of 332 records. It identified many Class 1 records but incorrectly assigned 93 Class 0 records to Class 1. This error pattern, together with the 64.12% balanced accuracy, indicates limited class-balanced performance in the later evaluation period.

### External test predictions

The saved pipeline classified the 1,030 unlabelled test records as follows:

| Predicted class | Meaning | Count | Percentage |
|---|---|---:|---:|
| 0 | Not climate-sensitive | 333 | 32.33% |
| 1 | Climate-sensitive | 697 | 67.67% |
| **Total** | **All records** | **1,030** | **100.00%** |

These percentages describe the model's predictions only. They are **not** accuracy, verified mortality proportions or evidence of population-level risk.

## Repository structure

```text
Climate-Risk-Health-Prediction/
│
├── README.md
├── REPORT.md
├── assets/
│   └── figures/
│       ├── target_distribution.png
│       ├── records_by_age_group.png
│       ├── annual_record_counts.png
│       └── temporal_distribution_shift.png
│
├── notebooks/
│   └── climate_risk_health_prediction.ipynb   
│
├── data/
│   ├── Train (1).csv                           
│   ├── Test.csv                                 
│   └── data_dictionary(1).csv
│
├── models/
│   └── climate_sensitive_mortality_lr_model.joblib
│
└── outputs/
    └── climate_sensitive_mortality_test_predictions.csv
```
## Tools and libraries

- **Python** — core programming language.
- **Google Colab** — hosted notebook environment.
- **pandas and NumPy** — data processing and numerical operations.
- **scikit-learn** — preprocessing, pipelines, classifiers, cross-validation, tuning and evaluation metrics.
- **SciPy** — Welch independent-samples t-tests.
- **statsmodels** — Holm multiple-testing correction.
- **Joblib** — saving and loading the fitted pipeline.
- **Matplotlib** — charts used in the report.

```

## Conclusion

## References

- Google Colaboratory. [Frequently asked questions](https://research.google.com/colaboratory/faq.html).
- Harris, C. R., et al. (2020). [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2). *Nature, 585*, 357–362.
- Joblib developers. [Persistence documentation](https://joblib.readthedocs.io/en/latest/user_guide/persistence.html).
- McKinney, W. (2010). [Data structures for statistical computing in Python](https://doi.org/10.25080/Majora-92bf1922-00a).
- pandas developers. [pandas documentation](https://pandas.pydata.org/docs/getting_started/index.html).
- Pedregosa, F., et al. (2011). [Scikit-learn: Machine learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). *Journal of Machine Learning Research, 12*, 2825–2830.
- scikit-learn developers. [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html); [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html); [model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html).
- Seabold, S., & Perktold, J. (2010). [Statsmodels](https://conference.scipy.org/proceedings/scipy2010/seabold.html).
- Virtanen, P., et al. (2020). [SciPy 1.0](https://doi.org/10.1038/s41592-019-0686-2). *Nature Methods, 17*, 261–272.
- SciPy developers. [Welch independent-samples t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html).
- statsmodels developers. [Multiple-testing correction](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html).
- Climate Hazards Center. [CHIRPS](https://www.chc.ucsb.edu/data/chirps3).
- Copernicus Climate Change Service. [ERA5-Land daily statistics](https://cds.climate.copernicus.eu/datasets/derived-era5-land-daily-statistics).
- Didan, K. (2021). [MODIS/Terra MOD13Q1 V061](https://doi.org/10.5067/MODIS/MOD13Q1.061).
- U.S. Geological Survey. [SRTM 1 Arc-Second Global](https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1).

---
