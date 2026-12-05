# Climate Risk and Health Prediction

## A Machine Learning Approach to Climate-Sensitive Mortality Classification

**Comprehensive project report — GitHub Markdown edition**  
**Project area:** Data Science and Machine Learning  
**Problem type:** Supervised binary classification  
**Study period:** 2007–2022  
**Development environment:** Python and Google Colab  
**Report date:** 5 December 2026

> **Important scope statement:** This project classifies the climate-sensitivity label supplied in the dataset. It does not establish that climate caused an individual death, estimate future mortality risk, or calculate population mortality rates. The separate `Test.csv` file has no target labels, so its predictions cannot be independently scored. The additional environmental feature dictionary lists 16 proposed measurements, but the actual measurements were not supplied, downloaded, merged, or used in the reported models.

## Document control and status

| Item | Description |
|---|---|
| Report title | Climate Risk and Health Prediction: A Machine Learning Approach to Climate-Sensitive Mortality Classification |
| Report type | Comprehensive final project report |
| Training data | `Train (1).csv` — 3,146 labelled records |
| External test data | `Test.csv` — 1,030 unlabelled records |
| Selected original model | Tuned Logistic Regression with Min-Max Normalization |
| Prediction output | `climate_sensitive_mortality_test_predictions.csv` |
| Saved model | `climate_sensitive_mortality_lr_model.joblib` |
| Current status | Initial model development and external prediction completed; additional data acquisition and independent validation remain outstanding |

## Group Members and Contributions

> **Action required before submission:** Replace the placeholders below with the full names of everyone who actively collaborated on the project. Add or remove rows to match the actual group. Do not leave placeholders in the submitted copy.

| No. | Group member's full name | Main contribution / responsibility |
|---:|---|---|
| 1 | [Enter full name of member 1] | [Data understanding, coordination or other actual contribution] |
| 2 | [Enter full name of member 2] | [Data cleaning, validation or other actual contribution] |
| 3 | [Enter full name of member 3] | [EDA, visualization or other actual contribution] |
| 4 | [Enter full name of member 4] | [Feature engineering, preprocessing or other actual contribution] |
| 5 | [Enter full name of member 5] | [Modelling, evaluation, documentation or other actual contribution] |

**Contribution statement:** The names and responsibilities entered in this table should reflect the actual work completed by each group member. The table is an editable template, not a claim that the project had five contributors.

## Executive summary

This project investigates whether demographic, geographical, temporal and climate-related variables can classify supplied mortality records as climate-sensitive or non-climate-sensitive. It uses a quantitative, retrospective, supervised machine-learning design. The original training data contained **3,146 records and 13 columns**. Initial inspection identified no missing values, no exact duplicate rows and 3,146 unique identifiers.

The target variable, `is_climate_sensitive`, contained **2,047 Class 1 records (65.07%)** and **1,099 Class 0 records (34.93%)**. Exploratory analysis examined age, gender, rural and peri-urban categories, location, annual and monthly record patterns, and climate measurements. Children represented 59.50% of the records. The mean climate measurements were relatively similar across the two target classes. Welch tests with Holm adjustment found no statistically significant differences in the five tested climate-variable means at the 5% level after correction.

The documented workflow follows this order: data understanding, data cleaning and quality assessment, exploratory data analysis (EDA), feature engineering, preprocessing, model development and model evaluation. Data preparation included date parsing, engineered age and time features, One-Hot Encoding, separate StandardScaler and MinMaxScaler experiments, and explicit handling of the moderate class imbalance. Across the project, six algorithm types were examined when the Dummy Classifier baseline is counted: Dummy Classifier, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and Support Vector Machine. Five were trainable classification algorithms; the Dummy Classifier served only as a baseline. Stratified five-fold cross-validation and four expanding chronological validation folds were used, alongside GridSearchCV hyperparameter tuning. Tuned Logistic Regression with Min-Max Normalization was selected as the preferred original model and fitted on 2,473 records from 2007–2018.

| Evaluation setting | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Random holdout (630 records) | 74.29% | 72.56% | 81.62% |
| Chronological validation (2019–2020) | 57.48% | 57.55% | 52.87% |
| Chronological evaluation (2021–2022) | 67.47% | 64.12% | 66.10% |
| Expanded training experiment (trained 2007–2020; evaluated 2021–2022) | 59.94% | 60.71% | 65.53% |

The model exceeded 70% accuracy on the initial random holdout, but it did not demonstrate consistent performance above 70% on later-period records. The 2021–2022 chronological accuracy was **67.47%**, which is **2.53 percentage points below** the stated 70% target. Further threshold, feature and model experiments did not resolve the generalisation problem.

The selected model generated predictions for all 1,030 records in `Test.csv`: 697 were classified as Class 1 (67.67%) and 333 as Class 0 (32.33%). Because the test file contains no target labels, accuracy could not be calculated. The project therefore produced a working classification prototype, not yet a validated decision-support solution.

## Table of contents

- [1. Introduction and Problem Definition](#section-1)
- [2. Research Methodology](#section-2)
- [3. Tools and Technologies Used](#section-3)
- [4. Data Understanding](#section-4)
- [5. Data Cleaning and Quality Assessment](#section-5)
- [6. Exploratory Data Analysis (EDA) and Visualization](#section-6)
- [7. Feature Engineering and Data Preprocessing](#section-7)
- [8. Model Development and Algorithm Comparison](#section-8)
- [9. Model Evaluation and Validation](#section-9)
- [10. External Test Dataset and Predictions](#section-10)
- [11. Additional Environmental Features and Integration Plan](#section-11)
- [12. Project Limitations](#section-12)
- [13. Discussion and Answers to Project Questions](#section-13)
- [14. Conclusion and Recommendations](#section-14)
- [15. References and Appendices](#section-15)

---

<a id="section-1"></a>

## 1. Introduction and Problem Definition

### 1.1 Background and context

Climate and environmental conditions vary across time and geographical location. Temperature, rainfall, vegetation and terrain describe different aspects of environmental exposure. These variables can be useful when investigating patterns in health-related datasets, provided the observations and target definitions are appropriate for the research question.

Machine learning methods can identify patterns in datasets that contain a mixture of numerical and categorical variables. In supervised classification, a model learns from examples for which the target label is already known. It then applies the learned relationship to new records for which the target label is unavailable.

The project dataset contains historical records with an indicator named is_climate_sensitive. The supplied dictionary defines 1 as climate-sensitive and 0 as not climate-sensitive. This label provides the outcome required for supervised binary classification. It does not, by itself, explain the clinical or epidemiological process used to assign each record to a class.

### 1.2 Why the problem is worth investigating

The project is useful as a data science exercise because it combines demographic, geographical, temporal and climate-related fields. It allows the analyst to examine how different feature types are prepared, encoded, scaled and used in classification. It also provides a way to compare random validation against chronological validation, which is important when historical data may change across time.

A model that produces a classification may support exploratory analysis, record triage or further investigation. However, a model should not be used for health decisions merely because it produces a prediction. Its target labels, validation performance, operational purpose and consequences of errors must be understood first.

### 1.3 Scope of interpretation

This report treats the task as retrospective classification of supplied records. It does not claim that climate caused an individual death, that the model predicts future mortality before an event, or that the proportions in the dataset are population mortality rates. These distinctions guide the interpretation of every EDA result and evaluation metric in the report.

### 1.4 Problem Definition, Objectives and Scope

#### 1.4 Problem statement

The supplied data contain demographic, geographical and climate-related information associated with recorded deaths. The project investigates whether these available variables can predict the supplied climate-sensitivity class and whether the learned relationship remains useful on records from later years.

#### 1.5 Aim

To develop and evaluate a machine learning classification model that uses demographic, geographical and climate-related variables to predict the supplied climate-sensitivity classification.

#### 1.6 Objectives

- Understand the classification problem and the meaning of the supplied target variable.
- Inspect the training data and evaluate its structure, quality and class distribution.
- Explore demographic, geographical, temporal and climate-related patterns.
- Clean and prepare the data through feature engineering, encoding and numerical scaling.
- Develop and compare suitable supervised classification algorithms.
- Perform cross-validation and hyperparameter tuning.
- Evaluate the model using random and chronological validation strategies.
- Investigate the model’s generalisation limitations and generate predictions for the separate test file.

#### 1.7 Research questions

| No. | Question |
|---|---|
| RQ1 | What information is available in the climate and mortality dataset? |
| RQ2 | What demographic, geographical and temporal patterns exist in the records? |
| RQ3 | How is climate sensitivity distributed across available groups? |
| RQ4 | Can the available variables classify the supplied target? |
| RQ5 | Which evaluated model is the most suitable candidate? |
| RQ6 | Does the selected model generalise to later years? |
| RQ7 | Can the model generate predictions for a separate unlabelled dataset? |
| RQ8 | What limitations affect the reliability and practical value of the model? |

> **Note:** These project questions were formulated from the supplied files because no formal assignment brief or official list of research questions was provided.

<a id="section-2"></a>

## 2. Research Methodology

### 2.1 Research design

The project adopted a quantitative, retrospective and supervised machine learning design. The quantitative aspect comes from the use of numerical records, descriptive statistics, statistical tests and model performance measures. The retrospective aspect comes from the use of historical death dates and associated predictor records. The supervised aspect comes from the presence of an existing binary target in the training dataset.

The unit of analysis was one record in the supplied mortality dataset. The record contained an ID and demographic, geographical, temporal and climate fields. The model target was the dataset-provided binary classification, not an independently adjudicated clinical outcome.

### 2.2 Analytical sequence

| Stage | Method | Output |
|---|---|---|
| Problem formulation | Define the target and scope | Binary classification question |
| Data understanding | Inspect files, schema, field meanings and target definition | Dataset overview and data dictionary summary |
| Data cleaning | Check missing values, duplicates, IDs, data types, dates and category consistency | Cleaned and quality-checked source data |
| EDA and visualization | Summaries, distributions, group comparisons, trends, tables and charts | EDA findings and visualizations |
| Feature engineering | Derive age group, year, month and temperature range | Additional analytical/model features |
| Preprocessing | Split data, encode categorical fields, scale numerical fields and address class imbalance | Model-ready feature matrices |
| Model development | Compare algorithms, cross-validate and tune hyperparameters | Selected candidate model |
| Evaluation | Random holdout and chronological validation | Performance and error analysis |
| External prediction | Apply saved pipeline to unlabelled test records | Prediction CSV |

### 2.3 Why both random and chronological evaluation were used

A random split provides a common baseline for comparing algorithms when records are sampled from the same overall dataset. A chronological split is more demanding when time matters: a model trained on earlier years is evaluated on records from later years. In this project the random holdout produced stronger results than chronological validation, revealing that random performance did not adequately describe later-year generalisation.

### 2.4 Methodological boundary

This design evaluates the ability to reproduce existing labels. It does not estimate an individual’s probability of dying, measure causal effects of climate exposure or compare population mortality rates. The lack of a target-label methodology limits the scientific interpretation of model outputs.

### 2.5 Workflow and Data Sources

#### 2.5 Project workflow

| Phase | Activities performed | Evidence or output |
|---|---|---|
| 1. Problem understanding | Target definition, project aim, variables and scope | Problem statement and research questions |
| 2. Data understanding | File, schema, field and target review | Dataset overview |
| 3. Data cleaning | Missingness, duplicates, IDs, data types, dates and category checks | Quality assessment; no missing or duplicate rows found |
| 4. EDA and visualization | Demographic, location, temporal and climate exploration | Statistical tables and charts |
| 5. Feature engineering | Age group, year, month and temperature range | Derived features |
| 6. Preprocessing | Splitting, encoding, standardization/normalization and class-imbalance handling | Model-ready predictors |
| 7. Model development | Baseline, classifiers, CV and hyperparameter tuning | Saved Logistic Regression pipeline |
| 8. Model evaluation | Holdout and chronological checks | Metrics and confusion matrices |
| 9. External prediction | Apply the saved pipeline to Test.csv | Prediction CSV |

#### 2.6 Supplied project files

| File | Content | Use |
|---|---|---|
| Train (1).csv | 3,146 labelled records; 13 original columns | Training, exploration and evaluation |
| data_dictionary(1).csv | 13 original column descriptions | Interpret field meanings |
| Test.csv | 1,030 unlabelled records; 12 columns | Generate predictions |
| downloaded_climate_features_data_dictionary.csv | ID plus definitions of 16 extra environmental features | Identify potential enrichment variables; no measurements supplied |

#### 2.7 Data acquisition limitation

The additional environmental dictionary describes variables intended to be linked to the original records using ID. The dictionary is a specification, not a feature table. Since no corresponding measurement file was provided, external climate-data extraction was not performed. The report treats that work as a future recommendation rather than completed data acquisition.

#### 2.8 Reproducibility principle

The analysis was implemented in a Google Colab notebook using Python libraries. The final prediction pipeline and external prediction CSV were saved separately. Exact library versions were not captured in the recorded outputs; this is identified as a reproducibility limitation.

<a id="section-3"></a>

## 3. Tools and Technologies Used

The project was implemented using a cloud notebook environment and Python-based data science libraries. The tools below correspond to the recorded workflow and the report preparation.

| Tool / library | Role in this project | Examples of use |
|---|---|---|
| Google Colab | Hosted notebook development environment | Run Python cells, upload CSV files, inspect outputs, export results |
| Python | Primary programming language | Data preparation, feature engineering, model training and prediction |
| pandas | Tabular data processing | read_csv, DataFrame operations, groupby, crosstab, datetime conversion, CSV export |
| NumPy | Numerical computation | Array operations, threshold sequences and numerical calculations |
| scikit-learn | Machine learning and preprocessing | Encoders, scalers, pipelines, classifiers, CV, GridSearchCV and metrics |
| SciPy | Statistical tests | Welch independent-samples t-tests |
| statsmodels | Multiple-testing correction | Holm-adjusted p-values |
| Joblib | Model persistence | Save and reload the fitted model pipeline |
| Matplotlib | Figures in this report | Bar charts for target, age, year and period summaries |

### 3.1 Why these tools were appropriate

pandas supports importing and manipulating tabular datasets, including grouping records and handling date columns (pandas developers, n.d.). NumPy provides array-oriented numerical operations (Harris et al., 2020). scikit-learn provides transformations, pipelines, classification algorithms, cross-validation and evaluation measures (Pedregosa et al., 2011; scikit-learn developers, n.d.).

SciPy supports the independent-samples t-test used for mean comparisons (Virtanen et al., 2020). statsmodels provides multiple-testing correction methods, including Holm (Seabold & Perktold, 2010; statsmodels developers, n.d.). Joblib was used to persist the trained pipeline. Google Colab provided the hosted notebook environment (Google, n.d.).

> **Note:** The exact Python and package versions used in the original Colab session were not preserved in the outputs. Therefore, no specific version numbers are claimed in this report.

<a id="section-4"></a>

## 4. Data Understanding

Data understanding was the first data-focused stage. The objective was to establish what each file contained, identify the meaning of each column, understand the target, confirm the unit of analysis and determine whether the available variables were suitable for the stated classification task. This stage involved loading the files, inspecting their dimensions, reviewing column names and data types, and consulting the supplied data dictionary. The detailed quality checks and any cleaning decisions are described separately in Section 5.

### 4.1 Original training dataset

The supplied training dataset contained 3,146 records and 13 original columns. The fields covered unique identification, geographical zone, gender, death date, age, temperature measurements, precipitation, coordinates, location and the binary target variable.

| Original field | Type / nature | Description / role |
|---|---|---|
| ID | Identifier | Unique identifier for each mortality record; excluded from predictors |
| zone | Categorical | Area classification, e.g. Rural or Peri-urban |
| gender | Categorical | Gender of the individual |
| deathdate | Date | Date of death; used to derive year and month |
| age | Numerical | Age at time of death |
| avg_temperature | Numerical | Average temperature at location and time of record |
| max_temperature | Numerical | Maximum temperature at location and time of record |
| min_temperature | Numerical | Minimum temperature at location and time of record |
| precipitation | Numerical | Total precipitation at location and time of record |
| latitude | Numerical | Latitude of location |
| longitude | Numerical | Longitude of location |
| location | Categorical/text | Name of location, village or area |
| is_climate_sensitive | Binary target | 1 = climate-sensitive; 0 = not climate-sensitive |

### 4.2 Dataset period

The date range extended from 2 October 2007 to 13 December 2022. This wide time span made temporal analysis and chronological evaluation possible. However, records were not distributed evenly across years, and some year-level counts were small.

### 4.3 Source documentation

The original data dictionary explained the meaning of each of the 13 columns. It did not provide a detailed methodology for generating the target variable, nor did it provide population denominators or a formal clinical definition of climate-sensitive mortality.

<a id="section-5"></a>

## 5. Data Cleaning and Quality Assessment

Data cleaning was carried out after the initial understanding of the dataset and before detailed EDA. The purpose was to check whether records could be analysed consistently and whether obvious structural problems required correction. The checks included dataset dimensions, missing values, exact duplicate rows, duplicate identifiers, data types, date handling and categorical values.

### 5.1 Cleaning procedure

| Step | Check or action | Recorded result / treatment |
|---|---|---|
| 1. File and structure inspection | Confirmed rows, columns and expected field names | Training file contained 3,146 rows and 13 original columns |
| 2. Missing-value check | Counted null values by column | No missing values were detected; no imputation was required |
| 3. Exact duplicate check | Checked whether complete rows were repeated | No exact duplicate rows were detected |
| 4. Identifier check | Checked uniqueness of `ID` | All 3,146 IDs were unique |
| 5. Data-type inspection | Reviewed numerical, categorical and date fields | Date parsing was required for `deathdate`; other fields were reviewed according to their role |
| 6. Date handling | Converted `deathdate` to datetime format | Enabled reliable extraction of year and month in feature engineering |
| 7. Categorical inspection | Reviewed unique values in `gender`, `zone` and `location` | Gender contained Male/Female; zone contained Rural/Peri_urban; 39 distinct location labels were present |
| 8. Location text check | Created a lowercase `location_check` field for consistency inspection | Used as a validation aid; excluded from the original model predictors |
| 9. Cleaning decision | Avoided unnecessary row deletion or imputation | No missing or duplicate records needed to be removed |

### 5.2 Data quality summary

| Check | Observed result | Interpretation |
|---|---|---|
| Rows and columns | 3,146 × 13 | Original labelled training dataset |
| Missing values | 0 across all columns | No missing-value imputation was required |
| Exact duplicate rows | 0 | No identical full rows detected |
| Duplicate IDs | 0 | ID was unique for all 3,146 records |
| Target values | 0 and 1 | Binary target values were present |
| Unique locations | 39 | Location is a multi-category variable |
| Zone categories | Rural, Peri_urban | Two recorded geographical categories |
| Gender categories | Male, Female | Two recorded gender categories |

### 5.3 What cleaning did not involve

No missing values or exact duplicate rows were found, so there was no need to remove such records. The report does not claim that outliers were deleted, that missing values were imputed, or that all possible source-data errors were corrected. The supplied files did not document a complete validation protocol for the original target labels or all underlying measurements. These remain data-provenance limitations.

The date conversion and lowercase location check prepared the fields for subsequent analysis. Derived features such as `year`, `month`, `age_group` and `temperature_range` are documented separately under feature engineering in Section 7.

<a id="section-6"></a>

## 6. Exploratory Data Analysis (EDA) and Visualization

EDA was performed after the initial data checks and cleaning steps. Its purpose was to understand the distribution of the target and predictors, identify patterns across demographic and geographical groups, explore temporal changes, and inspect how climate measurements varied between the two target classes. EDA used descriptive statistics, grouped counts, percentages, cross-tabulations, charts and selected statistical tests. The findings are descriptive and do not establish causation.

### 6.1 Target distribution

| Target | Meaning | Records | Percentage |
|---|---|---:|---:|
| 0 | Not climate-sensitive | 1,099 | 34.93% |
| 1 | Climate-sensitive | 2,047 | 65.07% |
| Total | All records | 3,146 | 100.00% |

*Figure 1. Target-class counts in the original training dataset.*

Class 1 formed approximately two-thirds of the records. This moderate imbalance motivated stratification during splitting and the use of balanced accuracy and class-specific recall. It also motivated investigation of class weighting during Logistic Regression tuning.

> **Note:** A record proportion is not a mortality rate. Without population denominators, the 65.07% Class 1 share describes only the composition of the supplied dataset.

### 6.2 Age and Target Patterns

#### 6.2.1 Age-group distribution

| Age group | Records | Percentage | Average age |
|---|---:|---:|---:|
| 0–17: Children | 1,872 | 59.50% | 1.33 |
| 18–34: Young adults | 254 | 8.07% | 25.67 |
| 35–49: Adults | 249 | 7.91% | 41.67 |
| 50–64: Older adults | 197 | 6.26% | 56.65 |
| 65+: Elderly | 574 | 18.25% | 79.67 |

*Figure 2. Number of records represented in each age group.*

#### 6.2.2 Interpretation

Children were the most represented age group, accounting for 59.50% of the records. The dataset also showed that 1,756 of the 1,872 children were aged 0–5 years. This concentration means that the overall model may be strongly influenced by patterns among very young children.

| Age group | Class 1 records / total | Class 1 proportion |
|---|---:|---:|
| 0–17 | 1,536 / 1,872 | 82.05% |
| 18–34 | 128 / 254 | 50.39% |
| 35–49 | 133 / 249 | 53.41% |
| 50–64 | 80 / 197 | 40.61% |
| 65+ | 170 / 574 | 29.62% |

The proportion of records assigned Class 1 was highest among children and lowest among the elderly. These are within-dataset label proportions. They should not be interpreted as proof that children in the wider population have a higher mortality risk.

### 6.3 Gender and Geographical Zone

#### 6.3.1 Gender distribution

| Gender | Records | Percentage | Average age | Class 1 within group |
|---|---:|---:|---:|---:|
| Female | 1,501 | 47.71% | 24.57 | 67.16% |
| Male | 1,645 | 52.29% | 23.95 | 63.16% |

Male records represented a slightly larger share of the dataset than female records. The within-group Class 1 proportion was 67.16% for female records and 63.16% for male records. The difference is descriptive and does not demonstrate that gender causes climate sensitivity.

#### 6.3.2 Geographical zone distribution

| Zone | Records | Percentage | Average age | Class 1 within group |
|---|---:|---:|---:|---:|
| Rural | 1,972 | 62.68% | 23.93 | 65.67% |
| Peri-urban | 1,174 | 37.32% | 24.77 | 64.05% |

Rural records represented nearly two-thirds of the training data. The Class 1 proportions were similar across rural and peri-urban records, differing by 1.62 percentage points. The average temperature and precipitation values were also very similar between the two zones in the exploratory summaries.

#### 6.3.3 Interpretation for modelling

Gender and geographical zone were retained as categorical predictors in the original feature set. Their inclusion allowed the model to evaluate whether these variables added predictive information when considered alongside age, location, coordinates, time and climate measurements. The descriptive results alone were not used as a reason to infer causation.

### 6.4 Geographical Location Patterns

#### 6.4.1 Location representation

The training dataset contained 39 unique location labels. The ten most frequently represented locations accounted for 1,473 records, or approximately 46.82% of the full dataset. This indicates that a substantial share of observations came from a relatively limited set of location categories.

| Location finding | Observed value | Interpretation |
|---|---|---|
| Unique locations | 39 | Location is a multi-category feature |
| Records in top 10 locations | 1,473 | 46.82% of the dataset |
| Highest Class 1 share among locations with at least 30 records | Bukoyo: 77.42% | Descriptive within-location proportion |
| Lowest Class 1 share among locations with at least 30 records | Namirali: 56.41% | Descriptive within-location proportion |

#### 6.4.2 Location-name and coordinate considerations

Location names and latitude/longitude may describe overlapping but not identical information. Some place names can appear with different text forms or administrative-area descriptions. During the project, location text was normalised to lowercase for a consistency check, but no broad location consolidation was performed.

Coordinates were retained as separate numerical features. This allowed the model to use geographic position independently of the categorical location label. The approach also introduced a generalisation concern: an unseen location category may occur in later validation or external test records. The encoder used `handle_unknown=ignore` to avoid prediction failure when a new category was encountered.

#### 6.4.3 Interpretation

The variation in location-level Class 1 proportions may reflect differences in record composition, local characteristics, label assignment, or other unobserved factors. Since the dataset did not include population denominators, those proportions do not provide comparative population mortality rates for the locations.

### 6.5 Temporal Patterns

#### 6.5.1 Annual record counts

| Year | Records | Year | Records |
|---|---:|---|---:|
| 2007 | 1 | 2015 | 192 |
| 2008 | 113 | 2016 | 207 |
| 2009 | 444 | 2017 | 75 |
| 2010 | 334 | 2018 | 83 |
| 2011 | 319 | 2019 | 157 |
| 2012 | 246 | 2020 | 184 |
| 2013 | 270 | 2021 | 270 |
| 2014 | 189 | 2022 | 62 |

*Figure 3. Annual record counts. These are counts of dataset rows, not annual mortality rates.*

The largest annual record count was 444 in 2009. The smallest was one record in 2007. The later period also showed uneven annual counts: 270 records in 2021 and 62 in 2022. The very small 2007 count means that estimates for that year are particularly unstable.

#### 6.5.2 Monthly findings

| Monthly observation | Result |
|---|---|
| Highest monthly record count | June: 314 records |
| Lowest monthly record count | October: 205 records |
| Highest mean monthly temperature | February: approximately 23.40 |
| Lowest mean monthly temperature | July: approximately 21.13 |
| Highest mean monthly precipitation | April: approximately 2.67 |
| Lowest mean monthly precipitation | January: approximately 0.92 |

The year and month features were subsequently engineered from deathdate. They were included in the original predictor set to allow the classifier to learn temporal patterns. The temporal analysis also motivated the chronological validation strategy.

### 6.6 Climate Variables and Statistical Tests

#### 6.6.1 Climate means by target class

| Variable | Class 0 mean | Class 1 mean | Difference (Class 1 – Class 0) |
|---|---:|---:|---:|
| Average temperature | 22.110776 | 22.042792 | -0.067984 |
| Maximum temperature | 26.289257 | 26.162652 | -0.126605 |
| Minimum temperature | 18.531646 | 18.504822 | -0.026824 |
| Temperature range | 7.757611 | 7.657830 | -0.099781 |
| Precipitation | 1.458528 | 1.552860 | +0.094332 |

The means were relatively similar across the two classes. The mean precipitation was somewhat higher in Class 1 records, while the temperature means were slightly lower. These differences were investigated statistically rather than interpreted from mean values alone.

#### 6.6.2 Welch independent-samples t-tests with Holm adjustment

| Variable | Original p-value | Holm-adjusted p-value | Significant after adjustment? |
|---|---:|---:|---|
| Average temperature | 0.099881 | 0.399524 | No |
| Maximum temperature | 0.046909 | 0.234544 | No |
| Minimum temperature | 0.428710 | 0.428710 | No |
| Temperature range | 0.112369 | 0.399524 | No |
| Precipitation | 0.109955 | 0.399524 | No |

Welch’s t-test was selected because it compares the means of two independent samples without assuming equal population variances (SciPy documentation, n.d.). Holm adjustment was used to reduce the family-wise error risk when making multiple comparisons (statsmodels documentation, n.d.).

None of the tested variables had an adjusted p-value below 0.05. This result means that the analysis did not detect statistically significant differences in these group means after adjustment. It does not prove that these variables have no predictive value. Predictive relationships can involve interactions, non-linear effects or distributions beyond the mean.

> **Note:** Statistical testing was limited to the five listed climate measurements. No claim is made that every feature or every possible statistical relationship was tested.

### 6.7 EDA visualizations

Visualizations were used to make the main patterns easier to interpret. Four principal charts were prepared for the report and repository. The corresponding image files are referenced in the README under `assets/figures/`.

| Figure | Visualization | Purpose | Repository image |
|---|---|---|---|
| Figure 1 | Target-class distribution | Shows the record counts and imbalance between Class 0 and Class 1 | `assets/figures/target_distribution.png` |
| Figure 2 | Records by age group | Shows the concentration of records among children, adults and elderly groups | `assets/figures/records_by_age_group.png` |
| Figure 3 | Annual record counts | Shows how record volume varies across 2007–2022 | `assets/figures/annual_record_counts.png` |
| Figure 4 | Temporal distribution shift | Compares key class and age-composition indicators across development, validation and evaluation periods | `assets/figures/temporal_distribution_shift.png` |

In addition to charts, tables were used to present gender and zone proportions, location-level summaries, monthly statistics, climate means and statistical-test results. These tables provide exact values alongside the visual summaries.

> **EDA interpretation boundary:** Dataset counts and class proportions describe the supplied records only. They are not population mortality rates. Group differences and associations should not be interpreted as causal climate effects.
<a id="section-7"></a>

## 7. Feature Engineering and Data Preprocessing

Feature engineering created additional variables from the cleaned source columns. Preprocessing then prepared the model predictors by separating the target, selecting features, splitting records, encoding categories and scaling numerical values. These operations were kept distinct from the earlier data cleaning stage so that the report shows what was checked, what was derived and what was transformed for machine learning.

### 7.1 Engineered feature definitions

| Feature | Derivation | Role in analysis |
|---|---|---|
| age_group | Assign age to one of five age bands | Demographic EDA and alternative model experiment |
| year | Extract year from deathdate | Annual analysis and chronological splits |
| month | Extract month from deathdate | Monthly analysis and predictor |
| temperature_range | max_temperature − min_temperature | Derived climate predictor |
| location_check | Lowercase location text | Consistency validation; excluded from original model |

### 7.2 Feature validation

The engineered fields were compared with their source variables. The recorded checks confirmed that age-group labels followed the intended boundaries, year and month matched deathdate, temperature_range equalled maximum temperature minus minimum temperature, and location_check matched the lowercase location string.

The original model retained exact age and excluded age_group to avoid using two representations of the same underlying variable in the primary feature set. Age_group was introduced later as an alternative feature configuration during the ablation experiment.

The original model used the following 13 predictors: `age`, `gender`, `zone`, `location`, `latitude`, `longitude`, `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`, `temperature_range`, `year` and `month`. The unique identifier, raw `deathdate`, target column and helper field `location_check` were not included as model predictors. The target remained `is_climate_sensitive`.

### 7.3 Data Splitting and Leakage Control

#### 7.3.1 Two complementary splitting strategies

| Strategy | Training / development | Evaluation | Purpose |
|---|---|---|---|
| Random stratified split | 2,516 records | 630 records | Initial model comparisons; maintain class proportions |
| Chronological split | 2007–2018: 2,473 records | 2019–2020: 341 validation; 2021–2022: 332 evaluation | Assess performance on later periods |

The random split was stratified so that the proportions of the two target classes remained similar in the training and holdout subsets. The chronological split used the year feature to separate earlier development records from later validation and evaluation records.

#### 7.3.2 Data leakage control

A data-leakage risk occurs when information from evaluation records influences model fitting or preprocessing. The model workflows used pipelines and transformations that were fitted on the applicable training data and then applied to evaluation data. The One-Hot Encoder used `handle_unknown=ignore` to handle categories not observed during fitting.

The chronology also helped reduce a different form of leakage: allowing later-year records to influence a model that is supposed to predict future records. The final original model was fitted on 2007–2018 before it was evaluated on 2019–2020 and 2021–2022.

#### 7.3.3 Important evaluation qualification

The 630-record random holdout was consulted repeatedly during model comparison and tuning. The 2021–2022 chronological evaluation set was also revisited during exploratory experiments. Therefore, neither should be represented as an untouched, independent final sample. A new labelled time period would be needed for a stronger final claim of generalisation performance.

### 7.4 Encoding, Standardization, Normalization and Class Imbalance

#### 7.4.1 One-Hot Encoding

Gender, zone and location were categorical variables. One-Hot Encoding converted each category into a binary indicator column. The encoder was configured with `handle_unknown=ignore`, which prevents an unseen category in evaluation or prediction data from causing a transformation error.

#### 7.4.2 Standardization and normalization

| Method | Transformation idea | Project use |
|---|---|---|
| StandardScaler | Centre each numerical feature using the training mean and scale using the training standard deviation | Separate Logistic Regression experiment |
| MinMaxScaler | Scale each numerical feature into a 0–1 range using training minimum and maximum | Selected original Logistic Regression pipeline |

The two approaches were tested separately rather than applied sequentially to the same column. Standardization converts a numerical value into the number of standard deviations it is from the training-set mean. Normalization with MinMaxScaler maps a numerical feature into a 0–1 range using the training-set minimum and maximum. The transformations can affect algorithms such as Logistic Regression because features on very different numerical scales can otherwise influence model fitting unevenly.

The standardized Logistic Regression and normalized Logistic Regression were compared as separate experiments. The selected original pipeline used Min-Max Normalization. The categorical features were encoded separately and were not scaled as though they were continuous measurements. Scaling parameters were fitted on the applicable training data and then applied to validation or test records, rather than being calculated from the full dataset.

#### 7.4.3 Transformed feature shape

| Dataset | Transformed shape | Components |
|---|---|---|
| Training subset | 2,516 × 52 | 10 numerical + 42 one-hot encoded columns |
| Random holdout | 630 × 52 | Same fitted transformations as training |
| Chronological development | 2,473 raw predictors | 13 original selected predictors before transformation |

#### 7.4.4 Class imbalance

Class 1 represented 65.07% of records (2,047 rows), while Class 0 represented 34.93% (1,099 rows). This was a moderate class imbalance, not an extreme imbalance. The project addressed it in several documented ways:

| Technique | Applied? | Explanation |
|---|---|---|
| Stratified train/holdout split | Yes | Preserved a similar share of each target class in the random training and holdout subsets |
| `class_weight="balanced"` | Yes, in the selected Logistic Regression | Increased the fitting penalty associated with mistakes on the less frequent class |
| Balanced accuracy | Yes | Reported the average recall across the two classes so the majority class did not dominate the score |
| Class-specific precision and recall | Yes | Helped show how the model performed separately for Class 0 and Class 1 |
| SMOTE oversampling | No | Synthetic minority examples were not generated in the reported experiments |
| Random undersampling | No | Majority-class records were not deliberately discarded |

This approach retained the original observations while making the model evaluation more sensitive to Class 0 performance. The `class_weight` setting does not change the dataset counts; it changes how classification errors contribute to model fitting.

> **Note:** Scikit-learn documents StandardScaler and MinMaxScaler as transformations that learn parameters from training data and can be placed inside a Pipeline to apply consistent transformations without using test-set statistics.

<a id="section-8"></a>

## 8. Model Development and Algorithm Comparison

### 8.1 Baseline and candidate models

Model development compared a majority-class baseline with several supervised classifiers. The purpose was not simply to maximise training accuracy, but to find a model that performed reasonably on both target classes and could be explained clearly.

| Algorithm | What it does (plain language) | Reason for inclusion |
|---|---|---|
| Dummy Classifier | Predicts the most frequent class without learning feature patterns | Provides a minimum reference level |
| Logistic Regression | Estimates class probabilities using a linear combination of predictors | Interpretable binary classifier |
| Decision Tree | Learns a sequence of feature-based decision rules | Captures non-linear splits and interactions |
| Random Forest | Combines predictions from many decision trees | Ensemble method that can reduce single-tree variance |
| Gradient Boosting | Builds sequential trees that focus on correcting prior errors | Ensemble candidate with strong initial holdout results |
| Support Vector Machine | Finds a decision boundary with a maximum-margin principle | Alternative classifier in chronological experiments |

#### 8.1.1 Number of algorithms examined

Six algorithm types were examined across the full project when the baseline is included. These consisted of **five trainable classification algorithms** and **one baseline algorithm**:

| Category | Algorithm | Role in the project |
|---|---|---|
| Baseline | Dummy Classifier | Majority-class reference; does not learn relationships from predictors |
| Trainable classifier 1 | Logistic Regression | Main linear classification model; standardized and normalized versions were compared |
| Trainable classifier 2 | Decision Tree | Non-linear rule-based classifier |
| Trainable classifier 3 | Random Forest | Tree ensemble classifier |
| Trainable classifier 4 | Gradient Boosting | Sequential tree ensemble classifier |
| Trainable classifier 5 | Support Vector Machine (SVM) | Additional classifier compared in later chronological experiments |

In the initial random-holdout comparison, the Dummy Classifier and four trained classifiers (Logistic Regression, Decision Tree, Random Forest and Gradient Boosting) were reported. SVM was added in later chronological validation experiments. Therefore, the correct total across the complete project is **six algorithm types**, of which **five are predictive classifiers** and one is the baseline.

### 8.2 Model-development workflow

The development sequence included fitting each algorithm, calculating training and evaluation metrics, comparing model behaviour, performing stratified cross-validation and tuning selected parameters using GridSearchCV. Chronological cross-validation was later added because random-split performance did not provide sufficient evidence of future-period performance.

### 8.3 Why a baseline matters

The Dummy Classifier established how well a trivial rule would perform if it always predicted the majority class. A machine learning model should do better than this baseline, especially on balanced accuracy and class-specific recall. The baseline is not a useful operational predictor; it is a benchmark for evaluating whether model learning adds information.

### 8.4 Initial Model Comparison

#### 8.4.1 Random holdout results

| Model | Train accuracy | Holdout accuracy | Balanced accuracy | ROC-AUC |
|---|---|---:|---:|---:|
| Dummy most-frequent | Baseline | 65.08% | 50.00% | 50.00% |
| Logistic Regression – standardized | Not reported | 75.08% | 68.95% | 81.65% |
| Logistic Regression – normalized | Not reported | 75.08% | 68.74% | 81.62% |
| Decision Tree | 100.00% | 67.14% | 63.91% | 63.91% |
| Random Forest | 100.00% | 72.38% | 66.77% | 80.39% |
| Gradient Boosting | 82.27% | 75.87% | 71.14% | 83.54% |

Gradient Boosting had the strongest initial random holdout results: 75.87% accuracy, 71.14% balanced accuracy and 83.54% ROC-AUC. Decision Tree and Random Forest achieved 100% training accuracy but lower holdout performance, indicating overfitting. Logistic Regression produced similar initial accuracy under standardization and normalization.

#### 8.4.2 Baseline interpretation

The majority-class baseline achieved 65.08% accuracy because Class 1 was the more common class. Its balanced accuracy and ROC-AUC were both 50%, and it did not identify Class 0. This demonstrates why accuracy alone can be misleading when the target classes are imbalanced.

#### 8.4.3 Development decision

The initial random comparison suggested that Gradient Boosting deserved consideration. Subsequent cross-validation and chronological tuning changed the selection decision. The preferred model was ultimately chosen using balanced performance and temporal cross-validation evidence, not only the highest initial holdout accuracy.

### 8.5 Cross-Validation and Hyperparameter Tuning

Cross-validation was used to estimate how model performance varied across different training and validation subsets. Two complementary approaches were used:

1. **Stratified five-fold cross-validation:** The development data were divided into five folds while preserving the target-class proportions as far as possible. Each fold was used for validation in turn, and the results were averaged. This provided a more stable comparison than relying on one random split.
2. **Expanding chronological cross-validation:** Four time-ordered folds were used. Each fold trained on earlier years and validated on the next period. The training window expanded over time, which more closely represented the intended task of applying a model trained on historical records to later records.

Hyperparameter tuning used GridSearchCV to compare specified parameter combinations using cross-validation. For Logistic Regression, the regularisation parameter `C` controls the strength of regularisation: smaller values apply stronger regularisation. The class-weight option was also considered. For Gradient Boosting, the search considered learning rate, tree depth, minimum leaf size, number of estimators and subsampling. The best parameter set was selected according to cross-validated balanced accuracy, rather than training accuracy alone.

#### 8.5.1 Stratified five-fold cross-validation

| Model | CV accuracy | CV balanced accuracy | CV ROC-AUC |
|---|---:|---:|---:|
| Dummy Classifier | 65.06% | 50.00% | 50.00% |
| Logistic Regression – standardized | 73.57% | 67.81% | 78.97% |
| Logistic Regression – normalized | 73.89% | 68.03% | 78.99% |
| Decision Tree | 68.64% | 64.89% | 64.89% |
| Random Forest | 72.89% | 68.32% | 79.22% |
| Gradient Boosting | 73.25% | 69.31% | 80.52% |

Gradient Boosting had the highest initial stratified CV balanced accuracy at 69.31% and ROC-AUC at 80.52%. Normalized Logistic Regression had the highest CV accuracy in the displayed comparison at 73.89%.

#### 8.5.2 GridSearchCV

| Search | Best reported parameters | Best CV balanced accuracy |
|---|---|---:|
| Normalized Logistic Regression (stratified CV) | C = 1; class_weight = balanced | 71.53% |
| Gradient Boosting (stratified CV) | learning_rate 0.1; max_depth 3; min_samples_leaf 10; n_estimators 100; subsample 0.8 | 70.48% |

#### 8.5.3 Expanding chronological cross-validation

To approximate future prediction, the model was also tuned with expanding chronological folds. The folds trained on earlier periods and validated on subsequent periods: 2007–2010 to 2011–2012; 2007–2012 to 2013–2014; 2007–2014 to 2015–2016; and 2007–2016 to 2017–2018.

| Model | Selected temporal parameters | Temporal CV balanced accuracy |
|---|---|---:|
| Logistic Regression | C = 0.1; class_weight = balanced | 76.67% |
| Gradient Boosting | learning_rate 0.1; max_depth 2; min_samples_leaf 10; n_estimators 100; subsample 1.0 | 71.64% |

The temporal cross-validation comparison favoured Logistic Regression. However, validation on the later 2019–2020 period was still weak. Strong performance in earlier temporal folds did not guarantee stable performance on the later holdout.

### 8.6 Final Model Selection and Training

#### 8.6.1 Selected original model

The preferred original model was Tuned Logistic Regression with Min-Max Normalization. It was selected because it offered a competitive balanced classification result during model comparisons, performed slightly better than Gradient Boosting on the temporal cross-validation balanced-accuracy criterion, and was relatively straightforward to interpret.

| Configuration item | Selected value |
|---|---|
| Classifier | LogisticRegression |
| C | 0.1 |
| class_weight | balanced |
| Numerical scaling | MinMaxScaler |
| Categorical encoding | OneHotEncoder |
| Classification threshold | 0.50 |
| Predictor columns | 13 original selected features |
| Training period | 2007–2018 |
| Training records | 2,473 |

#### 8.6.2 Final fitting

The selected pipeline was fitted using the 2007–2018 development records. The development data contained 2,473 observations: 1,691 Class 1 records and 782 Class 0 records. The fitted pipeline contained preprocessing steps and the Logistic Regression classifier so that the same transformations would be applied to future data.

#### 8.6.3 Model persistence

| Artifact | Filename | Purpose |
|---|---|---|
| Saved model pipeline | climate_sensitive_mortality_lr_model.joblib | Reload complete fitted preprocessing and classifier pipeline |
| External predictions | climate_sensitive_mortality_test_predictions.csv | Store predictions and Class 1 probability for each external test ID |

The model file was saved successfully. Its reported size was 6.36 KB. The model used for external predictions was the original selected model trained on 2007–2018, not the later expanded experimental model.

<a id="section-9"></a>

## 9. Model Evaluation and Validation

### 9.1 Metrics used

| Metric | Meaning | Why it matters |
|---|---|---|
| Accuracy | Correct predictions divided by all predictions | Simple overall score; can be distorted by class imbalance |
| Balanced accuracy | Mean recall across classes | Shows performance on both classes more evenly |
| Precision | Correct predictions for a class divided by all predictions for that class | Shows how trustworthy a class prediction is |
| Recall | Correct predictions for a class divided by actual records in that class | Shows how many actual cases are detected |
| F1-score | Harmonic mean of precision and recall | Balances two error-related measures |
| ROC-AUC | Ranking discrimination from probability scores | Evaluates class separation across thresholds |
| Confusion matrix | Counts true and false predictions by class | Shows the types of mistakes |

### 9.2 Random holdout performance

| Metric | Tuned Logistic Regression | Tuned Gradient Boosting |
|---|---:|---:|
| Accuracy | 74.29% | 74.29% |
| Balanced accuracy | 72.56% | 69.71% |
| ROC-AUC | 81.62% | 82.15% |

Logistic Regression was preferred over Gradient Boosting for this comparison because its balanced accuracy was higher by 2.85 percentage points, even though Gradient Boosting had slightly higher ROC-AUC. The difference highlights that different metrics measure different aspects of model behaviour.

### 9.3 Qualification

The random holdout results exceeded 70% accuracy, but this sample was repeatedly consulted during model comparison and tuning. It should therefore be treated as an initial development benchmark, not as a pristine independent final test.

### 9.4 Chronological Validation (2019–2020)

#### 9.4.1 Validation design

The original selected model was fitted on 2,473 records dated 2007–2018 and evaluated on a later validation period, 2019–2020, containing 341 records. The validation target was close to balanced: 171 Class 0 and 170 Class 1 records.

#### 9.4.2 Validation results

| Metric | Result |
|---|---:|
| Accuracy | 57.48% |
| Balanced accuracy | 57.55% |
| ROC-AUC | 52.87% |

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Class 0: Not climate-sensitive | 0.66 | 0.32 | 0.43 | 171 |
| Class 1: Climate-sensitive | 0.55 | 0.84 | 0.66 | 170 |

#### 9.4.3 Interpretation

The model correctly identified a high proportion of Class 1 records but had low recall for Class 0. Its balanced accuracy of 57.55% indicates that it did not distinguish the two classes well in this later period. The ROC-AUC of 52.87% was only modestly above the 50% level associated with random ranking.

This chronological validation result was a warning that the random holdout scores were not sufficient to demonstrate reliable performance on later records. It also motivated threshold investigation, alternative feature configurations, algorithm comparisons and distribution-shift analysis.

#### 9.4.4 Threshold decision

The threshold was not changed based on the later 2021–2022 evaluation data. Threshold experiments were carried out using the 2019–2020 validation records. This was intended to keep the later period from directly determining the threshold, although the 2021–2022 set was revisited in other exploratory experiments.

### 9.5 Chronological Evaluation (2021–2022)

#### 9.5.1 Evaluation population

| Item | Result |
|---|---|
| Evaluation period | 2021–2022 |
| Records | 332 |
| Class 0 actual records | 146 |
| Class 1 actual records | 186 |
| Predictor columns | 13 |

#### 9.5.2 Model performance

| Metric | Result | 70% accuracy criterion |
|---|---:|---|
| Accuracy | 67.47% | Below by 2.53 percentage points |
| Balanced accuracy | 64.12% | Not the stated accuracy criterion; indicates class balance is also weak |
| ROC-AUC | 66.10% | Indicates limited discrimination |

#### 9.5.3 Confusion matrix

| Actual class | Predicted Class 0 | Predicted Class 1 | Total actual |
|---|---:|---:|---:|
| Class 0 | 53 | 93 | 146 |
| Class 1 | 15 | 171 | 186 |
| Total predicted | 68 | 264 | 332 |

The model correctly classified 53 Class 0 records and 171 Class 1 records. It incorrectly classified 93 Class 0 records as Class 1 and 15 Class 1 records as Class 0. In total, 224 of 332 records were correctly classified, corresponding to 67.47% accuracy.

#### 9.5.4 Comparison with baseline

| Model | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Majority-class baseline | 56.02% | 50.00% | 50.00% |
| Selected Logistic Regression | 67.47% | 64.12% | 66.10% |

The selected model outperformed the baseline by 11.45 percentage points in accuracy. This supports the conclusion that it learned patterns from the predictors. However, the 67.47% chronological accuracy remained below the lecturer’s 70% requirement.

### 9.6 Threshold and Feature Ablation Experiments

#### 9.6.1 Classification threshold investigation

The default 0.50 probability threshold was compared with thresholds from 0.20 to 0.80 using the 2019–2020 validation data. The objective was to determine whether changing the cut-off would improve the balance between detecting Class 0 and Class 1.

| Threshold | Accuracy | Balanced accuracy | Class 0 recall | Class 1 recall |
|---:|---:|---:|---:|---:|
| 0.50 | 57.48% | 57.55% | 31.58% | 83.53% |
| 0.51 | 57.48% | 57.55% | 32.16% | 82.94% |
| 0.45 | 57.18% | 57.27% | 28.65% | 85.88% |
| 0.48 | 57.18% | 57.27% | 29.24% | 85.29% |
| 0.33 | 56.60% | 56.70% | 23.39% | 90.00% |

The best validation balanced accuracy remained at 0.50. Lowering the threshold improved Class 1 recall but reduced Class 0 recall. No meaningful improvement was achieved; the default threshold was retained.

#### 9.6.2 Feature ablation

| Feature configuration | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Age group instead of age | 57.77% | 57.85% | 54.53% |
| Full model | 57.48% | 57.55% | 52.87% |
| Without year | 56.30% | 56.40% | 54.60% |
| Without age | 50.15% | 50.00% | 44.09% |
| Without age and year | 48.68% | 48.68% | 46.71% |

Replacing exact age with age group improved balanced accuracy by only 0.30 percentage points. Removing age had a much larger negative effect. These results supported the importance of age information, but no feature configuration achieved 70% on chronological validation.

### 9.7 Alternative Models and Expanded Training

#### 9.7.1 Alternative algorithms on chronological validation

| Model | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression (balanced) | 57.77% | 57.85% | 54.53% |
| Logistic Regression (unweighted) | 57.77% | 57.85% | 53.98% |
| Support Vector Machine | 57.77% | 57.85% | 55.29% |
| Random Forest | 57.77% | 57.84% | 54.11% |
| Gradient Boosting | 56.89% | 56.98% | 56.10% |

All five configurations produced similar chronological accuracy and balanced accuracy. The comparison suggested that simply changing the algorithm was not enough to overcome the performance decline.

#### 9.7.2 Expanded training experiment

A second Logistic Regression experiment used records from 2007–2020, totalling 2,814 records, and used age group instead of exact age. It was evaluated on the same 332 records from 2021–2022.

| Metric | Original model | Expanded model |
|---|---:|---:|
| Accuracy | 67.47% | 59.94% |
| Balanced accuracy | 64.12% | 60.71% |
| ROC-AUC | 66.10% | 65.53% |

The expanded model did not improve overall performance. It increased recognition of Class 0 but missed more Class 1 records. The original model remained the preferred candidate.

#### 9.7.3 Feature importance observations

| Predictor | Permutation importance (balanced accuracy) |
|---|---:|
| age | 0.1977 |
| year | 0.0406 |
| latitude | 0.0047 |
| gender | 0.0032 |
| avg_temperature | 0.0029 |
| longitude | 0.0026 |
| month | 0.0012 |
| max_temperature | 0.0011 |
| min_temperature | 0.0006 |
| temperature_range | 0.0003 |
| zone | -0.0018 |
| precipitation | -0.0028 |
| location | -0.0114 |

Age had the largest reported permutation importance, followed by year. Small or negative permutation values do not prove that variables are irrelevant; correlated predictors can share information, and the importance analysis used a holdout that had already been consulted during development.

### 9.8 Temporal Distribution Changes

#### 9.8.1 Comparing the three chronological periods

| Indicator | Development 2007–2018 | Validation 2019–2020 | Evaluation 2021–2022 |
|---|---:|---:|---:|
| Records | 2,473 | 341 | 332 |
| Class 0 records | 782 | 171 | 146 |
| Class 1 records | 1,691 | 170 | 186 |
| Class 1 share | 68.38% | 49.85% | 56.02% |
| Average age | 27.58 | 13.55 | 10.40 |
| Children share | 53.98% | 77.42% | 82.23% |

*Figure 4. Class 1 share and children share across the development, validation and evaluation periods.*

#### 9.8.2 Change within age groups

| Age group | Class 1: development | Class 1: validation | Class 1: evaluation |
|---|---:|---:|---:|
| Children (0–17) | 91.16% | 54.92% | 63.74% |
| Young adults (18–34) | 53.81% | 29.41% | 21.43% |
| Adults (35–49) | 56.31% | 26.67% | 33.33% |
| Older adults (50–64) | 38.76% | 57.14% | 60.00% |
| Elderly (65+) | 31.07% | 25.81% | 7.14% |

These shifts suggest possible predictor-distribution change and possible changes in the relationship between age group and target label. Some later-period age-group sample sizes were small, so percentages in those groups are unstable. The available information does not establish why the proportions changed.

#### 9.8.3 Interpretation

The model was trained on a development period with an older average age and a higher Class 1 proportion. Later periods contained more children and different within-age-group target proportions. This is a plausible contributor to weaker chronological performance, but additional evidence is needed before attributing the decline to a specific cause.

<a id="section-10"></a>

## 10. External Test Dataset and Predictions

### 10.1 External Test.csv

A separate file named Test.csv was uploaded to Google Colab. It contained 1,030 records and 12 original columns. It did not contain the is_climate_sensitive target. The file therefore supported prediction but not independent accuracy evaluation.

| Inspection item | Observed result |
|---|---|
| Rows | 1,030 |
| Original columns | 12 |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Target column | Not present |
| Date range | 24 November 2007 to 17 May 2022 |
| Original fields | ID, zone, gender, deathdate, age, avg_temperature, max_temperature, min_temperature, precipitation, latitude, longitude, location |

### 10.2 Feature preparation

The external dataset contained the original predictors needed by the selected model, except that year, month and temperature_range had to be recreated from the death date and temperature fields. The raw deathdate was converted to datetime, year and month were extracted, and temperature_range was calculated as maximum temperature minus minimum temperature.

| Prepared field | Preparation |
|---|---|
| year | Extracted from deathdate |
| month | Extracted from deathdate |
| temperature_range | max_temperature − min_temperature |

The prepared predictor matrix contained 1,030 rows and 13 columns, matching the original model’s predictor list. The prepared data had zero missing values.

### 10.3 Prediction pipeline

The saved original Logistic Regression pipeline was used so that the same fitted categorical encoder, numerical scaler and classifier were applied to the external test records. This preserved the preprocessing learned during model development.

### 10.4 External Predictions and Interpretation

#### 10.4.1 Prediction distribution

| Predicted class | Meaning | Count | Percentage |
|---|---|---:|---:|
| 0 | Not climate-sensitive | 333 | 32.33% |
| 1 | Climate-sensitive | 697 | 67.67% |
| Total | All external records | 1,030 | 100.00% |

#### 10.4.2 First five generated predictions

| ID | Predicted class | Probability of Class 1 |
|---|---:|---:|
| ID_E760D84B | 0 | 0.314512 |
| ID_6EDEA907 | 0 | 0.486379 |
| ID_B9FFC8D8 | 0 | 0.295921 |
| ID_74C6C94E | 0 | 0.234896 |
| ID_0E02825D | 1 | 0.753239 |

The probability column gives the model’s estimated probability for Class 1. With a threshold of 0.50, probabilities at or above 0.50 were assigned to Class 1, while probabilities below 0.50 were assigned to Class 0.

#### 10.4.3 Interpretation and business meaning

The model assigned 697 of the 1,030 records to Class 1. This is a predicted class proportion, not a measured accuracy or a verified rate of climate-sensitive mortality. The model’s correctness cannot be calculated without actual target labels for those records.

The output may be useful as a preliminary classification file for further review, but it should not be used to allocate clinical resources or make public-health decisions without independent validation and an appropriate operational definition of the decision problem.

#### 10.4.4 Output artifact

The prediction results were saved as `climate_sensitive_mortality_test_predictions.csv`. The file contains the original ID, predicted class and probability_class_1. The trained pipeline was saved as `climate_sensitive_mortality_lr_model.joblib`.

The probability column gives the model’s estimated probability for Class 1. With a threshold of 0.50, probabilities at or above 0.50 were assigned to Class 1, while probabilities below 0.50 were assigned to Class 0.

#### 10.4.3 Interpretation and business meaning

The model assigned 697 of the 1,030 records to Class 1. This is a predicted class proportion, not a measured accuracy or a verified rate of climate-sensitive mortality. The model’s correctness cannot be calculated without actual target labels for those records.

The output may be useful as a preliminary classification file for further review, but it should not be used to allocate clinical resources or make public-health decisions without independent validation and an appropriate operational definition of the decision problem.

#### 10.4.4 Output artifact

The prediction results were saved as `climate_sensitive_mortality_test_predictions.csv`. The file contains the original ID, predicted class and probability_class_1. The trained pipeline was saved as `climate_sensitive_mortality_lr_model.joblib`.

<a id="section-11"></a>

## 11. Additional Environmental Features and Integration Plan

### 11.1 Discovery and contents

A second environmental feature dictionary was supplied during the final review. It contains an ID field and 16 feature definitions. The dictionary describes variables that can potentially be matched to the original mortality records using ID. It does not contain the measurements themselves.

| Feature | Description (shortened) | Source / unit |
|---|---|---|
| rain_sum_7d | Rainfall accumulated during the 7 days before death | CHIRPS; mm |
| rain_sum_30d | Rainfall accumulated during the 30 days before death | CHIRPS; mm |
| rain_sum_90d | Rainfall accumulated during the 90 days before death | CHIRPS; mm |
| rain_days_30d | Days with rainfall >1 mm in 30 days | CHIRPS; days |
| max_daily_rain_30d | Maximum single-day rainfall in 30 days | CHIRPS; mm |
| tavg_7d | Mean 2-m air temperature over 7 days | ERA5-Land; °C |
| tavg_30d | Mean 2-m air temperature over 30 days | ERA5-Land; °C |
| tavg_90d | Mean 2-m air temperature over 90 days | ERA5-Land; °C |
| tmax_30d | Highest daily maximum air temperature in 30 days | ERA5-Land; °C |
| tmin_30d | Lowest daily minimum air temperature in 30 days | ERA5-Land; °C |
| hot_days_30d | Days with daily maximum temperature >35°C in 30 days | ERA5-Land; days |
| temp_range_mean_30d | Mean daily maximum-minus-minimum range in 30 days | ERA5-Land; °C |
| ndvi_30d | Median vegetation index over 30 days | MODIS MOD13Q1; -1 to 1 |
| ndvi_90d | Median vegetation index over 90 days | MODIS MOD13Q1; -1 to 1 |
| elevation | Ground elevation at record location | SRTM; metres |
| slope | Terrain slope | Derived from SRTM; degrees |

> **Note:** The dictionary also includes ID as the unique identifier for joining downloaded climate and environmental features to the original dataset. ID is not one of the 16 environmental measurements.

### 11.2 Environmental Data Acquisition and Integration Plan

#### 11.2.1 Named data products

| Product | Potential role | Important processing consideration |
|---|---|---|
| CHIRPS Daily | Daily rainfall for 7-, 30- and 90-day rainfall summaries | Record product version, units, grid cell, completeness and extraction dates |
| ERA5-Land Daily Aggregated | Historical mean, minimum, maximum and heat exposure summaries | Record variables, time zone, daily aggregation and spatial grid; check how accumulated variables are retrieved |
| MODIS MOD13Q1 | NDVI for 30- and 90-day windows | 16-day composite product at 250 m; quality flags and observation dates matter |
| SRTM | Elevation and terrain slope | Select exact SRTM product/resolution and document slope derivation |

CHIRPS provides gridded rainfall estimates from satellite and station information (Climate Hazards Center, n.d.). ERA5-Land provides land reanalysis and daily statistics that are generated from hourly data (Copernicus Climate Change Service, n.d.). MODIS MOD13Q1 provides 16-day vegetation-index composites at 250-metre resolution (Didan, 2021). SRTM provides digital elevation data, with product resolution depending on the selected collection (U.S. Geological Survey, n.d.).

#### 11.2.2 Recommended integration workflow

1. Confirm the extraction scope, time range and exact product versions for every source.
2. Use each record’s latitude, longitude and death date to obtain spatially and temporally matched measurements.
3. Calculate the specified 7-, 30- and 90-day windows strictly before the death date.
4. Apply source-specific quality filters and document missing or invalid observations.
5. Ensure one environmental feature row per original ID before merging.
6. Use a validated one-to-one left join for training records and separately for test records.
7. Check unmatched IDs, row counts, duplicate keys, units and plausible ranges after merging.
8. Retrain models using the enriched features and compare against the original baseline using the same chronological splits.

#### 11.2.3 Status

This acquisition and integration procedure is recommended future work. It was not performed in the current project because the actual environmental measurement file was not supplied.

<a id="section-12"></a>

## 12. Project Limitations

| Limitation | Effect on findings | Recommended response |
|---|---|---|
| No formal assignment brief | Cannot confirm all lecturer-specific questions and marking criteria | Obtain and cross-check the official brief/rubric |
| Target-label method not documented | Model reproduces supplied labels; label validity cannot be independently assessed | Obtain label-generation rules or source documentation |
| No additional environmental measurements | 16 dictionary features were not used | Acquire and validate source measurements if in scope |
| Chronological performance below 70% | Future-period generalisation not demonstrated | Rebuild and validate with better temporal design and features |
| Repeated evaluation-set use | Reported later-period scores are exploratory, not untouched final estimates | Collect a new labelled temporal holdout |
| External test target absent | Cannot calculate external accuracy or error rates | Obtain ground-truth labels or treat predictions as unverified |
| No population denominators | Dataset proportions are not population mortality rates | Obtain population-at-risk denominators for rate analysis |
| Potential temporal and target drift | Predictor-target relationship may change over time | Monitor drift and validate by period |
| No causal design | Associations do not prove climate causes deaths | Use appropriate epidemiological causal design |
| Versions not recorded | Exact computational environment not reproducible from outputs | Record package versions and notebook metadata |

These limitations are not minor reporting details. They define what conclusions can and cannot be drawn. The project should be presented as an initial classification prototype with documented evaluation weaknesses, not as a validated clinical or public-health system.

<a id="section-13"></a>

## 13. Discussion and Answers to Project Questions

### 13.1 Answers to project questions

| Question | Answer based on project evidence | Status |
|---|---|---|
| RQ1: What information is available? | The training data contain demographic, geographical, time, climate and target fields. | Answered |
| RQ2: What patterns exist? | EDA identified differences in age composition, target proportions, geography and time. | Answered |
| RQ3: How does sensitivity vary across groups? | Within-dataset proportions were calculated by age, gender and zone. | Answered descriptively |
| RQ4: Can variables classify the target? | Models learned useful patterns, but later-period performance was weak. | Partially answered |
| RQ5: Which model is most suitable? | Tuned Logistic Regression was selected among the tested candidates. | Answered with limits |
| RQ6: Does it generalise to later years? | Chronological accuracy was 57.48% on validation and 67.47% on 2021–2022. | Not satisfactorily |
| RQ7: Can it predict unseen records? | It generated 1,030 predictions for Test.csv. | Answered |
| RQ8: What limits reliability? | Missing label method, absent extra features, drift, unlabelled test and repeated evaluation use. | Answered |

### 13.2 Does the prediction solve the business problem?

The predictions complete the technical step of assigning a class to each unlabelled record. However, generating a prediction is not the same as solving an operational problem. The project has not shown that the predictions are accurate enough for a real-world decision, and it has not established the intended business action that should follow a Class 1 or Class 0 result.

The current model is best described as a retrospective classification prototype. It does not predict the future mortality of people who are currently alive, does not estimate population-level mortality risk and does not demonstrate that climate caused the recorded deaths.

### 13.3 Practical implication

Before operational use, the project needs an agreed decision purpose, verified target labels, relevant environmental features, independent chronological validation and an assessment of the consequences of false-positive and false-negative classifications.

<a id="section-14"></a>

## 14. Conclusion and Recommendations

### 14.1 Final conclusion

The project successfully developed a machine learning classification model capable of generating predictions for climate-sensitive and non-climate-sensitive mortality records. The selected Logistic Regression model demonstrated 74.29% accuracy during random holdout evaluation and generated predictions for 1,030 previously unlabelled records.

However, chronological evaluation produced an accuracy of 67.47%, indicating that the model’s ability to generalise to later-period data remains limited. Furthermore, the external predictions could not be independently verified because actual target labels were unavailable. Although the project demonstrates the potential application of machine learning to climate-sensitive mortality classification, further environmental data integration, independent validation and clarification of target-label methodology are required before the model can be considered a reliable public-health decision-support solution.

### 14.2 Recommendations

- Obtain the target-label generation methodology and confirm the meaning and intended use of the supplied outcome.
- Obtain the official project brief and marking rubric, if available, and verify that all requested deliverables are present.
- Acquire the 16 additional environmental measurements described in the supplied feature dictionary if this is within the project scope.
- Integrate the environmental measurements by ID only after validating uniqueness, temporal windows, spatial extraction and data quality.
- Compare original and enriched models using identical development and chronological validation periods.
- Preserve a fresh labelled chronological holdout that is not used for tuning or feature decisions.
- Assess class-specific errors and the practical cost of false positives and false negatives.
- If the goal is population risk estimation, obtain population denominators and redesign the analysis accordingly.
- Document Python/library versions and retain the notebook, model, predictions and source-data versions.

### 14.3 Final project position

| Workstream | Status |
|---|---|
| Data inspection and EDA | Completed |
| Initial feature engineering and preprocessing | Completed |
| Model development and comparison | Completed |
| Chronological evaluation and error analysis | Completed with performance limitations |
| Predictions for 1,030 external records | Completed; accuracy unverified |
| Additional environmental feature acquisition and merge | Not completed |
| Independent labelled external evaluation | Not available |

<a id="section-15"></a>

## 15. References and Appendices

Google. (n.d.). Google Colaboratory: Frequently asked questions. Google Research. https://research.google.com/colaboratory/faq.html

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., ... Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2

Joblib developers. (n.d.). Persistence: Serialization and memory-mapped loading. Joblib documentation. https://joblib.readthedocs.io/en/latest/user_guide/persistence.html

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), Proceedings of the 9th Python in Science Conference (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

pandas developers. (n.d.). Getting started and user guide. pandas documentation. https://pandas.pydata.org/docs/getting_started/index.html

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Scikit-learn developers. (n.d.). Preprocessing data. Scikit-learn documentation. https://scikit-learn.org/stable/modules/preprocessing.html

Scikit-learn developers. (n.d.). GridSearchCV. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html

Scikit-learn developers. (n.d.). Metrics and scoring: Quantifying the quality of predictions. Scikit-learn documentation. https://scikit-learn.org/stable/modules/model_evaluation.html

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In Proceedings of the 9th Python in Science Conference. https://conference.scipy.org/proceedings/scipy2010/seabold.html

Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., ... SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. Nature Methods, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2

SciPy developers. (n.d.). scipy.stats.ttest_ind. SciPy documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html

statsmodels developers. (n.d.). statsmodels.stats.multitest.multipletests. statsmodels documentation. https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html

> **Note:** Software references document the capabilities of the tools used. The exact versions installed in the original Colab runtime were not recorded, so the references are to official documentation rather than a claimed installed version.

### 15.2 Environmental References and Appendices

Climate Hazards Center. (n.d.). CHIRPS: Rainfall estimates from rain gauge and satellite observations. University of California, Santa Barbara. https://www.chc.ucsb.edu/data/chirps3

Copernicus Climate Change Service. (n.d.). ERA5-Land post-processed daily statistics from 1950 to present. Climate Data Store. https://cds.climate.copernicus.eu/datasets/derived-era5-land-daily-statistics

Didan, K. (2021). MODIS/Terra vegetation indices 16-day L3 global 250m SIN grid V061 [Data set]. NASA Land Processes Distributed Active Archive Center. https://doi.org/10.5067/MODIS/MOD13Q1.061

U.S. Geological Survey. (n.d.). USGS EROS Archive: Digital elevation - Shuttle Radar Topography Mission (SRTM) 1 Arc-Second Global. https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1

#### Appendix A. Key project artifacts

| Artifact | Filename / location | Purpose |
|---|---|---|
| Training dataset | Train (1).csv | 3,146 labelled original records |
| Original data dictionary | data_dictionary(1).csv | Definitions of the 13 original columns |
| External test data | Test.csv | 1,030 unlabelled records |
| Environmental feature dictionary | downloaded_climate_features_data_dictionary.csv | ID plus 16 potential environmental feature definitions |
| Saved model | climate_sensitive_mortality_lr_model.joblib | Selected original fitted pipeline |
| Prediction output | climate_sensitive_mortality_test_predictions.csv | 1,030 external predictions and probabilities |
| Notebook | Google Colab notebook used for the project | Code, outputs and reproducibility record |

#### Appendix B. Final selected model summary

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| C | 0.1 |
| class_weight | balanced |
| Scaling | MinMaxScaler |
| Encoding | OneHotEncoder |
| Decision threshold | 0.50 |
| Training years | 2007–2018 |
| Training rows | 2,473 |
| Original predictors | 13 |

#### Appendix C. Final evidence checklist

- Retain the executed Colab notebook and its outputs.
- Retain the selected model pipeline file.
- Retain the external predictions CSV.
- Retain the supplied training/test files and data dictionaries.
- Do not describe unlabelled external predictions as accuracy.
- Do not claim that the 16 environmental features were acquired or merged.
- State the chronological performance result and its limitations.

---

## Final project status at a glance

| Workstream | Status |
|---|---|
| Data inspection and EDA | Completed |
| Initial feature engineering and preprocessing | Completed |
| Model development and comparison | Completed |
| Chronological evaluation and error analysis | Completed with performance limitations |
| Predictions for 1,030 external records | Completed; accuracy unverified |
| Additional environmental feature acquisition and merge | Not completed |
| Independent labelled external evaluation | Not available |

**Overall conclusion:** The project demonstrates a complete initial machine-learning workflow and produces a reusable classification pipeline. 
