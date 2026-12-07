Predictive Modeling of Climate-Sensitive Mortality Risk Using Demographic, Geospatial, and Meteorological Data
Table of Contents
Executive Summary
1. Problem Statement and Objectives
2. Dataset Overview and Pipeline Architecture
3. Exploratory Data Analysis (EDA)
3.1 Schema Inspection and Data Integrity Verification
3.2 Cardinality and Structural Insights
3.3 Demographic Distribution Analysis
3.4 Spatial Distribution Analysis
4. Feature Engineering and Preprocessing
5. Model Architecture, Validation Strategy, and Results
5.1 Model Specification and Leak-Free Validation
5.2 Empirical Validation Performance
6. Key Findings, Limitations, and Future Recommendations
6.1 Key Analytical Findings
6.2 Methodological Limitations
6.3 Actionable Recommendations
Conclusion
Executive Summary

Climate variability, manifested through ambient temperature extremes and precipitation anomalies, interacts with demographic vulnerability and geographic location to influence population health outcomes.

This study evaluates a supervised machine-learning pipeline designed to classify whether recorded mortality events are climate-sensitive (is_climate_sensitive) using demographic, spatial, temporal, and meteorological attributes.

Exploratory inspection of Train.csv (N = 3,146) confirmed complete data integrity across all 13 variables. The training dataset contains:

3,146 records.
13 raw columns.
39 unique hierarchical locations.
43 unique geographic coordinate pairs.
Zero missing values.
A reported memory footprint of 556.2 KB.

The dataset covers Eastern Uganda, including Iganga and Mbale City sub-regions.

Domain-specific feature engineering through build_features() extracted:

Calendar attributes: year, month, and dayofyear.
Cyclical seasonal encodings: doy_sin and doy_cos.
Diurnal thermal range: temp_range.
Administrative district information parsed from raw location strings.

Preprocessing and classification were encapsulated within a Scikit-Learn Pipeline.

The pipeline combines:

SimpleImputer(strategy='median') for numerical features.
OneHotEncoder(handle_unknown='ignore') for categorical features.
RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).

Under five-fold stratified cross-validation, the model achieved:

Evaluation Metric	Score
Out-of-fold ROC-AUC	0.8005
Out-of-fold F1-score (0.50 threshold)	0.8053

These results demonstrate predictive signal in the combined demographic, geographic, temporal, and meteorological feature space.

1. Problem Statement and Objectives

Public health surveillance systems increasingly seek to distinguish baseline mortality from deaths attributable to climate-sensitive pathways, including:

Vector-borne illnesses.
Waterborne diseases.
Heat-related physiological stress.
Other climate-associated health risks.

Given an individual mortality record containing demographic characteristics, administrative location, geographic coordinates, date of death, and daily weather conditions, the primary objective is to predict the binary target variable:

is_climate_sensitive

Target Value	Description
1	Climate-sensitive mortality
0	Non-climate-sensitive mortality
Key Objectives
Audit the raw surveillance datasets (Train.csv and Test.csv) for schema consistency, missingness, and spatial-temporal structure.
Engineer domain-informed temporal, cyclical, thermal, and administrative features without introducing target leakage.
Evaluate out-of-sample discrimination using ROC-AUC.
Assess classification balance using F1-score.
Generate probability predictions for unseen test instances.
2. Dataset Overview and Pipeline Architecture

The modeling workflow ingests structured tabular records from Train.csv (3,146 rows) and applies the same feature transformations to Test.csv before inference.

2.1 Pipeline Architecture

The complete workflow is structured as follows:

text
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
[Separate target variable]
  `-- is_climate_sensitive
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
  `-- n_estimators=300
  `-- random_state=42
  `-- n_jobs=-1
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


The target column is used exclusively as the training label, not as a predictor.

3. Exploratory Data Analysis (EDA)
3.1 Schema Inspection and Data Integrity Verification

Execution of train.info() and train.isnull().sum() on Train.csv established the following structural profile:

Dataset Property	Result
Total records	3,146
Total raw columns	13
Data types	float64 (7), int64 (1), string (5)
Memory footprint	556.2 KB
Missing values	0
Data completeness	100%

The training dataset is therefore complete with respect to null values across all reported variables.

Raw Column Profile and Modeling Disposition
#	Column	Non-null	Data Type	Unique Values	Modeling Disposition
1	ID	3,146	String	3,146	Dropped
2	zone	3,146	String	2	Retained
3	gender	3,146	String	2	Retained
4	deathdate	3,146	String	2,210	Transformed into calendar and cyclical features
5	age	3,146	float64	109	Retained
6	avg_temperature	3,146	float64	2,210	Retained
7	max_temperature	3,146	float64	2,210	Retained
8	min_temperature	3,146	float64	2,210	Retained
9	precipitation	3,146	float64	2,181	Retained
10	latitude	3,146	float64	43	Retained
11	longitude	3,146	float64	43	Retained
12	location	3,146	String	39	Parsed into district
13	is_climate_sensitive	3,146	int64	2	Training target
3.2 Cardinality and Structural Insights

Inspection of train.head() alongside train.nunique() revealed several important structural relationships.

1. Exact Temporal-Meteorological Coupling

The following variables each contain 2,210 unique values:

deathdate
avg_temperature
max_temperature
min_temperature

In the first five records, two observations occurred on the same date, 2008-02-15, but at different locations:

Nawanzu, Iganga, Uganda.
Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda.

Despite the different locations, both records shared identical weather measurements:

Variable	Value
avg_temperature	23.315198
max_temperature	28.056889
min_temperature	18.955708
precipitation	0.286814

This suggests that meteorological observations may be indexed at a regional daily level rather than independently measured at every individual location.

2. Variable-Depth Hierarchical Location Strings

The location column contains 39 unique administrative strings.

Their comma-separated token lengths vary from three to five components.

Examples:

Izimba, Iganga, Uganda
Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda

The dataset also contains 43 unique latitude-longitude pairs.

3. Age Granularity

The age variable contains 109 unique values, covering early-childhood records and older adult records.

Examples include:

1.0 years.
2.0 years.
69.0 years.

This provides useful demographic variation for modeling population vulnerability.

3.3 Demographic Distribution Analysis

A grouped count plot was generated using Seaborn:

python
sns.countplot(
    train,
    x='gender',
    hue='is_climate_sensitive'
)


Direct count labels were added to the bars.

Observation:

Climate-sensitive deaths (is_climate_sensitive = 1) and non-climate-sensitive deaths (is_climate_sensitive = 0) are nearly balanced across Male and Female records.

Modeling implication:

Gender alone does not create a sharp univariate separation between the classes.

However, retaining gender in cat_cols allows Random Forest decision trees to capture possible higher-order interactions, including:

Age-by-gender interactions.
Gender-by-zone exposure differences.
Demographic and geographic vulnerability patterns.
3.4 Spatial Distribution Analysis

Two interactive 40-bin grouped histograms were generated using Plotly Express:

python
px.histogram(
    train,
    x='latitude',
    color='is_climate_sensitive',
    nbins=40,
    barmode='group'
)


A corresponding histogram was generated for longitude.

The visualizations compared climate-sensitive and non-climate-sensitive mortality counts across geographic coordinates.

Latitude Profile

Observations cluster approximately between:

0.5° N
1.1° N

These coordinates correspond to Eastern Uganda districts, including Iganga and Mbale.

Some latitude bands exhibit pronounced spikes in mortality volume, with differing ratios of climate-sensitive and non-climate-sensitive records.

Longitude Profile

Observations cluster approximately between:

33.48° E
34.23° E

Distinct longitudinal peaks are associated with high-density surveillance locations, including:

Iganga parishes around 33.48° E to 33.55° E.
Mbale City around 34.23° E.

Modeling implication:

The spatial distributions suggest geographic heterogeneity in mortality patterns, supporting the inclusion of latitude, longitude, and administrative location features.

Visualization note: The original analysis describes the grouped gender count plot and two spatial histograms. Exact numerical chart values were not available in the report and are therefore not reconstructed here.

4. Feature Engineering and Preprocessing

All deterministic feature transformations were encapsulated in build_features(df) to ensure consistent processing across training, validation, and test datasets.

4.1 Calendar Decomposition

The deathdate column was parsed using:

python
pd.to_datetime(
    df['deathdate'],
    errors='coerce'
)


The following attributes were extracted:

Feature	Description
year	Captures longer-term temporal trends
month	Captures discrete monthly patterns
dayofyear	Identifies the calendar day within the year
4.2 Cyclical Seasonal Encoding

Calendar day-of-year is cyclical. December 31 and January 1 are temporally adjacent, although their numerical day-of-year values are far apart.

To represent this periodic relationship, day-of-year was transformed using sine and cosine functions.

A leap-year-adjusted period of 365.25 days was used:

𝑑
𝑜
𝑦
_
𝑠
𝑖
𝑛
=
sin
⁡
(
2
𝜋
⋅
𝑑
𝑎
𝑦
𝑜
𝑓
𝑦
𝑒
𝑎
𝑟
365.25
)
𝑑
𝑜
𝑦
_
𝑐
𝑜
𝑠
=
cos
⁡
(
2
𝜋
⋅
𝑑
𝑎
𝑦
𝑜
𝑓
𝑦
𝑒
𝑎
𝑟
365.25
)

These features provide a continuous representation of seasonal position.

4.3 Diurnal Thermal Range

The diurnal thermal range represents the difference between maximum and minimum daily temperatures.

It is calculated as:

𝑡
𝑒
𝑚
𝑝
_
𝑟
𝑎
𝑛
𝑔
𝑒
=
𝑚
𝑎
𝑥
_
𝑡
𝑒
𝑚
𝑝
𝑒
𝑟
𝑎
𝑡
𝑢
𝑟
𝑒
−
𝑚
𝑖
𝑛
_
𝑡
𝑒
𝑚
𝑝
𝑒
𝑟
𝑎
𝑡
𝑢
𝑟
𝑒

This feature may capture additional information about daily thermal variability and potential environmental stress.

4.4 Administrative District Extraction

The raw location strings contain fine-grained parish or village names alongside broader administrative units.

The implemented extraction logic is:

python
df['district'] = df['location'].apply(
    lambda x: x.split(',')[-2].strip()
    if len(x.split(',')) > 2 else x
)


Examples:

Original Location	Extracted District
Izimba, Iganga, Uganda	Iganga
Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda	Eastern Region

The objective was to consolidate sparse parish categories into broader administrative groupings.

However, the variable token depth introduces inconsistencies in the resulting administrative granularity.

4.5 Final Modeling Feature Space

After separating the target and dropping ID, deathdate, and location, the final feature matrix contains 16 predictors.

Numerical Features (13)
#	Feature
1	age
2	avg_temperature
3	max_temperature
4	min_temperature
5	precipitation
6	latitude
7	longitude
8	year
9	month
10	dayofyear
11	doy_sin
12	doy_cos
13	temp_range

Numerical preprocessing:

python
SimpleImputer(strategy='median')

Categorical Features (3)
#	Feature
1	zone
2	gender
3	district

Categorical preprocessing:

python
OneHotEncoder(handle_unknown='ignore')


All preprocessing transformations are fitted within the cross-validation pipeline.

5. Model Architecture, Validation Strategy, and Results
5.1 Model Specification and Leak-Free Validation

The preprocessing and classification stages were combined into a single Scikit-Learn Pipeline.

This design ensures that numerical imputation and categorical encoding are fitted independently within each training fold.

Classifier Configuration
python
RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

Validation Strategy

Five-fold stratified cross-validation was implemented using:

python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


Stratification preserves the approximate class distribution of is_climate_sensitive across the five folds.

Out-of-Fold Prediction Collection

Out-of-fold probabilities (oof_preds) were collected for all 3,146 training observations.

These predictions were used to calculate the overall ROC-AUC and F1-score.

Test Probability Aggregation

Test probabilities were averaged across the five fitted fold models:

python
test_preds += (
    model.predict_proba(X_test)[:, 1] / 5
)


The resulting probability predictions were saved to:

text
submission.csv

5.2 Empirical Validation Performance

The following results were obtained under five-fold stratified cross-validation.

Metric	Validation Scope	Score	Interpretation
ROC-AUC	Five-fold OOF, N = 3,146	0.8005	Strong rank-ordering discrimination
F1-score	Five-fold OOF, threshold = 0.50	0.8053	Balance between precision and recall
ROC-AUC: 0.8005

The ROC-AUC score indicates that the model demonstrates meaningful discriminatory ability between climate-sensitive and non-climate-sensitive mortality records across probability thresholds.

F1-score: 0.8053

The F1-score reflects the harmonic mean of precision and recall at the default classification threshold of 0.50.

These results provide an encouraging baseline for further experimentation.

6. Key Findings, Limitations, and Future Recommendations
6.1 Key Analytical Findings
1. Strong Predictive Signal Across Multi-Modal Features

Combining individual age, urban/rural zone, spatial coordinates, administrative district groupings, seasonal harmonics, and diurnal temperature amplitude achieved:

OOF ROC-AUC: 0.8005
OOF F1-score: 0.8053

This demonstrates that the combined feature space contains useful predictive information.

2. Spatial-Demographic Interaction Potential

Although univariate gender distributions show near-parity between classes, spatial histograms reveal geographic heterogeneity across Eastern Uganda.

This supports retaining location coordinates and demographic features to allow the model to capture potential interactions.

3. Pipeline Robustness

Wrapping median imputation and OneHotEncoder(handle_unknown='ignore') inside the cross-validation pipeline provides several benefits:

Prevents preprocessing from being fitted on validation data.
Maintains consistent feature transformations.
Handles previously unseen categorical values during inference.
Simplifies deployment and reproducibility.
6.2 Methodological Limitations
1. Variable Token Depth in District Extraction

The current implementation:

python
x.split(',')[-2].strip()


extracts different administrative levels depending on the number of tokens in the location string.

For example:

Location	Extracted Value
Izimba, Iganga, Uganda	Iganga
Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda	Eastern Region

This mixes district-level and region-level information, potentially reducing the consistency of the administrative feature.

2. Shared Regional Daily Weather

Distinct locations on the same death date can share identical temperature and precipitation measurements.

The reported 2,210 unique temperature records across 2,210 unique dates suggest that weather observations may be shared across multiple locations.

This limits the model's ability to distinguish micro-climate differences between locations on the same day.

3. Absence of Same-Day Lag Features

The model currently relies on daily meteorological measurements, including:

Average temperature.
Maximum temperature.
Minimum temperature.
Precipitation.
Diurnal temperature range.

These features do not capture cumulative weather exposure over preceding days or weeks.

However, recent rainfall and temperature anomalies may be relevant to vector-borne and waterborne mortality pathways.

4. Random-versus-Temporal Split Sensitivity

The year feature is included in the numerical feature set, while validation uses randomly shuffled stratified folds.

Consequently, observations from the same surveillance year may appear in both training and validation folds.

This can produce optimistic performance estimates when compared with real-world deployment on future years.

Forward-in-time validation is therefore necessary to evaluate temporal generalization.

6.3 Actionable Recommendations for Next Iterations
1. Normalize Hierarchical Location Parsing

The location parsing logic should be standardized to consistently extract administrative units.

The report proposes extracting the second comma-separated token:

python
df['municipality'] = df['location'].apply(
    lambda x: x.split(',')[1].strip()
    if len(x.split(',')) > 1 else x
)


Expected examples:

Original Location	Extracted Municipality
Izimba, Iganga, Uganda	Iganga
Magada, Mbale City, Bugisa sub-region, Eastern Region, Uganda	Mbale City

This provides a more consistent administrative grouping across locations.

2. Engineer Rolling and Lagged Climate Anomalies

Future iterations should incorporate historical meteorological conditions.

Recommended features include:

Feature	Description
7-day precipitation	Rolling 7-day precipitation total
14-day precipitation	Rolling 14-day precipitation total
30-day precipitation	Rolling 30-day precipitation total
Temperature anomaly	Deviation from local monthly climatology

These features should be calculated from chronologically sorted weather observations, using appropriate location-specific weather series.

Care must be taken to ensure that only meteorological information available before the prediction time is used.

3. Threshold Tuning and Gradient-Boosted Ensembling

The default classification threshold of 0.50 may not maximize F1-score.

A future iteration should optimize the probability threshold using out-of-fold predictions:

𝜏
∗
=
arg
⁡
max
⁡
𝜏
𝐹
1
(
𝑦
,
𝑝
^
≥
𝜏
)

Potential alternative models for comparison include:

LightGBM.
CatBoost.
XGBoost.

Blending Random Forest probabilities with regularized gradient-boosting models may capture additional nonlinear relationships.

The objective is to improve predictive performance while maintaining reliable out-of-sample validation.

Conclusion

This project demonstrates that demographic, geographic, temporal, and meteorological variables can be combined in a supervised machine-learning pipeline to identify mortality records labeled as climate-sensitive.

The Random Forest model achieved:

OOF ROC-AUC: 0.8005
OOF F1-score: 0.8053

These results establish a useful predictive baseline under five-fold stratified cross-validation.

The analysis also identifies several opportunities to strengthen the modeling workflow:

Standardize hierarchical administrative location parsing.
Engineer lagged and rolling climate variables.
Introduce forward-in-time validation to assess future-period generalization.
Optimize classification thresholds using out-of-fold predictions.
Compare Random Forest performance with gradient-boosting algorithms.

The findings should be interpreted within the boundaries of the available dataset and validation design.

Importantly, the model predicts the supplied is_climate_sensitive label. The reported analysis does not establish causal climate attribution or provide a clinical determination for individual deaths.

Technologies and Libraries

The project uses the following Python ecosystem:

Technology	Purpose
Python	Core programming language
Pandas	Data manipulation and analysis
NumPy	Numerical computation
Matplotlib	Data visualization
Seaborn	Statistical visualization
Plotly	Interactive visualizations
Scikit-Learn	Preprocessing, pipelines, model training, and validation
Random Forest	Binary classification
Project Outputs
Output	Description
Train.csv	Training dataset
Test.csv	Unseen test dataset
submission.csv	Generated test probability predictions
README.md	Project documentation
Reproducibility

The Random Forest model uses a fixed random seed:

python
random_state=42


The cross-validation strategy also uses a fixed random seed:

python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


This supports reproducibility of the reported experimental setup, subject to consistent data, library versions, and execution environments.
