# End-to-End Machine Learning & Predictive Analytics
### Applied Data Science | Credit Risk Classification | Housing Price Regression | Explainable AI

![Python](https://img.shields.io/badge/Python-3.13.2-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-168AAD)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-9333EA)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Data%20Visualization-3F4F75?logo=plotly&logoColor=white)
![CARTO](https://img.shields.io/badge/CARTO-Geospatial%20Analytics-0891B2)

![Data Science](https://img.shields.io/badge/Data%20Science-Statistical%20Modeling-2563EB)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-7C3AED)
![Data Analytics](https://img.shields.io/badge/Data%20Analytics-Predictive%20Analytics-0891B2)
![SQL](https://img.shields.io/badge/SQL-Data%20Engineering-336791)
![XAI](https://img.shields.io/badge/XAI-Model%20Interpretability-9333EA)

An end-to-end **Data Science, Machine Learning (ML), Data Analytics,
and Predictive Analytics** project integrating statistical modeling,
data engineering, supervised learning, feature engineering,
hyperparameter optimization, Explainable AI (XAI), and interactive
web applications.

The project demonstrates the complete analytical workflow, from
raw data ingestion, SQL-based data exploration, and Exploratory
Data Analysis (EDA) to model development, evaluation, serialization,
inference, and interactive application integration.

Developed using Python, SQL, Pandas, NumPy, SciPy, Scikit-learn,
XGBoost, LightGBM, SHAP, SQLite, Streamlit, and Plotly.

The project addresses two predictive modeling problems:

- **Housing Price Prediction:** estimating residential property prices
  using structural, geographic, and temporal characteristics.
- **Credit Risk Classification:** estimating the likelihood of credit card
  default using demographic and financial information.

Both applications integrate trained machine learning pipelines with
interactive data visualization and SHAP-based explanations.

<p align="center">
  <img src="reports/figures/dashboard/01_home.png" width="100%" alt="Analytics Division dashboard">
</p>

The application is presented through **Dunphy & Goodman Analytics
Division**, a fictional business environment developed for an academic
analytics project at Universidad de Antioquia, Colombia.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Core Technical Competencies](#core-technical-competencies)
- [Technical Architecture](#technical-architecture)
- [Datasets](#datasets)
- [Data Engineering](#data-engineering)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Housing Price Regression](#housing-price-regression)
- [Credit Risk Classification](#credit-risk-classification)
- [Explainable Machine Learning](#explainable-machine-learning)
- [Geospatial Analytics](#geospatial-analytics)
- [Application Gallery](#application-gallery)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Execution](#installation-and-execution)
- [CARTO API Configuration](#carto-api-configuration)
- [Notebooks and Reports](#notebooks-and-reports)
- [Limitations and Future Work](#limitations-and-future-work)
- [Author](#author)

---

## Project Highlights

| Component | Implementation |
|---|---|
| Predictive modeling tasks | Binary classification and multivariate regression |
| Historical observations | 51,613 across two datasets |
| Algorithms evaluated | 12 |
| Cross-validation | 10-fold and stratified 10-fold |
| Hyperparameter optimization | GridSearchCV and RandomizedSearchCV |
| Final models | XGBClassifier and XGBRegressor |
| Model preprocessing | Scikit-learn Pipeline and ColumnTransformer |
| Model persistence | Joblib |
| Explainability | SHAP |
| Data storage | CSV and SQLite |
| Interactive application | Streamlit |
| Data visualization | Plotly, Matplotlib and Seaborn |
| Geospatial analytics | CARTO and OpenStreetMap |
| Credential management | Streamlit Secrets |

### Key Experimental Results

| Metric | Housing Price Regression | Credit Risk Classification |
|---|---:|---:|
| Final algorithm | XGBoost | XGBoost |
| R² (cross-validation) | 0.899 | — |
| RMSE (cross-validation) | $114,076.38 | — |
| MAE (cross-validation) | $64,960.01 | — |
| MAPE (cross-validation) | 12.549% | — |
| Training ROC-AUC | — | 0.8161 |
| Test ROC-AUC | — | 0.7812 |
| Saved pipeline input features | 21 | 26 |

Regression metrics are mean cross-validation results obtained after
hyperparameter optimization. Classification ROC-AUC values refer to
the fitted model evaluated on the training and held-out test sets.

---


## Core Technical Competencies

| Domain | Demonstrated Competencies |
|---|---|
| Data Science | Statistical modeling, predictive modeling, hypothesis testing, experimental evaluation |
| Machine Learning (ML) | Supervised learning, binary classification, regression, ensemble learning, gradient boosting |
| Data Analytics | Exploratory Data Analysis (EDA), descriptive statistics, diagnostic analysis, predictive analytics |
| Explainable AI (XAI) | SHAP, global feature importance, local interpretability, log-odds analysis |
| Data Engineering | Data ingestion, data cleaning, data transformation, SQL, SQLite, data pipelines |
| Feature Engineering | Imputation, standardization, categorical encoding, temporal and financial features |
| Model Optimization | GridSearchCV, RandomizedSearchCV, cross-validation, hyperparameter tuning |
| Model Evaluation | ROC-AUC, precision, recall, F1-score, RMSE, MAE, MAPE, R-squared |
| Business Intelligence (BI) | Interactive dashboards, analytical indicators, data visualization, decision-support prototypes |
| Software Development | Python, reusable pipelines, model inference, model serialization, API integration |
| Geospatial Analytics | Geographic data visualization, latitude and longitude, CARTO, OpenStreetMap |
| Development Tools | Git, GitHub, Jupyter Notebook, Visual Studio Code, virtual environments |

---

## Technical Architecture

```mermaid
flowchart TD
    A[Raw Historical Datasets] --> B[Data Cleaning]
    B --> C[Interim Datasets]
    C --> D[SQLite Database]
    C --> E[Exploratory Data Analysis]
    D --> E
    B --> F[Feature Engineering]
    E --> F
    F --> G[Preprocessing Pipelines]
    G --> H[Housing Price Regression]
    G --> I[Credit Risk Classification]
    H --> J[Model Evaluation and Optimization]
    I --> K[Model Evaluation and Optimization]
    J --> L[XGBRegressor Pipeline]
    K --> M[XGBClassifier Pipeline]
    L --> N[Joblib Model Artifacts]
    M --> N
    N --> O[Streamlit Application]
    N --> P[SHAP Explainability]
    P --> O
    A --> Q[Geospatial Visualization]
    Q --> O
    R[CARTO Basemaps API] --> Q
```

The architecture separates data preparation, statistical exploration,
model development, persistence, explainability, and application delivery.

The trained preprocessing pipelines are serialized together with their
respective estimators, preserving the transformations required during
prediction.

The accompanying feature artifacts define the input schema expected
by each saved pipeline.

---

## Datasets

### Housing Sales — King County, Washington

| Attribute | Description |
|---|---|
| Observations | 21,613 |
| Original columns | 21 |
| Target variable | `price` |
| Task | Supervised regression |
| Geographic scope | King County, Washington, USA |
| Target units | US dollars |

The dataset contains historical residential property transactions,
including structural characteristics, construction quality, geographic
coordinates, renovation information, and sale dates.

Main variables include:

- Living area and lot area.
- Bedrooms and bathrooms.
- Construction grade and property condition.
- Construction and renovation years.
- Waterfront and property view.
- ZIP code, latitude, and longitude.
- Above-ground and basement areas.

Source:
[House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)

### Credit Card Default — Taiwan

| Attribute | Description |
|---|---|
| Observations | 30,000 |
| Original columns | 25 |
| Target | Credit card default in the following month |
| Task | Binary classification |
| Geographic scope | Taiwan |
| Minority class | Approximately 22.12% |

The dataset contains demographic information, credit limits, repayment
status, historical bill statements, and previous payment amounts.

The target represents whether a customer defaults in the following month.

Source:
[Default of Credit Card Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)

Additional dataset documentation is available in the `data/` directory.

---

## Data Engineering

The data preparation workflow includes:

- Data ingestion and schema inspection.
- Identification of missing values and inconsistent records.
- Correction and normalization of categorical values.
- Statistical inspection of outliers.
- Variable transformation and feature engineering.
- Separation of raw and interim datasets.
- Relational storage using SQLite.
- SQL-based data exploration and analytical queries.

### Regression Feature Engineering

The regression workflow incorporates temporal and structural features,
including sale year, sale month, renovation indicators, and elapsed
time since renovation.

ZIP codes are treated as categorical geographic information.

Numerical and categorical variables are processed through dedicated
transformations using Scikit-learn's `ColumnTransformer`.

The regression preprocessing pipeline incorporates:

- Iterative imputation.
- Standard scaling.
- Most-frequent categorical imputation.
- One-hot encoding.
- Handling of previously unseen categories.

### Classification Feature Engineering

The classification workflow includes the normalization of demographic
categories, repayment-status variables, and financial predictors.

Class imbalance is explicitly considered during model development
through class weights and XGBoost's `scale_pos_weight` parameter.

The final serialized classification pipeline expects 26 input features.

---

## Exploratory Data Analysis

The exploratory stage combines descriptive statistics, graphical
analysis, and statistical inference.

Analytical methods include:

- Univariate, bivariate, and multivariate analysis.
- Measures of central tendency and dispersion.
- Distribution and outlier analysis.
- Correlation analysis.
- Chi-square tests of independence.
- Statistical hypothesis testing.
- Mutual information.
- Feature relationships and predictive relevance.
- Geographic price patterns.
- Class imbalance analysis.

The results of the exploratory analysis inform feature selection,
preprocessing strategies, and model development.

The complete analytical procedures and visualizations are documented
in the corresponding Jupyter notebooks.

---

## Housing Price Regression

<p align="center">
  <img src="reports/figures/dashboard/02_real_estate.png" width="100%" alt="Real estate analytics module">
</p>

The regression task estimates residential property sale prices using
structural, geographic, and temporal information.

### Model Benchmarking

Eight regression algorithms were evaluated using 10-fold cross-validation.

| Model | MAE (USD) | RMSE (USD) | MAPE | R² |
|---|---:|---:|---:|---:|
| XGBoost | 66,619.83 | 122,799.07 | 12.589% | 0.883 |
| LightGBM | 66,401.70 | 123,618.73 | 12.655% | 0.882 |
| Gradient Boosting | 75,071.69 | 125,914.54 | 14.675% | 0.877 |
| Random Forest | 69,438.35 | 127,355.80 | 13.085% | 0.875 |
| Ridge | 95,206.44 | 158,591.03 | 19.706% | 0.806 |
| Lasso | 95,171.11 | 158,597.03 | 19.694% | 0.806 |
| Linear Regression | 95,168.86 | 158,597.57 | 19.694% | 0.806 |
| Decision Tree | 99,278.61 | 178,123.92 | 18.463% | 0.754 |

Values represent mean cross-validation results before hyperparameter
optimization.

XGBoost achieved the lowest baseline RMSE and was selected as the
principal nonlinear model for further optimization.

### Hyperparameter Optimization

GridSearchCV was applied to Ridge and XGBoost using RMSE as the
optimization criterion.

The selected XGBoost hyperparameters were:

| Hyperparameter | Value |
|---|---:|
| `learning_rate` | 0.1 |
| `max_depth` | 3 |
| `n_estimators` | 500 |
| `subsample` | 0.8 |

### Optimization Results

| Metric | Baseline XGBoost | Tuned XGBoost |
|---|---:|---:|
| MAE (USD) | 66,619.830 | 64,960.012 |
| RMSE (USD) | 122,799.069 | 114,076.379 |
| MAPE | 12.589% | 12.549% |
| R² | 0.883 | 0.899 |

Hyperparameter optimization reduced mean cross-validation RMSE by
approximately **7.10%**.

The modeling workflow also includes held-out test evaluation,
residual analysis, error distributions, and investigation of
properties with substantial prediction errors.

### Interactive Prediction

<p align="center">
  <img src="reports/figures/dashboard/05_regression_input.png" width="100%" alt="Housing price prediction form">
  <br>
  <em>Property characteristics and model input interface</em>
</p>

<p align="center">
  <img src="reports/figures/dashboard/06_regression_prediction.png" width="100%" alt="Housing price prediction">
  <br>
  <em>Estimated residential property sale price</em>
</p>

---

## Credit Risk Classification

<p align="center">
  <img src="reports/figures/dashboard/09_credit_risk.png" width="100%" alt="Credit risk analytics module">
</p>

The classification task estimates the likelihood of credit card
payment default.

The model considers demographic characteristics, credit limits,
repayment behavior, bill statements, and historical payments.

### Model Benchmarking

Four classification algorithms were evaluated:

| Model | Model family |
|---|---|
| Logistic Regression | Generalized linear model |
| Decision Tree | Tree-based classifier |
| Random Forest | Bagging ensemble |
| XGBoost | Gradient boosting ensemble |

Stratified 10-fold cross-validation was used to preserve the
distribution of the minority class across partitions.

Evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

Particular attention is given to the trade-off between detecting
default cases and generating false-positive alerts.

### Class Imbalance

The training dataset contains approximately:

| Class | Proportion |
|---|---:|
| Non-default | 77.88% |
| Default | 22.12% |

The imbalance ratio is approximately 3.52:1.

Class weighting is incorporated into the modeling process to address
the unequal distribution of the target classes.

### Baseline Model Findings

| Model | Metric | Result |
|---|---|---:|
| Logistic Regression | Recall | 0.6435 |
| Logistic Regression | Precision | 0.3833 |
| XGBoost | Recall | 0.5699 |
| XGBoost | F1-score | 0.5144 |
| XGBoost | ROC-AUC | 0.7576 |

These values correspond to the initial cross-validation experiments,
before hyperparameter optimization.

Logistic Regression provided strong default detection, while XGBoost
achieved a better balance between several classification metrics.

### Hyperparameter Optimization

RandomizedSearchCV was used to optimize Logistic Regression and
XGBoost under independent F1-score and ROC-AUC objectives.

The optimization process investigated regularization, class weighting,
learning rate, tree depth, number of estimators, and subsampling.

The final saved classifier is the XGBoost pipeline selected through
ROC-AUC optimization.

### Final Model Performance

| Evaluation metric | Result |
|---|---:|
| Training ROC-AUC | 0.8161 |
| Test ROC-AUC | 0.7812 |
| Absolute train-test gap | 0.0348 |

The held-out ROC-AUC measures the model's ability to rank default
cases above non-default cases across classification thresholds.

It does not establish that predicted probabilities are calibrated
or suitable for production lending decisions.

### Interactive Classification

<p align="center">
  <img src="reports/figures/dashboard/10_classification_input.png" width="100%" alt="Credit risk classification form">
  <br>
  <em>Financial and demographic input variables</em>
</p>

<p align="center">
  <img src="reports/figures/dashboard/11_classification_prediction.png" width="100%" alt="Credit risk prediction">
  <br>
  <em>Predicted class, estimated default probability, and risk indication</em>
</p>

---

## Explainable Machine Learning

The project integrates SHAP (SHapley Additive exPlanations) to
interpret model predictions at global and individual levels.

SHAP explanations are computed using the trained estimators and
their corresponding transformed input features.

### Mathematical Foundation

For a model output explained on its additive output scale:

$$
f(x)=\phi_0+\sum_{j=1}^{p}\phi_j(x)
$$

where:

- $\phi_0$ is the expected model output.
- $\phi_j(x)$ is the SHAP contribution of feature $j$.
- $p$ is the number of features being explained.

These contributions describe how features move a prediction away
from its baseline value.

### Regression Explainability

For the housing price regression model, SHAP contributions are
expressed on the model's price prediction scale.

Positive contributions increase the estimated price, while
negative contributions reduce it.

<p align="center">
  <img src="reports/figures/dashboard/07_regression_shap.png" width="100%" alt="Local regression SHAP explanation">
</p>

<p align="center">
  <img src="reports/figures/dashboard/08_regression_shap_details.png" width="100%" alt="Detailed regression SHAP contributions">
</p>

### Global Feature Importance

Global importance is summarized through the mean absolute SHAP value:

$$
I_j=\frac{1}{n}\sum_{i=1}^{n}|\phi_j(x_i)|
$$

<p align="center">
  <img src="reports/figures/shap_bar_importancia_global.png" width="47%" alt="Global SHAP feature importance">
  <img src="reports/figures/shap_beeswarm_global.png" width="47%" alt="SHAP beeswarm plot">
</p>

### SHAP Dependence Analysis

Dependence plots provide a graphical representation of the relationship
between feature values and their contributions to model predictions.

<p align="center">
  <img src="reports/figures/shap_dependencia_sqft_living.png" width="47%" alt="Living area SHAP dependence">
  <img src="reports/figures/shap_dependencia_grade.png" width="47%" alt="Construction grade SHAP dependence">
</p>

<p align="center">
  <img src="reports/figures/shap_dependencia_lat.png" width="47%" alt="Latitude SHAP dependence">
  <img src="reports/figures/shap_dependencia_long.png" width="47%" alt="Longitude SHAP dependence">
</p>

### Classification Explainability

For binary XGBoost classification, the local additive explanation
is computed on the log-odds scale.

$$
z(x)=\phi_0+\sum_{j=1}^{p}\phi_j(x)
$$

The predicted probability is obtained using the logistic function:

$$
P(Y=1\mid x)=\frac{1}{1+e^{-z(x)}}
$$

The corresponding odds are:

$$
\frac{P(Y=1\mid x)}{1-P(Y=1\mid x)}
=e^{z(x)}
$$

Consequently, an additive SHAP contribution on the log-odds scale
corresponds to a multiplicative factor on the odds scale:

$$
\text{Odds multiplier}_j=e^{\phi_j(x)}
$$

The interactive application presents:

- Baseline predicted probability.
- Positive and negative log-odds contributions.
- Multiplicative odds factors.
- Sequential changes in predicted probability.
- Final explained probability.
- Detailed contributions of transformed features.

Sequential probability changes depend on the order in which
contributions are applied. SHAP values describe model behavior
and should not be interpreted as causal effects.

<p align="center">
  <img src="reports/figures/dashboard/12_classification_shap.png" width="100%" alt="Credit risk SHAP interpretation">
</p>

---

## Geospatial Analytics

The real estate module incorporates an interactive geographic
representation of historical property transactions.

The map combines local property data with CARTO basemaps and
OpenStreetMap cartographic information.

Visual encodings include:

- Geographic position: latitude and longitude.
- Marker color: property sale price.
- Marker size: living area.
- Interactive hover information.
- Property selection and detailed transaction information.
- Zoom and geographic exploration.

<p align="center">
  <img src="reports/figures/dashboard/03_geospatial_map.png" width="100%" alt="Interactive real estate geospatial map">
</p>

<p align="center">
  <img src="reports/figures/dashboard/04_property_details.png" width="100%" alt="Selected property details">
</p>

The CARTO integration uses separate raster basemap and label layers,
allowing geographic labels to remain visible above property markers.

API authentication is configured through Streamlit Secrets.
When the CARTO API key is not configured, the application uses
an OpenStreetMap fallback.

---

## Application Gallery

The complete dashboard gallery is available in
[`reports/figures/dashboard/`](reports/figures/dashboard/).

| Real Estate Analytics | Credit Risk Analytics |
|---|---|
| ![Real estate](reports/figures/dashboard/02_real_estate.png) | ![Credit risk](reports/figures/dashboard/09_credit_risk.png) |
| ![Housing prediction](reports/figures/dashboard/06_regression_prediction.png) | ![Credit prediction](reports/figures/dashboard/11_classification_prediction.png) |
| ![Regression SHAP](reports/figures/dashboard/07_regression_shap.png) | ![Classification SHAP](reports/figures/dashboard/12_classification_shap.png) |

The application includes custom HTML and CSS styling, interactive
forms, analytical indicators, Plotly charts, model predictions,
and individual prediction explanations.

---

## Technology Stack

| Domain | Technologies |
|---|---|
| Programming | Python, SQL |
| Data engineering | Pandas, NumPy, SQLite |
| Statistical analysis | SciPy |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Explainable AI | SHAP |
| Model persistence | Joblib |
| Data visualization | Plotly, Matplotlib, Seaborn |
| Geospatial visualization | CARTO, OpenStreetMap |
| Web application | Streamlit, HTML, CSS |
| Analytical environment | Jupyter Notebooks |
| Development | Visual Studio Code |
| Version control | Git, GitHub |
| Environment management | venv, pip |
| API integration | HTTP requests, API key authentication |
| Credential management | Streamlit Secrets |

---

## Repository Structure

```text
end-to-end-machine-learning-and-predictive-analytics/
|
|-- data/
|   |-- raw/
|   |-- interim/
|   |-- documentacion_clasificacion.md
|   `-- documentacion_regresion.md
|
|-- database/
|   `-- analitica_data.db
|
|-- models/
|   |-- model_classification.joblib
|   |-- model_regression.joblib
|   |-- features_classification.joblib
|   `-- features_regression.joblib
|
|-- notebooks/
|   |-- notebook_clasificacion.ipynb
|   |-- notebook_clasificacion_modelo.ipynb
|   |-- notebook_regresion.ipynb
|   `-- notebook_regresion_modelo.ipynb
|
|-- reports/
|   |-- figures/
|   |   |-- dashboard/
|   |   `-- SHAP figures and visual assets
|   |-- tables/
|   |-- clasificacion.pdf
|   |-- regresion.pdf
|   `-- ML_Shap.pdf
|
|-- src/
|   |-- app.py
|   |-- app2.py
|   |-- app3.py
|   |-- consultas_sql.py
|   |-- interim_clasificacion.py
|   |-- interim_regresion.py
|   `-- setup_sqlite.py
|
|-- .gitignore
|-- .python-version
|-- requirements.txt
|-- requirements-lock.txt
`-- README.md
```

### Application Entry Point

`src/app2.py` contains the main interactive application.

The remaining application scripts are retained as earlier or
alternative implementations developed during the project.

---

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/juancaradi/end-to-end-machine-learning-and-predictive-analytics.git
cd end-to-end-machine-learning-and-predictive-analytics
```

### 2. Create a virtual environment

The documented development environment uses Python 3.13.2.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The `requirements.txt` file specifies the main project dependencies.

The `requirements-lock.txt` file records the original development
environment and may be used as a reference for reproducing its
dependency versions.

Windows is the locally tested platform. Other operating systems
have not been independently validated.

### 4. Run the application

From the repository root:

```bash
python -m streamlit run src/app2.py
```

Open the local application at:

```text
http://localhost:8501
```

The trained models, feature schemas, and historical datasets are
included in the repository. Retraining is not required to launch
the prediction application.

---

## CARTO API Configuration

The application supports authenticated CARTO Dark Matter basemaps.

To enable CARTO:

1. Request a Basemaps API key from
   [CARTO](https://carto.com/basemaps/apikey/).
2. Create a `.streamlit` directory in the repository root.
3. Create a `secrets.toml` file inside that directory.
4. Add the following configuration:

```toml
CARTO_API_KEY = "YOUR_CARTO_API_KEY"
```

The `secrets.toml` file is excluded from version control through
`.gitignore`.

If no API key is configured, the application uses an OpenStreetMap
fallback.

An internet connection is required to retrieve external map tiles.

The CARTO key is passed to the browser for map tile requests.
For publicly accessible deployments, appropriate key restrictions,
usage limits, and provider terms should be reviewed.

Never commit API keys or credentials to the repository.

---

## Notebooks and Reports

### Jupyter Notebooks

| Notebook | Description |
|---|---|
| [Classification EDA](notebooks/notebook_clasificacion.ipynb) | Statistical exploration and credit risk data analysis |
| [Classification Modeling](notebooks/notebook_clasificacion_modelo.ipynb) | Model training, benchmarking, optimization, and evaluation |
| [Regression EDA](notebooks/notebook_regresion.ipynb) | Statistical exploration of residential property sales |
| [Regression Modeling](notebooks/notebook_regresion_modelo.ipynb) | Regression models, optimization, residual analysis, and SHAP |

The notebooks retain the original Spanish-language analytical
documentation.

When executing notebooks, select the project's virtual environment
as the Jupyter kernel and preserve the relative directory structure.

### Technical Reports

- [Credit Risk Classification](reports/clasificacion.pdf)
- [Housing Price Regression](reports/regresion.pdf)
- [Machine Learning and SHAP](reports/ML_Shap.pdf)

### Data Documentation

- [Classification Dataset Documentation](data/documentacion_clasificacion.md)
- [Regression Dataset Documentation](data/documentacion_regresion.md)

---

## Limitations and Future Work

The models were developed using historical datasets for academic
and portfolio purposes.

Their performance should be interpreted within the geographic,
temporal, and statistical scope of those datasets.

Further development opportunities include:

- External and temporal validation.
- Probability calibration.
- Classification threshold optimization.
- Fairness and demographic bias assessment.
- Nested cross-validation.
- Automated testing and continuous integration.
- REST API development.
- Docker-based deployment.
- Model monitoring and data drift detection.
- Integration with larger relational databases.

The regression model is not a current market appraisal service.
The classification model is not intended for automated lending
decisions.

The application demonstrates the integration of predictive analytics,
statistical modeling, explainability, and interactive software.

---

## Author

**Juan Camilo Ramirez Diaz**

Mathematics — Universidad de Antioquia, Colombia.

Areas of interest:

- Data Analytics and Business Intelligence.
- Statistical Modeling.
- Machine Learning.
- Explainable Artificial Intelligence.
- Data Engineering and Visualization.
- Applied Mathematics.

[GitHub Profile](https://github.com/juancaradi)

---

## Acknowledgments

Developed within the academic context of the Data Analytics course
at Universidad de Antioquia.

The project uses historical datasets distributed through Kaggle,
open-source Python libraries, and cartographic services provided
by CARTO and OpenStreetMap.

Dunphy & Goodman Analytics Division is a fictional presentation
framework used for educational purposes.

Dataset and third-party software rights remain subject to their
respective terms and licenses.