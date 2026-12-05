# Diabetes Prediction – End-to-End Machine Learning Project

**Devixo Solutions Summer Internship – Week 3, Task 03 (AI/ML Internship)**

## Project overview

This project builds a complete supervised machine-learning workflow for predicting the binary `diabetes` target from demographic, health-related, and lifestyle features. It covers data inspection, cleaning, feature engineering, preprocessing, training four classifiers, hyperparameter tuning, stratified cross-validation, feature-importance analysis, model evaluation, and saving a reusable scikit-learn pipeline with Joblib.

> **Important:** This is an educational ML project, not a medical diagnostic tool. Predictions must not be used for clinical decisions.

## Dataset

- Expected CSV: `diabetes_prediction_dataset.csv`
- Original size: **100,000 rows × 9 columns**
- Missing values found during initial inspection: **0**
- Duplicate rows detected: **3,854**
- Rows after duplicate removal: **96,146**
- Target: `diabetes` (`0` = No Diabetes, `1` = Diabetes)
- Target distribution after duplicate removal: 87,664 class 0 (about 91.18%) and 8,482 class 1 (about 8.82%).

### Features

`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`.

The target column is `diabetes`. The project creates two additional features:

- `age_squared = age ** 2`
- `bmi_glucose_interaction = bmi * blood_glucose_level`

The value `No Info` in `smoking_history` is treated as a category, not as a missing value.

## Project workflow

1. Load and inspect the CSV using pandas.
2. Check missing values, data types, duplicates, descriptive statistics, and target distribution.
3. Remove duplicate rows and trim whitespace in column names/string fields.
4. Engineer `age_squared` and `bmi_glucose_interaction`.
5. Split the data into training and test sets (80:20, `random_state=42`, stratified).
6. Build preprocessing with `ColumnTransformer`:
   - Numerical: median imputation and `StandardScaler`.
   - Categorical: most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`.
7. Train Logistic Regression, Decision Tree, Random Forest, and SVM.
8. Tune hyperparameters with `GridSearchCV`, using `StratifiedKFold` (3 folds) and F1 scoring.
9. Evaluate the tuned models on the held-out test set.
10. Analyse Random Forest feature importance.
11. Save the fitted preprocessor and Random Forest classifier together in a Joblib pipeline.

## Model results

Held-out test-set results:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9581** | **0.7713** | 0.7459 | **0.7584** | **0.9678** |
| Decision Tree | 0.9535 | 0.7319 | 0.7453 | 0.7385 | 0.8598 |
| SVM | 0.8871 | 0.4332 | **0.9080** | 0.5866 | 0.9657 |
| Logistic Regression | 0.8825 | 0.4206 | 0.8809 | 0.5694 | 0.9600 |

**Selected model:** Random Forest, based on the strongest overall test-set balance and the highest test accuracy, precision, F1 score, and ROC-AUC. SVM had the highest diabetes-class recall but substantially lower precision.

### Best cross-validation F1 scores

| Model | Best CV F1 |
|---|---:|
| Logistic Regression | 0.5773 |
| Decision Tree | 0.7297 |
| Random Forest | **0.7634** |
| SVM | 0.6009 |

### Random Forest feature importance

| Feature | Importance |
|---|---:|
| HbA1c level | 0.3192 |
| Blood glucose level | 0.1791 |
| BMI × glucose interaction | 0.1723 |
| Age | 0.0981 |
| Age squared | 0.0980 |
| BMI | 0.0719 |

These are model-specific impurity-based importance scores, not causal or clinical explanations.



## Installation

Use Python 3.12 (the notebook environment reported Python 3.12.10).

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the notebook

1. Place `diabetes_prediction_dataset.csv` in the dataset folder expected by the notebook, or update the CSV path in the data-loading cell.
2. Open `Task_03_Data_Analysis.ipynb` in Jupyter Notebook or JupyterLab.
3. Run the notebook cells in order.
4. The final saved pipeline is named `diabetes_prediction_model.pkl`.

The original notebook used a local Windows path. Update that path for your own machine rather than copying the original absolute path unchanged.

## Loading the saved pipeline

The model and preprocessing transformer were saved together as one scikit-learn `Pipeline`:

```python
import joblib

loaded_pipeline = joblib.load("diabetes_prediction_model.pkl")

# X_new must contain the original input columns plus the two engineered columns:
# age_squared and bmi_glucose_interaction.
predictions = loaded_pipeline.predict(X_new)
```

The complete pipeline expects the same input feature schema used during training. Feature engineering must therefore be applied before calling `predict`, unless you extend the pipeline to include those feature-generation steps.

## Limitations and future work

- The target classes are imbalanced.
- Results were evaluated on a held-out split from the same dataset; external validation was not reported.
- Impurity-based feature importance is model-specific and does not establish causation.
- Threshold adjustment, probability calibration, permutation importance/SHAP, external validation, and additional models could be explored.
- A Streamlit interface is an optional assignment bonus and is not included in this implementation.

## Assignment alignment

This project addresses the required parts of Devixo Solutions Task 03:

- **Part 1 – Data Preparation:** import, missing-value inspection/handling pipeline, duplicate removal, feature engineering, feature-importance-based analysis, and scaling.
- **Part 2 – Model Development:** four different classifiers.
- **Part 3 – Model Optimization:** hyperparameter tuning, cross-validation, and feature importance.
- **Part 4 – Save the Best Model:** complete pipeline saved using Joblib.
- **Part 5 – Project Documentation:** dataset, workflow, model selection, results, limitations, and future improvements.

## Environment versions recorded in the notebook

- Python 3.12.10
- pandas 3.1.1
- NumPy 2.5.5
- scikit-learn 1.9.1
- Matplotlib 3.11.2
- Seaborn 0.13.2


## Author Name

** Name:** Syeda Rania Fatima

**Organization:** Devixo Solutions

**Task:** Task 03 – Machine Learning Model Building and Comparison

**Dataset** Diabetes_prediction_dataset
https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset