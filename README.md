# Diabetes Prediction System

An end-to-end machine learning classification project for Shohojcoding MLB Batch-2.

**Author:** Md Sabbir Hossain  
**Instructor:** Md. Mahabub Hasan Mamun

> **Education-only disclaimer:** This project classifies a self-reported survey indicator. It is not a medical diagnosis tool, does not predict future diabetes onset, and must not be used for medical advice or treatment decisions.

## Dataset and target
- **Dataset:** CDC Diabetes Health Indicators, based on the 2015 Behavioral Risk Factor Surveillance System (BRFSS) survey.
- **Official source:** [UCI Machine Learning Repository, dataset 891](https://archive.ics.uci.edu/dataset/891).
- **Required file:** `diabetes_binary_health_indicators_BRFSS2015.csv` — the full binary file with 253,680 rows and 21 predictors. The balanced subset and three-class file were not used.
- **Target:** `Diabetes_binary` (0 = no diabetes; 1 = prediabetes or diabetes, as grouped in the binary file). This is a self-reported indicator, not a verified clinical diagnosis.
- **Class distribution:** 218,334 negatives (86.07%) and 35,346 positives (13.93%).

## Workflow and feature preparation
1. Inspect shape, data types, missing values, duplicates and valid ranges. The supplied file contains no missing values. All 24,206 duplicate-looking rows are retained because different respondents can report identical values; respondent IDs are unavailable.
2. Explore the data with eight plots and six written findings. Associations are not interpreted as causes.
3. Split the full dataset into 202,944 training and 50,736 test records using a stratified 80/20 split (`random_state=42`). Full-dataset EDA is descriptive; no predictors are dropped based on it.
4. Use independent scikit-learn `ColumnTransformer` and `Pipeline` instances for each classifier. Fit preprocessing on training folds only. Keep 14 binary features as 0/1 with most-frequent imputation; median-impute and standardize BMI, MentHlth and PhysHlth; one-hot encode GenHlth, Age, Education and Income with most-frequent imputation.
5. Choose one-hot ordinal encoding using training-only five-fold CV (ROC-AUC 0.8255 vs 0.8233 for scaled ordinal codes); the chosen representation has 49 transformed features.
6. Handle imbalance using class weights rather than resampling. Tune linear-model hyperparameters and choose the final classifier using training-only CV before evaluating the test set. No test-set threshold tuning is performed.

## Models trained
| Classifier | Settings |
|---|---|
| Logistic Regression | C = 0.01, max_iter = 1000, class_weight = balanced |
| Linear SVM (LinearSVC) | C = 0.01, max_iter = 5000, class_weight = balanced |
| Random Forest | 200 trees, max_depth = 12, min_samples_leaf = 20, class_weight = balanced_subsample |

The linear models' C values are selected using three-fold CV with positive-class F1 scoring. Random Forest uses fixed settings. All three are compared with five-fold stratified CV on the training data. The selected model is Logistic Regression (CV ROC-AUC 0.8255; SVM 0.8252; Random Forest 0.8244). These CV results guide selection, rather than serving as independent performance estimates.

## Final test results
Results below are taken from the submitted notebook's saved outputs (Section 5.2). Precision, recall and F1 refer to class 1; AP is Average Precision, not trapezoidal PR-AUC.

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (selected)** | 0.7298 | 0.3102 | 0.7676 | 0.4418 | 0.8214 | 0.3996 |
| Linear SVM | 0.7253 | 0.3073 | 0.7746 | 0.4401 | 0.8211 | 0.4005 |
| Random Forest | 0.7275 | 0.3079 | 0.7659 | 0.4392 | 0.8197 | 0.4141 |
| Majority baseline | 0.8607 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1393 |

The selected Logistic Regression model identifies 5,426 of 7,069 positive cases (TP), correctly identifies 31,600 negatives (TN), produces 12,067 false alarms (FP), and misses 1,643 positives (FN). The majority baseline has higher accuracy but zero positive recall. The trade-off is improved detection with frequent false alarms and modest precision.

## Main findings and responsible use
- Poor self-rated general health is associated with a 37.9% positive rate versus 2.5% for excellent health. High blood pressure is associated with a 24.4% rate versus 6.0% without high blood pressure.
- Positive rates generally increase with age, with a small decline in the 80+ group. The subgroup audit reports recall of 42.0% (18–44), 77.8% (45–69) and 81.6% (70+). The audit also examines Sex, Education and Income, with group support and false positive rates.
- The prediction demo uses the same fitted pipeline, accepts all 21 validated features and includes two hypothetical cases plus an invalid-input example. Its class-weighted probabilities are uncalibrated and must not be interpreted as personal diabetes risk.
- Limitations: self-reported, dated US survey data; no survey sampling weights; possible demographic bias; repeated response patterns with unknown respondent identity; prevalence shift and uncalibrated probabilities; no external clinical validation.

## How to run

### Locally
Use Python 3.10 or later (a compatible Python environment is required).
1. Obtain the exact full binary CSV specified above from a BRFSS 2015 dataset distribution and place it next to the notebook. The official UCI link is provided for attribution; the exact filename may be distributed separately. The original supplied CSV is not included in this repository.
2. Install dependencies and open the notebook:

```bash
python -m pip install -r requirements.txt
jupyter notebook Diabetes_Prediction_System.ipynb
```

3. Choose **Restart Kernel and Run All Cells**. Full training includes multiple cross-validation fits and may take several minutes or longer depending on CPU resources. No GPU is required.

### Kaggle
Upload `Diabetes_Prediction_System.ipynb`, add a dataset containing the exact full binary CSV as input, and select **Run All**. The notebook searches `/kaggle/input/` recursively and otherwise reads the file from the current directory.

## Repository files
- `Diabetes_Prediction_System.ipynb` — complete executed notebook, including plots, preprocessing, training, evaluation, fairness audit, prediction demo and conclusion.
- `summary.md` — concise one-page project summary.
- `requirements.txt` — Python dependencies (scikit-learn and pandas versions match the saved notebook environment).
- `README.md` — project documentation and instructions.
