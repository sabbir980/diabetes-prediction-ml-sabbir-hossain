# Diabetes Prediction System — One-Page Summary

**Author:** Md Sabbir Hossain · Shohojcoding MLB Batch-2  
**Instructor:** Md. Mahabub Hasan Mamun

**Problem and dataset.** Classify `Diabetes_binary` (0 = no diabetes; 1 = prediabetes/diabetes) from 21 health and lifestyle survey features. The full CDC BRFSS 2015 binary file contains 253,680 records, including 35,346 positives (13.93%). Source: [UCI dataset 891](https://archive.ics.uci.edu/dataset/891). No missing values were found; 24,206 duplicate-looking rows were retained because respondent identities are unavailable.

**Preprocessing and models.** Use a stratified 80/20 train/test split (202,944/50,736, seed 42). Training-only pipelines retain binary features, median-impute and standardize numeric features, and one-hot encode ordinal features (selected using five-fold CV). Train Logistic Regression, Linear SVM and Random Forest with class weighting. Tune the linear models using training-only three-fold CV and select the best classifier by five-fold training CV ROC-AUC.

**Selected model: Logistic Regression** (CV ROC-AUC = 0.8255). Final test results:

| Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | AP |
|---:|---:|---:|---:|---:|---:|
| 0.7298 | 0.3102 | 0.7676 | 0.4418 | 0.8214 | 0.3996 |

AP = Average Precision. The majority baseline achieves 86.07% accuracy but zero positive recall.

**Three major findings**
1. Self-rated poor general health is associated with a 37.9% positive rate, versus 2.5% for excellent health.
2. Positive rates generally rise with age; high blood pressure is associated with a 24.4% positive rate, versus 6.0% without it. These are associations, not causes.
3. The selected model identifies 5,426 positives but produces 12,067 false positives. Its 76.76% recall comes with only 31.02% precision, illustrating why accuracy alone is insufficient.

**Key limitation.** Self-reported 2015 US survey data have no external clinical validation and show uneven subgroup performance: recall is approximately 42.0% for ages 18–44 versus 81.6% for ages 70+. Probability calibration has not been established.

**Responsible use:** This educational classifier is not a clinical diagnosis or future-risk prediction tool and must not be used for medical decisions.
