# Titanic Survival Prediction Using Machine Learning

AI Capstone Project - Samsung Innovation Campus (SIC), Artificial Intelligence Course

**Author:** Dinesh Kumar | **SIC ID:** SIC35252 | **Batch 6** | **Faculty:** Ms. Monika Bhardwaj

## Problem
Can the recorded information about a Titanic passenger (sex, age, class, family, fare, ...) be used to
find the factors behind survival and to predict whether the passenger survived? (Binary classification.)

## Data (provided with the course)
| File | Content |
|---|---|
| `data_titanic.csv` | 891 passengers, 12 columns (raw data) |
| `data_titanic_2.csv` | 889 passengers, 9 columns (cleaned and encoded version, used as a cross-check) |

## Method (CRISP-DM)
1. **Problem definition** with design thinking (problem statement, persona, hypotheses)
2. **Data understanding:** exploration, missing values (Age 177, Cabin 687, Embarked 2)
3. **Data preparation:** Title, FamilySize, IsAlone, HasCabin, LogFare; imputation and encoding inside a scikit-learn Pipeline (no data leakage)
4. **Modelling:** 7 models compared with stratified 5-fold cross-validation, 3 tuned with grid search
5. **Evaluation:** one hold-out test set (179 passengers), confusion matrix, ROC, error analysis, feature importance
6. **Deployment:** saved pipeline `titanic_model.joblib` and a `predict_survival` function

## Main results
* Survival: women 74.2%, men 18.9%; 1st class 63.0%, 2nd 47.3%, 3rd 24.2%.
* Final model (selected by cross-validated ROC AUC): **gradient boosting**.
* Test set: accuracy **79.3%**, precision 74.2%, recall 71.0%, F1 72.6%, ROC AUC 0.829.
* Baselines on the test set: majority class 61.5%, simple rule "women survive" 77.7%.
* The three tuned models (79.3% to 81.6% test accuracy) cannot be separated reliably on a 179-passenger test set (about +/- 3 points of noise).

## How to run
```bash
pip install -r requirements.txt
python titanic_capstone.py     # full analysis: figures, results.json, titanic_model.joblib 
python demo.py                 # short demo: data facts, model results, predictions for 4 example passengers
```
The program uses a fixed random seed (42), so the numbers are reproducible. It was run with Python 3, scikit-learn 1.9.1,
pandas 3.0 and NumPy 2.5; other library versions can give slightly different numbers.

## Files
| File / folder | Content |
|---|---|
| `titanic_capstone.py` | Complete analysis program |
| `demo.py` | Short demo program (used in the demo video) |
| `titanic_model.joblib` | Trained final pipeline (refitted on all 891 passengers) |
| `results.json` | All numerical results of the analysis |
| `figures/` | EDA, model comparison, evaluation and feature importance figures |
| `data_titanic.csv`, `data_titanic_2.csv` | Provided data files |

## Limitations and ethics
Historical data from 1912 and a small sample (891 passengers). The model shows patterns of one disaster
(sex and class mattered); it is a learning project and must not be used to make decisions about real people.
Associations in the data are not proof of cause.
