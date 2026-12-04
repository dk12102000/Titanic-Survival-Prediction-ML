"""Quick demo of the Titanic capstone: data facts -> model results -> predictions with the saved model.
Run:  python demo.py   (needs data_titanic.csv, results.json and titanic_model.joblib in the same folder;
                        run titanic_capstone.py first if results.json / titanic_model.joblib are missing)"""
import json
import joblib
import numpy as np
import pandas as pd

print('[1] DATA')
df = pd.read_csv('data_titanic.csv')
miss = df.isna().sum()
print(f'Passengers: {len(df)}   Columns: {df.shape[1]}')
print('Missing values:', miss[miss > 0].to_dict())
print(f'Survival rate: {df.Survived.mean():.1%}')
print('By sex   :', df.groupby('Sex').Survived.mean().round(3).to_dict())
print('By class :', df.groupby('Pclass').Survived.mean().round(3).to_dict())

print('\n[2] MODEL RESULTS (5-fold CV on training set)')
R = json.load(open('results.json'))
print(f"{'Model':<26}{'Accuracy':>9}{'ROC AUC':>9}")
for name, v in R['cv'].items():
    print(f"{name:<26}{v['acc'][0]:>9.3f}{v['auc'][0]:>9.3f}")
t = R['test'][R['final_model']]
print(f"\nFinal model: {R['final_model']}  (chosen by CV ROC AUC)")
print(f"Test set ({R['split']['test']} passengers): accuracy {t['acc']:.3f}, precision {t['prec']:.3f}, "
      f"recall {t['rec']:.3f}, F1 {t['f1']:.3f}, AUC {t['auc']:.3f}")

print('\n[3] PREDICTIONS WITH THE SAVED MODEL')
model = joblib.load('titanic_model.joblib')

def predict_survival(sex, pclass, age, sibsp, parch, fare, embarked, title, has_cabin=0):
    row = pd.DataFrame([{'Age': age, 'LogFare': np.log1p(fare), 'SibSp': sibsp, 'Parch': parch,
                         'FamilySize': sibsp + parch + 1, 'IsAlone': int(sibsp + parch == 0),
                         'HasCabin': has_cabin, 'Pclass': str(pclass), 'Sex': sex,
                         'Embarked': embarked, 'Title': title}])
    return float(model.predict_proba(row)[0, 1])

people = [('Woman, 1st class, age 30', ('female', 1, 30, 0, 0, 80, 'C', 'Mrs', 1)),
          ('Man, 3rd class, age 25, alone', ('male', 3, 25, 0, 0, 8, 'S', 'Mr', 0)),
          ('Boy, 2nd class, age 6, family', ('male', 2, 6, 1, 2, 30, 'S', 'Master', 0)),
          ('Man, 1st class, age 45', ('male', 1, 45, 0, 0, 60, 'S', 'Mr', 1))]
for label, args in people:
    p = predict_survival(*args)
    print(f"{label:<32} -> P(survive) = {p:5.1%}  -> {'SURVIVED' if p >= 0.5 else 'DID NOT SURVIVE'}")
