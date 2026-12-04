"""
AI Capstone Project - Titanic survival prediction (CRISP-DM)
Data: data_titanic.csv (raw, 891 passengers) and data_titanic_2.csv (cleaned/encoded, 889 passengers)
Run:  python titanic_capstone.py   (put the two CSV files in the same folder)
Outputs: fig1..fig4 (PNG), results.json, titanic_model.joblib
"""
import json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
SEED = 42
R = {}                                   # all results are stored here (-> results.json)

# ------------------------------------------------------------------ 1. DATA UNDERSTANDING
df = pd.read_csv('data_titanic.csv')
R['shape'] = list(df.shape)
R['missing'] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
R['survival_rate'] = round(df.Survived.mean(), 4)
R['n_survived'] = int(df.Survived.sum())
R['by_sex'] = df.groupby('Sex').Survived.agg(['mean', 'count']).round(4).to_dict('index')
R['by_class'] = df.groupby('Pclass').Survived.agg(['mean', 'count']).round(4).to_dict('index')
R['by_embarked'] = df.groupby('Embarked').Survived.agg(['mean', 'count']).round(4).to_dict('index')
R['sex_class'] = df.pivot_table(index='Sex', columns='Pclass', values='Survived', aggfunc='mean').round(3).to_dict('index')
df['AgeGroup'] = pd.cut(df.Age, [0, 12, 18, 35, 60, 100], labels=['0-12', '13-18', '19-35', '36-60', '60+'])
R['by_agegroup'] = df.groupby('AgeGroup', observed=True).Survived.agg(['mean', 'count']).round(4).to_dict('index')
df['FamilySize'] = df.SibSp + df.Parch + 1
R['by_family'] = df.groupby('FamilySize').Survived.agg(['mean', 'count']).round(4).to_dict('index')
R['fare_by_class'] = df.groupby('Pclass').Fare.median().round(2).to_dict()
R['age_stats'] = df.Age.describe().round(2).to_dict()
R['fare_zero'] = int((df.Fare == 0).sum())

fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for a, (col, title) in zip(ax.flat[:3], [('Sex', 'Sex'), ('Pclass', 'Passenger class'), ('Embarked', 'Port of embarkation')]):
    g = df.groupby(col).Survived.mean()
    a.bar(g.index.astype(str), g.values, color='#2E75B6'); a.set_ylim(0, 1); a.set_title('Survival rate by ' + title.lower())
    a.set_ylabel('Survival rate')
    for i, v in enumerate(g.values): a.text(i, v + 0.02, f'{v:.0%}', ha='center')
a = ax[1, 0]
a.hist([df[df.Survived == 0].Age.dropna(), df[df.Survived == 1].Age.dropna()], bins=16, stacked=True,
       color=['#C00000', '#2E75B6'], label=['Died', 'Survived']); a.set_title('Age distribution'); a.set_xlabel('Age'); a.legend()
a = ax[1, 1]
g = df.groupby('FamilySize').Survived.mean(); a.bar(g.index.astype(str), g.values, color='#2E75B6'); a.set_ylim(0, 1)
a.set_title('Survival rate by family size'); a.set_xlabel('Family size (SibSp + Parch + 1)')
a = ax[1, 2]
sc = df.pivot_table(index='Sex', columns='Pclass', values='Survived', aggfunc='mean')
a.imshow(sc.values, cmap='Blues', vmin=0, vmax=1); a.set_xticks(range(3)); a.set_xticklabels(sc.columns); a.set_yticks(range(2)); a.set_yticklabels(sc.index)
for i in range(2):
    for j in range(3): a.text(j, i, f'{sc.values[i, j]:.0%}', ha='center', va='center', color='white' if sc.values[i, j] > 0.6 else 'black')
a.set_title('Survival rate: sex x class'); a.set_xlabel('Pclass')
plt.tight_layout(); plt.savefig('fig1_eda.png', dpi=160); plt.close()

# ------------------------------------------------------------------ 2. DATA PREPARATION
def engineer(d):
    d = d.copy()
    t = d.Name.str.extract(r' ([A-Za-z]+)\.', expand=False)
    t = t.replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
    d['Title'] = t.where(t.isin(['Mr', 'Mrs', 'Miss', 'Master']), 'Rare')
    d['FamilySize'] = d.SibSp + d.Parch + 1
    d['IsAlone'] = (d.FamilySize == 1).astype(int)
    d['HasCabin'] = d.Cabin.notna().astype(int)
    d['LogFare'] = np.log1p(d.Fare)
    d['Embarked'] = d.Embarked.fillna('S')          # 2 missing values -> most frequent port
    return d
raw = pd.read_csv('data_titanic.csv')
data = engineer(raw)
R['title_counts'] = data.Title.value_counts().to_dict()
R['title_survival'] = data.groupby('Title').Survived.mean().round(3).to_dict()
R['hascabin_survival'] = data.groupby('HasCabin').Survived.mean().round(3).to_dict()
R['alone_survival'] = data.groupby('IsAlone').Survived.mean().round(3).to_dict()
num = ['Age', 'LogFare', 'SibSp', 'Parch', 'FamilySize']
binf = ['IsAlone', 'HasCabin']
cat = ['Pclass', 'Sex', 'Embarked', 'Title']
feats = num + binf + cat
X, y = data[feats].copy(), data.Survived
X['Pclass'] = X.Pclass.astype(str)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
R['split'] = {'train': len(Xtr), 'test': len(Xte), 'train_rate': round(ytr.mean(), 4), 'test_rate': round(yte.mean(), 4)}

def make_pre(scale):
    n = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True))] + ([('sc', StandardScaler())] if scale else []))
    return ColumnTransformer([('num', n, num), ('bin', 'passthrough', binf),
                              ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])

# ------------------------------------------------------------------ 3. MODELLING
models = {
    'Majority baseline': (DummyClassifier(strategy='most_frequent'), False),
    'Logistic regression': (LogisticRegression(max_iter=2000), True),
    'KNN (k=7)': (KNeighborsClassifier(n_neighbors=7), True),
    'SVM (RBF)': (SVC(probability=True, random_state=SEED), True),
    'Decision tree (depth 4)': (DecisionTreeClassifier(max_depth=4, random_state=SEED), False),
    'Random forest': (RandomForestClassifier(n_estimators=300, random_state=SEED), False),
    'Gradient boosting': (GradientBoostingClassifier(random_state=SEED), False),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scoring = {'acc': 'accuracy', 'prec': 'precision', 'rec': 'recall', 'f1': 'f1', 'auc': 'roc_auc'}
cvres = {}
for name, (m, sc_) in models.items():
    s = cross_validate(Pipeline([('pre', make_pre(sc_)), ('m', m)]), Xtr, ytr, cv=cv, scoring=scoring)
    cvres[name] = {k: [round(s['test_' + k].mean(), 4), round(s['test_' + k].std(), 4)] for k in scoring}
R['cv'] = cvres

grids = {
    'Logistic regression': (LogisticRegression(max_iter=2000), True, {'m__C': [0.03, 0.1, 0.3, 1, 3, 10]}),
    'Random forest': (RandomForestClassifier(n_estimators=300, random_state=SEED), False,
                      {'m__max_depth': [4, 6, 8, None], 'm__min_samples_leaf': [1, 3, 5], 'm__max_features': ['sqrt', 0.5]}),
    'Gradient boosting': (GradientBoostingClassifier(random_state=SEED), False,
                          {'m__n_estimators': [100, 200], 'm__learning_rate': [0.03, 0.1], 'm__max_depth': [2, 3]}),
}
tuned, best_est = {}, {}
for name, (m, sc_, g) in grids.items():
    gs = GridSearchCV(Pipeline([('pre', make_pre(sc_)), ('m', m)]), g, cv=cv, scoring='roc_auc', n_jobs=-1).fit(Xtr, ytr)
    acc = cross_validate(gs.best_estimator_, Xtr, ytr, cv=cv, scoring='accuracy')['test_score']
    tuned[name] = {'params': {k.replace('m__', ''): v for k, v in gs.best_params_.items()},
                   'cv_auc': round(gs.best_score_, 4), 'cv_acc': [round(acc.mean(), 4), round(acc.std(), 4)]}
    best_est[name] = gs.best_estimator_
R['tuned'] = tuned

# ------------------------------------------------------------------ 4. EVALUATION (hold-out test set, used once)
def metrics(est, Xa, ya):
    p = est.predict(Xa); pr = est.predict_proba(Xa)[:, 1]
    tn, fp, fn, tp = confusion_matrix(ya, p).ravel()
    return {'acc': round(accuracy_score(ya, p), 4), 'prec': round(precision_score(ya, p), 4), 'rec': round(recall_score(ya, p), 4),
            'f1': round(f1_score(ya, p), 4), 'auc': round(roc_auc_score(ya, pr), 4), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
test = {n: metrics(e, Xte, yte) for n, e in best_est.items()}
base = Pipeline([('pre', make_pre(False)), ('m', DummyClassifier(strategy='most_frequent'))]).fit(Xtr, ytr)
test['Majority baseline'] = {'acc': round(accuracy_score(yte, base.predict(Xte)), 4)}
rule = (Xte.Sex == 'female').astype(int)
test['Rule: women survive'] = {'acc': round(accuracy_score(yte, rule), 4), 'prec': round(precision_score(yte, rule), 4),
                               'rec': round(recall_score(yte, rule), 4), 'f1': round(f1_score(yte, rule), 4)}
R['test'] = test
final_name = max(tuned, key=lambda k: tuned[k]['cv_auc'])
final = best_est[final_name]
R['final_model'] = final_name
pred = final.predict(Xte)

err = Xte.copy(); err['y'] = yte; err['pred'] = pred; err['wrong'] = (err.y != err.pred)
R['err_by_sex'] = err.groupby('Sex').wrong.mean().round(3).to_dict()
R['err_by_class'] = err.groupby('Pclass').wrong.mean().round(3).to_dict()
R['err_by_title'] = err.groupby('Title').wrong.agg(['mean', 'count']).round(3).to_dict('index')

pi = permutation_importance(final, Xte, yte, n_repeats=30, random_state=SEED, scoring='roc_auc')
imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
R['importance'] = {k: [round(v, 4), round(pi.importances_std[feats.index(k)], 4)] for k, v in imp.items()}

names = [n for n in cvres if n != 'Majority baseline']
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, k, t in zip(ax, ['acc', 'auc'], ['Accuracy', 'ROC AUC']):
    a.barh(names, [cvres[n][k][0] for n in names], xerr=[cvres[n][k][1] for n in names], color='#2E75B6', capsize=3)
    if k == 'acc': a.axvline(cvres['Majority baseline'][k][0], color='#C00000', ls='--', label='majority baseline')
    a.set_title('5-fold CV ' + t + ' (training set)'); a.set_xlim(0.5, 1.0); a.invert_yaxis()
ax[0].legend(loc='lower right', fontsize=8)
plt.tight_layout(); plt.savefig('fig2_models.png', dpi=160); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
cm = confusion_matrix(yte, pred); ax[0].imshow(cm, cmap='Blues')
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(['Died', 'Survived']); ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(['Died', 'Survived'])
ax[0].set_xlabel('Predicted'); ax[0].set_ylabel('Actual'); ax[0].set_title(f'Confusion matrix ({final_name})', fontsize=10)
for i in range(2):
    for j in range(2): ax[0].text(j, i, cm[i, j], ha='center', va='center', fontsize=16, color='white' if cm[i, j] > cm.max() / 2 else 'black')
for n, e in best_est.items():
    fpr, tpr, _ = roc_curve(yte, e.predict_proba(Xte)[:, 1]); ax[1].plot(fpr, tpr, label=f'{n} (AUC {test[n]["auc"]:.3f})')
ax[1].plot([0, 1], [0, 1], 'k--', lw=1); ax[1].set_xlabel('False positive rate'); ax[1].set_ylabel('True positive rate')
ax[1].set_title('ROC curves on the test set', fontsize=10); ax[1].legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig('fig3_eval.png', dpi=160); plt.close()

fig, a = plt.subplots(figsize=(7, 3.8))
a.barh(imp.index[::-1], imp.values[::-1], xerr=pi.importances_std[[feats.index(k) for k in imp.index]][::-1], color='#2E75B6', capsize=2)
a.set_xlabel('Drop in ROC AUC when the feature is shuffled'); a.set_title(f'Permutation importance ({final_name})', fontsize=10)
plt.tight_layout(); plt.savefig('fig4_importance.png', dpi=160); plt.close()

# ------------------------------------------------------------------ 5. CROSS-CHECK with the provided pre-processed file
d2 = pd.read_csv('data_titanic_2.csv')
y2, X2 = d2.Survived, d2.drop(columns='Survived').astype(float)
X2tr, X2te, y2tr, y2te = train_test_split(X2, y2, test_size=0.2, stratify=y2, random_state=SEED)
chk = {}
for n, m in [('Logistic regression', Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(max_iter=2000))])),
             ('Random forest', RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED)),
             ('Gradient boosting', GradientBoostingClassifier(random_state=SEED))]:
    c = cross_validate(m, X2tr, y2tr, cv=cv, scoring={'acc': 'accuracy', 'auc': 'roc_auc'})
    m.fit(X2tr, y2tr)
    chk[n] = {'cv_acc': round(c['test_acc'].mean(), 4), 'cv_auc': round(c['test_auc'].mean(), 4),
              'test_acc': round(accuracy_score(y2te, m.predict(X2te)), 4), 'test_auc': round(roc_auc_score(y2te, m.predict_proba(X2te)[:, 1]), 4)}
R['check_file'] = {'shape': list(d2.shape), 'columns': list(d2.columns), 'results': chk}

# ------------------------------------------------------------------ 6. DEPLOYMENT
final.fit(X, y)                                           # refit on all 891 passengers
joblib.dump(final, 'titanic_model.joblib')
def predict_survival(sex, pclass, age, sibsp, parch, fare, embarked, title, has_cabin=0):
    row = pd.DataFrame([{'Age': age, 'LogFare': np.log1p(fare), 'SibSp': sibsp, 'Parch': parch, 'FamilySize': sibsp + parch + 1,
                         'IsAlone': int(sibsp + parch == 0), 'HasCabin': has_cabin, 'Pclass': str(pclass), 'Sex': sex,
                         'Embarked': embarked, 'Title': title}])[feats]
    return float(final.predict_proba(row)[0, 1])
examples = [('Woman, 1st class, age 30', predict_survival('female', 1, 30, 0, 0, 80, 'C', 'Mrs', 1)),
            ('Man, 3rd class, age 25, alone', predict_survival('male', 3, 25, 0, 0, 8, 'S', 'Mr')),
            ('Boy, 2nd class, age 6, with family', predict_survival('male', 2, 6, 1, 2, 30, 'S', 'Master')),
            ('Man, 1st class, age 45', predict_survival('male', 1, 45, 0, 0, 60, 'S', 'Mr', 1))]
R['examples'] = [(a, round(b, 3)) for a, b in examples]

json.dump(R, open('results.json', 'w'), indent=1, default=str)
print('final model:', final_name)
print(json.dumps({k: R[k] for k in ['cv', 'tuned', 'test', 'check_file', 'importance', 'examples']}, indent=1, default=str))
