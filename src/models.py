from typing import Dict
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier


def make_models(class_weight='balanced', n_jobs=-1, seed=42) -> Dict[str, Pipeline]:

    cw = None if class_weight == 'none' else 'balanced'

    return {
        'svm': Pipeline([('clf', LinearSVC(class_weight=cw, random_state=seed))]),
        'logreg': Pipeline([('clf', LogisticRegression(class_weight=cw, max_iter=2000, n_jobs=n_jobs, solver='saga', random_state=seed))]),
        # 'nb': Pipeline([('clf', MultinomialNB())]),
        'sgd': Pipeline([('clf', SGDClassifier(loss='log_loss', class_weight=cw, random_state=seed))]),
        'rf': Pipeline([('clf', RandomForestClassifier(n_estimators=400, n_jobs=n_jobs, random_state=seed, class_weight=cw if cw=='balanced' else None))]),
    }
