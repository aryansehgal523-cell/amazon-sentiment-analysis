import os
import json
import re
import pandas as pd
import numpy as np
from joblib import dump

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder
from sklearn.base import TransformerMixin, BaseEstimator

# Optional imports (may not be installed)
try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None

# Try sentence-transformers if available
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False

# Lightweight text cleaner using NLTK where available
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    nltk_available = True
except Exception:
    nltk_available = False

DATA_PATH = os.path.join('data', 'sample_reviews.csv')
SAVED_DIR = 'saved_models'
os.makedirs(SAVED_DIR, exist_ok=True)


class TextCleaner(TransformerMixin, BaseEstimator):
    def __init__(self, lower=True, remove_punct=True, lemmatize=True):
        self.lower = lower
        self.remove_punct = remove_punct
        self.lemmatize = lemmatize
        if nltk_available:
            try:
                self.stopwords = set(stopwords.words('english'))
            except Exception:
                self.stopwords = set()
            self.wnl = WordNetLemmatizer()
        else:
            self.stopwords = set()
            self.wnl = None

    def clean(self, text):
        if not isinstance(text, str):
            return ''
        s = text
        if self.lower:
            s = s.lower()
        s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
        s = re.sub(r'@[A-Za-z0-9_]+', ' ', s)
        if self.remove_punct:
            s = re.sub(r'[^a-z0-9\s]', ' ', s)
        tokens = s.split()
        tokens = [t for t in tokens if t not in self.stopwords and len(t) > 1]
        if self.lemmatize and self.wnl is not None:
            tokens = [self.wnl.lemmatize(t) for t in tokens]
        return ' '.join(tokens)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [self.clean(x) for x in X]


def evaluate_model(name, model, X_test, y_test_str, label_encoder=None):
    preds = model.predict(X_test)
    if label_encoder is not None:
        try:
            preds = label_encoder.inverse_transform(preds)
        except Exception:
            pass
    acc = accuracy_score(y_test_str, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test_str, preds, average='weighted', zero_division=0)
    return {'model': name, 'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'label'])
    return df


def main():
    print('Loading data...')
    df = load_data()
    X = df['text'].values
    y = df['label'].values

    if len(np.unique(y)) < 2:
        print('Need at least two classes in the dataset (got', np.unique(y), ')')
        return

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    n_samples = len(y)
    # Adjust test size for very small datasets
    test_size = 0.25
    if int(n_samples * test_size) < len(np.unique(y)):
        test_size = min(0.5, (len(np.unique(y)) + 1) / n_samples)
        print(f'Adjusted test_size to {test_size:.2f} to accommodate {len(np.unique(y))} classes')

    X_train, X_test, y_train_str, y_test_str = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    _, _, y_train_enc, y_test_enc = train_test_split(X, y_enc, test_size=test_size, random_state=42, stratify=y_enc)

    print(f'Train samples: {len(X_train)}, Test samples: {len(X_test)}')
    if n_samples < 200:
        print(f'Warning: only {n_samples} samples found. High accuracy (>93%) is unlikely with very small datasets. Provide more labeled data for reliable results.')

    # Determine CV folds based on minimum class count in training
    _, counts = np.unique(y_train_str, return_counts=True)
    min_count = counts.min()
    # If there are fewer than 2 samples in any class, we cannot use StratifiedKFold.
    # In that case skip GridSearchCV and fit default estimators to avoid errors on tiny datasets.
    if min_count < 2:
        cv_folds = None
        print(f'Not enough samples per class for cross-validation (min per class = {min_count});')
        print('Skipping GridSearchCV and using default estimator fits.')
    else:
        cv_folds = min(5, int(min_count))

    results = []
    trained_estimators = []

    # Option A: Sentence-BERT embeddings (if available and dataset is not tiny)
    if SBERT_AVAILABLE and n_samples >= 30:
        print('SentenceTransformer detected: using SBERT embeddings (all-MiniLM-L6-v2)')
        sbert = SentenceTransformer('all-MiniLM-L6-v2')
        X_train_emb = sbert.encode(list(X_train), convert_to_numpy=True)
        X_test_emb = sbert.encode(list(X_test), convert_to_numpy=True)

        # Logistic Regression with GridSearch
        pipe = Pipeline([('clf', LogisticRegression(max_iter=2000))])
        param_grid = {'clf__C': [0.01, 0.1, 1, 10], 'clf__class_weight': [None, 'balanced']}
        if cv_folds is not None:
            gs = GridSearchCV(pipe, param_grid, cv=StratifiedKFold(n_splits=cv_folds), scoring='f1_weighted', n_jobs=-1)
            print('Grid-searching LogisticRegression on SBERT embeddings...')
            gs.fit(X_train_emb, y_train_str)
            best_lr = gs.best_estimator_
        else:
            print('Fitting LogisticRegression(SBERT) with default params (no CV)')
            pipe.fit(X_train_emb, y_train_str)
            best_lr = pipe
        res = evaluate_model('LogisticRegression(SBERT)', best_lr, X_test_emb, y_test_str)
        print('Result:', res)
        results.append(res)
        trained_estimators.append(('LogisticRegression(SBERT)', best_lr))

        # LinearSVC
        pipe2 = Pipeline([('clf', LinearSVC(max_iter=10000))])
        param_grid2 = {'clf__C': [0.01, 0.1, 1, 10]}
        if cv_folds is not None:
            gs2 = GridSearchCV(pipe2, param_grid2, cv=StratifiedKFold(n_splits=cv_folds), scoring='f1_weighted', n_jobs=-1)
            print('Grid-searching LinearSVC on SBERT embeddings...')
            gs2.fit(X_train_emb, y_train_str)
            best_svc = gs2.best_estimator_
        else:
            print('Fitting LinearSVC(SBERT) with default params (no CV)')
            pipe2.fit(X_train_emb, y_train_str)
            best_svc = pipe2
        res = evaluate_model('LinearSVC(SBERT)', best_svc, X_test_emb, y_test_str)
        print('Result:', res)
        results.append(res)
        trained_estimators.append(('LinearSVC(SBERT)', best_svc))

    # Option B: TF-IDF with word+char n-grams and classical models
    print('Building TF-IDF feature union (word + char_wb)')
    word_tfidf = TfidfVectorizer(ngram_range=(1, 2), analyzer='word', max_features=20000)
    char_tfidf = TfidfVectorizer(ngram_range=(3, 5), analyzer='char_wb', max_features=10000)
    features = FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])

    # LogisticRegression pipeline
    pipe_lr = Pipeline([('clean', TextCleaner()), ('features', features), ('clf', LogisticRegression(max_iter=2000))])
    param_grid_lr = {'clf__C': [0.01, 0.1, 1, 10], 'clf__class_weight': [None, 'balanced']}
    print('Grid-searching LogisticRegression (TF-IDF)...')
    if cv_folds is not None:
        gs_lr = GridSearchCV(pipe_lr, param_grid_lr, cv=StratifiedKFold(n_splits=cv_folds), scoring='f1_weighted', n_jobs=-1)
        gs_lr.fit(X_train, y_train_str)
        best_lr_tfidf = gs_lr.best_estimator_
    else:
        print('Fitting LogisticRegression(TFIDF) with default params (no CV)')
        pipe_lr.fit(X_train, y_train_str)
        best_lr_tfidf = pipe_lr
    res = evaluate_model('LogisticRegression(TFIDF)', best_lr_tfidf, X_test, y_test_str)
    print('Result:', res)
    results.append(res)
    trained_estimators.append(('LogisticRegression(TFIDF)', best_lr_tfidf))

    # LinearSVC pipeline
    pipe_svc = Pipeline([('clean', TextCleaner()), ('features', features), ('clf', LinearSVC(max_iter=10000))])
    param_grid_svc = {'clf__C': [0.01, 0.1, 1, 10]}
    print('Grid-searching LinearSVC (TF-IDF)...')
    if cv_folds is not None:
        gs_svc = GridSearchCV(pipe_svc, param_grid_svc, cv=StratifiedKFold(n_splits=cv_folds), scoring='f1_weighted', n_jobs=-1)
        gs_svc.fit(X_train, y_train_str)
        best_svc_tfidf = gs_svc.best_estimator_
    else:
        print('Fitting LinearSVC(TFIDF) with default params (no CV)')
        pipe_svc.fit(X_train, y_train_str)
        best_svc_tfidf = pipe_svc
    res = evaluate_model('LinearSVC(TFIDF)', best_svc_tfidf, X_test, y_test_str)
    print('Result:', res)
    results.append(res)
    trained_estimators.append(('LinearSVC(TFIDF)', best_svc_tfidf))

    # MultinomialNB pipeline (fast)
    pipe_nb = Pipeline([('clean', TextCleaner()), ('features', features), ('clf', MultinomialNB())])
    print('Training MultinomialNB (TF-IDF)')
    pipe_nb.fit(X_train, y_train_str)
    res = evaluate_model('MultinomialNB(TFIDF)', pipe_nb, X_test, y_test_str)
    print('Result:', res)
    results.append(res)
    trained_estimators.append(('MultinomialNB(TFIDF)', pipe_nb))

    # Optionally XGBoost / LightGBM on TF-IDF numeric features
    try:
        X_train_vec = features.fit_transform(TextCleaner().transform(X_train))
        X_test_vec = features.transform(TextCleaner().transform(X_test))
        if xgb is not None:
            print('Training XGBoost on TF-IDF features')
            xclf = xgb.XGBClassifier(eval_metric='mlogloss', use_label_encoder=False)
            xclf.fit(X_train_vec, y_train_enc)
            res = evaluate_model('XGBoost(TFIDF)', xclf, X_test_vec, y_test_str, label_encoder=le)
            print('Result:', res)
            results.append(res)
            trained_estimators.append(('XGBoost(TFIDF)', xclf))
        if lgb is not None:
            print('Training LightGBM on TF-IDF features')
            lclf = lgb.LGBMClassifier()
            lclf.fit(X_train_vec, y_train_enc)
            res = evaluate_model('LightGBM(TFIDF)', lclf, X_test_vec, y_test_str, label_encoder=le)
            print('Result:', res)
            results.append(res)
            trained_estimators.append(('LightGBM(TFIDF)', lclf))
    except Exception as e:
        print('Skipping XGBoost/LightGBM on TF-IDF due to error:', e)

    # pick best by f1
    best = max(results, key=lambda r: r['f1'])
    best_name = best['model']
    print('Best model:', best_name)

    # find corresponding estimator
    best_estimator = None
    for name, est in trained_estimators:
        if name == best_name:
            best_estimator = est
            break

    # Save best estimator and label encoder and metrics
    if best_estimator is not None:
        dump(best_estimator, os.path.join(SAVED_DIR, 'best_model.joblib'))
    dump(le, os.path.join(SAVED_DIR, 'label_encoder.joblib'))
    with open(os.path.join(SAVED_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'results': results, 'best': best_name}, f, indent=2)

    print('Saved best model and metrics to', SAVED_DIR)


if __name__ == '__main__':
    main()
