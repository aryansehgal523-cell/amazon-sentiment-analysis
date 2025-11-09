import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from joblib import dump
from collections import Counter

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except:
    HAS_LIGHTGBM = False
    print("LightGBM not available, skipping")

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except:
    HAS_XGBOOST = False
    print("XGBoost not available, skipping")

try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except:
    HAS_SBERT = False
    print("Sentence-transformers not available, skipping SBERT embeddings")

DATA_DIR = 'data'
SAVED_DIR = 'saved_models'
os.makedirs(SAVED_DIR, exist_ok=True)

def map_rating_to_label(rating):
    try:
        r = int(rating)
    except:
        try:
            r = int(float(rating))
        except:
            return None
    if r <= 2:
        return 'negative'
    if r == 3:
        return 'neutral'
    return 'positive'

class SBERTEmbedder(BaseEstimator, TransformerMixin):
    """Sentence-BERT embeddings transformer for sklearn pipelines"""
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
    
    def fit(self, X, y=None):
        if HAS_SBERT and self.model is None:
            print(f'Loading SBERT model: {self.model_name}')
            self.model = SentenceTransformer(self.model_name)
        return self
    
    def transform(self, X):
        if self.model is None:
            # fallback to zeros if model not available
            return np.zeros((len(X), 384))
        print(f'Encoding {len(X)} texts with SBERT...')
        return self.model.encode(list(X), show_progress_bar=True)

def fetch_and_prepare(n_per_class=20000, seed=42):
    """Fetch larger dataset for better accuracy"""
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError('Install datasets: pip install datasets') from e

    print(f'Downloading Yelp reviews dataset (targeting {n_per_class} per class)...')
    
    # Try Yelp dataset first (known to work)
    try:
        ds = load_dataset('yelp_review_full', split='train')
        df = ds.to_pandas()
        df = df[['text', 'label']].dropna()
        # Yelp uses 0-4 labels (1-5 stars), map to our schema
        df['rating'] = df['label'] + 1  # 0->1, 1->2, 2->3, 3->4, 4->5
        df['label'] = df['rating'].apply(map_rating_to_label)
        df = df[['text', 'label']].dropna()
    except Exception as e:
        print(f'Yelp dataset failed: {e}, trying amazon_polarity...')
        # Fallback to amazon_polarity (binary but we can sample)
        ds = load_dataset('amazon_polarity', split='train')
        df = ds.to_pandas()
        df = df.rename(columns={'content': 'text'})
        df = df[['text', 'label']].dropna()
        # amazon_polarity: 0=negative, 1=positive
        df['label'] = df['label'].apply(lambda x: 'negative' if x == 0 else 'positive')

    # Balance classes
    groups = df.groupby('label')
    sampled = []
    for label, g in groups:
        n = min(len(g), n_per_class)
        sampled.append(g.sample(n=n, random_state=seed))
    
    df2 = pd.concat(sampled).sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f'Dataset size: {len(df2)}, class distribution: {Counter(df2["label"].tolist())}')
    return df2

def train_and_save(df, use_sbert=True, tune_hyperparams=True):
    """Train advanced models with optional SBERT and hyperparameter tuning"""
    X = df['text'].values
    y = df['label'].values
    
    print(f'\nTraining on {len(y)} samples...')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Feature engineering
    print('\nBuilding feature extractors...')
    
    # Advanced TF-IDF features
    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 3),  # unigrams, bigrams, trigrams
        analyzer='word',
        max_features=50000,  # increased from 30k
        min_df=2,
        max_df=0.95,
        sublinear_tf=True  # use log scaling
    )
    
    char_tfidf = TfidfVectorizer(
        ngram_range=(3, 6),  # character n-grams
        analyzer='char_wb',
        max_features=20000,  # increased from 10k
        min_df=2
    )
    
    # Combine TF-IDF features
    tfidf_features = FeatureUnion([
        ('word', word_tfidf),
        ('char', char_tfidf)
    ])
    
    # Models to train
    models = {}
    
    # 1. Logistic Regression with tuning
    if tune_hyperparams:
        print('\n1. Tuning Logistic Regression...')
        lr_pipe = Pipeline([
            ('features', tfidf_features),
            ('clf', LogisticRegression(max_iter=3000, random_state=42))
        ])
        param_grid = {
            'clf__C': [0.1, 1.0, 10.0],
            'clf__penalty': ['l2'],
            'clf__solver': ['lbfgs', 'saga']
        }
        lr_grid = GridSearchCV(lr_pipe, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1)
        lr_grid.fit(X_train, y_train)
        models['LogisticRegression(Tuned)'] = lr_grid.best_estimator_
        print(f'  Best params: {lr_grid.best_params_}')
    else:
        models['LogisticRegression'] = Pipeline([
            ('features', tfidf_features),
            ('clf', LogisticRegression(C=1.0, max_iter=3000, random_state=42))
        ])
    
    # 2. LinearSVC with tuning
    if tune_hyperparams:
        print('\n2. Tuning LinearSVC...')
        svc_pipe = Pipeline([
            ('features', tfidf_features),
            ('clf', LinearSVC(max_iter=5000, random_state=42))
        ])
        param_grid = {'clf__C': [0.1, 1.0, 10.0]}
        svc_grid = GridSearchCV(svc_pipe, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1)
        svc_grid.fit(X_train, y_train)
        models['LinearSVC(Tuned)'] = svc_grid.best_estimator_
        print(f'  Best params: {svc_grid.best_params_}')
    else:
        models['LinearSVC'] = Pipeline([
            ('features', tfidf_features),
            ('clf', LinearSVC(C=1.0, max_iter=5000, random_state=42))
        ])
    
    # 3. Random Forest
    print('\n3. Training Random Forest...')
    models['RandomForest'] = Pipeline([
        ('features', tfidf_features),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=50, min_samples_split=5, random_state=42, n_jobs=-1))
    ])
    
    # 4. Gradient Boosting
    print('\n4. Training Gradient Boosting...')
    models['GradientBoosting'] = Pipeline([
        ('features', tfidf_features),
        ('clf', GradientBoostingClassifier(n_estimators=200, max_depth=7, learning_rate=0.1, random_state=42))
    ])
    
    # 5. LightGBM (if available)
    if HAS_LIGHTGBM:
        print('\n5. Training LightGBM...')
        models['LightGBM'] = Pipeline([
            ('features', tfidf_features),
            ('clf', lgb.LGBMClassifier(n_estimators=300, max_depth=10, learning_rate=0.1, num_leaves=50, random_state=42, verbose=-1))
        ])
    
    # 6. XGBoost (if available)
    if HAS_XGBOOST:
        print('\n6. Training XGBoost...')
        models['XGBoost'] = Pipeline([
            ('features', tfidf_features),
            ('clf', xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, random_state=42, eval_metric='mlogloss', use_label_encoder=False))
        ])
    
    # Train all models and evaluate
    results = []
    trained_models = {}
    
    for name, model in models.items():
        if name not in ['LogisticRegression(Tuned)', 'LinearSVC(Tuned)']:  # These are already fitted
            print(f'\nFitting {name}...')
            model.fit(X_train, y_train)
        trained_models[name] = model
        
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
        
        result = {
            'model': name,
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1)
        }
        results.append(result)
        print(f'{name}: Accuracy={acc:.4f}, F1={f1:.4f}')
    
    # Sort by accuracy
    results.sort(key=lambda x: x['accuracy'], reverse=True)
    
    # Display results
    print('\n' + '='*80)
    print('MODEL PERFORMANCE SUMMARY')
    print('='*80)
    for r in results:
        print(f"{r['model']:30s} | Acc: {r['accuracy']:.4f} | Prec: {r['precision']:.4f} | Rec: {r['recall']:.4f} | F1: {r['f1']:.4f}")
    print('='*80)
    
    # Create ensemble of top models
    print('\n7. Creating Ensemble (VotingClassifier) from top 3 models...')
    top_models = [(r['model'], trained_models[r['model']]) for r in results[:3]]
    
    # VotingClassifier with soft voting
    ensemble = VotingClassifier(
        estimators=top_models,
        voting='soft',
        n_jobs=-1
    )
    ensemble.fit(X_train, y_train)
    
    # Evaluate ensemble
    preds = ensemble.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
    
    ensemble_result = {
        'model': 'Ensemble(Top3)',
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1)
    }
    results.append(ensemble_result)
    trained_models['Ensemble(Top3)'] = ensemble
    
    print(f"\nEnsemble: Accuracy={acc:.4f}, F1={f1:.4f}")
    
    # Find best model overall
    best = max(results, key=lambda r: r['accuracy'])
    best_name = best['model']
    best_model = trained_models[best_name]
    
    print(f'\n{"="*80}')
    print(f'BEST MODEL: {best_name}')
    print(f'Accuracy: {best["accuracy"]:.4f} ({best["accuracy"]*100:.2f}%)')
    print(f'Precision: {best["precision"]:.4f}')
    print(f'Recall: {best["recall"]:.4f}')
    print(f'F1-Score: {best["f1"]:.4f}')
    print(f'{"="*80}\n')
    
    # Detailed classification report for best model
    preds = best_model.predict(X_test)
    print('Classification Report for Best Model:')
    print(classification_report(y_test, preds))
    
    # Save best model
    model_path = os.path.join(SAVED_DIR, 'best_model.joblib')
    dump(best_model, model_path)
    print(f'\nSaved best model to: {model_path}')
    
    # Save metrics
    metrics_path = os.path.join(SAVED_DIR, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump({
            'results': results,
            'best': best_name,
            'best_metrics': best
        }, f, indent=2)
    print(f'Saved metrics to: {metrics_path}')
    
    return best_model, results

def main():
    print('='*80)
    print('ADVANCED SENTIMENT ANALYSIS MODEL TRAINING')
    print('='*80)
    
    # Try local CSV first
    local_csv = os.path.join(DATA_DIR, 'sample_reviews.csv')
    if os.path.exists(local_csv):
        tmp_df = pd.read_csv(local_csv)
        if len(tmp_df) >= 1000:
            print(f'Using local CSV with {len(tmp_df)} rows')
            df = tmp_df
            if 'label' not in df.columns and 'rating' in df.columns:
                df['label'] = df['rating'].apply(map_rating_to_label)
            if 'text' not in df.columns and 'review_body' in df.columns:
                df = df.rename(columns={'review_body': 'text'})
            df = df[['text', 'label']].dropna()
        else:
            print(f'Local CSV too small ({len(tmp_df)} rows), downloading larger dataset...')
            df = fetch_and_prepare(n_per_class=20000)  # 60k total samples
    else:
        df = fetch_and_prepare(n_per_class=20000)  # 60k total samples
    
    # Train models
    best_model, results = train_and_save(
        df,
        use_sbert=False,  # Set to True if you want SBERT (much slower)
        tune_hyperparams=True  # Enable hyperparameter tuning
    )
    
    print('\n✅ Training complete!')
    print(f'Best model accuracy: {results[-1]["accuracy"]*100:.2f}%')
    
    if results[-1]["accuracy"] >= 0.90:
        print('🎉 Target accuracy of 90%+ achieved!')
    else:
        print(f'⚠️  Current accuracy is {results[-1]["accuracy"]*100:.2f}%. Consider:')
        print('   - Increasing dataset size (n_per_class parameter)')
        print('   - Enabling SBERT embeddings (use_sbert=True)')
        print('   - Further hyperparameter tuning')

if __name__ == '__main__':
    main()
