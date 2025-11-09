import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from joblib import dump
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except:
    HAS_LIGHTGBM = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except:
    HAS_XGBOOST = False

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

def fetch_dataset(n_per_class=10000):
    """Fast dataset fetch with balanced classes"""
    from datasets import load_dataset
    
    print(f'Downloading Yelp dataset ({n_per_class} samples per class)...')
    ds = load_dataset('yelp_review_full', split='train', streaming=False)
    df = ds.to_pandas()
    df = df[['text', 'label']].dropna()
    df['rating'] = df['label'] + 1
    df['label'] = df['rating'].apply(map_rating_to_label)
    df = df[['text', 'label']].dropna()
    
    # Quick balanced sampling
    sampled = []
    for label in ['negative', 'neutral', 'positive']:
        group = df[df['label'] == label]
        n = min(len(group), n_per_class)
        sampled.append(group.sample(n=n, random_state=42))
    
    result = pd.concat(sampled).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f'Dataset: {len(result)} samples, distribution: {Counter(result["label"])}')
    return result

def train_models(df):
    """Train multiple models efficiently and compare"""
    X = df['text'].values
    y = df['label'].values
    
    # Encode labels for XGBoost compatibility
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f'\nTraining on {len(y_train)} samples, testing on {len(y_test)}...\n')
    
    # Optimized TF-IDF features
    tfidf = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,3), max_features=40000, min_df=2, sublinear_tf=True)),
        ('char', TfidfVectorizer(ngram_range=(3,5), analyzer='char_wb', max_features=15000, min_df=2))
    ])
    
    models = {}
    
    # 1. Logistic Regression (fast, reliable)
    print('1. Training Logistic Regression...')
    models['LogisticRegression'] = Pipeline([
        ('tfidf', tfidf),
        ('clf', LogisticRegression(C=2.0, max_iter=1000, random_state=42))
    ])
    
    # 2. LinearSVC (fast, high accuracy)
    print('2. Training LinearSVC...')
    models['LinearSVC'] = Pipeline([
        ('tfidf', tfidf),
        ('clf', LinearSVC(C=1.5, max_iter=3000, random_state=42))
    ])
    
    # 3. LightGBM (if available - very fast boosting)
    if HAS_LIGHTGBM:
        print('3. Training LightGBM...')
        models['LightGBM'] = Pipeline([
            ('tfidf', tfidf),
            ('clf', lgb.LGBMClassifier(n_estimators=200, max_depth=8, learning_rate=0.15, 
                                       num_leaves=40, random_state=42, verbose=-1, n_jobs=-1))
        ])
    
    # 4. XGBoost (if available - powerful)
    if HAS_XGBOOST:
        print('4. Training XGBoost...')
        models['XGBoost'] = Pipeline([
            ('tfidf', tfidf),
            ('clf', xgb.XGBClassifier(n_estimators=200, max_depth=7, learning_rate=0.15,
                                     random_state=42, eval_metric='mlogloss', n_jobs=-1))
        ])
    
    # Train and evaluate all models
    results = []
    trained = {}
    
    for name, model in models.items():
        print(f'\nFitting {name}...')
        model.fit(X_train, y_train)
        trained[name] = model
        
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
        
        results.append({
            'model': name,
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1)
        })
        print(f'  ✓ Accuracy: {acc*100:.2f}%, F1: {f1:.4f}')
    
    # Create ensemble from top models
    if len(trained) >= 2:
        print(f'\n5. Creating Ensemble from all {len(trained)} models...')
        ensemble = VotingClassifier(
            estimators=[(name, model) for name, model in trained.items()],
            voting='soft',
            n_jobs=-1
        )
        ensemble.fit(X_train, y_train)
        
        preds = ensemble.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
        
        results.append({
            'model': 'Ensemble',
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1)
        })
        trained['Ensemble'] = ensemble
        print(f'  ✓ Accuracy: {acc*100:.2f}%, F1: {f1:.4f}')
    
    # Find best model
    results.sort(key=lambda x: x['accuracy'], reverse=True)
    best = results[0]
    best_model = trained[best['model']]
    
    # Display summary
    print('\n' + '='*70)
    print('MODEL COMPARISON RESULTS'.center(70))
    print('='*70)
    for i, r in enumerate(results, 1):
        marker = '🏆' if i == 1 else '  '
        print(f"{marker} {r['model']:20s} | Acc: {r['accuracy']*100:6.2f}% | F1: {r['f1']:.4f}")
    print('='*70)
    
    print(f'\n🏆 BEST MODEL: {best["model"]}')
    print(f'   Accuracy: {best["accuracy"]*100:.2f}%')
    
    # Detailed report for best model
    print(f'\nDetailed Classification Report ({best["model"]}):')
    preds = best_model.predict(X_test)
    print(classification_report(y_test, preds, target_names=le.classes_, digits=4))
    
    # Save best model
    dump(best_model, os.path.join(SAVED_DIR, 'best_model.joblib'))
    with open(os.path.join(SAVED_DIR, 'metrics.json'), 'w') as f:
        json.dump({'results': results, 'best': best['model']}, f, indent=2)
    
    print(f'\n✅ Saved best model: {best["model"]}')
    
    if best['accuracy'] >= 0.90:
        print(f'🎉 TARGET ACHIEVED! Accuracy: {best["accuracy"]*100:.2f}% (≥90%)')
    else:
        print(f'⚠️  Accuracy: {best["accuracy"]*100:.2f}% (target: 90%)')
        print('   Tip: Increase dataset size for better accuracy')
    
    return best_model, results

def main():
    print('='*70)
    print('FAST SENTIMENT ANALYSIS TRAINING'.center(70))
    print('='*70 + '\n')
    
    # Fetch moderate dataset (30k samples total)
    df = fetch_dataset(n_per_class=10000)
    
    # Train and compare models
    best_model, results = train_models(df)
    
    print('\n' + '='*70)
    print('TRAINING COMPLETE!'.center(70))
    print('='*70)

if __name__ == '__main__':
    main()
