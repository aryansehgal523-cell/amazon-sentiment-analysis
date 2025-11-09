import os
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
from joblib import dump

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

DATA_DIR = 'data'
SAVED_DIR = 'saved_models'
os.makedirs(SAVED_DIR, exist_ok=True)

def map_rating_to_label(rating):
    # rating expected as int/float or string
    try:
        r = int(rating)
    except Exception:
        try:
            r = int(float(rating))
        except Exception:
            return None
    if r <= 2:
        return 'negative'
    if r == 3:
        return 'neutral'
    return 'positive'

def fetch_and_prepare(n_per_class=5000, seed=42):
    # Try to use the datasets library to fetch english Amazon reviews
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError('Please install the `datasets` package to download public datasets: pip install datasets') from e

    # Try known datasets in order of preference. Some environments may not support all dataset scripts,
    # so fall back to alternatives (yelp_review_full is commonly available).
    tried = []
    ds = None
    for ds_name, ds_config in [('amazon_reviews_multi', 'en'), ('yelp_review_full', None), ('amazon_polarity', None)]:
        try:
            tried.append(ds_name)
            if ds_config is None:
                ds = load_dataset(ds_name, split='train')
            else:
                ds = load_dataset(ds_name, ds_config, split='train')
            print(f'Loaded dataset: {ds_name}')
            break
        except Exception as e:
            print(f'Failed loading {ds_name}:', e)
            ds = None
    if ds is None:
        raise RuntimeError(f'Unable to load any dataset from {tried} - please provide a CSV in `data/`')

    df = ds.to_pandas()
    # Normalize possible column names to `text` and `rating`/`label`
    if 'review_body' in df.columns:
        df = df.rename(columns={'review_body': 'text', 'star_rating': 'rating'})
    if 'text' not in df.columns and 'review_body' in df.columns:
        df = df.rename(columns={'review_body': 'text'})
    # Determine rating column
    rating_col = None
    for c in ['star_rating', 'label', 'overall', 'rating']:
        if c in df.columns:
            rating_col = c
            break
    if rating_col is not None:
        df = df.rename(columns={rating_col: 'rating'})
        # some datasets encode labels as 0..4 -> map to 1..5
        if df['rating'].dtype.kind in 'iu' and df['rating'].max() <= 4:
            df['rating'] = df['rating'] + 1
        df['label'] = df['rating'].apply(map_rating_to_label)
    else:
        # if no numeric rating, try to use existing textual label column
        if 'label' in df.columns:
            # assume label is 0/1 or text
            df['label'] = df['label'].apply(lambda v: str(v))
        else:
            raise RuntimeError('Downloaded dataset has no rating/label column; please provide a CSV instead')

    df = df[['text', 'label']].dropna()

    # balance classes by sampling up to n_per_class each
    groups = df.groupby('label')
    sampled = []
    for label, g in groups:
        sampled.append(g.sample(n=min(len(g), n_per_class), random_state=seed))
    df2 = pd.concat(sampled).sample(frac=1, random_state=seed).reset_index(drop=True)
    print('Prepared dataset size:', len(df2), 'class counts:', Counter(df2['label'].tolist()))
    return df2

def train_and_save(df):
    X = df['text'].values
    y = df['label'].values
    n_samples = len(y)
    # ensure test_size allows stratify when dataset is tiny
    test_size = 0.2
    n_classes = len(set(y))
    if int(n_samples * test_size) < n_classes:
        test_size = min(0.5, (n_classes + 1) / n_samples)
        print(f'Adjusted test_size to {test_size:.2f} for {n_classes} classes and {n_samples} samples')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

    # feature union
    word_tfidf = TfidfVectorizer(ngram_range=(1,2), analyzer='word', max_features=30000)
    char_tfidf = TfidfVectorizer(ngram_range=(3,5), analyzer='char_wb', max_features=10000)
    features = FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])

    pipelines = {
        'LogisticRegression(TFIDF)': Pipeline([('features', features), ('clf', LogisticRegression(max_iter=2000))]),
        'LinearSVC(TFIDF)': Pipeline([('features', features), ('clf', LinearSVC(max_iter=10000))]),
        'MultinomialNB(TFIDF)': Pipeline([('features', features), ('clf', MultinomialNB())]),
    }

    results = []
    trained = []
    for name, pipe in pipelines.items():
        print('Training', name)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
        results.append({'model': name, 'accuracy': float(acc), 'precision': float(prec), 'recall': float(rec), 'f1': float(f1)})
        trained.append((name, pipe))

    best = max(results, key=lambda r: r['f1'])
    best_name = best['model']
    best_pipe = dict(trained)[best_name]

    # save
    dump(best_pipe, os.path.join(SAVED_DIR, 'best_model.joblib'))
    with open(os.path.join(SAVED_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'results': results, 'best': best_name}, f, indent=2)
    print('Saved best model:', best_name)

def main():
    # prefer local CSV if present
    local_csv = os.path.join(DATA_DIR, 'sample_reviews.csv')
    if os.path.exists(local_csv):
        tmp_df = pd.read_csv(local_csv)
        if len(tmp_df) >= 200:
            print('Found local CSV with sufficient rows; using it')
            df = tmp_df
        else:
            print('Local CSV too small for moderate training (rows:', len(tmp_df), '), downloading public dataset instead')
            df = fetch_and_prepare(n_per_class=5000)
    else:
        # download balanced dataset
        df = fetch_and_prepare(n_per_class=5000)
    # At this point, ensure df has required columns
    if 'label' not in df.columns and 'rating' in df.columns:
        df['label'] = df['rating'].apply(map_rating_to_label)
    if 'text' not in df.columns and 'review_body' in df.columns:
        df = df.rename(columns={'review_body': 'text'})
    df = df[['text', 'label']].dropna()
    train_and_save(df)

if __name__ == '__main__':
    main()
