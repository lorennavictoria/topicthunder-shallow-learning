from joblib import dump, load
from sklearn.metrics import classification_report
from .data import load_train_val_test
from .features import build_tfidf, transform_tfidf, avg_embed_features, load_embeddings
from .metrics import compute_all_metrics
from .models import make_models
import argparse, os, json, pandas as pd, yaml


def join_topic_text(df: pd.DataFrame, mode: str):
    if mode == 'concat': 
        return (df['topic'].astype(str) + ' </T> ' + df['text'].astype(str)).tolist()
    elif mode == 'feature': 
        return (df['topic'].astype(str) + ' </T> ' + df['text'].astype(str)).tolist()
    else: 
        return df['text'].astype(str).tolist()


def ensure_dirs(path: str): 
    os.makedirs(path, exist_ok=True)


def run(cfg):

    train_df, val_df, test_df = load_train_val_test(cfg['data']['train_files'], 
                                                    cfg['data']['val_file'], 
                                                    cfg['data']['test_file'],
                                                    sep=cfg['data'].get('sep','\t'), 
                                                    encoding=cfg['data'].get('encoding','utf-8'))

    include_topic = cfg['experiment'].get('include_topic','concat')

    X_train_raw = join_topic_text(train_df, include_topic)
    X_val_raw = join_topic_text(val_df, include_topic)
    X_test_raw = join_topic_text(test_df, include_topic)

    y_train = train_df['label'].values
    y_val = val_df['label'].values
    y_test = test_df['label'].values
    
    feature_mode = cfg['experiment'].get('feature_mode','tfidf')
    ngram_range = (cfg['experiment'].get('ngram_min',1), cfg['experiment'].get('ngram_max',2))
    max_features = cfg['experiment'].get('max_features', 200000); min_df = cfg['experiment'].get('min_df', 2)
    
    if feature_mode == 'tfidf':
        vec = build_tfidf(X_train_raw, ngram_range=ngram_range, max_features=max_features, min_df=min_df)
        X_train = transform_tfidf(vec, X_train_raw); X_val = transform_tfidf(vec, X_val_raw); X_test = transform_tfidf(vec, X_test_raw); vectorizer = vec
    
    elif feature_mode == 'avg_emb':
        emb_path = cfg['experiment'].get('embeddings_path', None)
        
        if not emb_path or not os.path.exists(emb_path): 
            raise FileNotFoundError('Embeddings não encontrados.')
        
        emb = load_embeddings(emb_path)
        
        X_train = avg_embed_features(X_train_raw, emb)
        X_val = avg_embed_features(X_val_raw, emb)
        X_test = avg_embed_features(X_test_raw, emb)
        vectorizer=None
    
    else: 
        raise ValueError('feature_mode desconhecido')
    
    models_to_run = cfg['experiment'].get('models', ['svm','logreg','sgd','rf'])
    class_weight = cfg['experiment'].get('class_weight','balanced')
    n_jobs = cfg['experiment'].get('n_jobs',-1)
    seed = cfg['experiment'].get('seed',42)
    
    models = make_models(class_weight=class_weight, n_jobs=n_jobs, seed=seed)
    
    save_dir = cfg['experiment'].get('save_dir','outputs')
    vec_dir = cfg['experiment'].get('vectorizer_dir','outputs/vectorizers')
    mdl_dir = cfg['experiment'].get('models_dir','outputs/models')
    
    for d in (save_dir, vec_dir, mdl_dir): 
        ensure_dirs(d)
    
    if feature_mode=='tfidf': 
        dump(vectorizer, os.path.join(vec_dir, f'vectorizer_{feature_mode}.joblib'))
    
    rows=[]
    results_val={}
    results_test={}
    
    for name in models_to_run:
        if name not in models: 
            print(f"[WARN] Modelo '{name}' não reconhecido.")
            continue
        
        clf = models[name]
        clf.fit(X_train, y_train)

        yhat_val = clf.predict(X_val)
        yhat_test = clf.predict(X_test)

        met_val = compute_all_metrics(y_val, yhat_val)
        met_test = compute_all_metrics(y_test, yhat_test)

        results_val[name]=met_val
        results_test[name]=met_test
        dump(clf, os.path.join(mdl_dir, f"{name}_{feature_mode}.joblib"))
        
        rows.append({'model':name,'split':'val',**met_val})
        rows.append({'model':name,'split':'test',**met_test})
        
        with open(os.path.join(save_dir, f'classification_report_{name}_val.txt'),'w') as f: 
            f.write(classification_report(y_val, yhat_val, zero_division=0))
        with open(os.path.join(save_dir, f'classification_report_{name}_test.txt'),'w') as f: 
            f.write(classification_report(y_test, yhat_test, zero_division=0))
    
    pd.DataFrame(rows).to_csv(os.path.join(save_dir, 'scores.csv'), index=False)
    
    with open(os.path.join(save_dir, 'results_val.json'),'w') as f: json.dump(results_val, f, indent=2)
    with open(os.path.join(save_dir, 'results_test.json'),'w') as f: json.dump(results_test, f, indent=2)
    
    print('[OK] Experimento concluído. Resultados em:', save_dir)


if __name__ == '__main__':

    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    with open(args.config,'r') as f: 
        cfg = yaml.safe_load(f)
    
    run(cfg)


