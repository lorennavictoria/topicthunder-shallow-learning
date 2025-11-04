#!/usr/bin/env python3
import argparse, os, sys, re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from joblib import dump

POS_PAT = re.compile(r'(\:\)|:-\)|\(^\)|\bXD\b|😊|🙂|😍|😄|😁|😃)', re.IGNORECASE)
NEG_PAT = re.compile(r'(\:\(|:-\(|😢|😞|😔|☹️|😡|😠)', re.IGNORECASE)


def weak_label(text: str):
    t=text or ''
    pos=bool(POS_PAT.search(t))
    neg=bool(NEG_PAT.search(t))
    if pos and not neg: 
        return 'positive'
    if neg and not pos: 
        return 'negative'
    return None


def read_lines_or_tsv(path: str):
    ext = Path(path).suffix.lower()
    if ext in ['.tsv','.csv','.txt']:
        try:
            df = pd.read_csv(path, sep='\t')
            if 'text' in df.columns: 
                return df['text'].astype(str).tolist()
        except Exception: 
            pass
        
        with open(path,'r',encoding='utf-8') as f: return [line.strip() for line in f if line.strip()]
    
    else:
        with open(path,'r',encoding='utf-8') as f: return [line.strip() for line in f if line.strip()]


def main():
    
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--min_samples', type=int, default=10000)
    args=ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    texts = read_lines_or_tsv(args.input)
    labels=[weak_label(t) for t in texts]
    data=[(t,l) for t,l in zip(texts, labels) if l is not None]
    
    if len(data) < args.min_samples:
        print(f'[Phase2] Not enough weak labels ({len(data)} < {args.min_samples}).', file=sys.stderr)
        sys.exit(2)
    
    X_texts = [t for t,_ in data]
    y = [l for _,l in data]
    
    vec=TfidfVectorizer(ngram_range=(1,2), min_df=2, lowercase=True)
    X=vec.fit_transform(X_texts)
    
    clf=SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42)
    clf.fit(X,y)
    
    dump(vec, os.path.join(args.output_dir, 'vectorizer_tfidf.joblib'))
    dump(clf, os.path.join(args.output_dir, 'sgd_weak.joblib'))
    print('Saved weak artifacts in', args.output_dir)


if __name__=='__main__': 
    main()
