#!/usr/bin/env python3
import argparse, os, csv, random


def read_tsv_texts(path):
    texts=[]

    with open(path,'r',encoding='utf-8',newline='') as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            if not row: 
                continue
            text = row[-1] if len(row)>=4 else (row[2] if len(row)>=3 else None)
            
            if text: 
                texts.append(str(text))
    return texts


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--dev', required=True)
    ap.add_argument('--devtest', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--unlabeled_size', type=int, default=200000)
    ap.add_argument('--weak_size', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=42)
    args=ap.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True); random.seed(args.seed)
    
    texts=[]

    for p in [args.train, args.dev, args.devtest]: 
        texts.extend(read_tsv_texts(p))
    
    texts=[t.strip() for t in texts if t and t.strip()]
    texts=list(dict.fromkeys(texts)); random.shuffle(texts)
    
    unlabeled = texts[:args.unlabeled_size] if len(texts)>args.unlabeled_size else texts
    weak = texts[:args.weak_size] if len(texts)>args.weak_size else texts
    
    with open(os.path.join(args.out_dir,'unlabeled_corpus.txt'),'w',encoding='utf-8') as f:
        for t in unlabeled: f.write(t.replace('\n',' ').strip()+'\n')
    
    with open(os.path.join(args.out_dir,'weak_corpus.txt'),'w',encoding='utf-8') as f:
        for t in weak: f.write(t.replace('\n',' ').strip()+'\n')
    
    print('[Prepare] wrote corpora in', args.out_dir)


if __name__=='__main__': 
    main()
    
