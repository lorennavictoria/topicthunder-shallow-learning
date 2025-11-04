#!/usr/bin/env python3
import argparse, os
from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence


def main():
    
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--size', type=int, default=200)
    ap.add_argument('--window', type=int, default=5)
    ap.add_argument('--min_count', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)

    args=ap.parse_args(); os.makedirs(os.path.dirname(args.output), exist_ok=True)
    sentences=LineSentence(args.input)
    model=Word2Vec(sentences=sentences, 
                   vector_size=args.size, 
                   window=args.window, 
                   min_count=args.min_count, 
                   workers=args.workers, sg=1)
    
    model.wv.save_word2vec_format(args.output)
    print('Saved:', args.output)


if __name__=='__main__': 
    main()
    
