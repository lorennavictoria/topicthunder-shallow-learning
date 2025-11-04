#!/usr/bin/env python3
import argparse
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def read_semeval_test(path: str) -> pd.DataFrame:
    # lê como SemEval (sem header): tweet_id | topic | label | text | ...
    df = pd.read_csv(path, sep="\t", header=None, encoding="utf-8", on_bad_lines="skip")
    if df.shape[1] < 3:
        raise ValueError("Arquivo SemEval de teste não tem colunas suficientes.")

    if df.shape[1] >= 4:
        # junta tudo da 4ª coluna em diante como texto
        text = df.iloc[:, 3:].astype(str).apply(
            lambda r: "\t".join([x for x in r if x != "nan"]),
            axis=1,
        )
    else:
        text = df.iloc[:, 2].astype(str)

    out = pd.DataFrame({
        "topic": df.iloc[:, 1].astype(str),
        "label": df.iloc[:, 2].astype(str),
        "text": text.astype(str),
    })

    # normaliza labels P/N
    out["label"] = out["label"].str.lower().str.strip()
    out = out[out["label"].isin(["positive", "negative", "pos", "neg"])].copy()
    out["label"] = out["label"].map({
        "positive": "positive",
        "pos": "positive",
        "negative": "negative",
        "neg": "negative",
    })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="caminho do twitter-2016test-BD.txt")
    ap.add_argument("--val_output", required=True, help="arquivo de saída da parte de validação")
    ap.add_argument("--test_output", required=True, help="arquivo de saída da parte de teste")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = read_semeval_test(args.input)

    # split 50/50 estratificado por label
    df_val, df_test = train_test_split(
        df,
        test_size=0.5,          # metade pra teste, metade pra validação
        random_state=args.seed,
        stratify=df["label"],
    )

    Path(args.val_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.test_output).parent.mkdir(parents=True, exist_ok=True)

    # salvamos já no formato topic \t label \t text
    df_val.to_csv(args.val_output, sep="\t", index=False)
    df_test.to_csv(args.test_output, sep="\t", index=False)

    print(f"[OK] validação: {len(df_val)} linhas -> {args.val_output}")
    print(f"[OK] teste:      {len(df_test)} linhas -> {args.test_output}")

if __name__ == "__main__":
    main()
