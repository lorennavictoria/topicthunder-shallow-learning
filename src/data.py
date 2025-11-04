import pandas as pd

LABEL_ALIASES = {
    "pos": "positive", "neg": "negative",
    "positive": "positive", "negative": "negative",
    "1": "positive", "-1": "negative",
    "0": "neutral", "neutral": "neutral"
}

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    
    cols_lower = {c.lower(): c for c in df.columns}
    text_col  = next((cols_lower[c] for c in ["text","tweet","tweet_text","content"] if c in cols_lower), None)
    topic_col = next((cols_lower[c] for c in ["topic","target","term"] if c in cols_lower), None)
    label_col = next((cols_lower[c] for c in ["label","sentiment","polarity","class"] if c in cols_lower), None)

    if text_col and topic_col and label_col:
        df = df.rename(columns={text_col: "text", topic_col: "topic", label_col: "label"})
        return df[["topic","label","text"]]

    if df.shape[1] >= 3:
        if df.shape[1] >= 4:
            tail = df.iloc[:, 3:].astype(str).apply(lambda r: "\t".join([x for x in r if x != "nan"]), axis=1)
            text = tail
        else:
            text = df.iloc[:, 2].astype(str)

        out = pd.DataFrame({
            "topic": df.iloc[:, 1].astype(str),
            "label": df.iloc[:, 2].astype(str) if df.shape[1] >= 3 else "",
            "text":  text.astype(str)
        })
        return out[["topic","label","text"]]

    raise ValueError("sem as colunas de topic/label/text.")


def _normalize_labels(df: pd.DataFrame) -> pd.DataFrame:

    def map_label(x):
        x2 = str(x).strip().lower()
        return LABEL_ALIASES.get(x2, x2)

    df["label"] = df["label"].map(map_label)

    df = df[df["label"].isin(["positive","negative"])].copy()
    
    return df


def load_tsv(path: str, sep="\t", encoding="utf-8") -> pd.DataFrame:

    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding, quoting=3, on_bad_lines="skip")
    
        if df.shape[1] < 2:
            raise ValueError("sem headerr")
    
        df = _standardize_columns(df)
    
    except Exception:
    
        df = pd.read_csv(path, sep=sep, encoding=encoding, header=None, quoting=3, on_bad_lines="skip")
        df = _standardize_columns(df)

    df = _normalize_labels(df)
    df.dropna(subset=["text","topic","label"], inplace=True)
    df["text"]  = df["text"].astype(str)
    df["topic"] = df["topic"].astype(str)
    df["label"] = df["label"].astype(str)

    return df


def load_train_val_test(train_files, val_file, test_file, sep="\t", encoding="utf-8"):
    parts = [load_tsv(p, sep=sep, encoding=encoding) for p in train_files]
    train_df = pd.concat(parts, ignore_index=True)
    val_df   = load_tsv(val_file,  sep=sep, encoding=encoding)
    test_df  = load_tsv(test_file, sep=sep, encoding=encoding)

    return train_df, val_df, test_df
