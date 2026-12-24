"""Compare the current and retrained models on every group, including the sealed test outlets."""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)
from model_loader import load_saved_model, load_tokenizer
from stopwords_en import STOP_WORDS
from tensorflow.keras.preprocessing.sequence import pad_sequences


def raw_text(d):
    """Raw article for each held-out row, matched on its cleaned text."""
    from text_cleaning import clean_text
    from prepare_data import DEV, TEST
    import glob
    c = pd.concat(pd.read_parquet(f, columns=["domain", "text"], filters=[("domain", "in", [q + k for k in {**TEST, **DEV} for q in ("", "www.", "edition.")])])
                  for f in glob.glob(f"{HERE}/cc_news/*.parquet")).text
    w = pd.read_csv("Testing/fake_news_database1.csv", low_memory=False).text.dropna()
    raw = pd.concat([c, w]).drop_duplicates().str[:8000]
    import multiprocessing as mp
    with mp.Pool(6) as pool:
        cleaned = pool.map(clean_text, raw, chunksize=500)
    return d.text.map(dict(zip(cleaned, raw)))


def original_clean(t):
    return " ".join(w for w in re.sub(r"[^a-zA-Z\s]", "", t.lower()).split() if w not in STOP_WORDS)


def scores(folder, ext, texts):
    tok = load_tokenizer(f"{folder}/tokenizer.pickle")
    x = pad_sequences(tok.texts_to_sequences(texts), maxlen=200, padding="post", truncating="post")
    p = {n: load_saved_model(f"{folder}/{n}_fake_news_model{ext}").predict(x, batch_size=256, verbose=0).ravel()
         for n in ("lstm", "cnn", "bilstm")}
    p["ensemble"] = np.mean(list(p.values()), axis=0)
    return p


def report(d):
    cols = [c for c in d if c.startswith(("current_", "retrained_"))]
    ok = d[["part", "label", "grp", "src"]].copy()
    for c in cols:
        ok[c] = (d[c] > 0.5) == (d.label == 1)
    print(ok.groupby(["part", "label", "grp"])[cols].mean().mul(100).round(1).T.to_string())
    s = ok[(ok.part == "test") & (ok.label == 0)]
    print(s.groupby("src")[["current_ensemble", "retrained_ensemble"]].mean().mul(100).round(1).to_string())
    x = ok[ok.part == "test"]
    for c in cols:
        r, f = x[x.label == 0][c], x[x.label == 1][c]
        tp, fn, fp = f.sum(), (~f).sum(), (~r).sum()
        print(f"{c:20} balanced accuracy {50 * (r.mean() + f.mean()):.1f}  F1(fake) {2 * tp / (2 * tp + fp + fn):.3f}  confusion [[{r.sum()}, {fp}], [{fn}, {tp}]]")


if __name__ == "__main__":
    # Stages: raw, then current and retrained (may run side by side), then report
    stage, held = sys.argv[1], f"{HERE}/heldout.pkl"
    if stage == "raw":
        d = pd.read_pickle(f"{HERE}/prepared.pkl")
        d = d[d.part.isin(["dev", "test"])].copy()
        d["raw"] = raw_text(d)
        print("held-out", len(d), "raw text not recovered", d.raw.isna().sum())
        d = d.dropna(subset=["raw"])
        d["old"] = d.raw.map(original_clean)
        d.to_pickle(held)
    elif stage in ("current", "retrained"):
        d = pd.read_pickle(held)
        args = ("new_model", ".h5", d.old) if stage == "current" else (f"{HERE}/prepared_politics_models", ".keras", d.text)
        pd.DataFrame({f"{stage}_{n}": p for n, p in scores(*args).items()}, index=d.index).to_pickle(f"{HERE}/scores_{stage}.pkl")
    else:
        report(pd.concat([pd.read_pickle(held)] + [pd.read_pickle(f"{HERE}/scores_{t}.pkl") for t in ("current", "retrained")], axis=1))
