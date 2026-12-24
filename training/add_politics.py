"""Add real US political articles to the training part of data/prepared.pkl -> data/prepared_politics.pkl.

Only outlets outside the dev and test groups are used, and anything matching a held-out article is dropped.
"""
import glob
import multiprocessing as mp
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare_data import DEV, TEST, TRAIN
from text_cleaning import clean_text

POLITICS = r"\b(?:Trump|Obama|Clinton|Senate|Congress|White House|Republicans?|Democrats?|GOP|Capitol Hill|Mueller|Pentagon|Supreme Court)\b"
EXTRA = """politico.com thehill.com foxnews.com reuters.com uk.reuters.com in.reuters.com businessinsider.com theatlantic.com
foreignpolicy.com stripes.com federalnewsradio.com scpr.org marketwatch.com foxbusiness.com theweek.com arkansasonline.com
ctpost.com registercitizen.com lmtonline.com news10.com kimt.com wave3.com wthitv.com wdef.com whdh.com fox6now.com
news9.com newson6.com q13fox.com wsvn.com wafb.com ktla.com times-standard.com news-herald.com mcclatchydc.com
pbs.org csmonitor.com bostonglobe.com ajc.com dallasnews.com azcentral.com sacbee.com""".split()

if __name__ == "__main__":
    base = pd.read_pickle("data/prepared.pkl")
    assert not set(EXTRA) & (set(DEV) | set(TEST))
    c = pd.concat(pd.read_parquet(f, columns=["domain", "text"]) for f in glob.glob("data/cc_news/*.parquet"))
    c["domain"] = c.domain.str.replace(r"^(www|edition)\.", "", regex=True)
    c = c[c.domain.isin(TRAIN + EXTRA)].drop_duplicates("text")
    c = c[(c.text.str[:1500].str.count(POLITICS) >= 3) & ~c.text.str.contains("CNN Wire|CNN-Wire", regex=True)]
    with mp.Pool(6) as pool:
        text = pool.map(clean_text, c.text.str[:8000], chunksize=300)
    new = pd.DataFrame({"label": 0, "src": "cc:" + c.domain.values, "part": "train", "text": text, "grp": "politics"})
    new["nw"] = new.text.str.split().str.len()
    new = new[new.nw >= 20]
    new["key"] = new.text.str[:200]
    held = set(base[base.part != "train"].text.str[:200])
    new = new[~new.key.isin(held)].drop_duplicates("key")
    keys = base.text.str[:200]
    moved = (base.part == "train") & keys.isin(set(new.key))  # already in training: relabel instead of duplicating
    out = pd.concat([base[~moved], new.drop(columns="key")]).sample(frac=1, random_state=42).reset_index(drop=True)
    out.to_pickle("data/prepared_politics.pkl")
    print("political articles", len(new), "already in training", int(moved.sum()), "outlets", new.src.nunique())
    print(out.part.value_counts().to_dict())
