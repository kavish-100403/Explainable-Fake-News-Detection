"""Train one model on the prepared multi-outlet data.

encode: python training/train_models.py encode     (CPU; needs pandas)
train:  python training/train_models.py cnn|lstm|bilstm   (GPU container; needs only numpy + TensorFlow)
Only the tuning outlets choose the best epoch. The sealed test outlets are not read here.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "data")
NAME = os.environ.get("DATASET", "prepared_politics")  # file in data/ to train on, without .pkl
OUT = os.path.join(HERE, NAME + "_models")
ENC = os.path.join(HERE, NAME + "_encoded.npz")
VOCAB, MAXLEN = 50000, 200


def encode():
    import pandas as pd
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    os.makedirs(OUT, exist_ok=True)
    d = pd.read_pickle(os.path.join(HERE, NAME + ".pkl"))
    d = d[d.part.isin(["train", "dev"])].copy()
    d["text"] = [" ".join(t.split(None, MAXLEN)[:MAXLEN]) for t in d.text]  # all the models read
    train, dev = d[d.part == "train"], d[d.part == "dev"]
    tok = Tokenizer(num_words=VOCAB, oov_token="<OOV>")
    tok.fit_on_texts(train.text)
    with open(os.path.join(OUT, "tokenizer.pickle"), "wb") as f:
        pickle.dump(tok, f)

    def x(q):
        return pad_sequences(tok.texts_to_sequences(q.text), maxlen=MAXLEN, padding="post", truncating="post")

    def balance(q):
        return np.where(q.label == 1, (q.label == 0).sum() / (q.label == 1).sum(), 1.0)

    np.savez(ENC, xt=x(train), yt=train.label.values, wt=balance(train) * train.grp.map({"web": 4.0, "politics": 2.0}).fillna(1.0).values,
             xd=x(dev), yd=dev.label.values, wd=balance(dev))
    print("train", len(train), "dev", len(dev))


def train(name):
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras import layers as L

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    tf.keras.utils.set_random_seed(42)
    d = np.load(ENC)
    body = {
        "cnn": lambda: [L.Conv1D(128, 5, activation="relu"), L.GlobalMaxPooling1D(), L.Dense(64, activation="relu"), L.Dropout(0.3)],
        "lstm": lambda: [L.LSTM(64), L.Dropout(0.2), L.Dense(16, activation="relu")],
        "bilstm": lambda: [L.Bidirectional(L.LSTM(64)), L.Dropout(0.2), L.Dense(32, activation="relu"), L.Dropout(0.2)],
    }[name]()
    m = Sequential([tf.keras.Input((MAXLEN,), dtype="int32"),
                    L.Embedding(VOCAB, 100, mask_zero=name != "cnn"), L.SpatialDropout1D(0.3), *body,
                    L.Dense(1, activation="sigmoid")])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", weighted_metrics=["accuracy"])
    path = os.path.join(OUT, f"{name}_fake_news_model.keras")
    t = time.time()
    h = m.fit(d["xt"], d["yt"], sample_weight=d["wt"], validation_data=(d["xd"], d["yd"], d["wd"]),
              epochs=5, batch_size=256, verbose=2, callbacks=[
                  tf.keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
                  tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2)])
    with open(os.path.join(OUT, f"{name}_history.json"), "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in h.history.items()}, f)
    print(f"DONE {name} {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    encode() if sys.argv[1] == "encode" else train(sys.argv[1])
