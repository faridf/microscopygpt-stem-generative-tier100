#!/usr/bin/env python3
"""Prepare the cached training/inference arrays used by src/run_5fold_pipeline.py.

Inputs (downloaded by scripts/download_data.py):
    data/train.parquet  (3,155 samples)   data/test.parquet  (352 samples)

Outputs (written to data/):
    train_imgs_p1.npz, train_imgs_p2.npz   256x256 uint8 grayscale STEM images, train rows [0:1600] and [1600:]
    train_meta.json                       per-sample labels parsed from the train 'answer' POSCAR-like text
    test_imgs.npz, test_meta.json         test images; test metadata holds only id, formula and formula counts
                                          (no test labels are used anywhere in the pipeline)
    splits.json                           'folds': 5-fold assignment from sklearn KFold(5, shuffle=True, random_state=42)
    data/ptable.json is shipped with the repository (element features used by the model).

Label parsing (train only):
    a, b, c, alpha, beta, gamma from the first two lines of 'answer'; atom lines give element + fractional coords.
    formula / q_counts from the question text ("The chemical formula is ...").
    z_off_A = (z_frac - mean(z_frac)) * c     (absolute out-of-plane offsets relative to the slab centre)
    z_mult  = n_atoms / sum(q_counts)          (in-plane multiplicity, one of 1, 2, 4)
"""
import io
import json
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def parse_answer(ans):
    lines = [l.strip() for l in ans.strip().splitlines() if l.strip()]
    a, b, c = [float(x) for x in lines[0].split()[:3]]
    al, be, ga = [float(x) for x in lines[1].split()[:3]]
    elems, coords = [], []
    for ln in lines[2:]:
        ln = ln.split(". The miller")[0].strip()
        ps = ln.split()
        if len(ps) >= 4:
            elems.append(ps[0])
            coords.append([float(ps[1].rstrip(".")), float(ps[2].rstrip(".")), float(ps[3].rstrip("."))])
    fc3 = (np.array(coords, dtype=np.float64) % 1.0)
    return a, b, c, al, be, ga, elems, fc3


def formula_of(question):
    return re.search(r"formula is (\S+?)\.", question).group(1)


def counts_of(formula):
    d = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        d[el] = d.get(el, 0) + int(n or 1)
    return d


def images(df):
    return np.stack([np.array(Image.open(io.BytesIO(im["bytes"])).convert("L"), dtype=np.uint8) for im in df["image"]])


def main():
    train = pd.read_parquet(os.path.join(DATA, "train.parquet"))
    test = pd.read_parquet(os.path.join(DATA, "test.parquet"))

    tr_imgs = images(train)
    np.savez_compressed(os.path.join(DATA, "train_imgs_p1.npz"), imgs=tr_imgs[:1600])
    np.savez_compressed(os.path.join(DATA, "train_imgs_p2.npz"), imgs=tr_imgs[1600:])
    np.savez_compressed(os.path.join(DATA, "test_imgs.npz"), imgs=images(test))

    meta = []
    for i, row in train.iterrows():
        a, b, c, al, be, ga, elems, fc3 = parse_answer(row["answer"])
        f = formula_of(row["question"])
        q = counts_of(f)
        z = fc3[:, 2]
        z_off = (z - z.mean()) * c
        meta.append({
            "idx": int(i), "id": str(row["id"]), "formula": f, "q_counts": q,
            "a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga,
            "elems": elems, "fc3": fc3.astype(np.float32).tolist(),
            "z_off_A": z_off.astype(np.float32).tolist(),
            "z_mult": int(round(len(elems) / sum(q.values()))),
        })
    with open(os.path.join(DATA, "train_meta.json"), "w") as fh:
        json.dump(meta, fh)

    tmeta = []
    for i, row in test.iterrows():
        f = formula_of(row["question"])
        tmeta.append({"idx": int(i), "id": str(row["id"]), "formula": f, "q_counts": counts_of(f)})
    with open(os.path.join(DATA, "test_meta.json"), "w") as fh:
        json.dump(tmeta, fh)

    from sklearn.model_selection import KFold
    folds = np.zeros(len(train), dtype=int)
    for k, (_, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(len(train)))):
        folds[va] = k
    splits_path = os.path.join(DATA, "splits.json")
    splits = json.load(open(splits_path)) if os.path.exists(splits_path) else {}
    splits["folds"] = folds.tolist()
    with open(splits_path, "w") as fh:
        json.dump(splits, fh)
    print(f"[prepare_data] wrote arrays and metadata for {len(train)} train / {len(test)} test samples to {DATA}")


if __name__ == "__main__":
    main()
