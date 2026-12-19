#!/usr/bin/env python3
"""Official 7-benchmark evaluator for MicroscopyGPT 2D STEM Crystal Reconstruction.
Evaluates predictions JSON against train_meta.json (for val/CV) or test.parquet (ONLY for final test).
"""
import argparse
import os
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_atoms(a, b, c, al, be, ga, elems, fc3):
    lat = Lattice.from_parameters(float(a), float(b), float(c), float(al), float(be), float(ga))
    return Atoms(lattice_mat=lat.matrix, elements=list(elems), coords=np.asarray(fc3, dtype=np.float64).tolist(), cartesian=False)


def _eval_batch(chunk):
    m_lb = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    m_std = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    m_tgt = StructureMatcher(ltol=0.05, stol=0.1, angle_tol=2)
    out = []
    for pr, tr in chunk:
        try:
            p_at = make_atoms(pr["a"], pr["b"], pr["c"], pr["alpha"], pr["beta"], pr["gamma"], pr["elems"], pr["fc3"])
            t_at = make_atoms(tr["a"], tr["b"], tr["c"], tr["alpha"], tr["beta"], tr["gamma"], tr["elems"], tr["fc3"])
            form_ok = (p_at.composition.reduced_formula == t_at.composition.reduced_formula)
            ps = p_at.pymatgen_converter()
            ts = t_at.pymatgen_converter()
            r_lb = m_lb.get_rms_dist(ps, ts)
            lb_rmsd = float(r_lb[0]) if r_lb is not None else None
            std_ok = bool(m_std.fit(ps, ts)) if r_lb is not None else False
            tgt_ok = bool(m_tgt.fit(ps, ts)) if std_ok else False
            out.append((pr["idx"], form_ok, lb_rmsd, std_ok, tgt_ok, True))
        except Exception:
            out.append((pr["idx"], False, None, False, False, False))
    return out


def load_test_truth():
    import pandas as pd
    df = pd.read_parquet(os.path.join(REPO_ROOT, "data", "test.parquet"))
    out = {}
    for i, row in df.iterrows():
        lines = [l.strip() for l in row["answer"].strip().splitlines() if l.strip()]
        a, b, c = [float(x) for x in lines[0].split()[:3]]
        al, be, ga = [float(x) for x in lines[1].split()[:3]]
        elems, coords = [], []
        for ln in lines[2:]:
            ln = ln.split(". The miller")[0].strip()
            ps = ln.split()
            if len(ps) >= 4:
                elems.append(ps[0])
                coords.append([float(ps[1].rstrip(".")), float(ps[2].rstrip(".")), float(ps[3].rstrip("."))])
        out[int(i)] = {
            "idx": int(i), "a": a, "b": b, "c": c,
            "alpha": al, "beta": be, "gamma": ga,
            "elems": elems, "fc3": (np.array(coords, dtype=np.float64) % 1.0).tolist(),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(args.preds) as f:
        preds = json.load(f)

    if args.split == "train":
        with open(os.path.join(REPO_ROOT, "data", "train_meta.json")) as f:
            truth_list = json.load(f)
        truth = {r["idx"]: r for r in truth_list}
    else:
        truth = load_test_truth()

    pairs = [(p, truth[p["idx"]]) for p in preds]
    n = len(pairs)

    a_err = [abs(p["a"] - t["a"]) for p, t in pairs]
    b_err = [abs(p["b"] - t["b"]) for p, t in pairs]
    c_err = [abs(p["c"] - t["c"]) for p, t in pairs]
    al_err = [abs(p["alpha"] - t["alpha"]) for p, t in pairs]
    be_err = [abs(p["beta"] - t["beta"]) for p, t in pairs]
    ga_err = [abs(p["gamma"] - t["gamma"]) for p, t in pairs]
    z_acc = [int(len(p["elems"]) == len(t["elems"])) for p, t in pairs]

    chunks = [pairs[i::args.workers] for i in range(args.workers)]
    chunks = [c for c in chunks if c]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_eval_batch, chunks):
            results.extend(res)

    valid = sum(1 for r in results if r[5])
    form_ok = sum(1 for r in results if r[1])
    rmsds = [r[2] for r in results if r[2] is not None]
    std_ok = sum(1 for r in results if r[3])
    tgt_ok = sum(1 for r in results if r[4])

    metrics = {
        "N": n,
        "valid_pct": 100.0 * valid / n,
        "exact_formula_pct": 100.0 * form_ok / n,
        "z_mult_acc_pct": 100.0 * float(np.mean(z_acc)),
        "a_mae": float(np.mean(a_err)),
        "a_med": float(np.median(a_err)),
        "b_mae": float(np.mean(b_err)),
        "c_mae": float(np.mean(c_err)),
        "alpha_mae": float(np.mean(al_err)),
        "beta_mae": float(np.mean(be_err)),
        "gamma_mae": float(np.mean(ga_err)),
        "lb_match_pct": 100.0 * len(rmsds) / n,
        "lb_rmsd_mean": float(np.mean(rmsds)) if rmsds else None,
        "lb_rmsd_med": float(np.median(rmsds)) if rmsds else None,
        "std_match_pct": 100.0 * std_ok / n,
        "tight_match_pct": 100.0 * tgt_ok / n,
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
