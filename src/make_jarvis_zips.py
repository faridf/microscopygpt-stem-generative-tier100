#!/usr/bin/env python3
"""Package pure-generative STEM-FlowMM held-out test predictions into all 7 official
JARVIS-Leaderboard AI-AtomGen .csv.zip files + predicted_structures.jsonl.
"""
import argparse
import csv
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice


def make_poscar_str(a, b, c, al, be, ga, elems, fc3):
    lat = Lattice.from_parameters(float(a), float(b), float(c), float(al), float(be), float(ga))
    at = Atoms(lattice_mat=lat.matrix, elements=list(elems), coords=np.asarray(fc3, dtype=np.float64).tolist(), cartesian=False)
    return at.get_string().replace("\n", "\\n")


def parse_ans(ans_str):
    lines = [l.strip() for l in ans_str.strip().splitlines() if l.strip()]
    a, b, c = [float(x) for x in lines[0].split()[:3]]
    al, be, ga = [float(x) for x in lines[1].split()[:3]]
    elems, coords = [], []
    for ln in lines[2:]:
        ln = ln.split(". The miller")[0].strip()
        ps = ln.split()
        if len(ps) >= 4:
            elems.append(ps[0])
            coords.append([float(ps[1].rstrip(".")), float(ps[2].rstrip(".")), float(ps[3].rstrip("."))])
    return a, b, c, al, be, ga, elems, (np.array(coords, dtype=np.float64) % 1.0).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-parquet", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "test.parquet"),
                    help="held-out test parquet; used only to write the reference target column and sample ids")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    preds = {p["idx"]: p for p in json.load(open(args.preds))}
    df = pd.read_parquet(args.test_parquet)

    scalar_rows = {k: [] for k in ("a", "b", "c", "alpha", "beta", "gamma")}
    poscar_rows = []
    jsonl_lines = []

    for i, row in df.iterrows():
        p = preds[int(i)]
        rid = str(row["id"])
        ta, tb, tc, tal, tbe, tga, telems, tfc3 = parse_ans(row["answer"])
        t_vals = {"a": ta, "b": tb, "c": tc, "alpha": tal, "beta": tbe, "gamma": tga}
        for k in scalar_rows:
            scalar_rows[k].append((rid, t_vals[k], round(float(p[k]), 2)))
        t_pos = make_poscar_str(ta, tb, tc, tal, tbe, tga, telems, tfc3)
        p_pos = make_poscar_str(p["a"], p["b"], p["c"], p["alpha"], p["beta"], p["gamma"], p["elems"], p["fc3"])
        poscar_rows.append((rid, t_pos, p_pos))
        jsonl_lines.append(json.dumps({
            "id": rid, "a": p["a"], "b": p["b"], "c": p["c"],
            "alpha": p["alpha"], "beta": p["beta"], "gamma": p["gamma"],
            "elements": p["elems"], "frac_coords": p["fc3"],
        }))

    for k, rows in scalar_rows.items():
        csv_name = f"AI-AtomGen-stem_{k}-c2db-test-mae.csv"
        zip_path = os.path.join(args.out_dir, csv_name + ".zip")
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "target", "prediction"])
        w.writerows(rows)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(csv_name, buf.getvalue())

    csv_name = "AI-AtomGen-stem-c2db-test-rmse.csv"
    zip_path = os.path.join(args.out_dir, csv_name + ".zip")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "target", "prediction"])
    w.writerows(poscar_rows)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, buf.getvalue())

    with open(os.path.join(args.out_dir, "predicted_structures.jsonl"), "w") as f:
        f.write("\n".join(jsonl_lines) + "\n")

    print(f"Wrote all 7 JARVIS-Leaderboard .csv.zip files + predicted_structures.jsonl to {args.out_dir}")


if __name__ == "__main__":
    main()
