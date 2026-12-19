#!/usr/bin/env python3
"""Evaluate the packaged JARVIS-Leaderboard submission .csv.zip files (held-out test, N=352).

Scalar benchmarks: MAE between 'target' and 'prediction' exactly as stored in the zip.
Structure benchmark (AI-AtomGen-stem-c2db-test-rmse): POSCARs parsed with jarvis Poscar and
compared with pymatgen StructureMatcher, exactly as in jarvis_leaderboard/rebuild.py
(official: ltol=0.3, stol=0.5, angle_tol=10; LB_RMSD = mean over matched structures).
Also reports standard (0.2/0.3/5) and tight (0.05/0.1/2) match rates, validity and composition.
"""
import argparse, csv, io, json, os, zipfile, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from jarvis.io.vasp.inputs import Poscar
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition
warnings.filterwarnings("ignore")

SCALARS = ["a", "b", "c", "alpha", "beta", "gamma"]

def read_zip(path):
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        rows = list(csv.DictReader(io.StringIO(z.read(name).decode())))
    return rows

def _batch(chunk):
    m_lb = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    m_std = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    m_tgt = StructureMatcher(ltol=0.05, stol=0.1, angle_tol=2)
    out = []
    for tgt, pred in chunk:
        try:
            ta = Poscar.from_string(tgt.replace("\\n", "\n")).atoms
            pa = Poscar.from_string(pred.replace("\\n", "\n")).atoms
        except Exception:
            out.append((False, False, None, False, False, None, False)); continue
        try:
            # compare reduced formulas as compositions (element order in the string is irrelevant)
            form_ok = Composition(pa.composition.reduced_formula) == Composition(ta.composition.reduced_formula)
            form_ok_jarvis_str = pa.composition.reduced_formula == ta.composition.reduced_formula
            z_ok = len(pa.elements) == len(ta.elements)
            ps, ts = pa.pymatgen_converter(), ta.pymatgen_converter()
            r = m_lb.get_rms_dist(ps, ts)
            lb = float(r[0]) if r is not None else None
            std = bool(m_std.fit(ps, ts)) if r is not None else False
            tight = bool(m_tgt.fit(ps, ts)) if std else False
            out.append((True, form_ok, lb, std, tight, z_ok, form_ok_jarvis_str))
        except Exception:
            out.append((False, False, None, False, False, False, False))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submission"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    res = {}
    ids_ref = None
    for k in SCALARS:
        rows = read_zip(os.path.join(args.submission_dir, f"AI-AtomGen-stem_{k}-c2db-test-mae.csv.zip"))
        ids = [r["id"] for r in rows]
        ids_ref = ids_ref or ids
        assert ids == ids_ref, f"id mismatch in {k}"
        err = np.array([abs(float(r["prediction"]) - float(r["target"])) for r in rows])
        res[f"{k}_mae"] = float(err.mean()); res[f"{k}_median"] = float(np.median(err)); res["N"] = len(rows)
    rows = read_zip(os.path.join(args.submission_dir, "AI-AtomGen-stem-c2db-test-rmse.csv.zip"))
    assert [r["id"] for r in rows] == ids_ref
    pairs = [(r["target"], r["prediction"]) for r in rows]
    chunks = [c for c in (pairs[i::args.workers] for i in range(args.workers)) if c]
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for o in ex.map(_batch, chunks): out.extend(o)
    n = len(out)
    rms = [o[2] for o in out if o[2] is not None]
    res.update({
        "valid_poscar_pct": 100.0 * sum(o[0] for o in out) / n,
        "exact_reduced_formula_pct": 100.0 * sum(o[1] for o in out) / n,
        "exact_reduced_formula_pct_jarvis_string_equal": 100.0 * sum(o[6] for o in out) / n,
        "z_multiplicity_acc_pct": 100.0 * sum(bool(o[5]) for o in out) / n,
        "lb_match_pct": 100.0 * len(rms) / n,
        "lb_matched": len(rms),
        "lb_rmsd_mean_matched": float(np.mean(rms)),
        "lb_rmsd_median_matched": float(np.median(rms)),
        "std_match_pct": 100.0 * sum(o[3] for o in out) / n,
        "tight_match_pct": 100.0 * sum(o[4] for o in out) / n,
    })
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
