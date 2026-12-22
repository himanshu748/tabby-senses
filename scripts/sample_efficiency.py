"""How many logged rows does each detector need? (offline, per-row scores)

Context sizes are drawn from the training logs; every detector is scored on the
same held-out rows from different arms (seed 300).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from tabby_senses.detectors import (
    LightGBMDetector,
    LogisticDetector,
    RandomForestDetector,
    ResidualThreshold,
    TabPFNAPIDetector,
    context_sample,
)
from tabby_senses.sim import make_episodes, run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("detectors")  # comma list: threshold,lightgbm,tabpfn
    ap.add_argument("--train", type=Path, default=Path("data/train_rows.npz"))
    ap.add_argument("--sizes", default="32,64,128,256,512,1024")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--test-rows", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=Path("results/sample_efficiency.json"))
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--max-estimated-tokens", type=int, default=None)
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    dets = args.detectors.split(",")
    d = np.load(args.train)
    X, y = d["X"], d["y"]

    test = run(make_episodes(30, seed=300), mode="primary", log_rows=True)
    Xt_all, yt_all = np.concatenate(test.rows), np.concatenate(test.labels)
    Xt, yt = context_sample(Xt_all, yt_all, args.test_rows, seed=999, pos_frac=0.3)

    if "tabpfn" in dets:
        import tabpfn_client

        tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
        total = 0
        for n in sizes:
            q = tabpfn_client.estimate_cost(np.zeros((n, X.shape[1])), np.zeros((len(yt), X.shape[1])))
            total += int(q.estimated_cost) * len(seeds)
        print("quote:", json.dumps({"total": total, "sizes": sizes, "seeds": seeds, "test_rows": len(yt)}))
        if args.estimate_only:
            return
        if args.max_estimated_tokens is not None and total > args.max_estimated_tokens:
            raise SystemExit(f"quote {total} is above the cap {args.max_estimated_tokens}")

    out = json.loads(args.out.read_text()) if args.out.exists() else {"test_rows": int(len(yt)),
                                                                      "test_faulty": int(yt.sum()),
                                                                      "results": []}
    for name in dets:
        for n in sizes:
            for seed in seeds:
                Xc, yc = context_sample(X, y, n, seed=seed)
                if name == "threshold":
                    det = ResidualThreshold().fit(Xc, yc)
                elif name == "lightgbm":
                    det = LightGBMDetector(seed=seed).fit(Xc, yc)
                elif name == "random_forest":
                    det = RandomForestDetector(seed=seed).fit(Xc, yc)
                elif name == "logistic":
                    det = LogisticDetector(seed=seed).fit(Xc, yc)
                elif name == "tabpfn":
                    det = TabPFNAPIDetector(usage_path=Path("results/usage_log.jsonl"))
                    det.model.fit_mode = "fit_preprocessors"
                    det.fit(Xc, yc)
                else:
                    raise SystemExit(f"unknown detector {name}")
                p = det.predict_proba(Xt)
                row = {"detector": name, "context": n, "seed": seed,
                       "f1": round(float(f1_score(yt, p >= 0.5)), 4),
                       "recall": round(float(np.mean(p[yt == 1] >= 0.5)), 4),
                       "false_alarm_rate": round(float(np.mean(p[yt == 0] >= 0.5)), 4)}
                if name != "threshold":
                    row["auc"] = round(float(roc_auc_score(yt, p)), 4)
                    row["ap"] = round(float(average_precision_score(yt, p)), 4)
                out["results"] = [r for r in out["results"]
                                  if not (r["detector"] == name and r["context"] == n and r["seed"] == seed)]
                out["results"].append(row)
                print(json.dumps(row))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
