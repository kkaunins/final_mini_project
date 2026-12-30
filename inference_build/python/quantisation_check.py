"""Effect of 8-bit weights on accuracy, for all 6 configurations (test user = igor).

    python quantisation_check.py [cnn_iir snn_iir ...]

Repeats train.py with the same seed and evaluates the network at three points:
    float      after the float training, before any quantisation
    direct     the same weights rounded to int8, without further training
    qat        after quantisation-aware training (the deployed models)
"qat" is also compared with results/metrics/<model>_<cond>.json: equal numbers mean that the run
reproduced the deployed models. The deployed models are not changed.
The numbers depend slightly on the number of CPU threads: if a configuration does not reproduce the deployed
model, run it alone (python quantisation_check.py cnn_iir), which uses the same default as train.py.
Output: results/metrics/quantisation_check.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import data
import models
import train


def accuracy(kind, m, sets, norm):
    out = {}
    for part in ("val", "test"):
        W, y, _ = sets[part]
        X = train.to_t(data.normalise(W, norm))
        p = train.predict(m, X, m.encode(X) if kind == "snn" else None)
        out[part] = round(float((p == y).mean()), 4)
    return out


def run(kind, cond):
    sets, norm = data.build(cond)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    (Wtr, ytr, _), (Wva, yva, _) = sets["train"], sets["val"]
    Xva = train.prep(Wva, norm)
    cnn = kind == "cnn"
    m = models.CNN() if cnn else models.SNN()
    sp = None if cnn else m.encode(Xva)
    ep, qep, lr, qlr = (40, 12, 2e-3, 3e-4) if cnn else (30, 10, 5e-3, 1e-3)      # as in train.train_model
    train.fit(m, Wtr, ytr, Xva, yva, norm, ep, lr, 128, rng, True, sp, tag=f"{kind}/{cond} float")
    row = dict(model=kind, cond=cond, float=accuracy(kind, m, sets, norm))
    if cnn:
        m.calibrate(train.prep(Wtr[:2048], norm))
    else:
        m.calibrate()
    row["direct"] = accuracy(kind, m, sets, norm)
    train.fit(m, Wtr, ytr, Xva, yva, norm, qep, qlr, 128, rng, True, sp, tag=f"{kind}/{cond} qat")
    row["qat"] = accuracy(kind, m, sets, norm)
    dep = json.loads((train.RES / "metrics" / f"{kind}_{cond}.json").read_text())
    row["deployed"] = {p: round(dep[p]["accuracy"], 4) for p in ("val", "test")}
    row["reproduces_deployed"] = row["qat"] == row["deployed"]
    print("==", row, flush=True)
    return row


if __name__ == "__main__":
    # optional: configurations to run, e.g. "cnn_iir snn_iir"; results are merged into the output file
    todo = sys.argv[1:] or [f"{k}_{c}" for c in data.CONDITIONS for k in ("cnn", "snn")]
    out = train.RES / "metrics" / "quantisation_check.json"
    if len(todo) > 1:                               # one process per configuration, 4 at a time
        for c in data.CONDITIONS:
            data.build(c)                           # fill the cache before the processes start
        with ProcessPoolExecutor(4, initializer=torch.set_num_threads, initargs=(2,)) as ex:
            new = list(ex.map(run, *zip(*(t.split("_") for t in todo))))
    else:
        new = [run(*todo[0].split("_"))]
    rows = {(r["model"], r["cond"]): r for r in (json.loads(out.read_text()) if out.exists() else []) + new}
    out.write_text(json.dumps(list(rows.values()), indent=1))
