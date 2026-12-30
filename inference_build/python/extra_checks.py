"""Extra evidence for the report, no board needed. Writes results/extra_checks.json.

1. filters : FIR/IIR streams captured from the board by the recording build vs the Python models,
             plus missing samples (sequence gaps) in those recordings.
2. packets : corrupted, truncated and missing UART packets fed to the PC-side parser (board_link.py).
3. robust  : held-out test windows changed on purpose (speed, orientation, amplitude, cut short).
             SIMULATED changes of real recordings, kept separate from the main test results.

    python extra_checks.py
"""
import json
import struct

import numpy as np

import board_link
import data
import models

RES = data.IB / "results"
REC = data.ROOT / "recording_build"
IIR_SETTLE = 200          # samples: the IIR state before the recording started is unknown


def read(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d["seq"].astype(int), np.column_stack([d[c] for c in data.CHANNELS]).astype(np.int64)


def check_filters():
    out = dict(recordings=0, samples=0, missing_samples=0)
    for c in ("fir", "iir"):
        out[c] = dict(values=0, different=0, max_abs_diff=0)
    for f in sorted((REC / "gesture_data").rglob("*.csv")):
        rel = f.relative_to(REC / "gesture_data")
        seq, raw = read(f)
        out["recordings"] += 1
        out["samples"] += len(seq)
        step = np.diff(seq) & 0xFFFF
        out["missing_samples"] += int((step - 1).sum())
        for c, skip in (("fir", len(data.FIR_Q) - 1), ("iir", IIR_SETTLE)):
            s2, hw = read(REC / f"gesture_data_{c}" / rel)
            assert np.array_equal(seq, s2)
            for a, b in zip(np.r_[0, np.flatnonzero(step != 1) + 1], np.r_[np.flatnonzero(step != 1) + 1, len(seq)]):
                if b - a <= skip:
                    continue
                d = np.abs(data.apply_filter(raw[a:b], c)[skip:] - hw[a:b][skip:])
                out[c]["values"] += int(d.size)
                out[c]["different"] += int((d > 0).sum())
                out[c]["max_abs_diff"] = max(out[c]["max_abs_diff"], int(d.max()))
    return out


class FakeSerial:
    """Hands the parser the bytes in small random pieces, like a real UART."""
    def __init__(self, blob, rng):
        self.b, self.rng = blob, rng

    @property
    def in_waiting(self):
        return int(self.rng.integers(1, 40))

    def read(self, n):
        r, self.b = self.b[:n], self.b[n:]
        return r


def packet(seq, x):
    p = b"\xA5\x5A\x01" + struct.pack("<HI6h", seq, seq * 2400, *x)
    return p + bytes([sum(p[2:]) & 0xFF])


def check_packets(n=5000):
    res = {}
    for case in ("clean", "bit_flip", "byte_lost", "packet_lost", "noise_between"):
        rng = np.random.default_rng(1)
        X = rng.integers(-3000, 3000, (n, 6))
        bad, blob = set(), bytearray()
        for i in range(n):
            p = bytearray(packet(i, X[i].tolist()))
            if case != "clean" and i % 50 == 25:
                if case != "noise_between":
                    bad.add(i)
                k = int(rng.integers(0, len(p)))
                if case == "bit_flip":
                    p[k] ^= 1 << int(rng.integers(0, 8))
                elif case == "byte_lost":
                    del p[k]
                elif case == "packet_lost":
                    p = bytearray()
                else:
                    blob += rng.integers(0, 256, 15, dtype=np.uint8).tobytes()
            blob += p
        link = board_link.Board.__new__(board_link.Board)
        link.s, link.buf, link.text = FakeSerial(bytes(blob), rng), bytearray(), []
        got = []
        while link.s.b:
            got += list(link.packets())
        good = [g for g in got if g["type"] == 1 and g["seq"] < n and g["x"] == X[g["seq"]].tolist()]
        res[case] = dict(sent=n, damaged=len(bad), received_correct=len({g["seq"] for g in good}),
                         accepted_wrong=len(got) - len(good),
                         intact_but_lost=n - len(bad) - len({g["seq"] for g in good} - bad))
    return res


def rotate(w, deg, axis):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[j, j], R[i, j], R[j, i] = c, c, -s, s
    return np.concatenate([w[..., :3] @ R.T, w[..., 3:] @ R.T], -1)


def speed(w, k):
    """Same path drawn k times faster: time / k, gyro * k, motion part of accel * k^2, rest held at the ends."""
    n = w.shape[1]
    t = np.clip((np.arange(n) - n / 2) * k + n / 2, 0, n - 1)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    fr = (t - lo)[None, :, None]
    v = w[:, lo] * (1 - fr) + w[:, hi] * fr
    g = w[..., 3:].mean(1, keepdims=True)
    inside = ((np.arange(n) - n / 2) * k + n / 2 >= 0) & ((np.arange(n) - n / 2) * k + n / 2 <= n - 1)
    gy = v[..., :3] * k * inside[None, :, None]
    ac = g + (v[..., 3:] - g) * k ** 2 * inside[None, :, None]
    return np.concatenate([gy, ac], -1)


def cut(w, keep):
    """Only the first part of the window, then the hand stops (last accel held, gyro 0)."""
    v = w.copy()
    m = int(w.shape[1] * keep)
    v[:, m:, :3] = 0
    v[:, m:, 3:] = v[:, m - 1:m, 3:]
    return v


def check_robust(cond="iir"):
    sets, norm = data.build(cond)
    cnn = load_int("cnn", cond)
    snn = load_int("snn", cond)
    res = {}
    cases = {"unchanged": lambda w: w,
             "speed x0.7": lambda w: speed(w, 0.7), "speed x1.4": lambda w: speed(w, 1.4),
             "amplitude x0.5": lambda w: w * 0.5, "amplitude x1.5": lambda w: w * 1.5,
             "first half only": lambda w: cut(w, 0.5)}
    for deg in (20, 45, 90):
        for ax, name in enumerate("xyz"):
            cases[f"rotated {deg} deg about {name}"] = lambda w, d=deg, a=ax: rotate(w, d, a)
    for part in ("val", "test"):
        W, y, _ = sets[part]
        W = W.astype(np.float64)
        for name, fn in cases.items():
            Q = data.normalise(np.clip(np.round(fn(W)), -32768, 32767).astype(np.int64), norm)
            pc = np.array([models.cnn_int_ref(cnn, q.T).argmax() for q in Q])
            ps = np.array([models.snn_int_ref(snn, q.T)[0].argmax() for q in Q])
            res.setdefault(name, {})[part] = dict(cnn=round(float((pc == y).mean()), 4),
                                                  snn=round(float((ps == y).mean()), 4))
            if name == "unchanged":
                idle, nc = data.CLASSES.index("idle"), y != data.CLASSES.index("idle")
                res[name][part].update(
                    idle_called_gesture=dict(cnn=round(float((pc[~nc] != idle).mean()), 4), snn=round(float((ps[~nc] != idle).mean()), 4)),
                    gesture_called_idle=dict(cnn=round(float((pc[nc] == idle).mean()), 4), snn=round(float((ps[nc] == idle).mean()), 4)))
            print(part, name, res[name][part], flush=True)
    return dict(condition=cond, cases=res)


def load_int(kind, cond):
    z = np.load(RES / "models" / f"{kind}_{cond}_int.npz")
    if kind == "snn":
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    return dict(layers=[dict(w=z[f"w{i}"], b=z[f"b{i}"], shift=int(z[f"s{i}"]), k=k, stride=s, pad=pad)
                        for i, (_, _, _, k, s, pad) in enumerate(models.CNN_LAYERS)],
                fc_w=z["fc_w"], fc_b=z["fc_b"])


if __name__ == "__main__":
    out = dict(filters_board_vs_model=check_filters(), packet_faults=check_packets())
    print(json.dumps(out, indent=1), flush=True)
    out["robustness_simulated"] = check_robust()
    (RES / "extra_checks.json").write_text(json.dumps(out, indent=1))
