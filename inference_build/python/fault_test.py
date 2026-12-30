"""On-board fault test: send damaged replay frames and check that the board rejects them and recovers.

    python fault_test.py --port COM6            # about 2 minutes

Cases, each repeated --repeat times (default 20):
    cut_off          the frame stops after a random number of data bytes
    wrong_checksum   the last byte is wrong
    invalid_set      only the header is sent, with weight set 3-255 (valid: 0, 1, 2)
    invalid_set_full the same with all data bytes. The firmware stops reading after the header, so the
                     data bytes are then taken as commands; this shows whether it still recovers.
Pass for one repeat = no result packet for the damaged frame, an error packet with its id, and correct
outputs (identical to Python) for the valid window that is sent directly after it.
Writes results/fault_test.json.
"""
import argparse
import json
import time

import numpy as np

import board_link as bl
import data
from replay_test import frame

RES = data.IB / "results"
CASES = ("cut_off", "wrong_checksum", "invalid_set", "invalid_set_full")


def damaged(case, wid, W, rng):
    f = frame(1, wid, W)
    if case == "cut_off":
        return f[:4 + int(rng.integers(1, len(f) - 5))]
    if case == "wrong_checksum":
        return f[:-1] + bytes([(f[-1] + int(rng.integers(1, 256))) & 0xFF])
    bad = f[:1] + bytes([int(rng.integers(3, 256))]) + f[2:]
    return bad[:4] if case == "invalid_set" else bad


def settle(b, quiet=0.8, limit=10.0):
    """Discard packets until nothing has arrived for `quiet` seconds (longer than the board's 0.5 s timeout)."""
    t0 = last = time.time()
    got = []
    while time.time() - last < quiet and time.time() - t0 < limit:
        n = b.s.in_waiting
        got += list(b.packets())
        if n:
            last = time.time()
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=bl.PORT)
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()
    z = np.load(RES / "replay_set.npz")
    W, exp_c, exp_s = z["iir_W"], z["iir_cnn_logits"], z["iir_snn_scores"]
    rng = np.random.default_rng(0)
    b = bl.Board(args.port)
    b.send(b"q")
    settle(b, 0.3)
    if b.info() is None:
        raise SystemExit("no answer from the board: is it programmed, and is this the right COM port?")

    def valid(wid):
        i = int(rng.integers(len(W)))
        b.send(frame(1, wid, W[i]))
        r = b.wait_for(lambda p: p["type"] in (bl.REPLAY, bl.ERROR) and p["id"] == wid, 5.0)
        return (r is not None and r["type"] == bl.REPLAY and r["flags"] == 3
                and r["cnn_logits"] == exp_c[i].tolist() and r["snn_scores"] == exp_s[i].tolist())

    if not valid(1):
        raise SystemExit("a valid window already fails: check the board with replay_test.py --max 20 first")
    res, wid = {}, 100
    for case in CASES:
        n = dict(sent=0, error_packet=0, wrongly_accepted=0, recovered=0)
        for _ in range(args.repeat):
            wid += 2
            b.send(damaged(case, wid, W[int(rng.integers(len(W)))], rng))
            b.s.flush()
            got = settle(b)
            n["sent"] += 1
            n["error_packet"] += any(p["type"] == bl.ERROR and p["id"] == wid for p in got)
            n["wrongly_accepted"] += any(p["type"] == bl.REPLAY for p in got)
            b.send(b"q")                                  # stray bytes may have switched live packets on
            settle(b, 0.2)
            n["recovered"] += valid(wid + 1)
        n["pass"] = n["error_packet"] == n["recovered"] == n["sent"] and n["wrongly_accepted"] == 0
        res[case] = n
        print(case, n, flush=True)
    b.send(b"1")                                          # back to the default: IIR, live packets on
    b.send(b"v")
    b.close()
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RES / "fault_test.json").write_text(json.dumps(res, indent=1))
    print("written results/fault_test.json")


if __name__ == "__main__":
    main()
