"""Live demo: shows the IMU stream and the CNN / SNN decisions made on the board.

    python live_demo.py                 # COM6, prompted mode
    python live_demo.py --port COM7 --log

Two modes (key m switches):
  prompted   (default) press SPACE -> 3-2-1 countdown -> GO: do ONE gesture within the 4 s recording
             (grey band in the plot). The board classifies every 0.25 s the last 2.46 s (256 samples);
             all windows that lie completely inside the 4 s recording vote, the result is shown at the end
             (majority, ties broken by the summed scores). Start the gesture right at GO.
  continuous the board's decision every 0.25 s, majority of the last 3.
Keys 0 = raw, 1 = IIR, 2 = FIR switch the PL stream and the weight set together.
Scored test: python live_demo.py --test K      (K = letter of the person)
  asks for every gesture 10 times in mixed order (--trials changes this) and writes the requested and the
  recognised gesture of every trial to results/live_test_<letter>_<time>.csv. x = the last trial was
  performed wrongly: it stays in the file as invalid and is asked again. --filter raw|IIR|FIR, --note "text".
With --log every board decision (and in prompted mode every trial) is appended to results/live_log_<time>.csv.
"""
import argparse
import collections
import csv
import time

import matplotlib.pyplot as plt
import numpy as np

import board_link as bl
import data

SET_NAMES = ["raw", "IIR", "FIR"]
SHOW_S = 6.0                         # seconds of signal in the plot
REC_S = 4.0                          # prompted recording length
COUNTDOWN_S = 3.0
WIN = data.WIN                       # 256 samples per network window


def vote(results, key_cls, key_score):
    """Majority of the window decisions; ties -> largest summed score among the tied classes."""
    cnt = collections.Counter(r[key_cls] for r in results)
    top = max(cnt.values())
    tied = [c for c, n in cnt.items() if n == top]
    tot = np.sum([r[key_score] for r in results], axis=0)
    best = max(tied, key=lambda c: tot[c])
    return best, cnt


def test_plan(trials):
    """Every gesture once per round, each round in a different (repeatable) order."""
    rng = np.random.default_rng(0)
    return [data.CLASSES[k] for _ in range(trials) for k in rng.permutation(len(data.CLASSES))]


def test_summary(rows):
    ok = [r for r in rows if r["valid"]]
    lines = [f"{len(ok)} valid trials, {len(rows) - len(ok)} invalid"]
    for c in data.CLASSES + ["all"]:
        R = [r for r in ok if c in (r["requested"], "all")]
        lines.append(f"  {c:9s} CNN {sum(r['cnn'] == r['requested'] for r in R)}/{len(R)}   "
                     f"SNN {sum(r['snn'] == r['requested'] for r in R)}/{len(R)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=bl.PORT)
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--test", metavar="LETTER", help="scored test with this person")
    ap.add_argument("--trials", type=int, default=10, help="trials per gesture in the scored test")
    ap.add_argument("--filter", choices=SET_NAMES, default="IIR", help="filter for the scored test")
    ap.add_argument("--note", default="", help="stored with every trial of the scored test")
    args = ap.parse_args()
    plan = test_plan(args.trials) if args.test else []
    trials = []                          # finished trials of the scored test
    n_valid = lambda: sum(r["valid"] for r in trials)
    test_path = data.IB / "results" / f"live_test_{args.test}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    def save_test():
        with open(test_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trials[0]))
            w.writeheader()
            w.writerows(trials)

    def ask():
        if not args.test:
            return "press SPACE, then do one gesture at GO"
        if n_valid() == len(plan):
            return "TEST FINISHED - close this window"
        return f"{n_valid() + 1}/{len(plan)}: {plan[n_valid()].upper()}   (SPACE = start)"

    b = bl.Board(args.port, timeout=0.01)
    b.send(b"v")
    info = b.info()
    if args.test:
        if info is None:
            raise SystemExit("no answer from the board: is it programmed, and is this the right COM port?")
        b.send(str(SET_NAMES.index(args.filter)).encode())
    cps = info["cps"] if info else 325_000_000
    rec_n = int(round(REC_S * data.FS))
    hist = int(SHOW_S * data.FS)

    st = dict(mode="prompted", phase="idle", t_go=0.0, start=0, results=[], msg=ask(),
              n=0, last=None, set=None)
    sig = collections.deque(maxlen=hist)
    votes = {"cnn": collections.deque(maxlen=3), "snn": collections.deque(maxlen=3)}
    logw = logf = None
    if args.log:
        path = data.IB / "results" / f"live_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        logf = open(path, "w", newline="")
        logw = csv.writer(logf)
        logw.writerow(["pc_time", "kind", "seq", "set", "cnn", "snn", "cnn_us", "snn_us", "cnn_arm_us", "snn_arm_us",
                       "n_in", "n_hid", "cnn_votes", "snn_votes"])
        print("logging to", path)

    plt.ion()
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 1.1, 0.5, 1])
    ax_g, ax_a = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    ax_m = fig.add_subplot(gs[2, :]); ax_m.axis("off")
    ax_c, ax_s = fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1])
    lg = [ax_g.plot([], [], lw=1, label=n)[0] for n in data.CHANNELS[:3]]
    la = [ax_a.plot([], [], lw=1, label=n)[0] for n in data.CHANNELS[3:]]
    ax_g.legend(loc="upper left", ncol=3, fontsize=8); ax_a.legend(loc="upper left", ncol=3, fontsize=8)
    ax_g.set_ylabel("gyro [counts]"); ax_a.set_ylabel("accel [counts]")
    spans = [ax.axvspan(0, 0, color="0.85", zorder=0) for ax in (ax_g, ax_a)]
    big = ax_m.text(0.5, 0.5, "", ha="center", va="center", fontsize=20, weight="bold", transform=ax_m.transAxes)
    bc = ax_c.bar(data.CLASSES, [0] * 5, color="#4C72B0")
    bs = ax_s.bar(data.CLASSES, [0] * 5, color="#DD8452")
    title = fig.suptitle("waiting for the board ...")

    def on_key(ev):
        if args.test and ev.key == "x" and st["phase"] == "done" and trials and trials[-1]["valid"]:
            trials[-1]["valid"] = 0
            save_test()
            st.update(phase="idle", msg="again  " + ask())
            return
        if args.test and (ev.key in ("0", "1", "2", "m") or n_valid() == len(plan)):
            return                          # fixed filter and mode during a scored test
        if ev.key in ("0", "1", "2"):
            b.send(ev.key.encode())
            for v in votes.values():
                v.clear()
            st.update(phase="idle", msg=ask())
        elif ev.key == "m":
            st["mode"] = "continuous" if st["mode"] == "prompted" else "prompted"
            st.update(phase="idle", msg=ask())
        elif ev.key == " " and st["mode"] == "prompted" and st["phase"] in ("idle", "done"):
            st.update(phase="countdown", t_go=time.time() + COUNTDOWN_S, results=[])
    fig.canvas.mpl_connect("key_press_event", on_key)

    def show_scores(cnn_vals, snn_vals):
        for bars, vals, ax in ((bc, cnn_vals, ax_c), (bs, snn_vals, ax_s)):
            v = np.array(vals, float)
            for r, h in zip(bars, v):
                r.set_height(h)
            ax.set_ylim(min(0, v.min()) * 1.1 - 1, max(1, v.max()) * 1.1)

    t_draw = 0.0
    while plt.fignum_exists(fig.number):
        for p in b.packets():
            if p["type"] in bl.SAMPLE:
                sig.append(p["x"]); st["n"] += 1
            elif p["type"] == bl.LIVE:
                st["last"] = p; st["set"] = p["set"]
                votes["cnn"].append(p["cnn_cls"]); votes["snn"].append(p["snn_cls"])
                end = st["n"]                       # window = the 256 samples up to here
                if st["phase"] == "recording" and end - WIN >= st["start"] and end <= st["start"] + rec_n:
                    st["results"].append(p)
                if logw:
                    us = lambda k: round(p[k] / cps * 1e6, 1)
                    logw.writerow([round(time.time(), 3), "window", p["id"], SET_NAMES[p["set"]],
                                   data.CLASSES[p["cnn_cls"]], data.CLASSES[p["snn_cls"]], us("t_cnn"), us("t_snn"),
                                   us("t_cnn_sw"), us("t_snn_sw"), p["n_in"], p["n_hid"], "", ""])

        # prompted-mode state machine (time for the countdown, sample count for the recording)
        if st["phase"] == "countdown":
            left = st["t_go"] - time.time()
            if left > 0:
                st["msg"] = f"get ready ... {int(np.ceil(left))}"
            else:
                st.update(phase="recording", start=st["n"])
        if st["phase"] == "recording":
            done_n = st["n"] - st["start"]
            st["msg"] = f"GO!  do the gesture   {max(0.0, REC_S - done_n / data.FS):.1f} s"
            if done_n >= rec_n + 30:                # + margin for the last result packet
                res = st["results"]
                if not res:
                    st.update(phase="done", msg="no complete window received - try again (SPACE)")
                else:
                    cc, ccnt = vote(res, "cnn_cls", "cnn_logits")
                    sc, scnt = vote(res, "snn_cls", "snn_scores")
                    n = len(res)
                    st.update(phase="done", msg=f"CNN: {data.CLASSES[cc]} ({ccnt[cc]}/{n})      "
                                                f"SNN: {data.CLASSES[sc]} ({scnt[sc]}/{n})      SPACE = again")
                    show_scores(np.sum([r["cnn_logits"] for r in res], 0), np.sum([r["snn_scores"] for r in res], 0))
                    fmt = lambda c: " ".join(f"{data.CLASSES[k]}:{v}" for k, v in c.items())
                    if args.test:
                        want = plan[n_valid()]
                        trials.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), person=args.test,
                                           filter=SET_NAMES[res[0]["set"]], requested=want, cnn=data.CLASSES[cc],
                                           snn=data.CLASSES[sc], valid=1, windows=n, cnn_votes=fmt(ccnt),
                                           snn_votes=fmt(scnt), note=args.note))
                        save_test()
                        st["msg"] = f"CNN: {data.CLASSES[cc]}   SNN: {data.CLASSES[sc]}   (x = redo)\n{ask()}"
                    if logw:
                        logw.writerow([round(time.time(), 3), "trial", "", SET_NAMES[res[0]["set"]], data.CLASSES[cc],
                                       data.CLASSES[sc], "", "", "", "", "", "", fmt(ccnt), fmt(scnt)])

        if time.time() - t_draw > 0.08 and sig:
            t_draw = time.time()
            s = np.array(sig)
            x = (st["n"] - len(s) + np.arange(len(s))) / data.FS
            for k, ln in enumerate(lg): ln.set_data(x, s[:, k])
            for k, ln in enumerate(la): ln.set_data(x, s[:, 3 + k])
            x1 = st["n"] / data.FS
            for ax, part in ((ax_g, s[:, :3]), (ax_a, s[:, 3:])):
                ax.set_xlim(x1 - SHOW_S, x1)
                m = max(500, np.abs(part).max() * 1.1)
                ax.set_ylim(-m, m)
            if st["phase"] in ("recording", "done") and st["mode"] == "prompted":
                a0 = st["start"] / data.FS
                a1 = min(st["n"], st["start"] + rec_n) / data.FS
                for sp in spans:
                    sp.set_x(a0); sp.set_width(a1 - a0)
            else:
                for sp in spans:
                    sp.set_width(0)
            last = st["last"]
            if st["mode"] == "continuous" and last:
                maj = {k: data.CLASSES[collections.Counter(v).most_common(1)[0][0]] for k, v in votes.items() if v}
                show_scores(last["cnn_logits"], last["snn_scores"])
                big.set_text(f"CNN: {maj.get('cnn', '')}      SNN: {maj.get('snn', '')}")
                big.set_color("black")
            else:
                big.set_text(st["msg"])
                big.set_color({"countdown": "#C44E52", "recording": "#2E8B57"}.get(st["phase"], "black"))
            if last:
                ax_c.set_title(f"CNN scores   ({last['t_cnn'] / cps * 1e6:.0f} us in PL, "
                               f"{last['t_cnn_sw'] / cps * 1e6:.0f} us on ARM)", fontsize=9)
                ax_s.set_title(f"SNN scores   ({last['t_snn'] / cps * 1e6:.0f} us in PL, "
                               f"{last['n_in']} in / {last['n_hid']} hidden spikes)", fontsize=9)
                title.set_text(f"mode: {st['mode']} (m)   filter + weights: {SET_NAMES[last['set']]} "
                               f"(0 raw, 1 IIR, 2 FIR)   SPACE = record 4 s")
            fig.canvas.draw_idle()
        plt.pause(0.01)
    if logf:
        logf.close()
    b.close()
    if trials:
        print(test_summary(trials))
        print("saved", test_path)


if __name__ == "__main__":
    main()
