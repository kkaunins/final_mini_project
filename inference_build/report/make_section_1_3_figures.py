"""Figures for report sections 1 and 3, drawn at the width of the report's text column.

    python make_section_1_3_figures.py

figure_1a_system_annotated.png : PS/PL partition with data formats, filter state and timing points
figure_1c_control_flow.png     : main loop of firmware/inference_main.c
figure_2_filters.png           : spectrum, response, delay and one recording (raw / FIR / IIR)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
import data  # noqa: E402

FIG = HERE / "figures"
FS = 102.459                    # measured sample rate
W = 7.05                        # text width of the report in inches
RED = "#B3261E"


def canvas(h_in, y_max):
    fig = plt.figure(figsize=(W, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, y_max); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, t, fc="white", fs=6.5, ec="#555555"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.2)


def line(ax, pts, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] if head else xs, ys[:-1] if head else ys, color="#333333", lw=0.8, solid_capstyle="butt")
    if head:
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333",
                                                          shrinkA=0, shrinkB=0, mutation_scale=7))


def tag(ax, x, y, t):
    ax.text(x, y, t, fontsize=6, color="white", weight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc=RED, ec="none"))


def fig_system():
    fig, ax = canvas(3.25, 46)
    for x, w, fc, ec, col, t in ((11.6, 55.4, "#F3F6FB", "#8AA1C8", "#3B62A0", "PL (xc7z020)"),
                                 (69, 19.6, "#FBF5EF", "#D9A982", "#A9551F", "PS (ARM Cortex-A9)")):
        ax.add_patch(FancyBboxPatch((x, 6.6), w, 38.6, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=1))
        ax.text(x + 1, 43.2, t, fontsize=7.5, color=col, weight="bold", va="center")

    box(ax, 0.4, 27, 8.4, 8, "IMU\nLSM6DSO32\n6 ch, int16", fs=5.9)
    box(ax, 13, 27, 11, 8, "SPI master +\nsequencer\n250 kHz clock")
    box(ax, 28, 33.6, 17, 7.6, "IIR, order 4, Q2.16\nstate: 1200 register bits\n(48 words, Q17.8)")
    box(ax, 28, 20.8, 17, 7.6, "FIR, 15 taps, Q2.16\nstate: 1440 register bits\n(90 words, int16)")
    box(ax, 48.5, 27, 7.6, 8, "Mux\nraw / IIR\n/ FIR")
    box(ax, 59, 27, 7, 8, "3 x AXI\nGPIO")
    box(ax, 70, 26, 17.6, 15, "Ring buffer\n256 x 6, int16\n\nNormalise window:\nsubtract mean, scale\nto int8 (every 0.25 s)")
    box(ax, 91.4, 27, 8.2, 8, "PC\nlive demo,\nlogging")
    box(ax, 13.5, 8.2, 22, 8.6, "CNN accelerator (HLS), 100 MHz\n8-bit weights, 3 weight sets\noutput: class + 5 x int32", fc="#E4ECF7")
    box(ax, 41.5, 8.2, 24, 8.6, "SNN accelerator (HLS), 100 MHz\nspike encoder + 64 recurrent LIF\noutput: class + 5 x int32", fc="#FBE8DA")
    box(ax, 70, 8.2, 17.6, 8.6, "Read results, compare\nwith the same networks\nin C, send packet")

    line(ax, [(8.8, 31), (13, 31)]); ax.text(10.2, 32, "SPI", fontsize=6, ha="center")
    line(ax, [(24, 31), (48.5, 31)])
    line(ax, [(26, 31), (26, 37.4), (28, 37.4)])
    line(ax, [(26, 31), (26, 24.6), (28, 24.6)])
    line(ax, [(45, 37.4), (46.7, 37.4), (46.7, 33.4), (48.5, 33.4)])
    line(ax, [(45, 24.6), (46.7, 24.6), (46.7, 28.6), (48.5, 28.6)])
    ax.text(36.4, 31.7, "raw: 6 x int16, seq. no., time", fontsize=5.6, ha="center")
    line(ax, [(56.1, 31), (59, 31)])
    line(ax, [(66, 31), (70, 31)])
    ax.text(61.7, 36, "5 x 32 bit,\nincl. flag", fontsize=5.8, ha="center", va="bottom")
    line(ax, [(87.6, 31), (91.4, 31)]); ax.text(94.5, 36, "UART\n115200 baud", fontsize=5.8, ha="center", va="bottom")
    # window to both accelerators
    line(ax, [(74, 26), (74, 19), (24.5, 19), (24.5, 16.8)])
    line(ax, [(53.5, 19), (53.5, 16.8)])
    ax.text(39, 17.2, "AXI4-Lite, 256 x 6 int8", fontsize=5.8, ha="center")
    # results back
    line(ax, [(65.5, 12.5), (70, 12.5)])
    line(ax, [(24.5, 8.2), (24.5, 7.3), (78.8, 7.3), (78.8, 8.2)])
    line(ax, [(87.6, 12.5), (95.5, 12.5), (95.5, 27)])

    tag(ax, 24.9, 34.0, "T0"); tag(ax, 46.7, 31.0 + 8.0, "T1"); tag(ax, 84.8, 27.6, "T2")
    tag(ax, 24.5, 19, "T3"); tag(ax, 53.5, 19, "T3"); tag(ax, 35.5, 8.6, "T4"); tag(ax, 65.5, 8.6, "T4")
    ax.text(0.4, 3.0, "Time per step:  T0 sample time-stamped (4 us resolution)   |   T0-T1 filter: IIR 0.30 ms, FIR 0.40 ms   |   T2 normalise window: 42 us\n"
                      "T3 write window: 104 us per network   |   T4 inference: CNN 127 us, SNN 182 us (mean)   |   T2-T4 are measured with the PS global timer",
            fontsize=6, va="center", linespacing=1.35)
    fig.savefig(FIG / "figure_1a_system_annotated.png", dpi=250)
    plt.close(fig)


def fig_control():
    fig, ax = canvas(1.75, 25)

    def diamond(cx, cy, w, h, t):
        ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                             fc="#F2F2F2", ec="#555555", lw=0.8))
        ax.text(cx, cy, t, ha="center", va="center", fontsize=6.2, linespacing=1.15)

    ps, cnn, snn = "#FBF5EF", "#E4ECF7", "#FBE8DA"
    box(ax, 0.6, 15.2, 13, 6.6, "Read PC command\n(filter / weight set)", fc=ps)
    diamond(26, 18.5, 17, 10.6, "New-sample\nflag changed?")
    box(ax, 39, 15.2, 17, 6.6, "Read 5 words; repeat if\nthe flag word changed", fc=ps)
    box(ax, 60, 15.2, 17, 6.6, "Store in ring buffer,\nsend sample packet", fc=ps)
    diamond(90.5, 18.5, 18.6, 10.6, "256 stored and\n26 new samples?")
    box(ax, 82, 2.4, 17, 6.6, "Copy and normalise\nwindow", fc=ps)
    box(ax, 62, 2.4, 16, 6.6, "CNN: write window,\nstart, wait for done", fc=cnn)
    box(ax, 42, 2.4, 16, 6.6, "SNN: write window,\nstart, wait for done", fc=snn)
    box(ax, 22, 2.4, 16, 6.6, "Run both in C and\ncompare results", fc=ps)
    box(ax, 2, 2.4, 16, 6.6, "Send result packet", fc=ps)
    line(ax, [(13.6, 18.5), (17.5, 18.5)]); line(ax, [(34.5, 18.5), (39, 18.5)])
    line(ax, [(56, 18.5), (60, 18.5)]); line(ax, [(77, 18.5), (81.2, 18.5)])
    line(ax, [(90.5, 13.2), (90.5, 9)])
    for a, b in ((82, 78), (62, 58), (42, 38), (22, 18)):
        line(ax, [(a, 5.7), (b, 5.7)])
    line(ax, [(7.1, 9), (7.1, 15.2)])
    line(ax, [(90.5, 23.8), (90.5, 24.5), (7.1, 24.5), (7.1, 21.8)])
    line(ax, [(26, 23.8), (26, 24.5)], head=False)
    ax.text(35.2, 19.3, "yes", fontsize=6); ax.text(91.3, 10.6, "yes", fontsize=6)
    ax.text(28.6, 22.7, "no", fontsize=6); ax.text(87.6, 22.7, "no", fontsize=6, ha="right")
    fig.savefig(FIG / "figure_1c_control_flow.png", dpi=250)
    plt.close(fig)


def fig_filters():
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
    fir = data.FIR_Q / (1 << data.FIR_FRAC)
    one = 1 << data.IIR_FRAC
    sos = np.array([[b0, b1, b2, one, -a1, -a2] for b0, b1, b2, a1, a2 in data.IIR_Q]) / one
    recs = data.load_recordings()
    split = data.split_recordings(recs)
    psd = []
    for r in recs:
        if split[r["path"]] == "train" and data.CLASSES[r["label"]] != "idle":
            fp, p = signal.welch(r["x"], FS, nperseg=min(256, len(r["x"])), nfft=512, detrend="constant", axis=0)
            psd.append(p)
    psd = np.mean(psd, axis=0)
    for name, sl in (("gyro", slice(0, 3)), ("accel", slice(3, 6))):
        c = psd[:, sl].sum(1)
        print(name, "power up to 8 Hz: %.2f %%" % (100 * c[fp <= 8].sum() / c.sum()))
    f = np.linspace(0, FS / 2, 2048)
    db = lambda h: 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    h_fir = signal.freqz(fir, worN=f, fs=FS)[1]
    h_iir = signal.sosfreqz(sos, worN=f, fs=FS)[1]
    gd = signal.group_delay(signal.sos2tf(sos), w=f, fs=FS)[1]
    print("gain at 8 / 25 Hz: FIR %.2f %.2f, IIR %.2f %.2f" % tuple(np.interp(v, f, db(h)) for h in (h_fir, h_iir) for v in (8, 25)))

    path = next(iter(sorted(data.OUR_BOARD.rglob("square_003.csv"))))
    x = data.load_csv(path)
    t = np.arange(len(x)) / FS
    s = (t >= 1.75) & (t <= 2.75)
    C = {"FIR": "#1F77B4", "IIR": "#E8710A"}
    fig, ax = plt.subplots(2, 2, figsize=(W, 3.1))
    a = ax[0, 0]
    a.semilogy(fp, psd[:, :3].sum(1), color="#2E7D32", label="gyro"); a.semilogy(fp, psd[:, 3:].sum(1), color="#7B4EA3", label="accel")
    a.set(title="(a) Motion spectrum, training set", ylabel="PSD [counts$^2$/Hz]", xlabel="Frequency [Hz]")
    a = ax[0, 1]
    a.plot(f, db(h_fir), C["FIR"], label="FIR"); a.plot(f, db(h_iir), C["IIR"], label="IIR")
    a.axvspan(0, 8, color="g", alpha=.08); a.axvspan(25, FS / 2, color="r", alpha=.08)
    a.set(title="(b) Response with quantised coefficients", ylabel="Gain [dB]", ylim=(-80, 5), xlabel="Frequency [Hz]")
    a = ax[1, 0]
    a.plot(f, np.full_like(f, 7000 / FS), C["FIR"], label="FIR"); a.plot(f, 1000 * gd / FS, C["IIR"], label="IIR")
    a.set(title="(c) Group delay", ylabel="Delay [ms]", ylim=(0, 80), xlabel="Frequency [Hz]")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.axvline(12, color="k", ls=":", lw=.8); a.set_xlim(0, FS / 2)
    a = ax[1, 1]
    a.plot(t[s], x[s, 2], color="0.6", lw=.9, label="raw")
    a.plot(t[s], data.fir_fixed(x)[s, 2], C["FIR"], lw=1.2, label="FIR"); a.plot(t[s], data.iir_fixed(x)[s, 2], C["IIR"], lw=1.2, label="IIR")
    a.set(title="(d) One side of a square, gyro z", ylabel="gz [counts]", xlabel="Time [s]")
    for a in ax.flat:
        a.grid(alpha=.35); a.legend(fontsize=6.5, loc="upper right")
    ax[1, 0].legend(fontsize=6.5, loc="center right")
    fig.tight_layout(pad=.4, h_pad=.8, w_pad=1)
    fig.savefig(FIG / "figure_2_filters.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    fig_system(); fig_control(); fig_filters()
