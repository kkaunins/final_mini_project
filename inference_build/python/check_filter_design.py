"""Reproduce the two filter designs in memory. Put this file next to data.py.

python check_filter_design.py
python check_filter_design.py --check-training
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

import data

# Import the original functions without running either script's main() or exports.
sys.path.insert(0, str(data.ROOT / "code"))
import fir_design as fir
import iir_design as iir


def design_rate():
    """Recover the rate from original board timestamps, using training files only."""
    folder = data.ROOT / "code" / "gesture_data" / "Filter_session"
    split = json.loads((folder / "split.json").read_text(encoding="utf-8-sig"))
    intervals = []
    for name, part in split.items():
        if part == "train":
            t = np.loadtxt(folder / name, delimiter=",", skiprows=1, usecols=0)
            intervals.append(np.diff(t))
    return 1 / np.median(np.concatenate(intervals))


def rebuild(fs):
    fc = fir.CUTOFF_HZ
    print(f"Board design rate: {fs:.3f} Hz | Dataset nominal rate: {data.FS:g} Hz")
    print(f"Cutoff: {fc:g} Hz | Passband: 0-{fir.PASS:g} Hz | Stopband starts at {fir.STOP:g} Hz")
    print(f"Max passband deviation: {fir.MAX_PASS_DB:g} dB | Min stopband rejection: {fir.MIN_STOP_DB:g} dB")

    # The original FIR selects the shortest passing odd length after quantization.
    trials = [fir.candidate(n, fs, fc) for n in range(7, 42, 2)]
    best = next(row for row in trials if row["meets_targets"])
    n = best["taps"]
    print("\nFIR candidates near the first passing length")
    print("Taps   Pass dev.   Stop rejection   Group delay")
    for row in trials:
        if abs(row["taps"] - n) <= 2:
            print(f"{row['taps']:4d}   {row['pass_max_abs_db']:6.2f} dB"
                  f"      {row['stop_min_db']:6.2f} dB     {row['delay_ms']:6.2f} ms")
    _, fir_q, _ = fir.design_fir(n, fs, fc)

    # Rebuild the deployed Butterworth IIR as two second-order sections.
    sos = signal.butter(4, fc, fs=fs, output="sos")
    iir_q = iir.quantize(sos)
    b, a = signal.sos2tf(iir.float_sos(iir_q))
    freq = np.linspace(0.5, fir.PASS, 50)
    delay = signal.group_delay((b, a), w=freq, fs=fs)[1] * 1000 / fs
    print(f"\nIIR order 4: mean group delay {delay.mean():.2f} ms over 0.5-{fir.PASS:g} Hz")
    print(f"IIR delay varies from {delay.min():.2f} to {delay.max():.2f} ms in that band.")

    # data.py reads its coefficients directly from inference_build/rtl/*.vhd.
    fir_ok = fir.FRAC == data.FIR_FRAC and np.array_equal(fir_q, data.FIR_Q)
    iir_ok = iir.COEF_FRAC == data.IIR_FRAC and np.array_equal(iir_q, data.IIR_Q)
    print(f"VHDL coefficient match: FIR {fir_ok} | IIR {iir_ok}")
    if not (fir_ok and iir_ok):
        raise SystemExit("Check the design rate and VHDL packages before comparing the outputs.")
    return fir_q, iir_q


def compare_training(folder, fir_q, iir_q):
    """Check two Python implementations on identical input, before windowing."""
    split = json.loads((data.IB / "results" / "split.json").read_text(encoding="utf-8-sig"))
    paths = [folder / name for name, part in split.items() if part == "train"]
    if not paths or not folder.is_dir():
        raise SystemExit(f"Check your training dataset path: {folder}")
    print(f"\nChecking {len(paths)} training recordings from {folder} ...", flush=True)
    total = 0
    for path in paths:
        x = data.load_csv(path)
        # Each call starts a new recording with its own filter history.
        y_fir = fir.fir_fixed(x, fir_q)[0]
        y_iir = iir.filter_fixed(x, iir_q)[0]
        for kind, expected in (("fir", y_fir), ("iir", y_iir)):
            actual = data.apply_filter(x, kind)
            if not np.array_equal(expected, actual):
                row, col = np.argwhere(expected != actual)[0]
                raise SystemExit(f"{kind} mismatch in {path}, sample {row}, channel {data.CHANNELS[col]}")
        total += x.size
    print(f"Design scripts vs data.py: {total:,} matching values per filter (all six channels).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-training", action="store_true", help="Also compare both fixed-point Python implementations")
    parser.add_argument("--dataset", type=Path, default=data.DATASET)
    args = parser.parse_args()
    q_fir, q_iir = rebuild(design_rate())
    if args.check_training:
        compare_training(args.dataset, q_fir, q_iir)
