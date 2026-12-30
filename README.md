# FPGA-Based IMU Gesture Recognition

Recognises hand gestures (circle, square, triangle, stroke and idle) from an LSM6DSO32 motion sensor on a
PYNQ-Z2 board (Zynq-7020). A CNN and a spiking neural network (SNN) run in the FPGA logic and are compared
on raw, FIR-filtered and IIR-filtered data.

```
IMU --SPI--> FIR / IIR filters --> stream selection --> PS: window + normalisation --> CNN and SNN --> UART --> PC
             [------------- FPGA logic -----------]     [------ ARM core ------]    [FPGA logic]
```

## Repository structure

| Folder | Contents |
|---|---|
| `inference_build/` | **The final system:** VHDL, HLS accelerators, firmware, training, live demo and results. Start with its [README](inference_build/README.md). |
| `inference_build/report/` | Figures and code excerpts linked from the report |
| `recording_build/` | Earlier build without the neural networks, used to test the filters and record gestures |
| `code/` | Filter design (`fir_design.py`, `iir_design.py`) and filter checks on the board (`verify_hw_*.py`) |
| `DATA/` | Dataset: original recordings (`dataset_raw`), the version used for training (`dataset_converted`) and the converter |
| `TESTS/filter_report/` | Filter analysis, simulation test vectors and implementation reports |
| `images/` | Block diagrams |

## Installation

The project uses Python 3.12 and Vivado / Vitis 2026.1.

```
python -m pip install -r requirements.txt
python -m pip install torch
```

The live demo, replay and offline filter checks can run without PyTorch. Training, model export and the result plotting script use PyTorch.

## Running the live demo

1. Connect the board over USB, with the boot jumper on JTAG.
2. From `inference_build`, run `xsdb scripts/program_board.tcl` using the Vitis 2026.1 environment. The bitstream, firmware and PS initialisation script are included.
3. In `inference_build/python`, start the demo with your serial port: `python live_demo.py --port COM6 --log`

Press Space, wait for the countdown and make one gesture. Keys `0`, `1` and `2` select raw, IIR and FIR.

For PowerShell without XSDB on the path, run this from `inference_build` and adjust the installation path as needed.

```powershell
& "C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat" scripts/program_board.tcl
```

## Recording and filter checks

The [recording build](recording_build/) runs separately from inference. From that folder run `xsdb program_recording.tcl` followed by `python gesture_recorder.py --port COM6`. Replace COM6 with your serial port. The files under `prebuilt/` are the recording bitstream, PS initialisation script and ELF. To rebuild the recording application, create a standalone Hello World project in Vitis using `record_fixed.xsa` for Cortex-A9 core 0 and replace the example application source with `hello_world.c`. The recording project already contains the reset and clock changes documented in `fix_reset_clock.tcl`.

Run these offline checks from the repository root.

```text
python inference_build/python/check_filter_design.py --check-training
python code/verify_hw_fir.py --all --no-show
python code/verify_hw_iir.py --all --skip 200 --tol 0 --no-show
python TESTS/filter_report/analyze_filters.py
```

The filter design scripts use the early captures in `code/gesture_data`. The board verifiers use the aligned recordings in `recording_build/gesture_data*`. The saved board check in `extra_checks.json` covers the original 34 trials. Five additional trials bring the included capture set to 39. The original filter split also lists historical paths. The analysis uses the 28 available training and validation captures in that split.

## Data

The training scripts read `DATA/dataset_converted`. To verify the conversion without replacing these files, run `python DATA/dataset_tools/convert_dataset.py --out DATA/conversion_check` from the root with a fresh output directory. This uses all 2,000 raw CSVs and retains 1,990 recordings. If changing inputs or preprocessing, clear `inference_build/results/cache` before rebuilding the windows.

## Reproducing the results

Run these in `inference_build/python`. Some commands replace saved results or trained weights, so use a separate working copy for new experiments. The supplied replay data matches the supplied firmware and bitstream.

| Command | Result |
|---|---|
| `python data.py` | Regenerates the recording split and caches the three types of windows |
| `python train.py` | Trains all six models |
| `python train.py --louo` | Leave-one-user-out test |
| `python train.py --snn-theta-study iir` | SNN threshold study |
| `python quantisation_check.py` | Accuracy before and after 8-bit quantisation |
| `python replay_test.py --port COM6` | Sends the test windows to the board and compares its outputs with Python |
| `python fault_test.py --port COM6` | Sends damaged data to the board and checks that it recovers |
| `python extra_checks.py` | Damaged-packet and robustness checks |
| `python make_figures.py` | Figures and [results summary](inference_build/results/summary.md) |

## Main results

| | CNN | SNN |
|---|---|---|
| Accuracy, new recordings of known users | 0.94-0.95 | 0.93-0.95 |
| Accuracy, leave-one-user-out mean | 0.66-0.68 | 0.62-0.63 |
| Time per window in the FPGA logic | 127 us | 121-232 us |
| Outputs identical to Python | 4,221 of 4,221 comparisons | 4,221 of 4,221 comparisons |
