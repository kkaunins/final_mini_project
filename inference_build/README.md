# Inference build — gesture recognition on the PYNQ-Z2 (CNN vs SNN, raw / FIR / IIR)

```
IMU (SPI, PL) --> IIR / FIR filters (PL) --> sample_mux (PL, picks raw | IIR | FIR) --> AXI GPIO
   --> PS: last 256 samples, subtract window mean, scale to int8
   --> CNN accelerator (PL, HLS)  +  SNN accelerator (PL, HLS)   [+ same nets in C on the ARM, for comparison]
   --> UART (115200) --> PC: python/live_demo.py
```
One bitstream holds both networks and three weight sets (trained on raw, IIR-filtered and FIR-filtered
data). Pressing `0` / `1` / `2` switches the PL stream **and** the weights together.

## Running the demo (board already programmed or not)

1. Connect the board over USB and power it on. The examples below use COM6. Substitute the port assigned to your board.
2. Program it — either
   - **PowerShell:** from `inference_build`, run `& C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat scripts\program_board.tcl`
   - **Vitis GUI after a firmware rebuild:** open the generated workspace `vitis_ws`, select `inference_app`, Run (it is a normal Hello-World-style app).
3. `cd python` then `python live_demo.py --port COM6` (add `--log` to save every decision and trial in `results/live_log_*.csv`).
   The window shows gyro and accel, a big status line, and the CNN and SNN scores with their PL time.

| key | action |
|---|---|
| `SPACE` | **prompted mode** (default): 3-2-1 countdown, then GO: do **one** gesture within the 4 s recording (grey band). At the end both answers are shown, e.g. `CNN: square (6/7)` |
| `m` | switch to **continuous mode**: the board's decision every 0.25 s (majority of the last 3), no prompting |
| `0` `1` `2` | filter + weight set: raw, IIR (default), FIR |

How a 4 s trial is decided: the board classifies the last 256 samples (2.46 s) every 26 samples (0.25 s);
the ~7 windows that lie completely inside the recording vote (ties: largest summed score). Start the
gesture right at GO and finish it within ~2.5 s.

**How to move:** the networks learned from the shared dataset: big gestures **in the air**, about
2 s each, with clear wrist rotation (circle, square, triangle, stroke), or the board held still (idle).
Small, slow moves on the table (like our first square recordings) are much weaker than anything they were trained on.

## Project files

- The live demo uses `inference.bit`, `inference_app.elf` and `scripts/ps7_init.tcl`. The programming script prefers a locally rebuilt ELF and its PS initialisation file when both are available.
- Open `vivado/inference.xpr` in Vivado 2026.1. The source HDL, block design, wrappers and exported HLS IP are included. Regenerate output products and launch synthesis or implementation to obtain fresh results.
- The C++ accelerators, weights and testbenches are in `hls/cnn` and `hls/snn`. The two packaged IP directories and synthesis summaries under `hls/build` support the Vivado project and the results script.
- `firmware/` contains the ARM program and its headers. The firmware build creates `vitis_ws` from `inference.xsa` and replaces any previous generated workspace at this path.
- [Results](results/summary.md) include [board replay](results/board_replay.json), [model metrics](results/metrics/), [Vivado reports](results/vivado_reports/) and [plots](results/figures/). The [report figures and excerpts](report/) retain their original paths.

## Rebuilding

Run from this directory using the AMD 2026.1 tools. Each command runs from the selected step through programming and replay. Use a separate working copy to preserve the saved results. Check the serial port in `python/board_link.py` before a full run.
```
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1                # train, export, hls, vivado, firmware, program, replay
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -From hls   # rebuild using the saved network headers
```
| Script | Does | GUI equivalent |
|---|---|---|
| `scripts/hls_cnn.tcl`, `hls_snn.tcl` | C-simulation against Python, synthesis, IP export | Vitis HLS component |
| `scripts/build_vivado.tcl` | project, block design = recording design + `cnn_accel_0` + `snn_accel_0`, bitstream, XSA, reports | Vivado: add the two IPs to the BD, connect to SmartConnect M03/M04, FCLK_CLK0, peripheral_aresetn |
| `scripts/build_firmware.py` | Vitis platform from `inference.xsa` + Hello World app with `inference_main.c` | Vitis: new platform from XSA, new app from Hello World, replace `helloworld.c` |
| `scripts/program_board.tcl` | bitstream + ps7_init + ELF over JTAG, starts the program | Vitis Run |
| `scripts/bd_picture.tcl` | exports the block design to `results/figures/block_design.svg/.pdf` | Vivado: File > Export > Export Block Design |
| `scripts/run_all.ps1` | runs the steps above in order, stops at the first failure | — |

Build logs go to `results/logs/`. To rebuild only the Vitis workspace from the included XSA, run `vitis -s scripts/build_firmware.py` in the AMD tools environment.

Changing the models only needs `-From train` (or `-From export` if you trained yourself): the weights
are compiled into the accelerators, so HLS + Vivado run again (~45 min).

## Checks that were run

| Check | How | Result |
|---|---|---|
| PL filters = Python filters | `TESTS/filter_report` (earlier) + on-board IIR check | bit-exact |
| Quantised network (torch) = integer reference | `train.py`, every window of val + test | 100 % agreement, 6 models |
| HLS accelerators = integer reference | C-simulation, 16 test windows x 3 weight sets per accelerator | 0 mismatches |
| Board = integer reference | `replay_test.py`: 1,407 held-out windows replayed under each of three input conditions, normalisation in the PS, CNN + SNN in the PL | **4221/4221 bit-exact, both networks** |
| ARM software = PL hardware | firmware compares both on every window | 4221/4221 |
| Timing / resources | Vivado | timing met at 100 MHz (WNS +0.41 ns); 45 % LUT, 53 % BRAM, 30 % DSP |

## Interfaces

UART 115200 8N1. Commands PC -> board: `0` `1` `2` (stream + weights), `q`/`v` (quiet/verbose), `I` (info),
`R` + set + id(2) + 3072 bytes + checksum (replay one window). Packets board -> PC start with `A5 5A`;
the exact layout is in the comment at the top of `firmware/inference_main.c` and in `python/board_link.py`.

Accelerator registers (AXI4-Lite, both IPs): `0x000` control (bit0 start, bit1 done), `0x010` weight set,
`0x020..0x030` 5 outputs (int32), `0x040` class, `0x800..0xDFF` input window (384 words = 256 samples x 6
channels int8, sample-major); SNN also `0x050` input spikes, `0x060` hidden spikes.

## Dataset and scope

The converter at `../DATA/dataset_tools/convert_dataset.py` corrects sensor channel order and rescales the gyroscope. Training uses `../DATA/dataset_converted`. User I was held out of weight fitting. Early results on this user informed some design choices.

The original summary includes an exploratory test on a separate set of slow square gestures. That optional dataset is absent from this copy. The figure script skips that test when the files are unavailable.
