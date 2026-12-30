"""Record labelled IMU gestures from the PYNQ-Z2 UART, with a live position view.

Run:   python gesture_recorder.py [--port COM6] [--batch 30]
View:  python gesture_recorder.py --view gesture_data/session_.../circle/circle_001.csv

Keys
  1-5          choose the gesture (only before a batch starts)
  Space        start the batch; during review: save the trial and start the next
  R            discard the current trial
  A            auto recording on / off
  Up/Down, +/- change the batch size by 1 (PgUp/PgDn by 10), only before a batch
  Esc          close

Auto recording (mainly for idle): choose a gesture, then press A instead of
Space. After the usual countdown each trial records 4 s, then a 1 s window lets
you press R to throw it away; otherwise it is saved and the next trial starts at
once. A discarded trial is recorded again after the 1 s pause. A stops auto mode
(an unsaved trial is dropped); it also stops when the batch is complete.

Position view: the XY, XZ and YZ planes show roughly where the board MOVES. The
gyro orientation rotates the acceleration into the world frame, gravity is
removed, and it is integrated twice. Velocity is reset to zero whenever the hand
pauses, which keeps the drift in check, so the trace is provisional while the
hand moves and final after the trial. All planes share one scale in cm, and the
one that faces the drawing is highlighted. The view is turned about the vertical
so the drawing's main horizontal direction is X. For clean shapes: keep still
~0.5 s at the start, pause briefly at corners, stop before the recording ends.
The planes are a visual reference only: the program saves just the 3-axis
acceleration and gyro data. The live graphs and the planes always show RAW data.

Enable SEND_RAW, SEND_IIR and SEND_FIR in the board firmware. Each saved trial
has three matching CSVs in gesture_data, gesture_data_iir and gesture_data_fir.
All three use session_<timestamp>/<class>/<class>_NNN.csv and contain time,
seq and six signed counts. The original filter delays are preserved.

Needs gesture_trajectory.py in the same folder (orientation, units, CSV loading).
"""

import argparse
import csv
import struct
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import serial
from matplotlib.animation import FuncAnimation

import gesture_trajectory as trajectory

# PORT = "COM6"
PORT = "COM10" # For Karis
BAUD_RATE = 115200
CLK_HZ = 250_000   # PL timestamp counter clock, as in iir_design.py
SYNC = b"\xA5\x5A"
RAW, IIR, FIR = 0, 1, 2
STREAMS = ("RAW", "IIR", "FIR")
# imu_fir_iir.c send_packet() sends sync, type, seq, ticks, six int16s and checksum.
PACKET = struct.Struct("<2sBHI6hB")
GESTURE_KEYS = {"1": "circle", "2": "square", "3": "triangle", "4": "stroke", "5": "idle"}
SAMPLES_PER_GESTURE = 10  # Default number of complete recordings in one batch (--batch, Up/Down)
MAX_BATCH = 999
BATCH_HINT = "Up/Down or +/- change the batch size, PgUp/PgDn by 10"
BATCH_KEYS = {"up": 1, "+": 1, "down": -1, "-": -1, "pageup": 10, "pagedown": -10}
COUNTDOWN = 2.0          # seconds before recording starts
RECORD_DURATION = 5.0   # seconds of recorded data
AUTO_RECORD = 4.0       # seconds recorded per trial in auto mode
AUTO_REVIEW = 1.0       # seconds to press R before auto mode saves the trial
CHANNELS = ["gx", "gy", "gz", "ax", "ay", "az"]
CSV_HEADER = ["time", "seq"] + CHANNELS
DATA_DIR = Path(__file__).parent / "gesture_data"

# Position view
STILL_GYRO = np.deg2rad(12)   # rad/s: below this (smoothed) the hand counts as paused ...
STILL_ACC = 0.35              # ... if | |a| - g | is also below this (m/s²)
STILL_SMOOTH = 7              # samples (~70 ms) of smoothing for the pause detector
MIN_HALF_SPAN_CM = 10         # planes never zoom in further than ±10 cm

PLANES = (("X", "Y"), ("X", "Z"), ("Y", "Z"))
PLANE_NOTE = ("Reference only: approximate position of the board (acceleration "
              "velocity reset when the hand pauses). Z = up, view turned so the drawing's main horizontal direction is X; scale approximate. "
              "The program only saves the 3-axis acceleration and gyro data.")


# --- Position estimate and planes --------------------------------------------
def rotation_matrices(q):
    """Body-to-world rotation matrices (n, 3, 3) from quaternions (n, 4) as w, x, y, z."""
    w, x, y, z = np.asarray(q).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def still_mask(acc, gyro):
    """True where the hand is paused (low rotation and |a| close to 1 g)."""
    width = max(1, min(STILL_SMOOTH, len(acc)))  # first frames of a trial have few samples
    kernel = np.ones(width) / width
    rate = np.convolve(np.linalg.norm(gyro, axis=1), kernel, "same")
    dev = np.convolve(np.abs(np.linalg.norm(acc, axis=1) - trajectory.GRAVITY), kernel, "same")
    return (rate < STILL_GYRO) & (dev < STILL_ACC)


def estimate_position(t, acc, gyro, final=True):
    """Approximate position (n, 3) in metres, world frame (Z up, X/Y = start heading).

    t in s, acc in m/s², gyro in rad/s. Each movement between two pauses is
    integrated to velocity and its velocity drift is removed so that it ends
    at zero. With final=False the last movement may still be in progress, so
    it is left uncorrected (provisional live view).
    """
    t = np.asarray(t, float)
    acc = np.asarray(acc, float)
    gyro = np.asarray(gyro, float)
    q = trajectory.integrate_orientation(t, acc, gyro)
    world = np.einsum("nij,nj->ni", rotation_matrices(q), acc)
    rest = t <= trajectory.STATIONARY_DURATION
    if np.count_nonzero(rest) < 2:
        rest = np.arange(len(t)) < 3
    world -= world[rest].mean(axis=0)  # gravity (and any accelerometer offset) measured at rest

    still = still_mask(acc, gyro)
    still[rest] = True
    velocity = np.zeros_like(world)
    n, i = len(t), 0
    while i < n:
        if still[i]:
            i += 1
            continue
        j = i
        while j < n and not still[j]:
            j += 1
        a, b = i - 1, min(j, n - 1)  # from the last paused sample to the next one
        tt = t[a:b + 1] - t[a]
        seg = np.zeros((len(tt), 3))
        seg[1:] = np.cumsum(0.5 * (world[a + 1:b + 1] + world[a:b]) * np.diff(tt)[:, None], axis=0)
        if j < n or final:  # the movement ended (or the trial did): it must end at rest
            seg -= (tt / tt[-1])[:, None] * seg[-1]
        velocity[a:b + 1] = seg
        i = j
    position = np.zeros_like(velocity)
    position[1:] = np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * np.diff(t)[:, None], axis=0)
    return position


def align_heading(position):
    """Turn the trace about the vertical (Z) axis so its main horizontal direction
    is X. A drawing in any vertical plane then faces you in the XZ plane, and
    Z stays up. Only the view changes, never the saved data."""
    horizontal = position[:, :2] - position[:, :2].mean(axis=0)
    if len(position) < 3 or not np.ptp(horizontal, axis=0).any():
        return position
    _, _, vt = np.linalg.svd(horizontal, full_matrices=False)
    angle = np.arctan2(vt[0, 1], vt[0, 0])
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2  # either direction of the axis: take the smaller turn
    c, s = np.cos(angle), np.sin(angle)
    turned = position.copy()
    turned[:, 0] = c * position[:, 0] + s * position[:, 1]
    turned[:, 1] = -s * position[:, 0] + c * position[:, 1]
    return turned


def best_plane(position_cm):
    """Index of the plane in PLANES that shows the largest area of the drawing."""
    span = np.ptp(position_cm, axis=0)
    return int(np.argmax([span[0] * span[1], span[0] * span[2], span[1] * span[2]]))


def setup_planes(axes):
    artists = []
    for ax, (h, v) in zip(axes, PLANES):
        line, = ax.plot([], [], color="tab:blue", linewidth=1.6)
        start, = ax.plot([], [], "o", color="tab:green", markersize=5)
        end, = ax.plot([], [], "x", color="tab:red", markersize=7)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{h} [cm]")
        ax.set_ylabel(f"{v} [cm]")
        ax.grid(alpha=0.4)
        artists.append((ax, line, start, end))
    update_planes(artists, None)
    return artists


def update_planes(artists, position_cm, label=""):
    """Draw the position (cm) in the three planes, all with the same scale."""
    if position_cm is None or len(position_cm) < 2:
        for ax, line, start, end in artists:
            for artist in (line, start, end):
                artist.set_data([], [])
            ax.set_xlim(-MIN_HALF_SPAN_CM, MIN_HALF_SPAN_CM)
            ax.set_ylim(-MIN_HALF_SPAN_CM, MIN_HALF_SPAN_CM)
            ax.set_title(f"{ax.get_xlabel()[0]}{ax.get_ylabel()[0]} plane", fontsize=10,
                         color="black", fontweight="normal")
        return
    half = max(MIN_HALF_SPAN_CM, 0.55 * np.ptp(position_cm, axis=0).max())
    center = (position_cm.max(axis=0) + position_cm.min(axis=0)) / 2
    best = best_plane(position_cm)
    for k, ((ax, line, start, end), (h, v)) in enumerate(zip(artists, PLANES)):
        i, j = "XYZ".index(h), "XYZ".index(v)
        line.set_data(position_cm[:, i], position_cm[:, j])
        start.set_data([position_cm[0, i]], [position_cm[0, j]])
        end.set_data([position_cm[-1, i]], [position_cm[-1, j]])
        ax.set_xlim(center[i] - half, center[i] + half)
        ax.set_ylim(center[j] - half, center[j] + half)
        title = f"{h}{v} plane{label}" + ("  ◀ faces the drawing" if k == best else "")
        ax.set_title(title, fontsize=10, color="tab:blue" if k == best else "black",
                     fontweight="bold" if k == best else "normal")


# --- UART --------------------------------------------------------------------
# Based on the sequence number and PL timestamp, reassemble the three packets that make up one IMU sample
class PacketDecoder:
    """Reassemble UART packets and emit one row per complete IMU sample."""

    def __init__(self):
        self.buffer = bytearray()
        self.bad_checksums = 0
        self.incomplete = 0
        self.last_seen = [None] * len(STREAMS)
        self.inference_seen = None  # result packets (0x10-0x13): the board runs the inference firmware
        self.key = None
        self.parts = {}

    def feed(self, chunk):
        self.buffer.extend(chunk)
        while True:
            start = self.buffer.find(SYNC)
            if start == -1:
                # Discard firmware messages, but keep a possible first sync byte.
                if self.buffer.endswith(SYNC[:1]):
                    del self.buffer[:-1]
                else:
                    self.buffer.clear()
                return
            del self.buffer[:start]
            if len(self.buffer) >= 3 and 0x10 <= self.buffer[2] <= 0x13:
                self.inference_seen = time.perf_counter()
                del self.buffer[:2]
                continue
            if len(self.buffer) < PACKET.size:
                return

            frame = self.buffer[:PACKET.size]
            if (sum(frame[2:-1]) & 0xFF) != frame[-1]:
                self.bad_checksums += 1
                del self.buffer[0]  # A dropped byte may put the next sync inside this frame.
                continue
            # A dropped byte can make the next sync look like a valid checksum.
            # Keep a trailing A5 across chunk boundaries in case 5A follows it.
            if self.buffer[PACKET.size - 1:PACKET.size + 1] == SYNC:
                self.bad_checksums += 1
                del self.buffer[:PACKET.size - 1]
                continue
            del self.buffer[:PACKET.size - int(frame[-1] == SYNC[0])]
            _, kind, seq, ticks, *counts, _ = PACKET.unpack(frame)
            if kind not in (RAW, IIR, FIR):
                continue
            self.last_seen[kind] = time.perf_counter()

            # Vitis sends all three packets before starting the next sample.
            # A new key ends the previous group, even if a packet was lost.
            if self.key != (seq, ticks):
                if self.parts and len(self.parts) < len(STREAMS):
                    self.incomplete += 1
                self.key = (seq, ticks)
                self.parts.clear()
            if kind in self.parts:
                continue
            self.parts[kind] = counts
            if len(self.parts) == len(STREAMS):
                yield seq, ticks, self.parts[RAW] + self.parts[IIR] + self.parts[FIR]


class GestureRecorder:
    def __init__(self, port=PORT, batch_size=SAMPLES_PER_GESTURE):
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH:
            raise ValueError(f"The batch size must be between 1 and {MAX_BATCH}.")
        self.batch_size = batch_size
        self.countdown = COUNTDOWN
        self.record_duration = RECORD_DURATION
        self.auto = False
        self.port = port
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.history = deque(maxlen=500)
        self.samples = []
        self.decoder = PacketDecoder()
        self.last_rx = self.last_sample = None
        self.first_tick = None
        self.gaps = 0
        self.timing_error = False
        self.capture_start = None
        self.capture_end = None
        self.state = "ready"
        self.error = None
        self.connected = False
        self.last_saved = ""
        # Create a session folder with a timestamp - date and time to the minute. Each gesture gets its own subfolder.
        self.session = DATA_DIR / datetime.now().strftime("session_%Y%m%d_%H%M")
        self.gesture = None
        self.batch_saved = 0  # Current batch only. File numbering continues across batches.
        self.saved_counts = {gesture: 0 for gesture in GESTURE_KEYS.values()}
        self.start_time = time.perf_counter()
        self.auto_state, self.state_since = self.state, self.start_time

        # R discards the trial instead of triggering Matplotlib's Home action.
        plt.rcParams["keymap.home"] = [k for k in plt.rcParams["keymap.home"] if k != "r"]
        self.fig = plt.figure(figsize=(14, 8))
        layout = self.fig.add_gridspec(2, 4, width_ratios=(1.35, 1.35, 1, 1))
        acc_ax = self.fig.add_subplot(layout[0, :2])
        gyro_ax = self.fig.add_subplot(layout[1, :2], sharex=acc_ax)
        self.ax = [acc_ax, gyro_ax]
        # Position estimate in the XY, XZ and YZ planes, drawn live while recording.
        plane_axes = [self.fig.add_subplot(layout[r, c]) for r, c in ((0, 2), (0, 3), (1, 2))]
        self.plane_artists = setup_planes(plane_axes)
        note_ax = self.fig.add_subplot(layout[1, 3])
        note_ax.axis("off")
        note_ax.text(0.0, 0.98, PLANE_NOTE, va="top", ha="left",
                     fontsize=8.5, color="0.3", wrap=True, transform=note_ax.transAxes,
                     bbox=dict(boxstyle="round", facecolor="0.95", edgecolor="0.7"))
        self.plane_message = note_ax.text(0.0, 0.3, "", va="top", ha="left", fontsize=10,
                                          transform=note_ax.transAxes)
        self.acc_lines = [self.ax[0].plot([], [], label=axis)[0] for axis in "XYZ"]
        self.gyro_lines = [self.ax[1].plot([], [], label=axis)[0] for axis in "XYZ"]
        self.ax[0].set_ylim(-40, 40)
        self.ax[1].set_ylim(-300, 300)
        self.ax[0].set_ylabel("Acceleration [m/s²]")
        self.ax[1].set_ylabel("Angular velocity [°/s]")
        self.ax[1].set_xlabel("Time [s]")
        for axis in self.ax:
            axis.legend(loc="upper right")
            axis.grid()
        self.ax[1].set_xlim(0, self.record_duration)
        self.clear_trajectory()
        self.title = self.fig.suptitle("Connecting to IMU...", fontsize=14)
        self.fig.text(0.5, 0.905, "Showing RAW    |    Saving RAW, IIR and FIR separately",
                      ha="center", fontsize=11)
        self.menu = self.fig.text(0.5, 0.02, "", ha="center", fontsize=11)
        self.fig.tight_layout(rect=(0, 0.06, 1, 0.89))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def acquire_data(self):
        """Continuously drain UART, including between trials and during review."""
        try:
            with serial.Serial(self.port, BAUD_RATE, timeout=0.2) as ser:
                ser.reset_input_buffer()
                self.connected = True
                while not self.stop_event.is_set():
                    chunk = ser.read(min(ser.in_waiting, 4096) or 1)
                    if not chunk:
                        continue
                    self.last_rx = time.perf_counter()
                    for seq, ticks, counts in self.decoder.feed(chunk):
                        self.add_sample(seq, ticks, counts)
        except (serial.SerialException, OSError) as exc:
            self.error = str(exc)
            print(f"Serial error: {exc}")
        finally:
            self.connected = False

    def add_sample(self, seq, ticks, counts):
        # Host time drives the countdown. PL time avoids USB arrival jitter in the CSV.
        with self.lock:
            now = time.perf_counter()
            self.last_sample = now
            self.history.append([now - self.start_time, seq, *counts])
            if self.capture_start is None or not self.capture_start <= now < self.capture_end:
                return
            if self.first_tick is None:
                self.first_tick = ticks
            elapsed = ((ticks - self.first_tick) & 0xFFFFFFFF) / CLK_HZ
            if self.samples:
                last_time, last_seq = self.samples[-1][:2]
                if elapsed == last_time and seq == last_seq:
                    return
                if elapsed <= last_time or elapsed > self.record_duration + 0.5:
                    self.timing_error = True
                    return
                if ((seq - last_seq) & 0xFFFF) != 1:
                    self.gaps += 1
            self.samples.append([elapsed, seq, *counts])

    def start_countdown(self):
        """Start the selected trial only if matched IMU data is arriving."""
        if self.gesture is None or not self.connected:
            return
        with self.lock:
            now = time.perf_counter()
            if self.last_sample is None or now - self.last_sample > 1:
                return
            self.samples = []
            self.first_tick = None
            self.gaps = 0
            self.timing_error = False
            self.capture_start = now + self.countdown
            self.capture_end = self.capture_start + self.record_duration
            self.state = "countdown"
        self.last_saved = ""

    def on_key(self, event):
        key = event.key
        if key == "escape":
            plt.close(self.fig)
            return

        # A paused batch still owns its label. Only 'ready' allows selection.
        if key in GESTURE_KEYS:
            if self.state == "ready":
                self.gesture = GESTURE_KEYS[key]
                self.last_saved = ""
            return

        if key in BATCH_KEYS:
            # Only before a batch starts: once trials are saved, the size is locked.
            if self.state == "ready":
                self.batch_size = min(MAX_BATCH, max(1, self.batch_size + BATCH_KEYS[key]))
                self.last_saved = ""
            return

        if key == "a":
            self.toggle_auto()
        elif key in (" ", "space"):
            if self.state in ("ready", "paused"):
                self.start_countdown()
            elif self.state == "review" and not self.timing_error:
                self.save_recording()
        elif key == "r" and self.state in ("countdown", "recording", "review"):
            self.discard()

    def discard(self):
        """Drop the current trial without saving it."""
        with self.lock:
            self.capture_start = None
            self.capture_end = None
            self.samples = []
            self.state = "paused"
        self.last_saved = "Trial discarded."
        self.clear_trajectory()

    # --- Auto recording ------------------------------------------------------
    def set_auto(self, on):
        self.auto = on
        self.record_duration = AUTO_RECORD if on else RECORD_DURATION
        self.countdown = 0.0 if on else COUNTDOWN
        self.ax[1].set_xlim(0, self.record_duration)

    def toggle_auto(self):
        if self.auto:
            # A trial not yet saved is never saved silently: drop it.
            if self.state in ("countdown", "recording", "review"):
                self.discard()
            self.set_auto(False)
            self.last_saved = "Auto recording stopped. Space = next trial by hand, A = auto again."
        elif self.gesture is not None and self.state in ("ready", "paused"):
            self.set_auto(True)
            self.countdown = COUNTDOWN  # the usual countdown before the first trial only
            self.start_countdown()
            self.countdown = 0.0
            if self.state != "countdown":  # no fresh IMU data
                self.set_auto(False)
                self.last_saved = "Auto recording not started: no IMU data."

    def step_auto(self):
        """Save or repeat the trial by itself once its 1 s window is over."""
        now = time.perf_counter()
        if self.state != self.auto_state:
            self.auto_state, self.state_since = self.state, now
        waited = now - self.state_since >= AUTO_REVIEW
        if self.state == "review" and waited:
            if self.timing_error or len(self.samples) < 3:
                self.discard()
                self.last_saved = "Bad trial discarded automatically, recording it again."
            else:
                self.save_recording()  # also starts the next trial, or ends the batch
                if self.state == "ready":
                    self.set_auto(False)
                    self.last_saved += " Auto recording finished."
        elif self.state == "paused" and waited:
            self.start_countdown()  # after R (or no data): record the trial again
        if self.state != self.auto_state:
            self.auto_state, self.state_since = self.state, now

    # Recordings being saved in 3 different CSVs: RAW, IIR and FIR. Each CSV contains the same number of samples, with the same timestamps and sequence numbers.
    def save_recording(self):
        with self.lock:
            samples = self.samples.copy()
        if len(samples) < 3:
            self.last_saved = "Too few samples. Press R to retry."
            return

        gesture = self.gesture
        number = self.saved_counts[gesture] + 1
        name = f"{gesture}_{number:03d}.csv"
        # Each matched sample starts with time and seq, then three groups of six.
        outputs = [
            (DATA_DIR, slice(2, 8)),  # RAW
            (DATA_DIR.with_name("gesture_data_iir"), slice(8, 14)),
            (DATA_DIR.with_name("gesture_data_fir"), slice(14, 20)),
        ]
        created = []
        try:
            for root, columns in outputs:
                path = root / self.session.name / gesture / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", newline="") as file:
                    created.append(path)
                    writer = csv.writer(file)
                    writer.writerow(CSV_HEADER)
                    writer.writerows(row[:2] + row[columns] for row in samples)
        except (OSError, csv.Error) as exc:
            # Remove only files created in this attempt so Space can retry safely.
            for path in created:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    print(f"Could not remove incomplete file {path}: {cleanup_error}")
            self.last_saved = f"Save failed: {exc}"
            return

        self.last_saved = f"Saved {name} in 3 folders ({len(samples)} samples each)"
        print(self.last_saved, *created, sep="\n")
        self.saved_counts[gesture] = number
        self.batch_saved += 1
        self.clear_trajectory()

        if self.batch_saved >= self.batch_size:
            self.last_saved = f"{gesture.capitalize()} batch complete ({self.batch_saved}/{self.batch_size} saved)."
            self.gesture = None
            self.batch_saved = 0
            self.state = "ready"
        else:
            # If data has stopped, stay paused until Space is pressed with fresh data.
            self.state = "paused"
            self.start_countdown()

    def clear_trajectory(self):
        update_planes(self.plane_artists, None)
        self.plane_message.set_text("The position is drawn live while recording.\n"
                                    "Keep still at the start, pause at corners.\n"
                                    "Green o = start, red x = now / end.")

    def show_position(self, data, final):
        """Redraw the position estimate (about 5 ms for a 5 s trial)."""
        if len(data) < 3 or np.any(np.diff(data[:, 0]) <= 0):
            if final:
                self.plane_message.set_text("Insufficient valid samples.\nPress R to repeat.")
            return
        try:
            position = estimate_position(data[:, 0] - data[0, 0], data[:, 4:7],
                                         np.deg2rad(data[:, 1:4]), final) * 100
            position = align_heading(position)
        except ValueError as exc:
            self.plane_message.set_text(f"Position unavailable:\n{exc}")
            return
        if not np.isfinite(position).all():
            return
        update_planes(self.plane_artists, position, "" if final else " (live)")
        span = np.ptp(position, axis=0)
        state = ("final" if final else
                 "live, provisional while moving" if not still_mask(data[-3:, 4:7], np.deg2rad(data[-3:, 1:4])).all()
                 else "live, hand paused")
        self.plane_message.set_text(f"Size {span[0]:.0f} x {span[1]:.0f} x {span[2]:.0f} cm (X x Y x Z), {state}.\n"
                                    "Green o = start, red x = now / end.")

    def update(self, frame):
        now = time.perf_counter()
        completed = False
        with self.lock:
            if self.state == "countdown" and now >= self.capture_start:
                self.state = "recording"
            if self.state == "recording" and now >= self.capture_end:
                self.state = "review"
                self.capture_start = None
                self.capture_end = None
                completed = True
            rows = np.asarray(self.samples if self.state in ("recording", "review") else self.history)
            deadline = self.capture_start if self.state == "countdown" else self.capture_end

        # Rows contain time, seq, six RAW, six IIR and six FIR counts.
        data = rows
        if len(rows):
            raw = rows[:, 2:8]
            data = np.column_stack((rows[:, 0], trajectory.physical_units(raw)))
        if completed:
            if self.timing_error:
                self.plane_message.set_text("Invalid PL timestamps.\nPress R to repeat.")
            else:
                self.show_position(data, final=True)
        elif self.state == "recording" and not self.timing_error:
            self.show_position(data, final=False)

        self.update_instructions(now, deadline, len(data))

        for i in range(3):
            if len(data):
                self.gyro_lines[i].set_data(data[:, 0], data[:, i + 1])
                self.acc_lines[i].set_data(data[:, 0], data[:, i + 4])
            else:
                self.gyro_lines[i].set_data([], [])
                self.acc_lines[i].set_data([], [])
        if self.state in ("recording", "review"):
            self.ax[1].set_xlim(0, self.record_duration)
        elif len(data):
            self.ax[1].set_xlim(max(0, data[-1, 0] - 5), max(5, data[-1, 0]))

        if self.auto:
            self.step_auto()

    def update_instructions(self, now, deadline, sample_count):
        options = []
        for key, name in GESTURE_KEYS.items():
            option = f"{key} {name.capitalize()} ({self.saved_counts[name]})"
            options.append(f"[ {option} ]" if name == self.gesture else option)
        hint = "Select with 1-5" if self.state == "ready" else "Selection locked"
        self.menu.set_text(f"{hint}    |    Saved this session    " + "     ".join(options)
                           + "    |    A = auto recording " + ("ON" if self.auto else "off"))

        trial = ""
        if self.gesture:
            trial = f"{self.gesture.capitalize()} {self.batch_saved + 1}/{self.batch_size}"
        if self.gesture is None:
            action = ""
        elif self.gesture == "idle":
            action = "Keep the IMU still throughout."
        elif self.gesture == "stroke":
            action = "Draw one straight line."
        else:
            action = f"Draw a {self.gesture}."

        if self.state == "countdown":
            seconds = max(1, int(np.ceil(deadline - now)))
            message = f"{trial} starts in {seconds} s. {action}"
            if self.gesture != "idle":
                message += "\nKeep still briefly at the start and end."
        elif self.state == "recording":
            message = f"{trial}   {action}   {max(0, deadline - now):.1f} s remaining"
        elif self.state == "review":
            if self.timing_error:
                message = f"{trial}   Check the PL clock or board reset. Press R to retry."
            elif sample_count < 3:
                message = f"{trial}   Too few matched samples. Check the UART stream and press R."
            else:
                warning = f", {self.gaps} sequence gaps" if self.gaps else ""
                if self.samples[-1][0] < self.record_duration - 0.5:
                    warning += ", short recording"
                final = self.batch_saved + 1 == self.batch_size
                next_step = "save and finish" if final else "save and start next"
                message = f"{trial}   {sample_count} samples{warning}   |   Space = {next_step}   |   R = discard"
        elif not self.connected:
            message = f"{trial}   Connecting to {self.port}..."
        elif self.last_rx is None or now - self.last_rx > 1:
            message = f"{trial}   Waiting for bytes on {self.port} at {BAUD_RATE} baud"
        elif self.last_sample is None or now - self.last_sample > 1:
            missing = [name for name, seen in zip(STREAMS, self.decoder.last_seen)
                       if seen is None or now - seen > 1]
            if self.decoder.inference_seen and now - self.decoder.inference_seen < 2:
                message = ("The board is running the INFERENCE firmware (one stream + results).\n"
                           "Program the recording build: xsdb program_recording.tcl (see the top of that file).")
            elif len(missing) == len(STREAMS):
                message = f"{trial}   Waiting for valid A5 5A packets"
            elif missing:
                flags = ", ".join(f"SEND_{name}" for name in missing)
                message = f"{trial}   Missing {' + '.join(missing)}. Check {flags} in Vitis."
            else:
                message = f"{trial}   Waiting for matching sequence numbers and timestamps."
            if self.decoder.incomplete:
                message += f" ({self.decoder.incomplete} incomplete groups)"
            if self.decoder.bad_checksums:
                message += f" ({self.decoder.bad_checksums} bad checksums)"
        elif self.gesture is None:
            message = f"Choose a gesture with 1–5. Batch size = {self.batch_size}.   |   {BATCH_HINT}"
        elif self.state == "paused":
            message = f"{trial}   Press Space to start this trial (A = auto recording)."
        else:
            message = (f"{trial}   Press Space to start the batch (A = auto recording).   |   "
                       f"Batch size {self.batch_size}: {BATCH_HINT}")
        if self.auto:
            if self.state == "review":
                left = max(0.0, AUTO_REVIEW - (now - self.state_since))
                message = (f"{trial}   {sample_count} samples   saving in {left:.1f} s"
                           "   |   R = discard   |   A = stop auto")
            elif self.state == "paused":
                message = f"{trial}   recording again in a moment   |   A = stop auto"
            else:
                message = message.split("\n")[0] + "   |   R = discard   |   A = stop auto"
            message = "AUTO   " + message
        if self.last_saved:
            message += f"\n{self.last_saved}"
        if self.error:
            message += f"\nSerial error: {self.error}"
        self.title.set_text(message)

    def run(self):
        thread = threading.Thread(target=self.acquire_data)
        thread.start()
        animation = FuncAnimation(self.fig, self.update, interval=50, cache_frame_data=False)
        try:
            manager = plt.get_current_fig_manager()
            manager.full_screen_toggle()  # toggle fullscreen before showing
            plt.show()
        finally:
            self.stop_event.set()
            thread.join()


def view_file(filename):
    """Show the final position planes of a saved recording."""
    t, acc, gyro = trajectory.load_recording(filename, "raw")
    position = align_heading(estimate_position(t, acc, gyro) * 100)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    update_planes(setup_planes(axes), position)
    span = np.ptp(position, axis=0)
    fig.suptitle(f"{Path(filename).name}: {len(t)} samples, {t[-1]:.2f} s, "
                 f"size {span[0]:.0f} x {span[1]:.0f} x {span[2]:.0f} cm")
    fig.text(0.5, 0.015, PLANE_NOTE, ha="center", fontsize=9, color="0.35", wrap=True)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record matching raw, IIR and FIR IMU samples "
                                                 "(with live XY/XZ/YZ position planes).")
    parser.add_argument("--port", default=PORT, help=f"UART port (default {PORT})")
    parser.add_argument("--view", type=Path, metavar="CSV",
                        help="Only show the position planes of a saved recording")
    parser.add_argument("--batch", type=int, default=SAMPLES_PER_GESTURE,
                        help=f"Trials per batch at start-up (default {SAMPLES_PER_GESTURE}); "
                             "also editable in the window with Up/Down before a batch starts")
    args = parser.parse_args()
    if not 1 <= args.batch <= MAX_BATCH:
        parser.error(f"--batch must be between 1 and {MAX_BATCH}")
    if args.view:
        view_file(args.view)
    else:
        GestureRecorder(args.port, args.batch).run()
