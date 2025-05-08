#!/usr/bin/env python3
"""
Visualise the serial wave-equation output files (output_*.dat).
Creates a Matplotlib animation from full-domain snapshots.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import glob
import re
from pathlib import Path

# --- Configuration -------------------------------------------
outdir = "out"
pattern = "output_*.dat"
imax, jmax = 501, 501  # Must match your C++ code
interval_ms = 40  # Delay between frames
dpi = 150  # Output video quality
outfile = "serial_wave.mp4"
cmap = "viridis"  # Try 'plasma', 'seismic', etc.
# -------------------------------------------------------------


def get_sorted_files():
    """Find and sort output_*.dat files numerically."""
    files = glob.glob(f"{outdir}/{pattern}")
    files.sort(key=lambda f: int(re.search(r"output_(\d+)", f).group(1)))
    return files


def load_field(filename):
    """Load a 2D array from a .dat file."""
    data = np.loadtxt(filename)
    if data.shape != (imax, jmax):
        raise ValueError(f"Expected shape {(imax, jmax)}, got {data.shape}")
    return data


def main():
    files = get_sorted_files()
    if not files:
        raise FileNotFoundError(f"No output files matching {pattern} found in {outdir}")

    fig, ax = plt.subplots()
    field = load_field(files[0])
    im = ax.imshow(field, origin="lower", cmap=cmap, animated=True)
    fig.colorbar(im, ax=ax)
    ax.set_title("t = 0.0")

    def update(frame):
        field = load_field(files[frame])
        im.set_data(field)
        ax.set_title(f"Frame {frame}")
        return (im,)

    ani = animation.FuncAnimation(
        fig, update, frames=len(files), interval=interval_ms, blit=True
    )

    # Make dimensions even to satisfy ffmpeg
    w, h = fig.canvas.get_width_height()
    if w % 2 or h % 2:
        fig.set_size_inches((w + w % 2) / dpi, (h + h % 2) / dpi, forward=True)

    print(f"[animate_serial] Saving {outfile}...")
    ani.save(outfile, writer="ffmpeg", dpi=dpi)
    print("[animate_serial] Done!")


if __name__ == "__main__":
    main()
