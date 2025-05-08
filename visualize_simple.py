#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import glob
import re
import os

# --- Configuration -------------------------------------------
outdir = "out"
imax, jmax = 500, 500  # Must match C++ global grid
interval_ms = 30
dpi = 150
outfile = "media/wave_visualization_periodic_8.mp4"
cmap = "viridis"
# -------------------------------------------------------------

# --- Step 1: Load & group by timestep ---
# Matches e.g., step_0004_rank_00002
pattern = re.compile(r"step_(\d+)_rank_(\d+)")
file_map = {}
for path in glob.glob(f"{outdir}/step_*_rank_*.dat"):
    match = pattern.search(os.path.basename(path))
    if match:
        tstep = int(match.group(1))
        rank = int(match.group(2))
        file_map.setdefault(tstep, {})[rank] = path

timesteps = sorted(file_map.keys())
num_procs = len(file_map[timesteps[0]])

# --- Step 2: Infer px, py from number of ranks ---
px = int(np.sqrt(num_procs))
while num_procs % px != 0:
    px -= 1
py = num_procs // px


# --- Step 3: Local domain sizes for each rank ---
def get_block_shape(rank):
    ix, iy = rank % px, rank // px
    nx = imax // px + (1 if ix < imax % px else 0)
    ny = jmax // py + (1 if iy < jmax % py else 0)
    return nx, ny


# --- Step 4: Reconstruct full domain from blocks ---
def load_frame(tstep):
    global_grid = np.zeros((imax, jmax))
    for py_idx in range(py):
        for px_idx in range(px):
            # Compute rank in column-major order
            rank = px_idx + py_idx * px

            temp_px_idx, temp_py_idx = px_idx, py_idx  # Keep a and d unchanged

            path = file_map[tstep][rank]
            block = np.loadtxt(path).T
            nx, ny = block.shape
            # Compute start indices based on adjusted coordinates
            x_start = sum(
                imax // px + (1 if x < imax % px else 0) for x in range(temp_px_idx)
            )
            y_start = sum(
                jmax // py + (1 if y < jmax % py else 0) for y in range(temp_py_idx)
            )
            global_grid[x_start : x_start + nx, y_start : y_start + ny] = block
    return global_grid


# --- Step 5: Setup plot ---
fig, ax = plt.subplots()
data = load_frame(timesteps[0])
im = ax.imshow(data, origin="lower", cmap=cmap, vmin=0, vmax=10, animated=True)
fig.colorbar(im, ax=ax)
ax.set_title("t = 0.0")


def update(i):
    frame = load_frame(timesteps[i])
    im.set_array(frame)
    ax.set_title(f"Timestep {timesteps[i]}")
    return (im,)


ani = animation.FuncAnimation(
    fig, update, frames=len(timesteps), interval=interval_ms, blit=True
)

# Fix dimensions for ffmpeg
w, h = fig.canvas.get_width_height()
if w % 2 or h % 2:
    fig.set_size_inches((w + w % 2) / dpi, (h + h % 2) / dpi, forward=True)

# --- Save animation ---
os.makedirs("media", exist_ok=True)
ani.save(outfile, writer="ffmpeg", dpi=dpi)
print(f"Saved to {outfile}")
