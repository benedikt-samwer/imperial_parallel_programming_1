#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import glob, re, os

# --- Configuration -------------------------------------------
outdir = "out"
imax, jmax = 300, 300  # Must match C++ global grid
interval_ms = 30
dpi = 150
outfile = "media/wave_visualization.mp4"
cmap = "viridis"
# -------------------------------------------------------------

# --- Step 1: Load & group by timestep ---
pattern = re.compile(r"step_(\d+)_rank_(\d+)")
file_map = {}
for path in glob.glob(f"{outdir}/step_*_rank_*.dat"):
    m = pattern.search(os.path.basename(path))
    if not m:
        continue
    tstep, rank = int(m.group(1)), int(m.group(2))
    file_map.setdefault(tstep, {})[rank] = path
timesteps = sorted(file_map)
num_procs = len(file_map[timesteps[0]])

# --- Step 2: Infer px, py from number of ranks (as before) ----
px = int(np.sqrt(num_procs))
while num_procs % px != 0:
    px -= 1
py = num_procs // px

# --- Step 2.5: Plug in your custom “machine” layout -----------
# (this must be a py×px 2D list of ranks)

map_2x4_snake = [
    [0, 2],
    [1, 3],
    [5, 4],
]
map_2x4_snake = [
    [4, 5],
    [2, 3],
    [0, 1],
]

map_2x4_snake = [
    [2, 4, 5],
    [0, 1, 3],
]
map_2x4_snake = [
    [0, 1, 2],
    [3, 4, 5],
]


if py == len(map_2x4_snake) and px == len(map_2x4_snake[0]):
    map_layout = map_2x4_snake
else:
    # fallback to row-major
    map_layout = [list(range(r * px, (r + 1) * px)) for r in range(py)]

# invert to get rank -> (ix, iy)
rank_pos = {
    rank: (ix, iy) for iy, row in enumerate(map_layout) for ix, rank in enumerate(row)
}
print(f"Using layout {px}×{py} →\n", map_layout)


# --- Step 3: reconstruct full domain from blocks ------------
def load_frame(tstep):
    global_grid = np.zeros((jmax, imax))

    py, px = len(map_layout), len(map_layout[0])  # layout shape

    # Precompute all block shapes by (ix, iy)
    shape_map = {}
    for iy in range(py):
        for ix in range(px):
            nx = imax // px + (1 if ix < imax % px else 0)
            ny = jmax // py + (1 if iy < jmax % py else 0)
            shape_map[(ix, iy)] = (ny, nx)  # rows first

    # Precompute all block offsets by (ix, iy)
    offset_map = {}
    for iy in range(py):
        for ix in range(px):
            x0 = sum(imax // px + (1 if x < imax % px else 0) for x in range(ix))
            y0 = sum(jmax // py + (1 if y < jmax % py else 0) for y in range(iy))
            offset_map[(ix, iy)] = (y0, x0)

    for iy in range(py):
        for ix in range(px):
            rank = map_layout[iy][ix]
            block = np.loadtxt(file_map[tstep][rank])  # <-- TRANSPOSE ADDED

            ny, nx = shape_map[(ix, iy)]
            y0, x0 = offset_map[(ix, iy)]

            if block.shape != (ny, nx):
                raise ValueError(
                    f"Rank {rank} at ({ix},{iy}) expected shape {(ny,nx)}, got {block.shape}"
                )

            global_grid[y0 : y0 + ny, x0 : x0 + nx] = block

    return global_grid


# --- Step 4: plotting & animation (unchanged) ---------------
fig, ax = plt.subplots()
im = ax.imshow(
    load_frame(timesteps[0]), origin="lower", cmap=cmap, vmin=0, vmax=10, animated=True
)
fig.colorbar(im, ax=ax)
ax.set_title("t = 0.0")


def update(i):
    im.set_array(load_frame(timesteps[i]))
    ax.set_title(f"Timestep {timesteps[i]}")
    return (im,)


ani = animation.FuncAnimation(
    fig, update, frames=len(timesteps), interval=interval_ms, blit=True
)

# Fix for ffmpeg even dimensions
w, h = fig.canvas.get_width_height()
if w % 2 or h % 2:
    fig.set_size_inches((w + w % 2) / dpi, (h + h % 2) / dpi, forward=True)

os.makedirs("media", exist_ok=True)
ani.save(outfile, writer="ffmpeg", dpi=dpi)
print(f"Saved to {outfile}")
