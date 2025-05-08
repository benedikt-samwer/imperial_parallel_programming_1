import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
from math import floor, sqrt
from typing import Tuple


def choose_proc_grid(P: int) -> Tuple[int, int]:
    """Choose a processor grid Px × Py given P processes."""
    Px = int(floor(sqrt(P)))
    while P % Px != 0:
        Px -= 1
    Py = P // Px
    return Px, Py


def block_sizes(imax: int, jmax: int, Px: int, Py: int):
    """Compute local block sizes for each (px, py)."""
    # heights for x-direction
    base_x, extra_x = divmod(imax, Px)
    heights = [base_x + (i < extra_x) for i in range(Px)]
    # widths for y-direction
    base_y, extra_y = divmod(jmax, Py)
    widths = [base_y + (j < extra_y) for j in range(Py)]
    return heights, widths


def assemble_grid(data_dir: str, out_id: int, P: int, imax: int, jmax: int):
    """
    Read all block files for a given timestep `out_id` and assemble
    the global grid of shape (imax, jmax).
    """
    Px, Py = choose_proc_grid(P)
    heights, widths = block_sizes(imax, jmax, Px, Py)
    grid = np.zeros((imax, jmax))

    # global offsets
    x_offsets = [sum(heights[:i]) for i in range(Px)]
    y_offsets = [sum(widths[:j]) for j in range(Py)]

    for rank in range(P):
        px = rank % Px
        py = rank // Px
        local_nx = heights[px]
        local_ny = widths[py]

        fname = os.path.join(data_dir, f"step_{out_id:04d}_rank_{rank:05d}.dat")
        block = np.loadtxt(fname)
        assert block.shape == (local_nx, local_ny)

        xs = x_offsets[px]
        ys = y_offsets[py]
        grid[xs : xs + local_nx, ys : ys + local_ny] = block

    return grid


def animate_results(
    data_dir: str,
    P: int,
    imax: int,
    jmax: int,
    out_prefix: str = "step",
    n_frames: int = None,
    fps: int = 10,
    cmap: str = "viridis",
    output_file: str = "animation.mp4",
):
    # detect frames as before…
    if n_frames is None:
        files = [
            f
            for f in os.listdir(data_dir)
            if f.startswith(out_prefix) and f.endswith(".dat")
        ]
        ids = sorted({int(f.split("_")[1]) for f in files})
    else:
        ids = list(range(n_frames))

    # 1)––OPTION A: pre‐scan all frames for global min/max
    global_min, global_max = float("inf"), float("-inf")
    for fid in ids:
        g = assemble_grid(data_dir, fid, P, imax, jmax)
        global_min = min(global_min, g.min())
        global_max = max(global_max, g.max())

    fig, ax = plt.subplots()
    im = ax.imshow(
        np.zeros((imax, jmax)),
        cmap=cmap,
        origin="lower",
        vmin=global_min,  # lock color scale
        vmax=global_max,
    )
    plt.colorbar(im, ax=ax)

    def update(frame_id):
        grid = assemble_grid(data_dir, frame_id, P, imax, jmax)
        im.set_data(grid)
        # 2)––OPTION B: dynamic autoscale on each frame
        # im.set_clim(grid.min(), grid.max())
        ax.set_title(f"{out_prefix} {frame_id:04d}")
        return (im,)

    ani = animation.FuncAnimation(fig, update, frames=ids, blit=True)

    if output_file.endswith(".mp4"):
        ani.save(output_file, fps=fps, extra_args=["-vcodec", "libx264"])
    elif output_file.endswith(".gif"):
        ani.save(output_file, fps=fps, writer="pillow")
    else:
        raise ValueError("Unsupported output format. Use .mp4 or .gif")

    plt.close(fig)
    print(f"Animation saved to {output_file}")


# Example usage:
# animate_results("out", P=8, imax=500, jmax=500, fps=5, output_file="wave.mp4")


import numpy as np
import matplotlib.pyplot as plt
import os
from math import floor, sqrt
from typing import Tuple


def choose_proc_grid(P: int) -> Tuple[int, int]:
    Px = int(floor(sqrt(P)))
    while P % Px != 0:
        Px -= 1
    Py = P // Px
    return Px, Py


def block_sizes(imax: int, jmax: int, Px: int, Py: int):
    base_x, extra_x = divmod(imax, Px)
    heights = [base_x + (i < extra_x) for i in range(Px)]
    base_y, extra_y = divmod(jmax, Py)
    widths = [base_y + (j < extra_y) for j in range(Py)]
    return heights, widths


def assemble_grid(
    data_dir: str,
    step_id: int,
    P: int,
    imax: int,
    jmax: int,
    Px: int = None,
    Py: int = None,
    col_major: bool = False,
) -> np.ndarray:
    """
    Read all block files for a given timestep `step_id` and assemble the global grid.
    You can override the proc-grid shape (Px×Py) manually, and swap between row-major
    (default) vs. column-major ordering.
    """
    # 1) decide Px,Py
    if Px is None or Py is None:
        Px, Py = choose_proc_grid(P)

    # 2) compute local heights/widths and offsets exactly as before
    heights, widths = block_sizes(imax, jmax, Px, Py)
    x_off = [sum(heights[:i]) for i in range(Px)]
    y_off = [sum(widths[:j]) for j in range(Py)]

    grid = np.zeros((imax, jmax))
    for rank in range(P):
        # 3) pick (px,py) depending on row vs. column major
        if not col_major:
            px = rank % Px
            py = rank // Px
        else:
            px = rank // Py
            py = rank % Py

        local_nx = heights[px]
        local_ny = widths[py]
        fname = os.path.join(data_dir, f"step_{step_id:04d}_rank_{rank:05d}.dat")
        block = np.loadtxt(fname)
        # sanity check
        if block.shape != (local_nx, local_ny):
            raise ValueError(
                f"{fname} is {block.shape}, expected {(local_nx,local_ny)}"
            )

        # 4) paste it in
        xs, ys = x_off[px], y_off[py]
        grid[xs : xs + local_nx, ys : ys + local_ny] = block

    return grid


def plot_frame(
    data_dir: str,
    step_id: int,
    P: int,
    imax: int,
    jmax: int,
    Px: int = None,
    Py: int = None,
    col_major: bool = False,
    cmap: str = "viridis",
    vmin: float = None,
    vmax: float = None,
):
    """
    Plot a single frame, allowing you to:
     - override Px×Py
     - choose column-major vs. row-major filling
     - lock or auto-scale the colorbar
    """
    grid = assemble_grid(
        data_dir, step_id, P, imax, jmax, Px=Px, Py=Py, col_major=col_major
    )

    if vmin is None:
        vmin = grid.min()
    if vmax is None:
        vmax = grid.max()

    plt.figure(figsize=(6, 6))
    im = plt.imshow(
        grid, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal"
    )
    plt.colorbar(im, label="Amplitude")
    plt.title(f"Wave at step {step_id}")
    plt.xlabel("j")
    plt.ylabel("i")
    plt.tight_layout()
    plt.show()


"""
plot_frame(
    "out",
    step_id=100,
    P=8,
    imax=600,
    jmax=600,
    Px=2,
    Py=3,
)
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from math import floor, sqrt
from typing import List, Optional, Tuple


def choose_proc_grid(P: int) -> Tuple[int, int]:
    Px = int(floor(sqrt(P)))
    while P % Px != 0:
        Px -= 1
    return Px, P // Px


def block_sizes(imax: int, jmax: int, Px: int, Py: int):
    base_x, extra_x = divmod(imax, Px)
    heights = [base_x + (i < extra_x) for i in range(Px)]
    base_y, extra_y = divmod(jmax, Py)
    widths = [base_y + (j < extra_y) for j in range(Py)]
    return heights, widths


def assemble_grid(
    data_dir: str,
    step_id: int,
    imax: int,
    jmax: int,
    *,
    P: Optional[int] = None,
    Px: Optional[int] = None,
    Py: Optional[int] = None,
    rank_map: Optional[List[List[int]]] = None,
) -> np.ndarray:
    """
    Reads all the `step_{step_id:04d}_rank_{rank:05d}.dat` files and
    stitches them into an (imax × jmax) grid.

    You can either:
      1️⃣ let the code auto-detect P, Px, Py and use row-major fill, or
      2️⃣ pass a custom `rank_map` of shape [Px][Py], explicitly mapping
         each grid cell (i,j) → rank.

    If you pass `rank_map`, it *overrides* P, Px, Py.
    """
    # auto-detect P,Px,Py
    if rank_map is None:
        if P is None:
            # count files on disk
            files = [
                f
                for f in os.listdir(data_dir)
                if f.startswith(f"step_{step_id:04d}_rank_") and f.endswith(".dat")
            ]
            P = len(files)
        if Px is None or Py is None:
            Px, Py = choose_proc_grid(P)
    else:
        # get dims from the map
        Px = len(rank_map)
        Py = len(rank_map[0])
        P = sum(len(row) for row in rank_map)  # should equal Px*Py

    heights, widths = block_sizes(imax, jmax, Px, Py)
    x_off = [sum(heights[:i]) for i in range(Px)]
    y_off = [sum(widths[:j]) for j in range(Py)]

    grid = np.zeros((imax, jmax))
    for i in range(Px):
        for j in range(Py):
            r = rank_map[i][j] if rank_map is not None else (i + j * Px)
            fname = os.path.join(data_dir, f"step_{step_id:04d}_rank_{r:05d}.dat")
            block = np.loadtxt(fname)
            expected = (heights[i], widths[j])
            if block.shape != expected:
                raise ValueError(f"{fname} is {block.shape}, expected {expected}")
            grid[x_off[i] : x_off[i] + heights[i], y_off[j] : y_off[j] + widths[j]] = (
                block
            )

    return grid


def plot_frame(
    data_dir: str,
    step_id: int,
    imax: int,
    jmax: int,
    *,
    P: Optional[int] = None,
    Px: Optional[int] = None,
    Py: Optional[int] = None,
    rank_map: Optional[List[List[int]]] = None,
    cmap: str = "viridis",
    vmin: float = None,
    vmax: float = None,
):
    """
    Plot a single frame, using the same arguments as assemble_grid().
    """
    grid = assemble_grid(
        data_dir, step_id, imax, jmax, P=P, Px=Px, Py=Py, rank_map=rank_map
    )

    if vmin is None:
        vmin = grid.min()
    if vmax is None:
        vmax = grid.max()

    plt.figure(figsize=(6, 6))
    im = plt.imshow(
        grid, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal"
    )
    plt.colorbar(im, label="Amplitude")
    plt.title(f"Wave at step {step_id}")
    plt.xlabel("j")
    plt.ylabel("i")
    plt.tight_layout()
    plt.show()


# want 2 rows × 4 cols, but arrange ranks like this:
my_map = [
    [0, 2, 1, 3],
    [4, 6, 5, 7],
]
# 1) 2×4 row-major (the “natural” default)
map_2x4_row = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
]

# 2) 2×4 column-major (fill down 1st col, then next col, …)
map_2x4_col = [
    [0, 2, 4, 6],
    [1, 3, 5, 7],
]

# 3) 2×4 snake-order (zig-zag each row)
map_2x4_snake = [
    [0, 1, 2, 3],
    [6, 7, 4, 5],
]

map_2x4_snake = [
    [0, 1, 4],
    [2, 3, 5],
]
# plot_frame("out", step_id=100, imax=500, jmax=500)
plot_frame("out", step_id=70, imax=300, jmax=300, rank_map=map_2x4_snake)
