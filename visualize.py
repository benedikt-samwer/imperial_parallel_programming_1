#!/usr/bin/env python3
# animate_wave.py ----------------------------------------------------------
"""
Create an animation from the per-rank output files written by Parallel_Wave_Equation.cpp.

Each file 'step_%04d_rank_%05d.dat' holds the interior block for one MPI rank
(no halo).  This script reconstructs the global field for every time step and
uses matplotlib.animation.FuncAnimation to save an MP4 or GIF.

Author  : <your-name>, 2025
Licence : MIT
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Animate wave-equation results written by waveMPI."
    )
    p.add_argument(
        "--outdir",
        required=True,
        help="Directory containing step_XXXX_rank_YYYYY.dat files",
    )
    p.add_argument(
        "--imax",
        type=int,
        required=True,
        help="Global grid size in x (number of columns)",
    )
    p.add_argument(
        "--jmax", type=int, required=True, help="Global grid size in y (number of rows)"
    )
    p.add_argument(
        "--px", type=int, required=True, help="Processor grid size in x (ranks per row)"
    )
    p.add_argument(
        "--py",
        type=int,
        required=True,
        help="Processor grid size in y (ranks per column)",
    )
    p.add_argument(
        "--interval",
        type=int,
        default=40,
        help="Delay between frames in milliseconds (default 40 ms)",
    )
    p.add_argument(
        "--dpi", type=int, default=144, help="DPI of the saved movie (default 144)"
    )
    p.add_argument(
        "--outfile",
        default="wave.mp4",
        help="Output filename (extension decides format: .mp4 or .gif)",
    )
    p.add_argument(
        "--cmap", default="viridis", help="Matplotlib colormap (default 'viridis')"
    )
    return p.parse_args()


def blocks_for_step(step: int, outdir: Path) -> list[Path]:
    pattern = f"step_{step:04d}_rank_*.dat"
    return sorted(outdir.glob(pattern))


def compute_block_layout(imax: int, jmax: int, px: int, py: int):
    base_nx, extra_x = divmod(imax, px)
    base_ny, extra_y = divmod(jmax, py)

    local_nx = np.array([base_nx + (ix < extra_x) for ix in range(px)], int)
    local_ny = np.array([base_ny + (iy < extra_y) for iy in range(py)], int)

    i0 = np.zeros(px, int)
    j0 = np.zeros(py, int)
    for ix in range(1, px):
        i0[ix] = i0[ix - 1] + local_nx[ix - 1]
    for iy in range(1, py):
        j0[iy] = j0[iy - 1] + local_ny[iy - 1]

    return local_nx, local_ny, i0, j0


def load_step(step: int, args, local_nx, local_ny, i0, j0) -> np.ndarray:
    # full field as rows (y) × cols (x)
    field = np.empty((args.jmax, args.imax), float)

    files = blocks_for_step(step, Path(args.outdir))
    if len(files) != args.px * args.py:
        raise RuntimeError(
            f"Expected {args.px*args.py} rank files for step {step}, found {len(files)}"
        )

    rank_re = re.compile(r"rank_(\d+)\.dat$")
    for fpath in files:
        m = rank_re.search(fpath.name)
        if not m:
            continue
        rank = int(m.group(1))

        # load raw
        raw = np.loadtxt(fpath).T
        shape0 = raw.shape

        # look for a unique (ix,iy) whose local_ny,local_nx matches shape0
        matches = []
        for iy in range(args.py):
            for ix in range(args.px):
                if shape0 == (local_ny[iy], local_nx[ix]):
                    matches.append((ix, iy, False))
                elif shape0 == (local_nx[ix], local_ny[iy]):
                    matches.append((ix, iy, True))

        if len(matches) == 1:
            ix, iy, do_T = matches[0]
        else:
            # fallback to simple divmod mapping if it's ambiguous (i.e. all blocks same size)
            iy, ix = divmod(rank, args.px)
            if shape0 == (local_ny[iy], local_nx[ix]):
                do_T = False
            elif shape0 == (local_nx[ix], local_ny[iy]):
                do_T = True
            else:
                raise RuntimeError(
                    f"Shape mismatch in {fpath.name}: got {shape0}, "
                    f"expected one of the block shapes"
                )

        # transpose if we detected it was written swapped
        arr = raw.T if do_T else raw
        ny, nx = arr.shape

        # now safely place it
        y0, x0 = j0[iy], i0[ix]
        field[y0 : y0 + ny, x0 : x0 + nx] = arr

    return field


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    if not outdir.is_dir():
        raise FileNotFoundError(f"No such directory: {outdir}")

    # discover steps
    files = glob.glob(str(outdir / "step_*.dat"))
    steps = sorted({int(re.search(r"step_(\d+)", f).group(1)) for f in files})
    if not steps:
        raise RuntimeError("No step_XXXX_rank_*.dat found")

    local_nx, local_ny, i0, j0 = compute_block_layout(
        args.imax, args.jmax, args.px, args.py
    )
    print(f"[animate_wave] Loading {len(steps)} steps into RAM…")
    all_fields = []
    for step in steps:
        field = load_step(step, args, local_nx, local_ny, i0, j0)
        all_fields.append(field)
    print("[animate_wave] Loading complete.")

    # set up figure
    fig, ax = plt.subplots()
    im = ax.imshow(all_fields[0], cmap=args.cmap, animated=True)
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")

    def update(frame_no):
        im.set_data(all_fields[frame_no])
        ax.set_title(f"t-step {steps[frame_no]}")
        return (im,)

    ani = animation.FuncAnimation(
        fig, update, frames=len(all_fields), interval=args.interval, blit=True
    )

    # pad to even dims …
    w, h = fig.canvas.get_width_height()
    if w % 2 or h % 2:
        fig.set_size_inches(
            (w + w % 2) / args.dpi, (h + h % 2) / args.dpi, forward=True
        )

    # ensure the visualizations folder exists
    vis_dir = Path("visualizations")
    vis_dir.mkdir(parents=True, exist_ok=True)

    # build the full output path inside that folder
    outpath = vis_dir / Path(args.outfile).name

    print(f"[animate_wave] saving {outpath} …")
    ext = outpath.suffix.lower()
    if ext == ".gif":
        ani.save(outpath, writer="pillow", dpi=args.dpi)
    else:
        ani.save(outpath, writer="ffmpeg", dpi=args.dpi)
    print("[animate_wave] done")


if __name__ == "__main__":
    main()
