# Parallel Wave Equation Solver with MPI

This repository contains a parallel C++ solver for the 2D wave equation using MPI, a Python visualization script, and an example PBS script for HPC job submission. Below you will find instructions for building, running, and visualizing the simulation, as well as detailed information on code structure and design.

---

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Building the Solver](#building-the-solver)
4. [Running the Solver](#running-the-solver)

   * [Command-Line Arguments](#command-line-arguments)
   * [Examples](#examples)
5. [Output Files](#output-files)
6. [Visualization](#visualization)

   * [Usage](#usage)
   * [Example](#example)
7. [PBS Script](#pbs-script)

   * [Usage](#pbs-script-usage)
8. [Code Structure](#code-structure)

   * [Domain Decomposition](#domain-decomposition)
   * [Non-blocking Communications](#non-blocking-communications)
   * [Custom MPI Datatypes](#custom-mpi-data-types)
   * [Boundary and Initial Conditions](#boundary-and-initial-conditions)
   * [Time-Stepping Loop](#time-stepping-loop)
9. [Extensions and Tips](#extensions-and-tips)
10. [License and Acknowledgments](#license-and-acknowledgments)

---

## Overview

This solver implements an explicit finite-difference scheme for the 2D wave equation:

$\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u,$

parallelized across a 2D MPI process grid. Each rank handles a subdomain, exchanges halo layers with its neighbors using non-blocking point-to-point communications and custom MPI datatypes, and writes local outputs for post-processing.

## Prerequisites

* A C++17 compiler supporting MPI (e.g., `mpic++` from Open MPI or MPICH)
* MPI library installed and configured (`mpirun` or `mpiexec` available)
* Python 3.6+ with `numpy` and `matplotlib` for visualization

## Building the Solver

Compile the C++ source with optimization and MPI support:

```bash
mpic++ -O3 -std=c++17 Parallel_Wave_MPI_Nonblocking_Corrected.cpp -o waveMPI
```

> You can change the output name (`waveMPI`) as desired.

## Running the Solver

### Command-Line Arguments

```text
Usage: mpirun -np <P> ./waveMPI [options] [imax jmax t_max dt_out]

Options:
  -d          Dirichlet (fixed u = 0) boundaries  [default]
  -n          Neumann (zero-gradient) boundaries
  -p          Periodic boundaries

Positional Arguments:
  imax        global grid size in x (columns)      [default 500]
  jmax        global grid size in y (rows)         [default 500]
  t_max       simulation end time                  [default 30.0]
  dt_out      output interval in seconds           [default 0.04]
```

* `-d`, `-n`, or `-p` to select boundary conditions
* If omitted, defaults are `500×500` grid, `t_max=30.0`, `dt_out=0.04`.

### Examples

1. **Basic run (4 ranks, Dirichlet):**

   ```bash
   mpirun -np 4 ./waveMPI
   ```
2. **Neumann boundaries on a 800×600 grid:**

   ```bash
   mpirun -np 6 ./waveMPI -n 800 600
   ```
3. **Periodic boundaries, custom time settings:**

   ```bash
   mpirun -np 9 ./waveMPI -p 1024 1024 50.0 0.1
   ```

## Output Files

Each rank writes its local subdomain snapshots into `out/step_XXXX_rank_YYYYY.dat`. These contain tab-separated displacement values at each grid point (interior only). File naming:

```
out/step_<time-index>_rank_<rank-id>.dat
```

* `time-index`: zero-padded output step number
* `rank-id`: zero-padded MPI rank

## Visualization

A Python script assembles per-rank outputs into full-field frames and generates an animation.

### Usage

```bash
python3 visualize.py \
  --outdir out \
  --imax IMAX --jmax JMAX \
  --px PX --py PY \
  [--interval MS] [--dpi DPI] [--outfile FILE] [--cmap CMAP]
```

* `--outdir`: folder with `step_XXXX_rank_*.dat`
* `--imax`, `--jmax`: global grid sizes used in the solver
* `--px`, `--py`: processor grid dimensions (ranks per row/column)
* Optional:

  * `--interval`: ms between frames (default 40)
  * `--dpi`: resolution of saved movie (default 144)
  * `--outfile`: output filename (`.mp4` or `.gif`, default `wave.mp4`)
  * `--cmap`: matplotlib colormap (default `viridis`)

### Example

```bash
python3 animate_wave.py \
  --outdir out \
  --imax 500 --jmax 500 \
  --px 2 --py 2 \
  --outfile simulation.mp4
```

## PBS Script

An example `run_wave_timing.pbs` submits batch jobs varying process counts for performance benchmarks.

### PBS Script Usage

1. Edit resource requests (nodes, processors per node, walltime).
2. Submit with:

   ```bash
   qsub run_wave_timing.pbs
   ```
3. Logs of runtime and write times appear in the job’s output files.

## Code Structure

This section dives into the core implementation details of the MPI-based solver, highlighting how each component is realized in `wave_equation.cpp`.

### Domain Decomposition

* **Processor Grid Selection (`choose_proc_grid`)**
  We compute `Px = ⌊√P⌋` and decrement until `P % Px == 0`, then set `Py = P / Px`. This heuristic yields nearly square subdomains, minimizing the communication‐to‐computation ratio and reducing boundary overhead.

* **Local Block Sizes (`height_for_ix`, `width_for_iy`)**
  For each processor index `ix` (0 to `Px−1`), `height_for_ix(imax_glob, Px, ix)` returns `base = ⌊imax_glob/Px⌋` plus one if `ix < (imax_glob mod Px)`. Likewise, `width_for_iy(jmax_glob, Py, iy)` handles the Y dimension. Any remainder is spread across the first few ranks to guarantee all grid points are covered evenly.

* **Global Offsets (`i0_glob`, `j0_glob`)**
  Each rank accumulates the sizes of lower‐indexed blocks to compute its starting global coordinates. These offsets are used for initializing the Gaussian disturbance and for mapping interior indices to global positions.

### Non‑blocking Communications

* **Halo Exchanges**
  We exchange one‐cell halos in the four cardinal directions (LEFT, RIGHT, DOWN, UP) using non‐blocking sends and receives:

  1. **Send interior boundary** via `MPI_Isend`.
  2. **Post matching `MPI_Irecv`** for the incoming ghost layer.
  3. **Overlap**: compute interior stencil points (`i=2..nx−1, j=2..ny−1`) while messages are in flight.

* **Tag Management**
  A scalar `tag_base`, initialized to `100`, is incremented by `4` every timestep, cycling back if it approaches `MPI_TAG_UB`. Unique offsets (`tag_base+{0,1,2,3}`) identify each direction, preventing message collisions across iterations.

* **Synchronization**
  After interior updates, a single `MPI_Waitall(cnt, reqs, stats)` call ensures all halo data has arrived before accessing ghost cells.

* **Absent Neighbours**
  Ranks at physical boundaries or non‐periodic edges use `MPI_PROC_NULL` in send/recv calls, allowing BC logic to proceed uniformly without extra checks.

### Custom MPI Data Types

* **Column Type (`TYPE_COL`)**

  1. Use `MPI_Get_address` on the first interior element as `base_address`.
  2. For each local row `i`, compute `displacement[i] = address(&g[IDX(1+i,1)]) - base_address`.
  3. Define `block_lengths[i]=1` and `types[i]=MPI_DOUBLE`.
  4. Call `MPI_Type_create_struct(local_nx, block_lengths, displacements, types, &TYPE_COL)` and commit.

* **Row Type (`TYPE_ROW`)**

  1. Rows are contiguous: define a single‐block struct of length `local_ny` at displacement `0`.
  2. Create and commit with `MPI_Type_create_struct(1, &local_ny, &zero_disp, &MPI_DOUBLE, &TYPE_ROW)`.

* **Cleanup**
  After finishing the time loop, both types are freed via `MPI_Type_free`.

### Boundary and Initial Conditions

* **Boundary Flags**
  Command‐line options `-d` (Dirichlet), `-n` (Neumann), and `-p` (Periodic) populate an `enum BCType`.

* **Neighbour Rank Computation**
  For periodic BCs, indices wrap with modulo arithmetic; otherwise, out‐of‐range neighbours map to `MPI_PROC_NULL`.

* **Applying BCs**
  After halo arrival:

  * **Dirichlet**: set ghost cell value to `0.0`.
  * **Neumann**: copy the adjacent interior cell into the ghost layer, enforcing zero gradient.
  * **Periodic**: implicitly handled through wrapped neighbour communications.

* **Gaussian Initial Disturbance**
  Each interior `(i,j)` computes global coordinates `(x,y) = ((i0_glob + i−1)*dx, (j0_glob + j−1)*dy)`.
  Disturbance formula:

  ```cpp
  double r2 = (x - x0)*(x - x0) + (y - y0)*(y - y0);
  g[IDX(i,j)] = old_g[IDX(i,j)] = amplitude * exp(-r2/(2*sigma*sigma));
  ```

  This smooth Gaussian bump yields zero initial velocity by setting both `g` and `old_g` identically.

### Time‑Stepping Loop

1. **Post non‑blocking halo exchanges** for columns and rows.
2. **Compute interior updates** (`i=2…nx−1, j=2…ny−1`) using the finite‐difference stencil with precomputed constants `c2dt2`, `1/dx2`, and `1/dy2`.
3. **MPI\_Waitall** to ensure halo reception.
4. **Apply BCs** to ghost cells based on `BCType`.
5. **Boundary‑adjacent updates** for `i=1, i=nx, j=1, j=ny`.
6. **Advance timestep**: swap buffers (`old_g`, `g`, `ng`), update `t += dt`, increment `iter`.
7. **Output**: if `t >= next_out`, write local grid to `out/step_%04d_rank_%05d.dat`, increment `out_id`, and set `next_out += dt_out`.
8. **Rotate tags**: `tag_base += 4`; reset if needed.

This structure maximizes compute/communication overlap, avoids costly data copies via pointer swaps, and supports flexible BCs and initial conditions.

## License and Acknowledgments

This code is released under the Imperial License. Inspired by coursework and MPI tutorials by \[Benedikt Pilgrim].

---

*Last updated: May 9, 2025*

