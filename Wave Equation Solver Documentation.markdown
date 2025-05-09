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

### Domain Decomposition

* `choose_proc_grid(P, Px, Py)`: chooses `Px×Py ≈ P` with nearly square domains
* `height_for_ix`, `width_for_iy`: distribute remainders for global grid sizes

### Non-blocking Communications

* Halo exchange with `MPI_Isend`/`MPI_Irecv` for four neighbors
* Unique tags per direction and iteration
* `MPI_Waitall` ensures safe data use

### Custom MPI Data Types

* `TYPE_COL`, `TYPE_ROW` built via `MPI_Type_create_struct`
* Handles non-contiguous column data efficiently

### Boundary and Initial Conditions

* Dirichlet: `u = 0` at outer halos
* Neumann: zero-gradient via copying adjacent interior values
* Periodic: wrap-around neighbor rank lookup
* Gaussian bump initial condition with parameters `x0, y0, sigma, amplitude`

### Time-Stepping Loop

1. Post non-blocking halo exchanges
2. Compute interior updates while communication completes
3. `MPI_Waitall`, apply BCs to ghost cells
4. Compute boundary-adjacent updates
5. Swap grids (`old_g`, `g`, `ng`) via `std::vector::swap`
6. Output subdomain snapshot if `t >= next_out`

## Extensions and Tips

* **Overlap work/communication:** perform interior stencil before `MPI_Waitall`
* **Obstacles:** add internal Dirichlet/Neumann regions
* **One-Sided RMA:** experiment with `MPI_Win_allocate`, `MPI_Put`/`MPI_Get`
* **Performance tuning:** measure idle vs compute time, balance processor grid

## License and Acknowledgments

This code is released under the MIT License. Inspired by coursework and MPI tutorials by \[Your Name].

---

*Last updated: May 9, 2025*
