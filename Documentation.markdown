# Documentation: Parallel 2D Wave Equation Solver with MPI

This document outlines my solution to the MPI programming assignment for solving the 2D wave equation, a fundamental partial differential equation modeling wave propagation in physical systems like sound, seismic activity, or water ripples. The core implementation is a C++ program (`wave_equation.cpp`) using MPI for parallelization, complemented by a Python visualization script (`visualize.py`) and a PBS script (`run_wave_timing.pbs`) for cluster execution. The focus is on my design decisions for parallelization, emphasizing scalability and efficiency, as well as the problem context and the benefits of parallel computing.

## Table of Contents
1. [Problem Overview and Parallelization Benefits](#problem-overview-and-parallelization-benefits)
2. [Wave Equation Solver (C++ with MPI)](#wave-equation-solver-c-with-mpi)
   - [Domain Decomposition](#domain-decomposition)
   - [Non-blocking Point-to-Point Communications](#non-blocking-point-to-point-communications)
   - [Custom MPI Data Types](#custom-mpi-data-types)
   - [Boundary Conditions](#boundary-conditions)
   - [Initial Conditions](#initial-conditions)
   - [Time-Stepping Loop](#time-stepping-loop)
3. [Visualization Script (Python)](#visualization-script-python)
4. [PBS Script](#pbs-script)
5. [Conclusion](#conclusion)

## Problem Overview and Parallelization Benefits

This project addresses the simulation of wave propagation in two dimensions by solving the wave equation:
$$
\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u
$$
where $ u $ is the wave displacement and $ c $ is the wave speed. This equation governs phenomena such as vibrations in a drum skin, ripples in water, or seismic waves in the earth. The solver uses an explicit finite difference method, discretizing the equation as:
$$
u_{i,j}^{n+1} = c^2 \Delta t^2 \left( \frac{u_{i+1,j}^n - 2u_{i,j}^n + u_{i-1,j}^n}{\Delta x^2} + \frac{u_{i,j+1}^n - 2u_{i,j}^n + u_{i,j-1}^n}{\Delta y^2} \right) + 2u_{i,j}^n - u_{i,j}^{n-1}
$$
This scheme updates each grid point based on its neighbors across time steps, approximating wave behavior on a 2D grid.

### The Challenge
Simulating wave propagation over large grids or long durations is computationally intensive. For a grid of size $ imax \times jmax $, each time step involves updating every point, yielding a complexity of $ O(imax \cdot jmax \cdot t_{max} / \Delta t) $. High-resolution grids (small $ \Delta x $, $ \Delta y $) or extended simulations (large $ t_{max} $) make sequential computation prohibitively slow, especially for real-time or large-scale scientific applications.

### Why Parallelize?
Parallelization addresses these challenges by distributing the workload across multiple processors, leveraging MPI for efficient coordination:
- **Workload Distribution**: The grid is divided into subdomains via domain decomposition, with each processor handling a portion. This reduces the per-processor workload to approximately $ O((imax \cdot jmax / P) \cdot t_{max} / \Delta t) $, where $ P $ is the number of processors.
- **Speedup**: Concurrent processing of subdomains significantly reduces simulation time, enabling rapid analysis of complex wave phenomena.
- **Scalability**: By adding more processors, the solver can handle larger grids or finer resolutions, supporting applications like geophysical modeling or acoustic simulations.
- **Efficient Communication**: Non-blocking MPI operations (e.g., `MPI_Isend`, `MPI_Irecv`) overlap computation with data exchange, minimizing processor idle time and enhancing performance.

Parallelization transforms the wave equation solver into a high-performance tool, making it feasible to tackle computationally demanding simulations on modern HPC clusters.

## Wave Equation Solver (C++ with MPI)

The core of the solution is `wave_equation.cpp`, which implements a parallel solver using an explicit finite difference method and MPI. Below are the key components and my design decisions for parallelization.

### Domain Decomposition

To distribute the computational load, I decomposed the global grid into a 2D processor grid, optimizing for minimal communication overhead and balanced workloads.

- **Processor Grid Selection**: The `choose_proc_grid` function determines the processor grid dimensions (Px, Py) such that Px * Py equals the total number of processors (P), with Px close to $ \sqrt{P} $. This creates nearly square subdomains, reducing the perimeter-to-area ratio and thus communication costs, as opposed to inefficient strip-based decompositions.
- **Subdomain Size Calculation**: Functions `height_for_ix` and `width_for_iy` compute local subdomain sizes, distributing global dimensions (imax_glob, jmax_glob) across processors and handling remainders to ensure complete grid coverage. This manual decomposition avoids MPI utilities like `MPI_Dims_create`, as required by the assignment.

This design ensures scalability and flexibility for arbitrary grid sizes, aligning with the assignment’s emphasis on custom decomposition.

### Non-blocking Point-to-Point Communications

I employed non-blocking communications to overlap computation with data exchange, enhancing parallel efficiency.

- **Halo Exchange**: Each processor exchanges halo regions (boundary data) with its left, right, up, and down neighbors using `MPI_Isend` and `MPI_Irecv`. This involves sending interior boundary rows/columns and receiving ghost layers, enabling stencil computations across subdomain boundaries.
- **Tag Management**: Unique tags (`tagL`, `tagR`, etc.) distinguish messages, with a `tag_base` incremented per iteration to prevent conflicts, ensuring robust communication across time steps.
- **Request Handling**: `MPI_Waitall` synchronizes non-blocking operations, guaranteeing data availability before boundary-adjacent computations.

This peer-to-peer approach, without a master process, minimizes latency by computing interior points during halo exchanges, a critical optimization for large-scale simulations.

### Custom MPI Data Types

To efficiently transfer non-contiguous halo data, I created custom MPI data types using `MPI_Type_create_struct`, as mandated by the assignment.

- **Column Type (`TYPE_COL`)**: For left/right exchanges, I defined a struct type for grid columns, calculating displacements dynamically to handle non-contiguous memory layouts.
- **Row Type (`TYPE_ROW`)**: For up/down exchanges, I used a struct type, despite rows being contiguous, to demonstrate the required use of `MPI_Type_create_struct` over simpler options like `MPI_Type_contiguous`.

This approach ensures precise and efficient data transfers, fulfilling the assignment’s requirement for generic MPI datatype creation.

### Boundary Conditions

I implemented three boundary condition options, selectable via command-line arguments, to support diverse physical scenarios:

- **Dirichlet**: Sets boundary values to zero, mimicking a fixed edge (e.g., a drum skin), causing wave inversion upon reflection.
- **Neumann**: Sets boundary values equal to adjacent interior points, enforcing a zero-gradient condition (e.g., water waves against a wall), preserving wave orientation.
- **Periodic**: Wraps the domain, connecting opposite edges via adjusted neighbor ranks (e.g., leftmost processor communicates with rightmost). This handles cases where periodic boundaries fall within the same process.

This flexibility enables testing of varied wave behaviors, with periodic conditions requiring careful rank mapping for correct communication.

### Initial Conditions

I initialized the grid with a Gaussian bump to generate observable wave propagation.

- **Gaussian Disturbance**: A single Gaussian bump, centered at (x0, y0) with configurable amplitude and width (sigma), is computed by each processor based on global coordinates (i0_glob, j0_glob).
- **Zero Velocity**: Initial velocity is set to zero by copying the current grid (`g`) to the previous timestep grid (`old_g`).

This smooth, radially symmetric disturbance is ideal for visualizing wave interactions and propagation patterns.

### Time-Stepping Loop

The solver employs an explicit finite difference scheme, optimized for performance and memory efficiency.

- **Three-Level Scheme**: Three grids (`old_g`, `g`, `ng`) store the previous, current, and next timesteps. Post-update, `std::vector::swap` exchanges pointers, avoiding costly data copies.
- **Stability**: The timestep `dt` is set to $ 0.1 \cdot \min(\Delta x, \Delta y) / c $, ensuring stability per the Courant-Friedrichs-Lewy condition.
- **Output**: Each processor writes its subdomain to files (e.g., `step_XXXX_rank_YYYYY.dat`) at intervals defined by `dt_out`, reducing I/O bottlenecks through distributed output.

The loop seamlessly integrates communication and computation, deferring boundary-adjacent updates until halo data is received, maximizing parallel efficiency.

## Visualization Script (Python)

The Python script (`visualize.py`) reconstructs the global field from per-rank output files and generates an animation.

- **Reconstruction**: It mirrors the C++ code’s subdomain layout logic, loading data and assembling the full grid.
- **Animation**: Using `matplotlib.animation.FuncAnimation`, it produces a video (e.g., `wave.mp4`) visualizing wave propagation over time.

This script is crucial for validating the simulation and presenting results visually, enhancing the solver’s utility.

## PBS Script

The PBS script (`run_wave_timing.pbs`) facilitates job submission on HPC clusters.

- **Resource Allocation**: It requests nodes, up to 128 processors, memory, and walltime, then compiles and executes the MPI program.
- **Benchmarking**: It iterates over processor counts (1 to 128), logging performance metrics to assess scalability.

Though secondary, it ensures efficient execution and performance evaluation on cluster resources.

## Conclusion

This solution effectively parallelizes the 2D wave equation solver using MPI, with design decisions like 2D domain decomposition, non-blocking communications, and custom data types optimizing scalability and performance. The visualization script and PBS script support result analysis and cluster deployment, respectively. By addressing the computational challenges of wave simulation through parallelization, the solver enables efficient modeling of complex wave phenomena. For detailed implementation details, refer to the source code and comments in the GitHub repository.