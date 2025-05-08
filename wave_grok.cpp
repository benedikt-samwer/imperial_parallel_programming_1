#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <string>

// Function to compute the index in the 1D vector
inline int idx(int i, int j, int n_x) {
    return i + j * (n_x + 2);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Simulation parameters
    const int N_x = 100;        // Global grid size in x
    const int N_y = 100;        // Global grid size in y
    const double c = 1.0;       // Wave speed
    const double dx = 1.0;      // Grid spacing in x
    const double dy = 1.0;      // Grid spacing in y
    const double dt = 0.1 * std::min(dx, dy) / c; // Time step (CFL condition)
    const int num_steps = 100; // Total number of time steps
    const int output_every = 10;// Output frequency
    const bool periodic = false;// Periodic boundaries (true/false)
    const std::string boundary_type = "Dirichlet"; // "Dirichlet" or "Neumann"

    // Compute processor grid dimensions p and q such that p * q = size
    int p = static_cast<int>(std::sqrt(size));
    while (p > 0 && size % p != 0) p--;
    if (p == 0) {
        if (rank == 0) std::cerr << "Cannot decompose grid with " << size << " processors." << std::endl;
        MPI_Finalize();
        return 1;
    }
    int q = size / p;
    if (rank == 0) {
        std::cout << "Processor grid: " << p << " x " << q << std::endl;
    }

    // Assign processor coordinates (i,j)
    int i = rank / q; // Row index in processor grid
    int j = rank % q; // Column index in processor grid

    // Compute local grid sizes n_x and n_y, distributing remainder
    int n_x = N_x / p + (i < N_x % p ? 1 : 0);
    int n_y = N_y / q + (j < N_y % q ? 1 : 0);

    // Compute global starting indices
    int start_x = 0;
    for (int k = 0; k < i; k++) {
        start_x += N_x / p + (k < N_x % p ? 1 : 0);
    }
    int start_y = 0;
    for (int k = 0; k < j; k++) {
        start_y += N_y / q + (k < N_y % q ? 1 : 0);
    }

    // Allocate grids with ghost cells
    int local_size = (n_x + 2) * (n_y + 2);
    std::vector<double> u_prev(local_size, 0.0); // Time step n-1
    std::vector<double> u_curr(local_size, 0.0); // Time step n
    std::vector<double> u_next(local_size, 0.0); // Time step n+1

    // Set initial conditions: Gaussian disturbance at the center
    double center_x = N_x / 2.0 * dx;
    double center_y = N_y / 2.0 * dy;
    for (int local_i = 1; local_i <= n_x; local_i++) {
        int global_i = start_x + local_i - 1;
        for (int local_j = 1; local_j <= n_y; local_j++) {
            int global_j = start_y + local_j - 1;
            double x = global_i * dx;
            double y = global_j * dy;
            double r = std::sqrt((x - center_x) * (x - center_x) + (y - center_y) * (y - center_y));
            // Gaussian bump
            u_curr[idx(local_i, local_j, n_x)] = std::exp(-r * r / (0.1 * 0.1));
            u_prev[idx(local_i, local_j, n_x)] = u_curr[idx(local_i, local_j, n_x)]; // Zero initial velocity
        }
    }

    // Create custom MPI datatypes for columns and rows
    // Column datatype: n_y doubles, strided by (n_x + 2)
    MPI_Datatype column_type;
    std::vector<MPI_Aint> col_displacements(n_y);
    for (int k = 0; k < n_y; k++) {
        col_displacements[k] = k * (n_x + 2) * sizeof(double);
    }
    std::vector<int> blocklengths(n_y, 1);
    std::vector<MPI_Datatype> types(n_y, MPI_DOUBLE);
    MPI_Type_create_struct(n_y, blocklengths.data(), col_displacements.data(), types.data(), &column_type);
    MPI_Type_commit(&column_type);

    // Row datatype: n_x contiguous doubles
    MPI_Datatype row_type;
    std::vector<MPI_Aint> row_displacements(n_x);
    for (int k = 0; k < n_x; k++) {
        row_displacements[k] = k * sizeof(double);
    }
    blocklengths.resize(n_x, 1);
    types.resize(n_x, MPI_DOUBLE);
    MPI_Type_create_struct(n_x, blocklengths.data(), row_displacements.data(), types.data(), &row_type);
    MPI_Type_commit(&row_type);

    // Determine neighboring ranks
    int left_neighbor = (j > 0) ? rank - 1 : (periodic ? rank + q - 1 : MPI_PROC_NULL);
    int right_neighbor = (j < q - 1) ? rank + 1 : (periodic ? rank - (q - 1) : MPI_PROC_NULL);
    int top_neighbor = (i > 0) ? rank - q : (periodic ? rank + (p - 1) * q : MPI_PROC_NULL);
    int bottom_neighbor = (i < p - 1) ? rank + q : (periodic ? rank - (p - 1) * q : MPI_PROC_NULL);

    // Time-stepping loop
    double coef = dt * dt * c * c; // Precompute coefficient
    for (int step = 0; step < num_steps; step++) {
        // Communication or boundary condition application
        MPI_Request requests[8];
        int req_count = 0;

        // Left neighbor communication
        if (left_neighbor != MPI_PROC_NULL) {
            MPI_Isend(&u_curr[idx(1, 1, n_x)], 1, column_type, left_neighbor, 0, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_curr[idx(0, 1, n_x)], 1, column_type, left_neighbor, 1, MPI_COMM_WORLD, &requests[req_count++]);
        } else if (!periodic && boundary_type == "Neumann") {
            for (int local_j = 1; local_j <= n_y; local_j++) {
                u_curr[idx(0, local_j, n_x)] = u_curr[idx(2, local_j, n_x)];
            }
        }

        // Right neighbor communication
        if (right_neighbor != MPI_PROC_NULL) {
            MPI_Isend(&u_curr[idx(n_x, 1, n_x)], 1, column_type, right_neighbor, 1, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_curr[idx(n_x + 1, 1, n_x)], 1, column_type, right_neighbor, 0, MPI_COMM_WORLD, &requests[req_count++]);
        } else if (!periodic && boundary_type == "Neumann") {
            for (int local_j = 1; local_j <= n_y; local_j++) {
                u_curr[idx(n_x + 1, local_j, n_x)] = u_curr[idx(n_x - 1, local_j, n_x)];
            }
        }

        // Top neighbor communication
        if (top_neighbor != MPI_PROC_NULL) {
            MPI_Isend(&u_curr[idx(1, 1, n_x)], 1, row_type, top_neighbor, 2, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_curr[idx(1, 0, n_x)], 1, row_type, top_neighbor, 3, MPI_COMM_WORLD, &requests[req_count++]);
        } else if (!periodic && boundary_type == "Neumann") {
            for (int local_i = 1; local_i <= n_x; local_i++) {
                u_curr[idx(local_i, 0, n_x)] = u_curr[idx(local_i, 2, n_x)];
            }
        }

        // Bottom neighbor communication
        if (bottom_neighbor != MPI_PROC_NULL) {
            MPI_Isend(&u_curr[idx(1, n_y, n_x)], 1, row_type, bottom_neighbor, 3, MPI_COMM_WORLD, &requests[req_count++]);
            MPI_Irecv(&u_curr[idx(1, n_y + 1, n_x)], 1, row_type, bottom_neighbor, 2, MPI_COMM_WORLD, &requests[req_count++]);
        } else if (!periodic && boundary_type == "Neumann") {
            for (int local_i = 1; local_i <= n_x; local_i++) {
                u_curr[idx(local_i, n_y + 1, n_x)] = u_curr[idx(local_i, n_y - 1, n_x)];
            }
        }

        // Wait for all communications to complete
        MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);

        // Compute u_next using finite difference scheme
        for (int local_i = 1; local_i <= n_x; local_i++) {
            for (int local_j = 1; local_j <= n_y; local_j++) {
                double laplacian = (u_curr[idx(local_i + 1, local_j, n_x)] - 2 * u_curr[idx(local_i, local_j, n_x)] + u_curr[idx(local_i - 1, local_j, n_x)]) / (dx * dx) +
                                   (u_curr[idx(local_i, local_j + 1, n_x)] - 2 * u_curr[idx(local_i, local_j, n_x)] + u_curr[idx(local_i, local_j - 1, n_x)]) / (dy * dy);
                u_next[idx(local_i, local_j, n_x)] = coef * laplacian + 2 * u_curr[idx(local_i, local_j, n_x)] - u_prev[idx(local_i, local_j, n_x)];
            }
        }

        // Apply Dirichlet boundary conditions (fix boundary points to 0)
        if (!periodic && boundary_type == "Dirichlet") {
            if (i == 0) { // Top boundary
                for (int local_j = 1; local_j <= n_y; local_j++) {
                    u_next[idx(1, local_j, n_x)] = 0.0;
                }
            }
            if (i == p - 1) { // Bottom boundary
                for (int local_j = 1; local_j <= n_y; local_j++) {
                    u_next[idx(n_x, local_j, n_x)] = 0.0;
                }
            }
            if (j == 0) { // Left boundary
                for (int local_i = 1; local_i <= n_x; local_i++) {
                    u_next[idx(local_i, 1, n_x)] = 0.0;
                }
            }
            if (j == q - 1) { // Right boundary
                for (int local_i = 1; local_i <= n_x; local_i++) {
                    u_next[idx(local_i, n_y, n_x)] = 0.0;
                }
            }
        }

        // Swap pointers for next time step
        std::swap(u_prev, u_curr);
        std::swap(u_curr, u_next);

        // Write output to file at specified intervals
        if (step % output_every == 0) {
            int out_id = step / output_every;
            std::ostringstream filename;
            filename << "out/step_" << std::setw(4) << std::setfill('0') << out_id
                     << "_rank_" << std::setw(5) << std::setfill('0') << rank << ".dat";
            std::ofstream out(filename.str());
            if (!out.is_open()) {
                std::cerr << "Rank " << rank << " failed to open file " << filename.str() << std::endl;
            } else {
                for (int local_i = 1; local_i <= n_x; local_i++) {
                    int global_i = start_x + local_i - 1;
                    for (int local_j = 1; local_j <= n_y; local_j++) {
                        int global_j = start_y + local_j - 1;
                        out << global_i << " " << global_j << " " << u_curr[idx(local_i, local_j, n_x)] << std::endl;
                    }
                }
                out.close();
            }
        }
    }

    // Clean up MPI datatypes
    MPI_Type_free(&column_type);
    MPI_Type_free(&row_type);
    MPI_Finalize();
    return 0;
}