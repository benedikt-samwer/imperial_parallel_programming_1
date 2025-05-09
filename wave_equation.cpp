// Parallel_Wave_MPI_Nonblocking_Corrected.cpp
//
// 2D finite-difference wave solver with MPI.
// Non-blocking halo exchanges using matched derived types for each neighbour,
// overlapping interior work with communication.
//
// Compile: mpic++ -O3 -std=c++17 Parallel_Wave_MPI_Nonblocking_Corrected.cpp -o waveMPI
// Run    : mpirun -np <P> ./waveMPI [-d|-n|-p] [imax jmax t_max dt_out]
//

#define _USE_MATH_DEFINES
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <iostream>
#include <filesystem>
#include <sstream>
#include <iomanip>

using std::vector;

// flat index into (local_nx+2)×(local_ny+2) array with 1-cell halos
#define IDX(i,j) ((i)*(local_ny+2) + (j))

static void choose_proc_grid(int P, int &Px, int &Py) {
    Px = int(std::floor(std::sqrt(P)));
    while (P % Px) --Px;
    Py = P / Px;
}
static int height_for_ix(int imax, int Px, int ix) {
    int base = imax / Px, extra = imax % Px;
    return base + (ix < extra);
}
static int width_for_iy(int jmax, int Py, int iy) {
    int base = jmax / Py, extra = jmax % Py;
    return base + (iy < extra);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // --- parse arguments ----------------------------------------------------
    enum BCType { DIRICHLET, NEUMANN, PERIODIC };
    BCType bc = DIRICHLET;
    int argp = 1;
    while (argp < argc && argv[argp][0]=='-') {
        switch(argv[argp][1]) {
            case 'd': bc = DIRICHLET; break;
            case 'n': bc = NEUMANN;   break;
            case 'p': bc = PERIODIC;  break;
            default:
                if (rank==0) std::cerr<<"Unknown option "<<argv[argp]<<"\n";
                MPI_Abort(MPI_COMM_WORLD,1);
        }
        ++argp;
    }
    int imax_glob = 500, jmax_glob = 500;
    double t_max = 30.0, dt_out = 0.04;
    if (argp < argc) imax_glob = std::atoi(argv[argp++]);
    if (argp < argc) jmax_glob = std::atoi(argv[argp++]);
    if (argp < argc) t_max     = std::atof(argv[argp++]);
    if (argp < argc) dt_out    = std::atof(argv[argp++]);

    // --- build processor grid ----------------------------------------------
    int Px, Py;
    choose_proc_grid(P, Px, Py);
    int px = rank % Px, py = rank / Px;

    // local block size
    int base_nx = imax_glob / Py, extra_x = imax_glob % Py;
    int base_ny = jmax_glob / Px, extra_y = jmax_glob % Px;
    int local_nx = base_nx + (py < extra_x);
    int local_ny = base_ny + (px < extra_y);

    // determine neighbour grid-coordinates (modulo for periodic)
    int pxL = (px > 0)        ? px - 1 : (bc == PERIODIC ? Px - 1 : -1);
    int pxR = (px < Px - 1)   ? px + 1 : (bc == PERIODIC ? 0     : -1);
    int pyD = (py > 0)        ? py - 1 : (bc == PERIODIC ? Py - 1 : -1);
    int pyU = (py < Py - 1)   ? py + 1 : (bc == PERIODIC ? 0      : -1);

    // 🛠 Debug print to verify neighbor detection
    printf("Rank %2d (px=%d, py=%d):\n"
          "   pxL=%2d  pxR=%2d  pyD=%2d  pyU=%2d  (bc=%s)\n",
          rank, px, py,
          //pxL, pxR, pyD, pyU,
          (bc == DIRICHLET ? "DIRICHLET" :
            bc == NEUMANN   ? "NEUMANN"   : "PERIODIC"));


    // convert to ranks or MPI_PROC_NULL
    auto rank_of = [&](int xx, int yy){
      return (xx<0||yy<0 ? MPI_PROC_NULL : yy*Px + xx);
    };
    int nbrL = rank_of(pxL, py);
    int nbrR = rank_of(pxR, py);
    int nbrD = rank_of(px,  pyD);
    int nbrU = rank_of(px,  pyU);

    MPI_Barrier(MPI_COMM_WORLD);  // ensure orderly output

    printf("Rank %2d (px=%d,py=%d): nbrL=%2d, nbrR=%2d, nbrD=%2d, nbrU=%2d\n",
          rank, px, py, nbrL, nbrR, nbrD, nbrU);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank==0) {
      std::cout<<"\nProcess grid (py from top to bottom):\n";
      for(int row=Py-1; row>=0; --row) {
        for(int col=0; col<Px; ++col) {
          int r = row*Px + col;
          std::cout<<"["<<std::setw(2)<<r<<"] ";
        }
        std::cout<<"\n";
      }
      std::cout<<"\n";
    }
    MPI_Barrier(MPI_COMM_WORLD);
    
    printf("Rank %2d (px=%d,py=%d): L=%2d  R=%2d  D=%2d  U=%2d\n",
           rank, px, py, nbrL, nbrR, nbrD, nbrU);
    MPI_Barrier(MPI_COMM_WORLD);
    
    // compute each neighbour's block-size
    int nbrL_nx = (pxL>=0) ? height_for_ix(imax_glob, Px, pxL) : 0;
    int nbrR_nx = (pxR>=0) ? height_for_ix(imax_glob, Px, pxR) : 0;
    int nbrD_ny = (pyD>=0) ? width_for_iy (jmax_glob,Py, pyD) : 0;
    int nbrU_ny = (pyU>=0) ? width_for_iy (jmax_glob,Py, pyU) : 0;

    MPI_Barrier(MPI_COMM_WORLD);  // sync for ordered printing
    printf("Rank %2d (px=%d,py=%d):\n"
           "   nbrL=%2d (nx=%3d),  nbrR=%2d (nx=%3d)\n"
           "   nbrD=%2d (ny=%3d),  nbrU=%2d (ny=%3d)\n",
           rank, px, py,
           nbrL, nbrL_nx,
           nbrR, nbrR_nx,
           nbrD, nbrD_ny,
           nbrU, nbrU_ny);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    
   


    // --- allocate fields ----------------------------------------------------
    vector<double> old_g((local_nx+2)*(local_ny+2), 0.0),
                   g    ((local_nx+2)*(local_ny+2), 0.0),
                   ng   ((local_nx+2)*(local_ny+2), 0.0);



 // --- build MPI derived‐types --------------------------------------------
    // Define TYPE_COL as struct
    MPI_Datatype TYPE_COL, TYPE_ROW;

    // Create a temporary array to calculate displacements
    MPI_Aint base_address, address;
    MPI_Get_address(&g[IDX(1,1)], &base_address);  // base_address of the first element of the column

    vector<MPI_Aint> displacements_col(local_nx);
    vector<int> block_lengths_col(local_nx, 1);  // each block length is 1
    vector<MPI_Datatype> types_col(local_nx, MPI_DOUBLE);

    // calculate displacements for each element in the column
    for (int i = 0; i < local_nx; i++) {
        MPI_Get_address(&g[IDX(1 + i, 1)], &address);
        displacements_col[i] = address - base_address;
    }

    // create the column type
    MPI_Type_create_struct(local_nx, block_lengths_col.data(), displacements_col.data(), types_col.data(), &TYPE_COL);
    MPI_Type_commit(&TYPE_COL);

    // Define TYPE_ROW as struct
    MPI_Get_address(&g[IDX(1,1)], &base_address);  // base_address of the first element of the row

    // Since row is contiguous, we have a single block
    MPI_Aint displacement_row[1] = {0};
    int block_length_row[1] = {local_ny};
    MPI_Datatype type_row[1] = {MPI_DOUBLE};

    // create the row type
    MPI_Type_create_struct(1, block_length_row, displacement_row, type_row, &TYPE_ROW);
    MPI_Type_commit(&TYPE_ROW);
    // global offsets for initial condition
    int i0_glob = px*base_nx + std::min(px, extra_x);
    int j0_glob = py*base_ny + std::min(py, extra_y);

    const double x_max=10.0, y_max=10.0;
    double dx   = x_max/(imax_glob-1),
           dy   = y_max/(jmax_glob-1),
           c    = 1.0,
           dt   = 0.1*std::min(dx,dy)/c,
           t    = 0.0,
           next_out = 0.0;
    long   iter = 0;
    int    out_id = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    printf("Rank %2d: local_nx=%3d  local_ny=%3d  alloc_size=%zu\n"
           "          i0_glob=%3d    j0_glob=%3d    dx=%.5f  dy=%.5f  dt=%.5f\n",
           rank,
           local_nx, local_ny, old_g.size(),
           i0_glob, j0_glob,
           dx, dy, dt);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    
    // --- before time loop, after computing dx, dy, i0_glob, j0_glob, etc. ---

    // choose one center (in global coords) and width:
    double x0 = 2, y0 = 2;
    double sigma = 0.3;      // controls how wide the bump is
    double amplitude = 5.0;  // peak height
    // zero out everything first
    std::fill(g.begin(),   g.end(),   0.0);
    std::fill(old_g.begin(), old_g.end(), 0.0);

    // now fill in the Gaussian bump on the interior only
    for(int i = 1; i <= local_nx; ++i) {
      double x = (i0_glob + (i-1)) * dx;
      for(int j = 1; j <= local_ny; ++j) {
        double y = (j0_glob + (j-1)) * dy;
        double r2 = (x - x0)*(x - x0) + (y - y0)*(y - y0);
        double h  = amplitude * std::exp( -r2 / (2.0*sigma*sigma) );
        if (h > 1e-3) {
          // print only the “non-negligible” points
          //printf("Rank %2d: local (i,j)=(%2d,%2d)  global (x,y)=(%.3f,%.3f)  h=%.3f\n",
          //      rank, i, j, x, y, h);
        }
        g  [IDX(i,j)] = h;
        old_g[IDX(i,j)] = h;
      }
    }
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);


    // --- output initial condition ------------------------------------------  
    std::filesystem::create_directories("out");
    // write step 0
    std::ostringstream fn;
    fn<<"out/step_"<<std::setw(4)<<std::setfill('0')<<out_id
      <<"_rank_"<<std::setw(5)<<std::setfill('0')<<rank<<".dat";
    FILE* f = fopen(fn.str().c_str(),"w");
    for(int i=1;i<=local_nx;i++){
      for(int j=1;j<=local_ny;j++)
        fprintf(f,"%.8g\t", g[IDX(i,j)]);
      fprintf(f,"\n");
    }
    fclose(f);
    next_out = dt_out;
    std::cout<<"Px×Py="<<Px<<"×"<<Py
              <<", local="<<local_nx<<"×"<<local_ny<<"\n";
  
    MPI_Barrier(MPI_COMM_WORLD);

    // --- time‐stepping loop -------------------------------------------------
    MPI_Request reqs[8];
    MPI_Status  stats[8];
    int tag_base = 100;   // pick any number < MPI_TAG_UB

    while (t < t_max) {
      int cnt = 0;

      // horizontal exchange: LEFT ↔ RIGHT
      int tagL = tag_base + 0;
      int tagR = tag_base + 1;

      // 1a) Send to LEFT
      if (nbrL != MPI_PROC_NULL) {
        MPI_Isend(&g[IDX(1,1)], 1, TYPE_COL, nbrL, tagL,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // 1b) Recv from RIGHT
      if (nbrR != MPI_PROC_NULL) {
        MPI_Irecv(&g[IDX(1,local_ny+1)], 1, TYPE_COL, nbrR, tagL,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // 1c) Send to RIGHT
      if (nbrR != MPI_PROC_NULL) {
        MPI_Isend(&g[IDX(1,local_ny)], 1, TYPE_COL, nbrR, tagR,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // 1d) Recv from LEFT
      if (nbrL != MPI_PROC_NULL) {
        MPI_Irecv(&g[IDX(1,0)], 1, TYPE_COL, nbrL, tagR,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // vertical exchange: DOWN ↔ UP
      int tagD = tag_base + 2;
      int tagU = tag_base + 3;

      // 2a) Send to DOWN
      if (nbrD != MPI_PROC_NULL) {
        MPI_Isend(&g[IDX(1,1)], 1, TYPE_ROW, nbrD, tagD,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // 2b) Recv from UP
      if (nbrU != MPI_PROC_NULL) {
        MPI_Irecv(&g[IDX(local_nx+1,1)], 1, TYPE_ROW, nbrU, tagD,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // 2c) Send to UP
      if (nbrU != MPI_PROC_NULL) {
        MPI_Isend(&g[IDX(local_nx,1)], 1, TYPE_ROW, nbrU, tagU,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }

      // 2d) Recv from DOWN
      if (nbrD != MPI_PROC_NULL) {
        MPI_Irecv(&g[IDX(0,1)], 1, TYPE_ROW, nbrD, tagU,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      }




      // 3) compute the interior stencil (i=2..nx-1, j=2..ny-1)
      double c2dt2 = (c*dt)*(c*dt),
             idx2  = 1.0/(dx*dx),
             idy2  = 1.0/(dy*dy);
      for(int i=2; i<=local_nx-1; ++i)
        for(int j=2; j<=local_ny-1; ++j) {
          double cen = g[IDX(i,j)];
          double lap = (g[IDX(i+1,j)] - 2*cen + g[IDX(i-1,j)])*idx2
                     +(g[IDX(i,j+1)] - 2*cen + g[IDX(i,j-1)])*idy2;
          ng[IDX(i,j)] = c2dt2 * lap + 2*cen - old_g[IDX(i,j)];
        }


      MPI_Waitall(cnt, reqs, stats);
      tag_base += 4;
      if (tag_base + 4 >= MPI_TAG_UB) tag_base = 100;



      //MPI_Barrier(MPI_COMM_WORLD);
      //if (rank==0)
      //  std::cout<<"got here 2"<<std::endl;

      // 5) apply BCs into ghost layers
      if (nbrL==MPI_PROC_NULL)
        for(int i=1;i<=local_nx;i++)
          g[IDX(i,0)] = (bc==DIRICHLET?0.0:g[IDX(i,1)]);
      if (nbrR==MPI_PROC_NULL)
        for(int i=1;i<=local_nx;i++)
          g[IDX(i,local_ny+1)] = (bc==DIRICHLET?0.0:g[IDX(i,local_ny)]);
      if (nbrD==MPI_PROC_NULL)
        for(int j=1;j<=local_ny;j++)
          g[IDX(0,j)] = (bc==DIRICHLET?0.0:g[IDX(1,j)]);
      if (nbrU==MPI_PROC_NULL)
        for(int j=1;j<=local_ny;j++)
          g[IDX(local_nx+1,j)] = (bc==DIRICHLET?0.0:g[IDX(local_nx,j)]);

      // 6) finish boundary‐adjacent update (i==1 or i==nx or j==1 or j==ny)
      for(int i=1;i<=local_nx;i++){
        for(int j=1;j<=local_ny;j++){
          if (i==1||i==local_nx||j==1||j==local_ny) {
            double cen = g[IDX(i,j)];
            double lap = (g[IDX(i+1,j)] - 2*cen + g[IDX(i-1,j)])*idx2
                       +(g[IDX(i,j+1)] - 2*cen + g[IDX(i,j-1)])*idy2;
            ng[IDX(i,j)] = c2dt2 * lap + 2*cen - old_g[IDX(i,j)];
          }
        }
      }

      // 7) advance
      t += dt;  ++iter;
      old_g.swap(ng);
      old_g.swap(g);

      // 8) output if needed
      if (t + 1e-12 >= next_out) {
        std::ostringstream fn;
        fn<<"out/step_"<<std::setw(4)<<std::setfill('0')<<out_id
          <<"_rank_"<<std::setw(5)<<std::setfill('0')<<rank<<".dat";
        FILE* f = fopen(fn.str().c_str(),"w");
        for(int i=1;i<=local_nx;i++){
          for(int j=1;j<=local_ny;j++)
            fprintf(f,"%.8g\t", g[IDX(i,j)]);
          fprintf(f,"\n");
        }
        fclose(f);
        if (rank==0)
          std::cout<<"t="<<t<<" it="<<iter<<" wrote step "<<out_id<<"\n";
        ++out_id;
        next_out += dt_out;
      }
    }

    // --- clean up ------------------------------------------------------------
    /*
    MPI_Type_free(&COL_SEND);
    if(nbrL!=MPI_PROC_NULL) MPI_Type_free(&COL_RECV_L);
    if(nbrR!=MPI_PROC_NULL) MPI_Type_free(&COL_RECV_R);
    MPI_Type_free(&ROW_SEND);
    if(nbrD!=MPI_PROC_NULL) MPI_Type_free(&ROW_RECV_D);
    if(nbrU!=MPI_PROC_NULL) MPI_Type_free(&ROW_RECV_U);
    */
    MPI_Type_free(&TYPE_COL);
    MPI_Type_free(&TYPE_ROW);    

    MPI_Finalize();
    return 0;
}
