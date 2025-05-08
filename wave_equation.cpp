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
    int base_nx = imax_glob / Px, extra_x = imax_glob % Px;
    int base_ny = jmax_glob / Py, extra_y = jmax_glob % Py;
    int local_nx = base_nx + (px < extra_x);
    int local_ny = base_ny + (py < extra_y);

    // determine neighbour grid-coordinates (modulo for periodic)
    int pxL = (px>0)         ? px-1 : (bc==PERIODIC ? Px-1 : -1);
    int pxR = (px<Px-1)      ? px+1 : (bc==PERIODIC ? 0    : -1);
    int pyD = (py>0)         ? py-1 : (bc==PERIODIC ? Py-1 : -1);
    int pyU = (py<Py-1)      ? py+1 : (bc==PERIODIC ? 0    : -1);
    MPI_Barrier(MPI_COMM_WORLD);
    printf("Rank %2d: (px,py)=(%d,%d),  pxL=%2d, pxR=%2d,  pyD=%2d, pyU=%2d\n",
          rank, px, py, pxL, pxR, pyD, pyU);
    MPI_Barrier(MPI_COMM_WORLD);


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
    
    // --- build MPI derived‐types --------------------------------------------
    MPI_Datatype TYPE_COL, TYPE_ROW;

    // your interior column is local_nx × 1 with stride local_ny+2
    MPI_Type_vector(local_nx, 1, local_ny+2, MPI_DOUBLE, &TYPE_COL);
    MPI_Type_commit(&TYPE_COL);
    // your interior row is 1 × local_ny, contiguous
    MPI_Type_contiguous(local_ny, MPI_DOUBLE, &TYPE_ROW);
    MPI_Type_commit(&TYPE_ROW);

    // --- allocate fields ----------------------------------------------------
    vector<double> old_g((local_nx+2)*(local_ny+2), 0.0),
                   g    ((local_nx+2)*(local_ny+2), 0.0),
                   ng   ((local_nx+2)*(local_ny+2), 0.0);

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
    
    // initial "splash"
    for(int i=1;i<=local_nx;i++){
      double x = (i0_glob + i-1)*dx;
      for(int j=1;j<=local_ny;j++){
        double y = (j0_glob + j-1)*dy;
        double d = std::hypot(x-3.0, y-3.0);
        if (d < 1.0) {
          double h = 5*(std::cos(d*M_PI/1.0)+1);
          g   [IDX(i,j)] = h;
          old_g[IDX(i,j)] = h;
        }
      }
    }

    if (rank==0) {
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
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // --- time‐stepping loop -------------------------------------------------
    MPI_Request reqs[8];
    MPI_Status  stats[8];
    int tagnum = 0;

    while (t < t_max) {
      int cnt = 0;
      // stamp your right‐edge column (i=local_nx) with your rank
      for(int i=1; i<=local_nx; ++i)
      g[IDX(i,local_ny)] = rank;
      // stamp your top‐edge row (j=local_ny) with your rank
      for(int j=1; j<=local_ny; ++j)
      g[IDX(local_nx,j)] = rank;
      // similarly stamp left‐edge (i=1) and bottom‐edge (j=1) for phase-2 sends
      for(int i=1; i<=local_nx; ++i)
      g[IDX(i,1)] = rank;       // this is the data that left/recv will use
      for(int j=1; j<=local_ny; ++j)
      g[IDX(1,j)] = rank;




      // 1) post four Irecv in original two‐phase tag order
      //    phase 1: right (tag 0) & up   (tag 2)
      if (nbrR!=MPI_PROC_NULL){
        MPI_Irecv(&g[IDX(1,local_ny+1)], 1, TYPE_COL, nbrR, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]); 
        MPI_Isend(&g[IDX(1,local_ny)], 1, TYPE_COL, nbrR, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);}
      if (nbrU!=MPI_PROC_NULL){
        MPI_Irecv(&g[IDX(local_nx+1,1)], 1, TYPE_ROW, nbrU, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);
        MPI_Isend(&g[IDX(local_nx,1)], 1, TYPE_ROW, nbrU, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);}
      //    phase 2: left  (tag 1) & down (tag 3)
      if (nbrL!=MPI_PROC_NULL){
        MPI_Irecv(&g[IDX(1,0)],        1, TYPE_COL, nbrL, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);
        MPI_Isend(&g[IDX(1,1)],        1, TYPE_COL, nbrL, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);}
      if (nbrD!=MPI_PROC_NULL){
        MPI_Irecv(&g[IDX(0,1)],        1, TYPE_ROW, nbrD, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);
        MPI_Isend(&g[IDX(1,1)],        1, TYPE_ROW, nbrD, tagnum,
                  MPI_COMM_WORLD, &reqs[cnt++]);}
/*
      // 2) post the matching four Isend
      //    phase 1: right (tag 0) & up   (tag 2)
      if (nbrR!=MPI_PROC_NULL)
        MPI_Isend(&g[IDX(1,local_ny)], 1, COL_SEND,    nbrR, 0,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      if (nbrU!=MPI_PROC_NULL)
        MPI_Isend(&g[IDX(local_nx,1)], 1, ROW_SEND,    nbrU, 2,
                  MPI_COMM_WORLD, &reqs[cnt++]);

      //    phase 2: left  (tag 1) & down (tag 3)
      if (nbrL!=MPI_PROC_NULL)
        MPI_Isend(&g[IDX(1,1)],        1, COL_SEND,    nbrL, 1,
                  MPI_COMM_WORLD, &reqs[cnt++]);
      if (nbrD!=MPI_PROC_NULL)
        MPI_Isend(&g[IDX(1,1)],        1, ROW_SEND,    nbrD, 3,
                  MPI_COMM_WORLD, &reqs[cnt++]);
*/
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

      //MPI_Barrier(MPI_COMM_WORLD);
      //  std::cout<<rank <<": got here 1: "<< cnt <<std::endl;

      // 4) wait for all posted comms
      MPI_Waitall(cnt, reqs, stats);
/*
      // right ghost (should be nbrR’s rank), if it exists
      if(nbrR!=MPI_PROC_NULL) {
        printf("Rank %2d: received right‐ghost stamps:", rank);
        for(int i=1; i<=local_nx; ++i)
          printf(" %2.0f", g[IDX(i,local_ny+1)]);
        printf("\n");
      }
      // top ghost (nbrU)
      if(nbrU!=MPI_PROC_NULL) {
        printf("Rank %2d: received up‐ghost stamps:", rank);
        for(int j=1; j<=local_ny; ++j)
          printf(" %2.0f", g[IDX(local_nx+1,j)]);
        printf("\n");
      }
      // left ghost (nbrL)
      if(nbrL!=MPI_PROC_NULL) {
        printf("Rank %2d: received left‐ghost stamps:", rank);
        for(int i=1; i<=local_nx; ++i)
          printf(" %2.0f", g[IDX(i,0)]);
        printf("\n");
      }
      // bottom ghost (nbrD)
      if(nbrD!=MPI_PROC_NULL) {
        printf("Rank %2d: received down‐ghost stamps:", rank);
        for(int j=1; j<=local_ny; ++j)
          printf(" %2.0f", g[IDX(0,j)]);
        printf("\n");
      }
      fflush(stdout);
*/
      tagnum++;
      if (tagnum>=MPI_TAG_UB) tagnum = 0;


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
/*
      // Sync so prints aren’t jumbled
      MPI_Barrier(MPI_COMM_WORLD);

      // Print the ghost‐layer values we just set:
      if (nbrL==MPI_PROC_NULL) {
        printf("Rank %2d: AFTER BC, left ghosts:", rank);
        for(int i=1; i<=local_nx; ++i)
          printf(" %.2f", g[IDX(i,0)]);
        printf("\n");
      }
      if (nbrR==MPI_PROC_NULL) {
        printf("Rank %2d: AFTER BC, right ghosts:", rank);
        for(int i=1; i<=local_nx; ++i)
          printf(" %.2f", g[IDX(i,local_ny+1)]);
        printf("\n");
      }
      if (nbrD==MPI_PROC_NULL) {
        printf("Rank %2d: AFTER BC, down ghosts:", rank);
        for(int j=1; j<=local_ny; ++j)
          printf(" %.2f", g[IDX(0,j)]);
        printf("\n");
      }
      if (nbrU==MPI_PROC_NULL) {
        printf("Rank %2d: AFTER BC, up ghosts:", rank);
        for(int j=1; j<=local_ny; ++j)
          printf(" %.2f", g[IDX(local_nx+1,j)]);
        printf("\n");
      }

      MPI_Barrier(MPI_COMM_WORLD);
*/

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
  
  /*
      MPI_Barrier(MPI_COMM_WORLD);

      // Print out the new ng values on the boundary
      printf("Rank %2d: ng edge values:\n", rank);
      for(int i=1; i<=local_nx; ++i) {
        printf(" ng(i,%d)=%.5f", i, ng[IDX(i,1)]);    // bottom edge
        printf(" ng(i,%d)=%.5f", i, ng[IDX(i,local_ny)]); // top edge
      }
      for(int j=1; j<=local_ny; ++j) {
        printf(" ng(%d,j)=%.5f", j, ng[IDX(1,j)]);     // left edge
        printf(" ng(%d,j)=%.5f", j, ng[IDX(local_nx,j)]); // right edge
      }
      printf("\n");
      MPI_Barrier(MPI_COMM_WORLD);
*/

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
