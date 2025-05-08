/*********************************************************************
 *  Parallel_Wave_Sendrecv_AllUpdate.cpp
 *
 *  Explicit 2-D finite-difference wave equation solver with MPI.
 *  Uses MPI_Sendrecv for halos and updates **all** interior cells
 *  (including those next to ghost layers) so waves propagate correctly.
 *  Supports Dirichlet, Neumann, or Periodic global boundaries.
 *
 *  Compile: mpic++ -O3 -std=c++17 Parallel_Wave_Sendrecv_AllUpdate.cpp -o waveMPI
 *  Run    : mpirun -np <P> ./waveMPI [-d|-n|-p] [imax jmax t_max dt_out]
 *********************************************************************/

 #define _USE_MATH_DEFINES
 #include <mpi.h>
 #include <cmath>
 #include <cstdio>
 #include <vector>
 #include <iostream>
 #include <filesystem>
 #include <sstream>
 #include <iomanip>
 #include <algorithm>
 
 using std::vector;
 
 // Domain parameters
 const double x_max    = 10.0;
 const double y_max    = 10.0;
 const double r_splash = 1.0, x_splash = 3.0, y_splash = 3.0;
 double       c        = 1.0;
 
 // Flat‐index into (local_nx+2)×(local_ny+2) array with 1-cell halos
 #define IDX(i,j) ((i)*(local_ny+2) + (j))
 
 // Choose Px×Py ≈ square decomposition
 static void choose_proc_grid(int P, int &Px, int &Py) {
     Px = int(std::floor(std::sqrt(P)));
     while (P % Px) --Px;
     Py = P / Px;
 }
 
 // Number of rows for column ix
 static int height_for_ix(int imax, int Px, int ix) {
     int base  = imax / Px, extra = imax % Px;
     return base + (ix < extra);
 }
 // Number of cols for row iy
 static int width_for_iy(int jmax, int Py, int iy) {
     int base  = jmax / Py, extra = jmax % Py;
     return base + (iy < extra);
 }
 
 int main(int argc, char** argv) {
     MPI_Init(&argc,&argv);
     int rank, P;
     MPI_Comm_rank(MPI_COMM_WORLD,&rank);
     MPI_Comm_size(MPI_COMM_WORLD,&P);
 
     // Boundary condition type
     enum BCType { DIRICHLET, NEUMANN, PERIODIC };
     BCType bc = DIRICHLET;
     int argp = 1;
     while(argp<argc && argv[argp][0]=='-') {
         switch(argv[argp][1]) {
             case 'd': bc = DIRICHLET; break;
             case 'n': bc = NEUMANN;   break;
             case 'p': bc = PERIODIC;  break;
             default:
                 if(rank==0) std::cerr<<"Unknown option "<<argv[argp]<<"\n";
                 MPI_Abort(MPI_COMM_WORLD,1);
         }
         ++argp;
     }
 
     // Defaults and overrides
     int    imax_glob = 501, jmax_glob = 501;
     double t_max     = 30.0, dt_out    = 0.04;
     if(argp<argc) imax_glob = std::atoi(argv[argp++]);
     if(argp<argc) jmax_glob = std::atoi(argv[argp++]);
     if(argp<argc) t_max     = std::atof(argv[argp++]);
     if(argp<argc) dt_out    = std::atof(argv[argp++]);
 
     // Processor grid
     int Px, Py;
     choose_proc_grid(P,Px,Py);
     int px = rank % Px, py = rank / Px;
 
     // Local block size (may differ by 1)
     int base_nx = imax_glob / Px, extra_x = imax_glob % Px;
     int base_ny = jmax_glob / Py, extra_y = jmax_glob % Py;
     int local_nx = base_nx + (px < extra_x);
     int local_ny = base_ny + (py < extra_y);
 
     // Global offsets
     int i0_glob = px * base_nx + std::min(px, extra_x);
     int j0_glob = py * base_ny + std::min(py, extra_y);
 
     // Grid spacing & timestep
     double dx = x_max / (imax_glob - 1);
     double dy = y_max / (jmax_glob - 1);
     double dt = 0.1 * std::min(dx,dy) / c;
     double t = 0.0, next_out = 0.0;
     int    out_id = 0;
     long   iter   = 0;
 
     // Allocate flat arrays including halos
     size_t Ntot = size_t(local_nx+2)*(local_ny+2);
     vector<double> old_g(Ntot,0.0), g(Ntot,0.0), ng(Ntot,0.0);
 
     // Determine neighbour ranks
     auto PN = MPI_PROC_NULL;
     int nbrL = (px>0)        ? rank-1     : (bc==PERIODIC? rank+Px-1    : PN);
     int nbrR = (px<Px-1)     ? rank+1     : (bc==PERIODIC? rank-Px+1    : PN);
     int nbrD = (py>0)        ? rank-Px    : (bc==PERIODIC? rank+Px*(Py-1): PN);
     int nbrU = (py<Py-1)     ? rank+Px    : (bc==PERIODIC? rank-Px*(Py-1): PN);
 
     // Compute neighbour block sizes
     int left_h  = (nbrL!=PN)? height_for_ix(imax_glob,Px,px-1) : 0;
     int right_h = (nbrR!=PN)? height_for_ix(imax_glob,Px,px+1) : 0;
     int down_w  = (nbrD!=PN)? width_for_iy (jmax_glob,Py,py-1): 0;
     int up_w    = (nbrU!=PN)? width_for_iy (jmax_glob,Py,py+1): 0;
 
     // Preallocate send/recv buffers
     vector<double>
       sendL(local_nx), recvL(left_h),
       sendR(local_nx), recvR(right_h),
       sendD(local_ny), recvD(down_w),
       sendU(local_ny), recvU(up_w);
 
     // Initial splash
     for(int i=1;i<=local_nx;++i){
       double x=(i0_glob+i-1)*dx;
       for(int j=1;j<=local_ny;++j){
         double y=(j0_glob+j-1)*dy;
         double d=std::hypot(x-x_splash,y-y_splash);
         if(d<r_splash){
           double h=5*(std::cos(d/r_splash*M_PI)+1);
           g[IDX(i,j)] = old_g[IDX(i,j)] = h;
         }
       }
     }
 
     // Output directory
     if(rank==0) std::filesystem::create_directories("out");
     MPI_Barrier(MPI_COMM_WORLD);
 
     auto write_step = [&](int step){
       std::ostringstream fn;
       fn<<"out/step_"
         <<std::setw(4)<<std::setfill('0')<<step
         <<"_rank_"<<std::setw(5)<<std::setfill('0')<<rank
         <<".dat";
       FILE* f=fopen(fn.str().c_str(),"w");
       for(int i=1;i<=local_nx;++i){
         for(int j=1;j<=local_ny;++j)
           fprintf(f,"%.8g\t",g[IDX(i,j)]);
         fprintf(f,"\n");
       }
       fclose(f);
     };
 
     // Initial output
     write_step(out_id++);
     next_out+=dt_out;
     if(rank==0)
       std::cout<<"Px×Py="<<Px<<"×"<<Py
                <<", local="<<local_nx<<"×"<<local_ny<<"\n";
 
     // Time-stepping loop
     while(t < t_max){
       // Pack halos
       for(int i=1;i<=local_nx;++i){
         sendL[i-1]=g[IDX(i,1)];
         sendR[i-1]=g[IDX(i,local_ny)];
       }
       for(int j=1;j<=local_ny;++j){
         sendD[j-1]=g[IDX(1,j)];
         sendU[j-1]=g[IDX(local_nx,j)];
       }
 
       // Exchange halos
       MPI_Sendrecv(sendL.data(), local_nx, MPI_DOUBLE, nbrL, 0,
                    recvR.data(), right_h, MPI_DOUBLE, nbrR, 0,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
       MPI_Sendrecv(sendR.data(), local_nx, MPI_DOUBLE, nbrR, 1,
                    recvL.data(), left_h,  MPI_DOUBLE, nbrL, 1,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
       MPI_Sendrecv(sendD.data(), local_ny, MPI_DOUBLE, nbrD, 2,
                    recvU.data(), up_w,    MPI_DOUBLE, nbrU, 2,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
       MPI_Sendrecv(sendU.data(), local_ny, MPI_DOUBLE, nbrU, 3,
                    recvD.data(), down_w,  MPI_DOUBLE, nbrD, 3,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
 
       // Unpack or apply BCs into ghost cells
       for(int i=1;i<=local_nx;++i){
         // left ghost
         if(nbrL==PN){
           g[IDX(i,0)] = (bc==DIRICHLET ? 0.0 : g[IDX(i,1)]);
         } else {
           g[IDX(i,0)] = recvL[i-1];
         }
         // right ghost
         if(nbrR==PN){
           g[IDX(i,local_ny+1)] = (bc==DIRICHLET ? 0.0 : g[IDX(i,local_ny)]);
         } else {
           g[IDX(i,local_ny+1)] = recvR[i-1];
         }
       }
       for(int j=1;j<=local_ny;++j){
         // down ghost
         if(nbrD==PN){
           g[IDX(0,j)] = (bc==DIRICHLET ? 0.0 : g[IDX(1,j)]);
         } else {
           g[IDX(0,j)] = recvD[j-1];
         }
         // up ghost
         if(nbrU==PN){
           g[IDX(local_nx+1,j)] = (bc==DIRICHLET ? 0.0 : g[IDX(local_nx,j)]);
         } else {
           g[IDX(local_nx+1,j)] = recvU[j-1];
         }
       }
 
       // Full interior update (1..local_nx,1..local_ny)
       double c2dt2 = (c*dt)*(c*dt);
       double idx2  = 1.0/(dx*dx), idy2 = 1.0/(dy*dy);
       for(int i=1;i<=local_nx;++i){
         for(int j=1;j<=local_ny;++j){
           double cen = g[IDX(i,j)];
           double lap =
             (g[IDX(i+1,j)] - 2*cen + g[IDX(i-1,j)]) * idx2 +
             (g[IDX(i,j+1)] - 2*cen + g[IDX(i,j-1)]) * idy2;
           ng[IDX(i,j)] = c2dt2 * lap + 2*cen - old_g[IDX(i,j)];
         }
       }
 
       // Swap and advance
       t += dt; ++iter;
       old_g.swap(ng); old_g.swap(g);
 
       // Output if needed
       if(t + 1e-12 >= next_out){
         write_step(out_id++);
         next_out += dt_out;
         if(rank==0)
           std::cout<<"t="<<t<<" it="<<iter<<" wrote step "<<out_id-1<<"\n";
       }
     }
 
     MPI_Finalize();
     return 0;
 }
 