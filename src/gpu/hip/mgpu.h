/*
   !---------------------------------------------------------------------!
   ! Written by Madu Manathunga on 04/29/2020                            !
   !                                                                     !
   ! Copyright (C) 2020-2021 Merz lab                                    !
   ! Copyright (C) 2020-2021 Götz lab                                    !
   !                                                                     !
   ! This Source Code Form is subject to the terms of the Mozilla Public !
   ! License, v. 2.0. If a copy of the MPL was not distributed with this !
   ! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
   !_____________________________________________________________________!

   !---------------------------------------------------------------------!
   ! This source file contains methods required for QUICK multi GPU      !
   ! implementation. Additional changes have been made in the gpu_type.h !
   ! where we define variables holding device information.               !
   !                                                                     !
   !---------------------------------------------------------------------!
*/

#ifdef MPIV_GPU

#define MPIV_GPU_MIN_BASIS (100)

#include "string.h"

// This header uses std::vector, but deliberately does NOT include <vector>:
// it is always included from gpu.cu *after* gpu.h, which pulls in libxc's
// util.h and its lowercase min/max macros. Those clobber std::max inside
// libstdc++'s <vector>, which then fails to parse. gpu.cu includes <vector>
// up front, before that macro pollution, so it is already available here.


//-----------------------------------------------
// Query the availability of devices.
//-----------------------------------------------
extern "C" void mgpu_query_(int *mpi_comm_rank, int *mgpu_id, int* ierr)
{
    int gpuCount = 0;           // Total number of GPU devices available
    hipError_t status;

    gpuGetDeviceCount(&gpuCount);

    if (gpuCount == 0) {
        *ierr = 24;
        return;
    }

    int devID = *mpi_comm_rank % gpuCount;
    hipDeviceProp_t devProp;
    status = hipGetDeviceProperties(&devProp, devID);
    PRINTERROR(status, "hipGetDeviceProperties failed!");

    if (devProp.major < 3) {
        *ierr = 29;
        return;
    }

    *mgpu_id = devID;

    return;
}


//-----------------------------------------------
// Get/set the rank and size that the greedy ERI/OEI distributors key off
// of. Mirrors src/gpu/cuda/mgpu.h -- see that file for why this is needed:
// code that temporarily solves independent sub-problems under a different
// (e.g. MPI_COMM_SELF) communicator, such as mfcc_fragment_scf, must
// override gpu->mpi_comm_rank/size too, or the greedy distributors keep
// splitting each sub-problem's own work across the original N-way
// partition. Added so mfcc_fragment_scf.f90's call to this pair (guarded
// by the same #if defined(GPU) || defined(MPIV_GPU) as the CUDA path)
// still links for a HIP+MPI build, even though that bug was only actually
// observed and fixed on CUDA+MPI.
//-----------------------------------------------
extern "C" void mgpu_get_rank_size_(int *mpi_comm_rank, int *mpi_comm_size)
{
    *mpi_comm_rank = gpu->mpi_comm_rank;
    *mpi_comm_size = gpu->mpi_comm_size;
}

extern "C" void mgpu_set_rank_size_(int *mpi_comm_rank, int *mpi_comm_size)
{
    gpu->mpi_comm_rank = *mpi_comm_rank;
    gpu->mpi_comm_size = *mpi_comm_size;
}


//-----------------------------------------------
// Initialize the devices
//-----------------------------------------------
extern "C" void mgpu_init_device_(int *mpi_comm_f, int *mpi_comm_rank, int *mpi_comm_size, int *device, int* ierr)
{
    hipError_t status;
    hipDeviceProp_t deviceProp;

    PRINTDEBUG("BEGIN MULTI GPU INITIALIZATION");

    gpu->mpi_comm = MPI_Comm_f2c((MPI_Fint) (*mpi_comm_f));
    gpu->mpi_comm_rank = *mpi_comm_rank;
    gpu->mpi_comm_size = *mpi_comm_size;
    gpu->gpu_dev_id = *device;

#ifdef DEBUG
    fprintf(gpu->debugFile,"mpi_comm_rank %i mpi_comm_size %i dev_id %i \n", *mpi_comm_rank, *mpi_comm_size, *device);
#endif

    status = hipSetDevice(gpu->gpu_dev_id);
    PRINTERROR(status, "hipSetDevice gpu_init failed!");
    status = hipGetDeviceProperties(&deviceProp, gpu->gpu_dev_id);
    PRINTERROR(status, "hipGetDeviceProperties gpu_init failed!");

#if defined(HIP) || defined(HIP_MPIV)
    hipDeviceSetCacheConfig(hipFuncCachePreferL1);
    /* NOTE: setting the stack size limit to 8K is required for correctness
     * in HIP/MPI+HIP codes to workaround GPU kernel issues for recent ROCm versions (>= v6.2.1);
     * ideally, this could be dropped in the future if ROCm properly addresses
     * this issues internally */
    hipDeviceSetLimit(hipLimitStackSize, 8192);
#endif

    size_t val;
    hipDeviceGetLimit(&val, hipLimitStackSize);
#ifdef DEBUG
    fprintf(gpu->debugFile,"mpi_comm_rank: %i Stack size limit:    %zu\n", gpu->mpi_comm_rank, val);
#endif

    hipDeviceGetLimit(&val, hipLimitPrintfFifoSize);
#ifdef DEBUG
    fprintf(gpu->debugFile,"mpi_comm_rank: %i Printf fifo limit:   %zu\n", gpu->mpi_comm_rank, val);
#endif

    hipDeviceGetLimit(&val, hipLimitMallocHeapSize);
#ifdef DEBUG
    fprintf(gpu->debugFile,"mpi_comm_rank: %i Heap size limit:     %zu\n", gpu->mpi_comm_rank, val);
#endif

    hipDeviceGetLimit(&val, hipLimitStackSize);
#ifdef DEBUG
    fprintf(gpu->debugFile,"mpi_comm_rank: %i New Stack size limit:    %zu\n", gpu->mpi_comm_rank, val);
#endif

    gpu->blocks = deviceProp.multiProcessorCount;

    gpu->sm_version = SM_2X;
    gpu->threadsPerBlock = SM_2X_THREADS_PER_BLOCK;
    gpu->twoEThreadsPerBlock = SM_2X_2E_THREADS_PER_BLOCK;
    gpu->XCThreadsPerBlock = SM_2X_XC_THREADS_PER_BLOCK;
    gpu->gradThreadsPerBlock = SM_2X_GRAD_THREADS_PER_BLOCK;
    gpu->sswGradThreadsPerBlock = SM_2X_SSW_GRAD_THREADS_PER_BLOCK;

    PRINTDEBUG("FINISH MULTI GPU INITIALIZATION");
}


//--------------------------------------------------------
// Function to distribute sorted OEI shell information among nodes
//--------------------------------------------------------
void mgpu_oei_greedy_distribute() {
    // Total number of items to distribute. Unlike the ERI distributor, which
    // only sees shell pairs surviving the Schwarz screen (sqrQshell), this is
    // the full unscreened Qshell^2 square, so it is the larger of the two by a
    // wide margin on any real system. size_t because mpi_comm_size * nitems is
    // a byte count below and overflows int for large basis sets.
    const size_t nitems = (size_t) gpu->gpu_basis->Qshell * (size_t) gpu->gpu_basis->Qshell;

    // Array to store total number of items each core would have
    int tot_pcore[gpu->mpi_comm_size];

    // These are mpi_comm_size * nitems in size, which reaches tens of MB on a
    // protein-sized DnC job and blows the (typically 8 MiB) stack if declared
    // as variable-length arrays -- the crash was a SIGSEGV in the memsets
    // below, inlined into gpu_upload_oei_. Heap-allocate instead.
#ifdef DEBUG
    // Save shell indices for each core (value-initialized, i.e. zero-filled)
    std::vector<int2> mpi_qidx((size_t) gpu->mpi_comm_size * nitems);

    // Keep track of primitive count
    std::vector<int2> mpi_pidx((size_t) gpu->mpi_comm_size * nitems);

    // Keep track of shell type
    std::vector<int2> qtypes((size_t) gpu->mpi_comm_size * nitems);
#endif

    // Save a set of flags unique to each core, these will be uploaded
    // to GPU by responsible cores. Row `core` starts at offset core * nitems.
    std::vector<unsigned char> mpi_flags((size_t) gpu->mpi_comm_size * nitems, 0);

    // Keep track of total primitive value of each core
    int tot_pval[gpu->mpi_comm_size];

    // Keep track of how many shell types each core has
    // ss, sp, sd, ps, pp, pd, dd, dp, dd
    int qtype_pcore[gpu->mpi_comm_size][16];

    //set arrays to zero
    memset(tot_pcore, 0, sizeof(int) * gpu->mpi_comm_size);
    memset(tot_pval, 0, sizeof(int) * gpu->mpi_comm_size);
    memset(qtype_pcore, 0, sizeof(int) * gpu->mpi_comm_size * 16);

#ifdef DEBUG
    fprintf(gpu->debugFile," Greedy distribute OEI Qshells= %zu number of GPUs= %i \n", nitems, gpu->mpi_comm_size);
    int q1_idx, q2_idx;
#endif

    if (nitems > (size_t) MPIV_GPU_MIN_BASIS) {
        int q1, q2, p1, p2, psum, minp, min_core;
        // Helps to store shell types per each core
        int a = 0;

        // Sort s,p,d for the time being, increase the value by one to facilitate sorting
        for (int q1_typ = 0; q1_typ <4 ; q1_typ++) {
            for (int q2_typ = 0; q2_typ < 4; q2_typ++) {
                //Go through items
                for (size_t i = 0; i < nitems; i++) {
                    // Get the shell type
                    q1 = gpu->gpu_basis->sorted_Qnumber->_hostData[gpu->gpu_cutoff->sorted_OEICutoffIJ->_hostData[i].x];
                    q2 = gpu->gpu_basis->sorted_Qnumber->_hostData[gpu->gpu_cutoff->sorted_OEICutoffIJ->_hostData[i].y];

                    // Check if the picked shell types match currently interested shell types
                    if (q1 == q1_typ && q2 == q2_typ) {
                        // Find out the core with least number of primitives of the current shell types
                        min_core = 0;       // Assume master has the lowest number of primitives
                        minp = tot_pval[0]; // Set master's primitive count as the lowest
                        for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
                            if (minp > tot_pval[impi]) {
                                minp = tot_pval[impi];
                                min_core = impi;
                            }
                        }

                        // Store the primitive value in the total primitive value counter
                        p1 = gpu->gpu_basis->kprim->_hostData[gpu->gpu_basis->sorted_Q->_hostData[gpu->gpu_cutoff->sorted_OEICutoffIJ->_hostData[i].x]];
                        p2 = gpu->gpu_basis->kprim->_hostData[gpu->gpu_basis->sorted_Q->_hostData[gpu->gpu_cutoff->sorted_OEICutoffIJ->_hostData[i].y]];
                        psum = p1 + p2;
                        tot_pval[min_core] += psum;

                        // Save the flag
                        mpi_flags[(size_t) min_core * nitems + i] = 1;

                        // Store shell types for debugging
                        qtype_pcore[min_core][a] += 1;

#ifdef DEBUG
                        //Get the q indices
                        q1_idx = gpu->gpu_basis->sorted_Q->_hostData[gpu->gpu_cutoff->sorted_OEICutoffIJ->_hostData[i].x];
                        q2_idx = gpu->gpu_basis->sorted_Q->_hostData[gpu->gpu_cutoff->sorted_OEICutoffIJ->_hostData[i].y];

                        const size_t dbg_idx = (size_t) min_core * nitems + tot_pcore[min_core];

                        //Assign the indices for corresponding core
                        mpi_qidx[dbg_idx].x = q1_idx;
                        mpi_qidx[dbg_idx].y = q2_idx;

                        //Store primitve number for debugging
                        mpi_pidx[dbg_idx].x = p1;
                        mpi_pidx[dbg_idx].y = p2;

                        // Store the Qshell type for debugging
                        qtypes[dbg_idx].x = q1;
                        qtypes[dbg_idx].y = q2;
#endif

                        // Increase the counter for minimum core
                        tot_pcore[min_core] += 1;
                    }
                }

                // Reset the primitive counter for current shell type
                memset(tot_pval, 0, sizeof(int) * gpu->mpi_comm_size);
                a++;
            }
        }
    } else {
        // set all flags of master to true if nitems is less than minimum amount
        memset(mpi_flags.data(), 1, sizeof(unsigned char) * nitems);
    }

#ifdef DEBUG
    // Print information for debugging
    for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
        for (int icount = 0; icount < tot_pcore[impi]; icount++) {
            const size_t dbg_idx = (size_t) impi * nitems + icount;
            fprintf(gpu->debugFile, " Greedy Distribute OEI GPU: %i Qindex= %i %i Qtype= %i %i Prim= %i %i \n ",
                    impi, mpi_qidx[dbg_idx].x, mpi_qidx[dbg_idx].y,
                    qtypes[dbg_idx].x, qtypes[dbg_idx].y, mpi_pidx[dbg_idx].x, mpi_pidx[dbg_idx].y);
        }
    }

    for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
        fprintf(gpu->debugFile, " Greedy Distribute OEI GPU: %i ss= %i sp= %i sd= %i sf= %i ps= %i pp= %i pd= %i pf= %i ds= %i dp= %i dd= %i df= %i fs= %i fp=%i fd=%i ff=%i \n",
                impi, qtype_pcore[impi][0], qtype_pcore[impi][1], qtype_pcore[impi][2], qtype_pcore[impi][3],
                qtype_pcore[impi][4], qtype_pcore[impi][5], qtype_pcore[impi][6], qtype_pcore[impi][7],
                qtype_pcore[impi][8], qtype_pcore[impi][9], qtype_pcore[impi][10], qtype_pcore[impi][11],
                qtype_pcore[impi][12], qtype_pcore[impi][13], qtype_pcore[impi][14], qtype_pcore[impi][15]);
    }

    fprintf(gpu->debugFile, " Greedy Distribute OEI GPU: %i Total shell pairs for this GPU= %i \n",
            gpu->mpi_comm_rank, tot_pcore[gpu->mpi_comm_rank]);
#endif

    // Upload the flags to GPU
    gpu->gpu_basis->mpi_boeicompute = new gpu_buffer_type<unsigned char>((unsigned int) nitems);

    memcpy(gpu->gpu_basis->mpi_boeicompute->_hostData,
            mpi_flags.data() + (size_t) gpu->mpi_comm_rank * nitems,
            sizeof(unsigned char) * nitems);

    gpu->gpu_basis->mpi_boeicompute->Upload();
    gpu->gpu_sim.mpi_boeicompute = gpu->gpu_basis->mpi_boeicompute->_devData;
}


//--------------------------------------------------------
// Method to distribute sorted shell information among nodes
//--------------------------------------------------------
void mgpu_eri_greedy_distribute() {
    // Total number of items to distribute. size_t because mpi_comm_size *
    // nitems is a byte count below and overflows int for large basis sets.
    const size_t nitems = (size_t) gpu->gpu_cutoff->sqrQshell;

    // Array to store total number of items each core would have
    int tot_pcore[gpu->mpi_comm_size];

    // These are mpi_comm_size * nitems in size, far too large for the stack on
    // a protein-sized job. See the equivalent comment in
    // mgpu_oei_greedy_distribute -- same SIGSEGV, same fix.
#ifdef DEBUG
    // Save shell indices for each core (value-initialized, i.e. zero-filled)
    std::vector<int2> mpi_qidx((size_t) gpu->mpi_comm_size * nitems);

    // Keep track of primitive count
    std::vector<int2> mpi_pidx((size_t) gpu->mpi_comm_size * nitems);

    // Keep track of shell type
    std::vector<int2> qtypes((size_t) gpu->mpi_comm_size * nitems);
#endif

    // Save a set of flags unique to each core, these will be uploaded
    // to GPU by responsible cores. Row `core` starts at offset core * nitems.
    std::vector<unsigned char> mpi_flags((size_t) gpu->mpi_comm_size * nitems, 0);

    // Keep track of total primitive value of each core
    int tot_pval[gpu->mpi_comm_size];

    // Keep track of how many shell types each core has
    // ss, sp, sd, ps, pp, pd, dd, dp, dd
    int qtype_pcore[gpu->mpi_comm_size][16];

    //set arrays to zero
    memset(tot_pcore,0, sizeof(int)*gpu->mpi_comm_size);
    memset(tot_pval,0,sizeof(int)*gpu->mpi_comm_size);
    memset(qtype_pcore,0,sizeof(int)*gpu->mpi_comm_size*16);

#ifdef DEBUG
    fprintf(gpu->debugFile, " Greedy distribute sqrQshells= %zu number of GPUs= %i \n",
            nitems, gpu->mpi_comm_size);
    int q1_idx, q2_idx;
#endif

    if (nitems > (size_t) MPIV_GPU_MIN_BASIS) {
        int q1, q2, p1, p2, psum, minp, min_core;
        // Helps to store shell types per each core
        int a = 0;

        // Sort s,p,d for the time being, increase the value by one to facilitate sorting
        for (int q1_typ = 0; q1_typ < 4; q1_typ++) {
            for (int q2_typ = 0; q2_typ < 4; q2_typ++) {

                //Go through items
                for (size_t i = 0; i < nitems; i++) {
                    // Get the shell type
                    q1 = gpu->gpu_basis->sorted_Qnumber->_hostData[
                        gpu->gpu_cutoff->sorted_YCutoffIJ->_hostData[i].x];
                    q2 = gpu->gpu_basis->sorted_Qnumber->_hostData[
                        gpu->gpu_cutoff->sorted_YCutoffIJ->_hostData[i].y];

                    // Check if the picked shell types match currently interested shell types
                    if (q1 == q1_typ && q2 == q2_typ) {
                        // Find out the core with least number of primitives of the current shell types
                        min_core = 0;       // Assume master has the lowest number of primitives
                        minp = tot_pval[0]; // Set master's primitive count as the lowest
                        for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
                            if (minp > tot_pval[impi]) {
                                minp = tot_pval[impi];
                                min_core = impi;
                            }
                        }

                        // Store the primitive value in the total primitive value counter
                        p1 = gpu->gpu_basis->kprim->_hostData[
                            gpu->gpu_basis->sorted_Q->_hostData[gpu->gpu_cutoff->sorted_YCutoffIJ->_hostData[i].x]];
                        p2 = gpu->gpu_basis->kprim->_hostData[
                            gpu->gpu_basis->sorted_Q->_hostData[gpu->gpu_cutoff->sorted_YCutoffIJ->_hostData[i].y]];
                        psum = p1 + p2;
                        tot_pval[min_core] += psum;

                        // Save the flag
                        mpi_flags[(size_t) min_core * nitems + i] = 1;

                        // Store shell types for debugging
                        qtype_pcore[min_core][a] += 1;

#ifdef DEBUG
                        //Get the q indices
                        q1_idx = gpu->gpu_basis->sorted_Q->_hostData[
                            gpu->gpu_cutoff->sorted_YCutoffIJ->_hostData[i].x];
                        q2_idx = gpu->gpu_basis->sorted_Q->_hostData[
                            gpu->gpu_cutoff->sorted_YCutoffIJ->_hostData[i].y];

                        const size_t dbg_idx = (size_t) min_core * nitems + tot_pcore[min_core];

                        //Assign the indices for corresponding core
                        mpi_qidx[dbg_idx].x = q1_idx;
                        mpi_qidx[dbg_idx].y = q2_idx;

                        //Store primitve number for debugging
                        mpi_pidx[dbg_idx].x = p1;
                        mpi_pidx[dbg_idx].y = p2;

                        // Store the Qshell type for debugging
                        qtypes[dbg_idx].x = q1;
                        qtypes[dbg_idx].y = q2;
#endif

                        // Increase the counter for minimum core
                        tot_pcore[min_core] += 1;
                    }
                }

                // Reset the primitive counter for current shell type
                memset(tot_pval, 0, sizeof(int) * gpu->mpi_comm_size);
                a++;
            }
        }
    } else {
        // set all flags of master to true if nitems is less than minimum amount
        memset(mpi_flags.data(), 1, sizeof(unsigned char) * nitems);
    }

#ifdef DEBUG
    // Print information for debugging
    for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
        for (int icount = 0; icount < tot_pcore[impi]; icount++) {
            const size_t dbg_idx = (size_t) impi * nitems + icount;
            fprintf(gpu->debugFile,
                    " Greedy Distribute GPU: %i Qindex= %i %i Qtype= %i %i Prim= %i %i \n ",
                    impi, mpi_qidx[dbg_idx].x, mpi_qidx[dbg_idx].y,
                    qtypes[dbg_idx].x, qtypes[dbg_idx].y,
                    mpi_pidx[dbg_idx].x, mpi_pidx[dbg_idx].y);
        }
    }

    for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
        fprintf(gpu->debugFile,
                " Greedy Distribute GPU: %i ss= %i sp= %i sd= %i sf= %i ps= %i pp= %i pd= %i pf= %i ds= %i dp= %i dd= %i df= %i fs= %i fp=%i fd=%i ff=%i \n",
                impi, qtype_pcore[impi][0],
                qtype_pcore[impi][1], qtype_pcore[impi][2], qtype_pcore[impi][3],
                qtype_pcore[impi][4], qtype_pcore[impi][5], qtype_pcore[impi][6],
                qtype_pcore[impi][7], qtype_pcore[impi][8], qtype_pcore[impi][9],
                qtype_pcore[impi][10], qtype_pcore[impi][11], qtype_pcore[impi][12],
                qtype_pcore[impi][13], qtype_pcore[impi][14], qtype_pcore[impi][15]);
    }

    fprintf(gpu->debugFile," Greedy Distribute GPU: %i Total shell pairs for this GPU= %i \n",
            gpu->mpi_comm_rank, tot_pcore[gpu->mpi_comm_rank]);
#endif

    // Upload the flags to GPU
    gpu->gpu_basis->mpi_bcompute = new gpu_buffer_type<unsigned char>((unsigned int) nitems);

    memcpy(gpu->gpu_basis->mpi_bcompute->_hostData,
            mpi_flags.data() + (size_t) gpu->mpi_comm_rank * nitems,
            sizeof(unsigned char) * nitems);

    gpu->gpu_basis->mpi_bcompute->Upload();
    gpu->gpu_sim.mpi_bcompute = gpu->gpu_basis->mpi_bcompute->_devData;
}


//--------------------------------------------------------
// Function to distribute XC quadrature bins among nodes.
// Method 1: Naively distribute packed bins.
//--------------------------------------------------------
//void mgpu_xc_naive_distribute() {
//    // due to grid point packing, npoints is always a multiple of bin_size
//    int nbins    = gpu -> gpu_xcq -> nbins;
//    int bin_size = gpu -> gpu_xcq -> bin_size;
//
//#ifdef DEBUG
//    fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i nbins= %i bin_size= %i \n", gpu->mpi_comm_rank, nbins, bin_size);
//#endif
//
//    // array to keep track of how many bins per core
//    int bins_pcore[gpu->mpi_comm_size];
//
//    memset(bins_pcore,0, sizeof(int)*gpu->mpi_comm_size);
//
//    int dividend  = (int) (nbins/gpu->mpi_comm_size);
//    int remainder = nbins - (dividend * gpu->mpi_comm_size);
//
//#ifdef DEBUG
//    fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i dividend= %i remainder= %i \n", gpu->mpi_comm_rank, dividend, remainder);
//#endif
//
//    for(int i=0; i< gpu->mpi_comm_size; i++){
//        bins_pcore[i] = dividend;
//    }
//
//#ifdef DEBUG
//    fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i bins_pcore[0]= %i bins_pcore[1]= %i \n", gpu->mpi_comm_rank, bins_pcore[0], bins_pcore[1]);
//#endif
//
//    // distribute the remainder among cores
//    int cremainder = remainder;
//    for(int i=0; i<remainder; i+=gpu->mpi_comm_size ){
//        for(int j=0; j< gpu->mpi_comm_size; j++){
//            bins_pcore[j] += 1;
//            cremainder--;
//
//            if(cremainder < 1) {
//                break;
//            }
//        }
//    }
//
//#ifdef DEBUG
//    fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i bins_pcore[0]= %i bins_pcore[1]= %i \n", gpu->mpi_comm_rank, bins_pcore[0], bins_pcore[1]);
//#endif
//
//    // compute lower and upper grid point limits
//    int xcstart, xcend, count;
//    count = 0;
//
//    if(gpu->mpi_comm_rank == 0){
//        xcstart = 0;
//        xcend   = bins_pcore[gpu->mpi_comm_rank] * bin_size;
//    }else{
//
//#ifdef DEBUG
//        fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i setting borders.. \n", gpu -> mpi_comm_rank);
//#endif
//
//        for(int i=0; i < gpu->mpi_comm_rank; i++){
//            count += bins_pcore[i];
//#ifdef DEBUG
//            fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i count= %i \n", gpu -> mpi_comm_rank, count);
//#endif
//        }
//
//        xcstart = count * bin_size;
//        xcend   = (count + bins_pcore[gpu->mpi_comm_rank]) * bin_size;
//#ifdef DEBUG
//        fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i start and end points= %i %i \n", gpu -> mpi_comm_rank, xcstart, xcend);
//#endif
//
//    }
//
//    gpu -> gpu_sim.mpi_xcstart = xcstart;
//    gpu -> gpu_sim.mpi_xcend   = xcend;
//
//#ifdef DEBUG
//    // print information for debugging
//
//    for(int i=0; i<gpu->mpi_comm_size; i++){
//        fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i number of bins for gpu %i = %i \n", gpu -> mpi_comm_rank, i, bins_pcore[i]);
//    }
//
//    fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i start and end points= %i %i \n", gpu -> mpi_comm_rank, xcstart, xcend);
//
//    fprintf(gpu->debugFile," XC Greedy Distribute GPU: %i start and end points= %i %i \n", gpu -> mpi_comm_rank, gpu -> gpu_sim.mpi_xcstart, gpu -> gpu_sim.mpi_xcend);
//
//#endif
//}


//--------------------------------------------------------
// Function to distribute XC quadrature points among nodes.
// Method 2: Consider number of true grid points in
// each bin during the distribution.
//--------------------------------------------------------
void mgpu_xc_tpbased_greedy_distribute() {
    PRINTDEBUG("BEGIN TO DISTRIBUTE XC GRID POINTS");

    // due to grid point packing, npoints is always a multiple of bin_size
    int nbins = gpu->gpu_xcq->nbins;

#ifdef DEBUG
    fprintf(gpu->debugFile, "GPU: %i nbins= %i \n", gpu->mpi_comm_rank, nbins);
#endif

    // array to keep track of how many true grid points per bin.
    // Heap-allocated: nbins reaches into the millions on a large DFT grid, so
    // these do not fit on the stack as variable-length arrays.
    std::vector<int2> tpoints((size_t) nbins);

    // save a set of flags to indicate if a given node should work on a
    // particular bin. Row `core` starts at offset core * nbins.
    std::vector<char> mpi_xcflags((size_t) gpu->mpi_comm_size * (size_t) nbins, 0);

    // array to keep track of how many bins per gpu
    int bins_pcore[gpu->mpi_comm_size];

    // array to keep track of how many true grid points per core
    int tpts_pcore[gpu->mpi_comm_size];

    // initialize all arrays to zero
    memset(bins_pcore, 0, sizeof(int) * gpu->mpi_comm_size);
    memset(tpts_pcore, 0, sizeof(int) * gpu->mpi_comm_size);

    // count how many true grid point in each bin and store in tpoints
    for (int i = 0; i < nbins; ++i) {
        tpoints[i].x = i;
        tpoints[i].y = gpu->gpu_xcq->bin_counter->_hostData[i + 1] - gpu->gpu_xcq->bin_counter->_hostData[i];
    }

#ifdef DEBUG
    for (int i = 0; i < nbins; i++) {
        fprintf(gpu->debugFile, "GPU: %i bin= %i true points= %i \n", gpu->mpi_comm_rank, i, tpoints[i].y);
    }
#endif

    // sort tpoints array based on the number of true points
    bool swapped;
    int sort_end = nbins - 1;
    int2 aux;
    do {
        swapped = false;
        for (int i = 0; i < sort_end; ++i) {
            if (tpoints[i].y < tpoints[i+1].y) {
                aux = tpoints[i + 1];
                tpoints[i + 1] = tpoints[i];
                tpoints[i] = aux;
                swapped = true;
            }
        }
        --sort_end;
    } while(swapped);

    // now distribute the bins considering the total number of true grid points each core would receive
    int mincore, min_tpts;

    for (int i = 0; i < nbins; i++) {
        // find out the core with minimum number of true grid points
        mincore = 0;             // assume master has the lowest number of points
        min_tpts = tpts_pcore[0]; // set master's point count as default

        for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
            if (min_tpts > tpts_pcore[impi]) {
                mincore = impi;
                min_tpts = tpts_pcore[impi];
            }
        }

        // increase the point counter by the amount in current bin
        tpts_pcore[mincore] += tpoints[i].y;

        // assign the bin to corresponding core
        mpi_xcflags[(size_t) mincore * (size_t) nbins + tpoints[i].x] = 1;
    }

    // printf(" XC Greedy Distribute GPU: %i number of points for gpu %i = %i \n", gpu -> mpi_comm_rank, gpu -> mpi_comm_rank, tpts_pcore[gpu -> mpi_comm_rank]);

#ifdef DEBUG
    // print information for debugging
    for (int i = 0; i < gpu->mpi_comm_size; i++) {
        fprintf(gpu->debugFile, " XC Greedy Distribute GPU: %i number of points for gpu %i = %i \n",
                gpu->mpi_comm_rank, i, tpts_pcore[i]);
    }
#endif

    // upload flags to gpu
    gpu->gpu_xcq->mpi_bxccompute = new gpu_buffer_type<char>(nbins);

    memcpy(gpu->gpu_xcq->mpi_bxccompute->_hostData,
            mpi_xcflags.data() + (size_t) gpu->mpi_comm_rank * (size_t) nbins, sizeof(char) * nbins);

    gpu->gpu_xcq->mpi_bxccompute->DeleteGPU();

    PRINTDEBUG("END DISTRIBUTING XC GRID POINTS");
}


//--------------------------------------------------------
// Function to distribute XC quadrature points among nodes.
// Method 3: Consider the number of true grid point-primitive
// funtcion product for each bin during the distribution.
//--------------------------------------------------------
void mgpu_xc_pbased_greedy_distribute() {
    PRINTDEBUG("BEGIN TO DISTRIBUTE XC GRID POINTS");

    // due to grid point packing, npoints is always a multiple of bin_size
    int nbins = gpu->gpu_xcq->nbins;

#ifdef DEBUG
    fprintf(gpu->debugFile, "GPU: %i nbins= %i \n", gpu->mpi_comm_rank, nbins);
#endif

    // array to keep track of how many true grid points per bin.
    // Heap-allocated for the same reason as in mgpu_xc_tpbased_greedy_distribute.
    std::vector<int> tpoints((size_t) nbins, 0);

    // array to keep track of how many primitive functions per bin
    std::vector<int> primfpb((size_t) nbins, 0);

    // array to keep track of true grid point primitive function product per bin
    std::vector<int2> ptpf_pb((size_t) nbins);

    // save a set of flags to indicate if a given node should work on a
    // particular bin. Row `core` starts at offset core * nbins.
    std::vector<char> mpi_xcflags((size_t) gpu->mpi_comm_size * (size_t) nbins, 0);

    // array to keep track of how many bins per gpu
    int bins_pcore[gpu->mpi_comm_size];

    // array to keep track of how many true grid points per gpu
    int tpts_pcore[gpu->mpi_comm_size];

    // array to keep track of how many primitive functions per gpu
    int primf_pcore[gpu->mpi_comm_size];

    // array to keep track of the true grid point primf product per gpu
    int ptpf_pcore[gpu->mpi_comm_size];

    // initialize all arrays to zero
    memset(bins_pcore, 0, sizeof(int) * gpu->mpi_comm_size);
    memset(tpts_pcore, 0, sizeof(int) * gpu->mpi_comm_size);
    memset(primf_pcore, 0, sizeof(int) * gpu->mpi_comm_size);
    memset(ptpf_pcore, 0, sizeof(int) * gpu->mpi_comm_size);

    // count how many primitive functions per each bin
    for (int i = 0; i < nbins; i++) {
        tpoints[i] = gpu->gpu_xcq->bin_counter->_hostData[i+1] - gpu->gpu_xcq->bin_counter->_hostData[i];

        int tot_primfpb = 0;
        for (int j = gpu->gpu_xcq->basf_locator ->_hostData[i]; j < gpu->gpu_xcq->basf_locator->_hostData[i + 1]; j++) {
            for (int k = gpu->gpu_xcq->primf_locator->_hostData[j]; k < gpu->gpu_xcq->primf_locator->_hostData[j + 1]; k++) {
                tot_primfpb++;
            }
        }

        primfpb[i] = tot_primfpb;
        //printf("bin_id:= %i npoints= %i primf= %i \n", i, tpoints[i], primfpb[i]);
    }

    // compute the number of true grid point - primitive function product per bin
    for (int i = 0; i < nbins; i++) {
        ptpf_pb[i].x = i;
        ptpf_pb[i].y = tpoints[i] * primfpb[i];
    }

    // sort tpoints array based on the number of true points
    bool swapped;
    int sort_end = nbins - 1;
    int2 aux;
    do {
        swapped = false;
        for (int i = 0; i < sort_end; ++i) {
            if (ptpf_pb[i].y < ptpf_pb[i+1].y) {
                aux = ptpf_pb[i + 1];
                ptpf_pb[i + 1] = ptpf_pb[i];
                ptpf_pb[i] = aux;
                swapped = true;
            }
        }
        --sort_end;
    } while(swapped);

#ifdef DEBUG
    for (int i = 0; i < nbins; i++) {
        fprintf(gpu->debugFile, "GPU: %i bin= %i true points= %i \n", gpu->mpi_comm_rank, i, tpoints[i]);
    }
#endif

    // now distribute the bins considering the total number of true grid points each core would receive
    int mincore, min_ptpf;

    // distribute bins based on true grid point-primitive function product per bin criteria
    for (int i = 0; i < nbins; i++) {
        mincore = 0;
        min_ptpf = ptpf_pcore[0];

        for (int impi = 0; impi < gpu->mpi_comm_size; impi++) {
            if (min_ptpf > ptpf_pcore[impi]) {
                mincore = impi;
                min_ptpf = ptpf_pcore[impi];
            }
        }

        // increase the point-primf counter by the amount in current bin
        ptpf_pcore[mincore] += ptpf_pb[i].y;

        // increase the point counter by the amount in current bin
        tpts_pcore[mincore] += tpoints[ptpf_pb[i].x];

        // assign the bin to corresponding core
        mpi_xcflags[(size_t) mincore * (size_t) nbins + ptpf_pb[i].x] = 1;
    }

    // upload flags to gpu
    gpu->gpu_xcq->mpi_bxccompute = new gpu_buffer_type<char>(nbins);

    memcpy(gpu->gpu_xcq->mpi_bxccompute->_hostData,
            mpi_xcflags.data() + (size_t) gpu->mpi_comm_rank * (size_t) nbins, sizeof(char) * nbins);

    gpu->gpu_xcq->mpi_bxccompute->DeleteGPU();

    PRINTDEBUG("END DISTRIBUTING XC GRID POINTS");
}


//--------------------------------------------------------
// Function to re-pack XC grid information based on flags
// generated by mgpu_xc_greedy_distribute function.
//--------------------------------------------------------
void mgpu_xc_repack() {
    // get the total number of true bins for this mpi rank
    int nbtr = 0;
    for (int i = 0; i < gpu->gpu_xcq->nbins; i++) {
        nbtr += gpu->gpu_xcq->mpi_bxccompute->_hostData[i];
    }

    // array to keep track of how many true grid points per bin.
    // Heap-allocated: nbins is too large for the stack on a big DFT grid.
    std::vector<int> tpoints((size_t) gpu->gpu_xcq->nbins, 0);

    // count how many true grid point in each bin and store in tpoints
    int ntot_tpts = 0;

    for (int i = 0; i < gpu->gpu_xcq->nbins; i++) {
        int tpts = gpu->gpu_xcq->bin_counter->_hostData[i + 1] - gpu->gpu_xcq->bin_counter->_hostData[i];
        tpoints[i]= tpts;

        if (gpu->gpu_xcq->mpi_bxccompute->_hostData[i] > 0)
            ntot_tpts += tpts;
    }

    // create a temporary XC_quadrature_type object and store packed data
    XC_quadrature_type* mgpu_xcq = new XC_quadrature_type;

    // set properties
    mgpu_xcq->nbins = nbtr;
    mgpu_xcq->npoints = ntot_tpts;

    mgpu_xcq->gridx = new gpu_buffer_type<QUICKDouble>(mgpu_xcq->npoints);
    mgpu_xcq->gridy = new gpu_buffer_type<QUICKDouble>(mgpu_xcq->npoints);
    mgpu_xcq->gridz = new gpu_buffer_type<QUICKDouble>(mgpu_xcq->npoints);
    mgpu_xcq->sswt = new gpu_buffer_type<QUICKDouble>(mgpu_xcq->npoints);
    mgpu_xcq->weight = new gpu_buffer_type<QUICKDouble>(mgpu_xcq->npoints);
    mgpu_xcq->gatm = new gpu_buffer_type<int>(mgpu_xcq->npoints);
    mgpu_xcq->dweight_ssd = new gpu_buffer_type<int>(mgpu_xcq->npoints);

    mgpu_xcq->bin_locator = new gpu_buffer_type<int>(mgpu_xcq->npoints);
    mgpu_xcq->basf_locator = new gpu_buffer_type<int>(mgpu_xcq->nbins + 1);

    // at this point we are still unsure about number of basis and primitive functions.
    // create the arrays with original sizes
    mgpu_xcq->primf_locator = new gpu_buffer_type<int>(gpu->gpu_xcq->ntotbf + 1);
    mgpu_xcq->basf = new gpu_buffer_type<int>(gpu->gpu_xcq->ntotbf);
    mgpu_xcq->primf = new gpu_buffer_type<int>(gpu->gpu_xcq->ntotpf);

    // load data, where obidx and nbidx are old and new bin indices, npidx is the new primitive index.
    // nbfidx_ul and npfidx_ul variables keep track of upper bounds of basis & primitive function
    // locator arrays.
    int nbidx = 0, nidx=0, npidx = 0, nbfidx_ul = 0, npfidx_ul = 0;

    // set the first element of the locator arrays to zero
    mgpu_xcq->basf_locator->_hostData[0] = 0;
    mgpu_xcq->primf_locator->_hostData[0] = 0;

    for (int obidx = 0; obidx < gpu->gpu_xcq->nbins; obidx++) {
        if (gpu->gpu_xcq->mpi_bxccompute->_hostData[obidx] > 0) {
            for (int oidx = gpu->gpu_xcq->bin_counter->_hostData[obidx]; oidx < gpu->gpu_xcq->bin_counter->_hostData[obidx + 1]; ++oidx) {
                mgpu_xcq->gridx->_hostData[nidx] = gpu->gpu_xcq->gridx->_hostData[oidx];
                mgpu_xcq->gridy->_hostData[nidx] = gpu->gpu_xcq->gridy->_hostData[oidx];
                mgpu_xcq->gridz->_hostData[nidx] = gpu->gpu_xcq->gridz->_hostData[oidx];
                mgpu_xcq->sswt->_hostData[nidx] = gpu->gpu_xcq->sswt->_hostData[oidx];
                mgpu_xcq->weight->_hostData[nidx] = gpu->gpu_xcq->weight->_hostData[oidx];
                mgpu_xcq->gatm->_hostData[nidx] = gpu->gpu_xcq->gatm->_hostData[oidx];
                mgpu_xcq->dweight_ssd->_hostData[nidx] = gpu->gpu_xcq->dweight_ssd->_hostData[oidx];
                mgpu_xcq->bin_locator->_hostData[nidx] = nbidx;
                ++nidx;
            }

            // transfer basis function info, where bffb is the number of basis functions for bin.
            int bffb = gpu->gpu_xcq->basf_locator->_hostData[obidx + 1] - gpu->gpu_xcq->basf_locator->_hostData[obidx];

            memcpy(&mgpu_xcq->basf->_hostData[nbfidx_ul], &gpu->gpu_xcq->basf->_hostData[gpu->gpu_xcq->basf_locator->_hostData[obidx]],
                    sizeof(int) * bffb);

            nbfidx_ul += bffb;
            mgpu_xcq->basf_locator->_hostData[nbidx + 1] = nbfidx_ul;

            // transfer primitive function info, where pffb is the number of primitive functions for a given basis function..
            for (int i = gpu->gpu_xcq->basf_locator->_hostData[obidx]; i < gpu->gpu_xcq->basf_locator->_hostData[obidx + 1]; i++) {
                int pffb = gpu->gpu_xcq->primf_locator->_hostData[i + 1] - gpu->gpu_xcq->primf_locator->_hostData[i];

                memcpy(&mgpu_xcq->primf->_hostData[npfidx_ul], &gpu->gpu_xcq->primf->_hostData[gpu->gpu_xcq->primf_locator->_hostData[i]],
                        sizeof(int) * pffb);

                npfidx_ul += pffb;
                mgpu_xcq->primf_locator->_hostData[npidx + 1] = npfidx_ul;

                npidx++;
            }

            nbidx++;
        }
    }

    // set the number of basis and primitive function for the current mpi rank
    mgpu_xcq->ntotbf = nbfidx_ul;
    mgpu_xcq->ntotpf = npfidx_ul;

#ifdef DEBUG
    /*fprintf(gpu->debugFile, " Repack XC data for GPU: original: %i, number of bins= %i, number of points= %i \n", gpu -> mpi_comm_rank, gpu->gpu_xcq->nbins, gpu->gpu_xcq->npoints);
      fprintf(gpu->debugFile, " Repack XC data for GPU: original: %i, number of basis functions= %i, number of primitive functions= %i \n", gpu->mpi_comm_rank, gpu->gpu_xcq->ntotbf, gpu->gpu_xcq->ntotpf);
      */
    for (int i = 0; i < gpu->gpu_xcq->npoints; i++) {
        fprintf(gpu->debugFile, " Repack XC data: original: point= %i x= %f, y= %f, z= %f, sswt= %f, weight= %f, gatm= %i, dweight_ssd= %i \n",
                i, gpu->gpu_xcq->gridx->_hostData[i], gpu->gpu_xcq->gridy->_hostData[i],
                gpu->gpu_xcq->gridz->_hostData[i], gpu->gpu_xcq->sswt->_hostData[i],
                gpu->gpu_xcq->weight->_hostData[i], gpu->gpu_xcq->gatm->_hostData[i],
                gpu->gpu_xcq->dweight_ssd->_hostData[i]);
    }

    for(int i=0; i <= gpu -> gpu_xcq -> nbins; i++){
        fprintf(gpu->debugFile, " Repack XC data: original: location= %i, bf loc= %i \n", i, gpu -> gpu_xcq -> basf_locator -> _hostData[i]);
    }

    for(int i=0; i <= gpu -> gpu_xcq -> ntotbf; i++){
        fprintf(gpu->debugFile, " Repack XC data: original: location= %i, pf loc= %i \n", i, gpu -> gpu_xcq -> primf_locator -> _hostData[i]);
    }

    for(int i = 0; i < gpu -> gpu_xcq -> nbins; i++){
        for(int j = gpu -> gpu_xcq -> basf_locator -> _hostData[i]; j < gpu -> gpu_xcq -> basf_locator -> _hostData[i+1]; j++){
            for(int k = gpu -> gpu_xcq -> primf_locator -> _hostData[j]; k < gpu -> gpu_xcq -> primf_locator -> _hostData[j+1]; k++){
                fprintf(gpu->debugFile, "Repack XC data: original: bin= %i, bf location= %i, pf location= %i, bf index= %i, pf index= %i \n", i, j, k, gpu -> gpu_xcq -> basf -> _hostData[j], gpu -> gpu_xcq -> primf -> _hostData[k]);
            }
        }
    }
#endif

    // delete existing arrays from gpu_xcq object
    SAFE_DELETE(gpu->gpu_xcq->gridx);
    SAFE_DELETE(gpu->gpu_xcq->gridy);
    SAFE_DELETE(gpu->gpu_xcq->gridz);
    SAFE_DELETE(gpu->gpu_xcq->sswt);
    SAFE_DELETE(gpu->gpu_xcq->weight);
    SAFE_DELETE(gpu->gpu_xcq->gatm);
    SAFE_DELETE(gpu->gpu_xcq->dweight_ssd);
    SAFE_DELETE(gpu->gpu_xcq->basf);
    SAFE_DELETE(gpu->gpu_xcq->primf);
    SAFE_DELETE(gpu->gpu_xcq->basf_locator);
    SAFE_DELETE(gpu->gpu_xcq->primf_locator);

    // reset properties of gpu_xcq object and reallocate arrays
    gpu->gpu_xcq->npoints = mgpu_xcq->npoints;
    gpu->gpu_xcq->nbins = mgpu_xcq->nbins;
    gpu->gpu_xcq->ntotbf = mgpu_xcq->ntotbf;
    gpu->gpu_xcq->ntotpf = mgpu_xcq->ntotpf;

    gpu->gpu_xcq->gridx = new gpu_buffer_type<QUICKDouble>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->gridy = new gpu_buffer_type<QUICKDouble>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->gridz = new gpu_buffer_type<QUICKDouble>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->sswt = new gpu_buffer_type<QUICKDouble>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->weight = new gpu_buffer_type<QUICKDouble>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->gatm = new gpu_buffer_type<int>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->dweight_ssd = new gpu_buffer_type<int>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->bin_locator = new gpu_buffer_type<int>(gpu->gpu_xcq->npoints);
    gpu->gpu_xcq->basf = new gpu_buffer_type<int>(gpu->gpu_xcq->ntotbf);
    gpu->gpu_xcq->primf = new gpu_buffer_type<int>(gpu->gpu_xcq->ntotpf);
    gpu->gpu_xcq->basf_locator  = new gpu_buffer_type<int>(gpu->gpu_xcq->nbins + 1);
    gpu->gpu_xcq->primf_locator = new gpu_buffer_type<int>(gpu->gpu_xcq->ntotbf + 1);

    // copy content from mgpu_xcq into gpu_xcq object
    memcpy(gpu->gpu_xcq->gridx->_hostData, mgpu_xcq->gridx->_hostData, sizeof(QUICKDouble) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->gridy->_hostData, mgpu_xcq->gridy->_hostData, sizeof(QUICKDouble) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->gridz->_hostData, mgpu_xcq->gridz->_hostData, sizeof(QUICKDouble) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->sswt->_hostData, mgpu_xcq->sswt->_hostData, sizeof(QUICKDouble) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->weight->_hostData, mgpu_xcq->weight->_hostData, sizeof(QUICKDouble) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->gatm->_hostData, mgpu_xcq->gatm->_hostData, sizeof(int) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->dweight_ssd->_hostData, mgpu_xcq->dweight_ssd->_hostData, sizeof(int) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->bin_locator->_hostData, mgpu_xcq->bin_locator->_hostData, sizeof(int) * gpu->gpu_xcq->npoints);
    memcpy(gpu->gpu_xcq->basf_locator->_hostData, mgpu_xcq->basf_locator->_hostData, sizeof(int) * (gpu->gpu_xcq->nbins + 1));
    memcpy(gpu->gpu_xcq->primf_locator->_hostData, mgpu_xcq->primf_locator->_hostData, sizeof(int) * (gpu->gpu_xcq->ntotbf + 1));
    memcpy(gpu->gpu_xcq->basf->_hostData, mgpu_xcq->basf->_hostData, sizeof(int) * gpu->gpu_xcq->ntotbf);
    memcpy(gpu->gpu_xcq->primf->_hostData, mgpu_xcq->primf->_hostData, sizeof(int) * gpu->gpu_xcq->ntotpf);

#ifdef DEBUG
    // print information for debugging

    fprintf(gpu->debugFile, " Repack XC data for GPU: new: %i, number of bins= %i, number of points= %i \n", gpu -> mpi_comm_rank, mgpu_xcq -> nbins, mgpu_xcq -> npoints);
    fprintf(gpu->debugFile, " Repack XC data for GPU: new: %i, number of basis functions= %i, number of primitive functions= %i \n", gpu -> mpi_comm_rank, mgpu_xcq -> ntotbf, mgpu_xcq -> ntotpf);

    for(int i=0; i < mgpu_xcq -> npoints; i++){
        fprintf(gpu->debugFile, " Repack XC data: new: point= %i x= %f, y= %f, z= %f, sswt= %f, weight= %f, gatm= %i, dweight_ssd= %i \n", i, mgpu_xcq -> gridx -> _hostData[i], mgpu_xcq -> gridy -> _hostData[i], mgpu_xcq -> gridz -> _hostData[i], mgpu_xcq -> sswt  -> _hostData[i], mgpu_xcq -> weight -> _hostData[i], mgpu_xcq -> gatm   -> _hostData[i], mgpu_xcq -> dweight_ssd -> _hostData[i]);
    }

    for(int i=0; i <= mgpu_xcq -> nbins; i++){
        fprintf(gpu->debugFile, " Repack XC data: new: location= %i, bf loc= %i \n", i, mgpu_xcq -> basf_locator -> _hostData[i]);
    }

    for(int i=0; i <= mgpu_xcq -> ntotbf; i++){
        fprintf(gpu->debugFile, " Repack XC data: new: location= %i, pf loc= %i \n", i, mgpu_xcq -> primf_locator -> _hostData[i]);
    }

    for(int i = 0; i < mgpu_xcq -> nbins; i++){
        for(int j = mgpu_xcq -> basf_locator -> _hostData[i]; j < mgpu_xcq -> basf_locator -> _hostData[i+1]; j++){
            for(int k = mgpu_xcq -> primf_locator -> _hostData[j]; k < mgpu_xcq -> primf_locator -> _hostData[j+1]; k++){
                fprintf(gpu->debugFile, "Repack XC data: new: bin= %i, bf location= %i, pf location= %i, bf index= %i, pf index= %i \n", i, j, k, mgpu_xcq -> basf -> _hostData[j], mgpu_xcq -> primf -> _hostData[k]);
            }
        }
    }

    /*fprintf(gpu->debugFile, " Repack XC data for GPU: %i, number of bins= %i, number of points= %i \n", gpu -> mpi_comm_rank, gpu -> gpu_xcq -> nbins, gpu -> gpu_xcq -> npoints);
      fprintf(gpu->debugFile, " Repack XC data for GPU: %i, number of basis functions= %i, number of primitive functions= %i \n", gpu -> mpi_comm_rank, gpu -> gpu_xcq -> ntotbf, gpu -> gpu_xcq -> ntotpf);

      for(int i=0; i < gpu -> gpu_xcq -> npoints; i++){
      fprintf(gpu->debugFile, " Repack XC data: point= %i x= %f, y= %f, z= %f, sswt= %f, weight= %f, gatm= %i, dweight= %i, dweight_ssd= %i \n", i, gpu -> gpu_xcq -> gridx -> _hostData[i], gpu -> gpu_xcq -> gridy -> _hostData[i], gpu -> gpu_xcq -> gridz -> _hostData[i], gpu -> gpu_xcq -> sswt  -> _hostData[i], gpu -> gpu_xcq -> weight -> _hostData[i], gpu -> gpu_xcq -> gatm   -> _hostData[i], gpu -> gpu_xcq -> dweight -> _hostData[i], gpu -> gpu_xcq -> dweight_ssd -> _hostData[i]);
      }

      for(int i = 0; i < gpu -> gpu_xcq -> nbins; i++){
      for(int j = gpu -> gpu_xcq -> basf_locator -> _hostData[i]; j < gpu -> gpu_xcq -> basf_locator -> _hostData[i+1]; j++){
      for(int k = gpu -> gpu_xcq -> primf_locator -> _hostData[j]; k < gpu -> gpu_xcq -> primf_locator -> _hostData[j+1]; k++){
      fprintf(gpu->debugFile, "Repack XC data: bin= %i, bf location= %i, pf location= %i, bf index= %i, pf index= %i \n", i, j, k, gpu -> gpu_xcq -> basf -> _hostData[j], gpu -> gpu_xcq -> primf -> _hostData[k]);
      }
      }
      }*/
#endif

    // delete arrays from mgpu_xcq object
    SAFE_DELETE(mgpu_xcq->gridx);
    SAFE_DELETE(mgpu_xcq->gridy);
    SAFE_DELETE(mgpu_xcq->gridz);
    SAFE_DELETE(mgpu_xcq->sswt);
    SAFE_DELETE(mgpu_xcq->weight);
    SAFE_DELETE(mgpu_xcq->gatm);
    SAFE_DELETE(mgpu_xcq->dweight_ssd);
    SAFE_DELETE(mgpu_xcq->basf);
    SAFE_DELETE(mgpu_xcq->primf);
    SAFE_DELETE(mgpu_xcq->basf_locator);
    SAFE_DELETE(mgpu_xcq->primf_locator);
    SAFE_DELETE(mgpu_xcq->bin_locator);
}


//--------------------------------------------------------
// Methods passing gpu information to f90 side for printing
//--------------------------------------------------------
extern "C" void mgpu_get_device_info_(int *gpu_dev_id, int *gpu_dev_mem,
        int *gpu_num_proc, double *gpu_core_freq, char *gpu_dev_name, int *name_len,
        char *gpu_arch_name, int *arch_len, int *majorv, int *minorv, int *ierr)
{
    hipDeviceProp_t prop;
    int gpu_clockrate_khz;
    size_t device_mem;

    hipGetDeviceProperties(&prop, *gpu_dev_id);
    device_mem = (prop.totalGlobalMem / (1024 * 1024));
    *gpu_dev_mem = (int) device_mem;
    *gpu_num_proc = (int) (prop.multiProcessorCount);
    hipDeviceGetAttribute(&gpu_clockrate_khz, hipDeviceAttributeClockRate, *gpu_dev_id);
    *gpu_core_freq = (double) (gpu_clockrate_khz * 1e-6f);
    // Fortran-side buffers are character(len=256) and are not NUL-terminated
    strncpy(gpu_dev_name, prop.name, 256);
    *name_len = strnlen(prop.name, 256);
    strncpy(gpu_arch_name, prop.gcnArchName, 256);
    *arch_len = strnlen(prop.gcnArchName, 256);
    *majorv = prop.major;
    *minorv = prop.minor;
}


//--------------------------------------------------------
// Send times for printing
//--------------------------------------------------------
extern "C" void mgpu_get_2elb_time_(double* t_2elb) {
    *t_2elb = gpu->timer->t_2elb;
}


extern "C" void mgpu_get_xclb_time_(double *t_xclb) {
    *t_xclb = gpu->timer->t_xclb;
}

extern "C" void mgpu_get_xcrb_time_(double* t_xcrb, double* t_xcpg) {
    *t_xcrb = gpu->timer->t_xcrb;
    *t_xcpg = gpu->timer->t_xcpg;
}


#endif
