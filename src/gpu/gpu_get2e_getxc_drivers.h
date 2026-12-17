/*
   !---------------------------------------------------------------------!
   ! Created by Madu Manathunga on 04/07/2021                            !
   !                                                                     !
   ! Previous contributors: Yipu Miao                                    !
   !                                                                     !
   ! Copyright (C) 2020-2021 Merz lab                                    !
   ! Copyright (C) 2020-2021 Götz lab                                    !
   !                                                                     !
   ! This Source Code Form is subject to the terms of the Mozilla Public !
   ! License, v. 2.0. If a copy of the MPL was not distributed with this !
   ! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
   !_____________________________________________________________________!

   !---------------------------------------------------------------------!
   ! This source file contains preprocessable get2e and getxc C functions!
   ! that can be called from f90 subroutines.                            !
   !---------------------------------------------------------------------!
   */

#if !defined(OSHELL)
//-----------------------------------------------
//  DnC far field (QUICK_CFMM_OVERLAP): start the closed-shell 2-e kernels
//  and return at once (kernel launches are asynchronous), so the CPU can
//  compute the multipole far field while the GPU computes the near field.
//  gpu_get_cshell_eri_ then skips the launch and only waits, downloads and
//  adds the result (DownloadSum adds into o, so the far field already in o
//  is kept).
//-----------------------------------------------
static bool cshell_eri_launched = false;

extern "C" void gpu_launch_cshell_eri_()
{
    PRINTDEBUG("BEGIN TO LAUNCH ERI (CFMM overlap)");
    upload_sim_to_constant(gpu);
    get2e(gpu);
    cshell_eri_launched = true;
}
#endif

//-----------------------------------------------
//  core part, compute 2-e integrals
//-----------------------------------------------
#if defined(OSHELL)
extern "C" void gpu_get_oshell_eri_(bool *deltaO, QUICKDouble* o, QUICKDouble* ob)
#else
extern "C" void gpu_get_cshell_eri_(bool *deltaO, QUICKDouble* o)
#endif
{
    PRINTDEBUG("BEGIN TO RUN GET ERI");
    COMPACT_O_TRACE("gpu_get_cshell_eri_: entry");
#if defined(OSHELL)
    upload_sim_to_constant(gpu);
    COMPACT_O_TRACE("gpu_get_cshell_eri_: sim uploaded to constant memory");
    PRINTDEBUG("BEGIN TO RUN KERNEL");
    get_oshell_eri(gpu);
#else
    if (!cshell_eri_launched) {
        upload_sim_to_constant(gpu);
        COMPACT_O_TRACE("gpu_get_cshell_eri_: sim uploaded to constant memory");
        PRINTDEBUG("BEGIN TO RUN KERNEL");
        get2e(gpu);
    }
    cshell_eri_launched = false;
#endif

    COMPACT_O_TRACE("gpu_get_cshell_eri_: 2e kernel returned");
    PRINTDEBUG("COMPLETE KERNEL");

#if defined(USE_LEGACY_ATOMICS)
    gpu->gpu_calculated->oULL->Download();
    gpuMemsetAsync(gpu->gpu_calculated->oULL->_devData, 0, sizeof(QUICKULL) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            QUICKDouble val = ULLTODOUBLE(LOC2(gpu->gpu_calculated->oULL->_hostData, j, i, gpu->nbasis, gpu->nbasis))
                * ONEOVEROSCALE;
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis) = val;
            LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis) = val;
        }
    }

#  if defined(OSHELL)
    gpu->gpu_calculated->obULL->Download();
    gpuMemsetAsync(gpu->gpu_calculated->obULL->_devData, 0, sizeof(QUICKULL) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            QUICKDouble val = ULLTODOUBLE(LOC2(gpu->gpu_calculated->obULL->_hostData, j, i, gpu->nbasis, gpu->nbasis))
                * ONEOVEROSCALE;
            LOC2(gpu->gpu_calculated->ob->_hostData, i, j, gpu->nbasis, gpu->nbasis) = val;
            LOC2(gpu->gpu_calculated->ob->_hostData, j, i, gpu->nbasis, gpu->nbasis) = val;
        }
    }
#  endif
#else
    // O-compaction (see 9.14): gated to DnC+DENSDIIS+single-point, closed-shell
    // only (use_compact_o is never set true for an OSHELL build). In that case
    // gpu->gpu_calculated->o was never allocated (NULL) -- the dense symmetrize
    // and DownloadSum(o) below do not apply, since FOCK_ATOMIC_ADD_O already
    // writes oCompact symmetrically on-device. Just download the raw compact
    // buffer here; Fortran retrieves it via gpu_download_compact_o and folds it
    // into quick_qm_struct%o via GatherCompactO (dnc_scf_operator.f90).
    if (!gpu->gpu_sim.use_compact_o) {
    gpu->gpu_calculated->o->Download();
    gpuMemsetAsync(gpu->gpu_calculated->o->_devData, 0, sizeof(QUICKDouble) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis)
                = LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis);
        }
    }
    } else {
        COMPACT_O_TRACE("gpu_get_cshell_eri_: about to download oCompact");
        gpu->gpu_calculated->oCompact->Download();
        COMPACT_O_TRACE("gpu_get_cshell_eri_: oCompact downloaded");
    }
#  if defined(OSHELL)
    gpu->gpu_calculated->ob->Download();
    gpuMemsetAsync(gpu->gpu_calculated->ob->_devData, 0, sizeof(QUICKDouble) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            LOC2(gpu->gpu_calculated->ob->_hostData, i, j, gpu->nbasis, gpu->nbasis)
                = LOC2(gpu->gpu_calculated->ob->_hostData, j, i, gpu->nbasis, gpu->nbasis);
        }
    }
#  endif
#endif

    if (!gpu->gpu_sim.use_compact_o) {
        gpu->gpu_calculated->o->DownloadSum(o);
    }
#if defined(OSHELL)
    gpu->gpu_calculated->ob->DownloadSum(ob);
#endif

    PRINTDEBUG("DELETE TEMP VARIABLES");

    if (gpu->gpu_sim.method == HF) {
        // o is only conditionally owned now (gpu_upload_calculated_ allocates
        // it on the dense path but not the compact one), so it has to be
        // cleared here. Deleting without clearing
        // was safe only while every SCF cycle re-allocated it; with compact-O
        // active it leaves a dangling pointer that the next delete frees a
        // second time.
        delete gpu->gpu_calculated->o;
        gpu->gpu_calculated->o = NULL;
        gpu->gpu_sim.o = NULL;
        // Keep oCompact alive for Fortran's subsequent gpu_download_compact_o call.
        delete gpu->gpu_calculated->dense;
#if defined(USE_LEGACY_ATOMICS)
        delete gpu->gpu_calculated->oULL;
#  if defined(OSHELL)
        delete gpu->gpu_calculated->obULL;
#  endif
#endif
#if defined(OSHELL)
        delete gpu->gpu_calculated->ob;
        delete gpu->gpu_calculated->denseb;
#endif
    } else if (*deltaO != 0) {
        delete gpu->gpu_calculated->dense;
#if defined(OSHELL)
        delete gpu->gpu_calculated->denseb;
#endif
    }

    delete gpu->gpu_cutoff->cutMatrix;

    PRINTDEBUG("COMPLETE RUNNING GET2E");
}


#if defined(OSHELL)
extern "C" void gpu_get_oshell_eri_grad_(QUICKDouble* grad)
#else
extern "C" void gpu_get_cshell_eri_grad_(QUICKDouble* grad)
#endif
{
    PRINTDEBUG("BEGIN TO RUN GRAD");
    upload_sim_to_constant(gpu);
    PRINTDEBUG("BEGIN TO RUN KERNEL");

    if(gpu -> gpu_sim.is_oshell == true){
        get_oshell_eri_grad(gpu);
    }else{
        getGrad(gpu);
    }

#if defined(GPU_SPDF)
    if (gpu->maxL >= 3) {
        upload_sim_to_constant_ffff(gpu);

        if(gpu -> gpu_sim.is_oshell == true){
            get_oshell_eri_grad_ffff(gpu);
        }else{
            getGrad_ffff(gpu);
        }
    }
#endif

    PRINTDEBUG("COMPLETE KERNEL");

    if (gpu->gpu_sim.method == HF) {
#if defined(USE_LEGACY_ATOMICS)
        gpu -> gradULL -> Download();

        for (int i = 0; i < 3 * gpu->natom; i++) {
            gpu->grad->_hostData[i] = ULLTODOUBLE(gpu->gradULL->_hostData[i]) * ONEOVERGRADSCALE;
        }
#else
        gpu->grad->Download();
#endif
    } else {
        /* sync to wait for kernel completion for CPU-side timers */
        gpuDeviceSynchronize( );
    }

    if (gpu -> gpu_sim.method == HF) {
        gpu->grad->DownloadSum(grad);

        delete gpu->grad;
#if defined(USE_LEGACY_ATOMICS)
        delete gpu->gradULL;
#endif
        delete gpu->gpu_calculated->dense;

#if defined(OSHELL)
        delete gpu->gpu_calculated->denseb;
#endif
    }

    PRINTDEBUG("COMPLETE RUNNING GRAD");
}


#if defined(OSHELL)
extern "C" void gpu_get_oshell_xc_(QUICKDouble* Eelxc, QUICKDouble* aelec, QUICKDouble* belec, QUICKDouble *o, QUICKDouble *ob)
#else
extern "C" void gpu_get_cshell_xc_(QUICKDouble* Eelxc, QUICKDouble* aelec, QUICKDouble* belec, QUICKDouble *o)
#endif
{
    PRINTDEBUG("BEGIN TO RUN GETXC");

    gpu->DFT_calculated = new gpu_buffer_type<DFT_calculated_type>(1, 1);
#if defined(USE_LEGACY_ATOMICS)
    gpu->DFT_calculated->_hostData[0].Eelxc = DOUBLETOULL(*Eelxc * OSCALE);
    gpu->DFT_calculated->_hostData[0].aelec = DOUBLETOULL(*aelec * OSCALE);
    gpu->DFT_calculated->_hostData[0].belec = DOUBLETOULL(*belec * OSCALE);
#else
    gpu->DFT_calculated->_hostData[0].Eelxc = 0.0;
    gpu->DFT_calculated->_hostData[0].aelec = 0.0;
    gpu->DFT_calculated->_hostData[0].belec = 0.0;
#endif
    gpu->DFT_calculated->Upload();
    gpu->gpu_sim.DFT_calculated = gpu->DFT_calculated->_devData;

    upload_sim_to_constant_dft(gpu);
    PRINTDEBUG("BEGIN TO RUN KERNEL");

    getxc(gpu);

    gpu->DFT_calculated->Download();

#if defined(USE_LEGACY_ATOMICS)
    gpu->gpu_calculated->oULL->Download();
    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            QUICKDouble val = ULLTODOUBLE(LOC2(gpu->gpu_calculated->oULL->_hostData, j, i, gpu->nbasis, gpu->nbasis))
                * ONEOVEROSCALE;
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis) = val;
            LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis) = val;
        }
    }

#  if defined(OSHELL)
    gpu->gpu_calculated->obULL->Download();
    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            QUICKDouble val = ULLTODOUBLE(LOC2(gpu->gpu_calculated->obULL->_hostData, j, i, gpu->nbasis, gpu->nbasis))
                * ONEOVEROSCALE;
            LOC2(gpu->gpu_calculated->ob->_hostData, i, j, gpu->nbasis, gpu->nbasis) = val;
            LOC2(gpu->gpu_calculated->ob->_hostData, j, i, gpu->nbasis, gpu->nbasis) = val;
        }
    }
#  endif

    *Eelxc = ULLTODOUBLE(gpu->DFT_calculated -> _hostData[0].Eelxc) * ONEOVEROSCALE;
    *aelec = ULLTODOUBLE(gpu->DFT_calculated -> _hostData[0].aelec) * ONEOVEROSCALE;
    *belec = ULLTODOUBLE(gpu->DFT_calculated -> _hostData[0].belec) * ONEOVEROSCALE;
#else
    gpu->gpu_calculated->o->Download();

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis)
                = LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis);
        }
    }

#  if defined(OSHELL)
    gpu->gpu_calculated->ob->Download();
    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            LOC2(gpu->gpu_calculated->ob->_hostData, i, j,gpu->nbasis, gpu->nbasis)
                = LOC2(gpu->gpu_calculated->ob->_hostData, j, i, gpu->nbasis, gpu->nbasis);
        }
    }
#  endif

    *Eelxc = gpu->DFT_calculated->_hostData[0].Eelxc;
    *aelec = gpu->DFT_calculated->_hostData[0].aelec;
    *belec = gpu->DFT_calculated->_hostData[0].belec;
#endif

    gpu->gpu_calculated->o->DownloadSum(o);
#if defined(OSHELL)
    gpu->gpu_calculated->ob->DownloadSum(ob);
#endif

    PRINTDEBUG("DELETE TEMP VARIABLES");

    // Same conditional ownership as in gpu_get_cshell_eri_ above: clear the
    // pointer, do not just free it.
    delete gpu->gpu_calculated->o;
    gpu->gpu_calculated->o = NULL;
    gpu->gpu_sim.o = NULL;
    delete gpu->gpu_calculated->dense;
#if defined(OSHELL)
    delete gpu->gpu_calculated->ob;
    delete gpu->gpu_calculated->denseb;
#endif
#if defined(USE_LEGACY_ATOMICS)
    delete gpu->gpu_calculated->oULL;
#  if defined(OSHELL)
    delete gpu->gpu_calculated->obULL;
#  endif
#endif
}


#if defined(OSHELL)
extern "C" void gpu_get_oshell_xcgrad_(QUICKDouble *grad)
#else
extern "C" void gpu_get_cshell_xcgrad_(QUICKDouble *grad)
#endif
{
#if defined(CEW) && !defined(USE_LEGACY_ATOMICS)
    gpu->cew_grad = new gpu_buffer_type<QUICKDouble>(3 * gpu->natom);
#endif

    // calculate smem size
    gpu -> gpu_xcq -> smem_size = gpu->natom * 3 * sizeof(QUICKULL);

    upload_sim_to_constant_dft(gpu);

    memset(gpu->grad->_hostData, 0, gpu -> gpu_xcq -> smem_size);

    getxc_grad(gpu);
#if defined(USE_LEGACY_ATOMICS)
    gpu->gradULL->Download();

    for (int i = 0; i < 3 * gpu->natom; i++) {
        gpu->grad->_hostData[i] += ULLTODOUBLE(gpu->gradULL->_hostData[i]) * ONEOVERGRADSCALE;
    }
#else
    gpu->grad->Download();
#endif

    gpu->grad->DownloadSum(grad);

#if defined(CEW) && !defined(USE_LEGACY_ATOMICS)
    gpu->cew_grad->DownloadSum(grad);
    delete gpu->cew_grad;
#endif

    delete gpu->grad;
#if defined(USE_LEGACY_ATOMICS)
    delete gpu->gradULL;
#endif
    delete gpu->gpu_calculated->dense;

#if defined(OSHELL)
    delete gpu->gpu_calculated->denseb;
#endif
}


#if !defined(OSHELL)
extern "C" void gpu_get_oeprop_(QUICKDouble* esp_electronic)
{
    upload_sim_to_constant_oeprop(gpu);
    upload_para_to_const_oeprop();

    getOEPROP(gpu);

#if defined(USE_LEGACY_ATOMICS)
    gpu->gpu_calculated->esp_electronicULL->Download();
    gpuMemsetAsync(gpu->gpu_calculated->esp_electronicULL->_devData, 0, sizeof(QUICKULL) * gpu->nextpoint, 0);

    for (int i = 0; i < gpu->nextpoint; i++) {
        gpu->gpu_calculated->esp_electronic->_hostData[i]
            = ULLTODOUBLE(gpu->gpu_calculated->esp_electronicULL->_hostData[i]) * ONEOVEROSCALE;
    }
#else
    gpu->gpu_calculated->esp_electronic->Download();
    gpuMemsetAsync(gpu->gpu_calculated->esp_electronic->_devData, 0, sizeof(QUICKDouble) * gpu->nextpoint, 0);
#endif
    
    gpu->gpu_calculated->esp_electronic->DownloadSum(esp_electronic);
}


extern "C" void gpu_get_oei_(QUICKDouble* o)
{
    COMPACT_O_TRACE("gpu_get_oei_: entry");
    upload_sim_to_constant_oei(gpu);
    COMPACT_O_TRACE("gpu_get_oei_: sim uploaded to constant memory");
    upload_para_to_const_oei();
    COMPACT_O_TRACE("gpu_get_oei_: params uploaded to constant memory");

    getOEI(gpu);

    COMPACT_O_TRACE("gpu_get_oei_: OEI kernel returned");

    if (gpu->gpu_sim.use_compact_o) {
        // OEI_ATOMIC_ADD_O put Hcore's attraction term into the compact
        // per-fragment buffer rather than a dense (nbasis,nbasis) one, which
        // the compact path does not allocate.
        //
        // It still has to reach the caller's dense o. get1e caches that array
        // as oneElecO the moment this returns, and every later SCF cycle
        // restores Hcore from the cache rather than recomputing it, so an
        // attraction term left behind on the device would be missing from the
        // operator for the whole run.
        //
        // The device buffer is zeroed afterwards for the same reason the dense
        // branch below zeroes devData: the two-electron kernel accumulates
        // into this same buffer next, and would otherwise add on top of Hcore
        // and have it gathered a second time.
        //
        // The kernel wrote both triangles of each block, so nothing is
        // symmetrised here.
        //
        // The gather itself is left to GatherCompactO on the Fortran side,
        // which get1e calls straight after this returns. That is not laziness:
        // a basis pair shared by several fragments is written to every one of
        // their blocks with the SAME value, so the blocks must be read back by
        // assignment and not by summation, or every shared element is counted
        // once per fragment that holds it. GatherCompactO already does exactly
        // that, and is the routine the two-electron path has been using.
        COMPACT_O_TRACE("gpu_get_oei_: about to download oCompact");
        gpu->gpu_calculated->oCompact->Download();
        COMPACT_O_TRACE("gpu_get_oei_: oCompact downloaded");

        gpuMemsetAsync(gpu->gpu_calculated->oCompact->_devData, 0,
                sizeof(QUICKDouble) * (size_t) gpu->gpu_sim.fragOCompactSize, 0);
        COMPACT_O_TRACE("gpu_get_oei_: oCompact zeroed, returning");

        return;
    }

#if defined(USE_LEGACY_ATOMICS)
    gpu->gpu_calculated->oULL->Download();
    gpuMemsetAsync(gpu->gpu_calculated->oULL->_devData, 0, sizeof(QUICKULL) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            QUICKDouble val = ULLTODOUBLE(LOC2(gpu->gpu_calculated->oULL->_hostData, j, i, gpu->nbasis, gpu->nbasis))
                * ONEOVEROSCALE;
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis) = val;
            LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis) = val;
        }
    }
#else
    gpu->gpu_calculated->o->Download();
    gpuMemsetAsync(gpu->gpu_calculated->o->_devData, 0, sizeof(QUICKDouble) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis)
                = LOC2(gpu->gpu_calculated->o->_hostData,j,i,gpu->nbasis, gpu->nbasis);
        }
    }
#endif

    gpu->gpu_calculated->o->DownloadSum(o);
}


extern "C" void gpu_get_oei_grad_(QUICKDouble* grad, QUICKDouble* ptchg_grad)
{
    // upload point charge grad vector
    if (gpu->nextatom > 0) {
        gpu->ptchg_grad = new gpu_buffer_type<QUICKDouble>(3 * gpu->nextatom);

#if defined(USE_LEGACY_ATOMICS)
        gpu->ptchg_gradULL = new gpu_buffer_type<QUICKULL>(3 * gpu->nextatom);
        gpu->ptchg_gradULL->Upload();
        gpu->gpu_sim.ptchg_gradULL = gpu->ptchg_gradULL->_devData;
        gpu->ptchg_grad->DeleteGPU();
#else
        gpu->ptchg_grad->Upload();
        gpu->gpu_sim.ptchg_grad =  gpu->ptchg_grad->_devData;
#endif
    }

    upload_sim_to_constant_oei(gpu);

    get_oei_grad(gpu);

    // download gradients
#if defined(USE_LEGACY_ATOMICS)
    gpu->gradULL->Download();
    gpuMemsetAsync(gpu->gradULL->_devData, 0, sizeof(QUICKULL) * 3 * gpu->natom, 0);

    for (int i = 0; i < 3 * gpu->natom; i++) {
        gpu->grad->_hostData[i] = ULLTODOUBLE(gpu->gradULL->_hostData[i]) * ONEOVERGRADSCALE;
    }
#else
    gpu->grad->Download();
    gpuMemsetAsync(gpu->grad->_devData, 0, sizeof(QUICKDouble) * 3 * gpu->natom, 0);
#endif

    gpu->grad->DownloadSum(grad);

    /*    for(int i=0; i<3*gpu->natom; ++i){
          printf("grad: %d %f %f \n", i, grad[i], gpu->grad->_hostData[i]);

          }
          */
    // download point charge gradients
    if (gpu -> nextatom > 0) {
#if defined(USE_LEGACY_ATOMICS)
        gpu->ptchg_gradULL->Download();
        gpuMemsetAsync(gpu->ptchg_gradULL->_devData, 0, sizeof(QUICKULL) * 3 * gpu->nextatom, 0);

        for (int i = 0; i < 3 * gpu->nextatom; i++) {
            gpu->ptchg_grad->_hostData[i] = ULLTODOUBLE(gpu->ptchg_gradULL->_hostData[i]) * ONEOVERGRADSCALE;
        }
#else
        gpu->ptchg_grad->Download();
        gpuMemsetAsync(gpu->ptchg_grad->_devData, 0, sizeof(QUICKDouble) * 3 * gpu->nextatom, 0);
#endif

        /*      for(int i=0; i<3*gpu->nextatom; ++i){
                printf("ptchg_grad: %d %f \n", i, gpu->ptchg_grad->_hostData[i]);
                }
                */
        gpu->ptchg_grad->DownloadSum(ptchg_grad);
    }

    // ptchg_grad is no longer needed. reclaim the memory.
    if (gpu->nextatom > 0
#if defined(CEW)
            && !gpu->gpu_sim.use_cew
#endif
    ) {
        SAFE_DELETE(gpu->ptchg_grad);
#if defined(USE_LEGACY_ATOMICS)
        SAFE_DELETE(gpu->ptchg_gradULL);
#endif
    }
}


#if defined(CEW)
extern "C" void gpu_get_lri_(QUICKDouble* o)
{
    //    gpu -> gpu_calculated -> o        =   new gpu_buffer_type<QUICKDouble>(gpu->nbasis, gpu->nbasis);

    //#if defined(LEGACY_ATOMIC_ADD)
    //    gpu -> gpu_calculated -> o        ->  DeleteGPU();
    //    gpu -> gpu_calculated -> oULL     =   new gpu_buffer_type<QUICKULL>(gpu->nbasis, gpu->nbasis);
    //    gpu -> gpu_calculated -> oULL     -> Upload();
    //    gpu -> gpu_sim.oULL              =  gpu -> gpu_calculated -> oULL -> _devData;
    /*#else
      gpu -> gpu_calculated -> o     -> Upload();
      gpu -> gpu_sim.o = gpu -> gpu_calculated -> o -> _devData;
#endif
*/

    upload_sim_to_constant_lri(gpu);

    upload_para_to_const_lri();

    get_lri(gpu);

    //compute xc quad potential
    upload_sim_to_constant_dft(gpu);
    getcew_quad(gpu);

#if defined(USE_LEGACY_ATOMICS)
    gpu->gpu_calculated->oULL->Download();
    gpuMemsetAsync(gpu->gpu_calculated->oULL->_devData, 0, sizeof(QUICKULL) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            QUICKDouble val = ULLTODOUBLE(LOC2(gpu->gpu_calculated->oULL->_hostData, j, i, gpu->nbasis, gpu->nbasis))
                * ONEOVEROSCALE;
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis) = val;
            LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis) = val;
        }
    }
#else
    gpu->gpu_calculated->o->Download();
    gpuMemsetAsync(gpu->gpu_calculated->o->_devData, 0, sizeof(QUICKDouble) * gpu->nbasis * gpu->nbasis, 0);

    for (int i = 0; i < gpu->nbasis; i++) {
        for (int j = i; j < gpu->nbasis; j++) {
            LOC2(gpu->gpu_calculated->o->_hostData, i, j, gpu->nbasis, gpu->nbasis)
                = LOC2(gpu->gpu_calculated->o->_hostData, j, i, gpu->nbasis, gpu->nbasis);
        }
    }
#endif

    /*    int idxf90=0;
          for (int i = 0; i< gpu->nbasis; i++) {
          for (int j = i; j< gpu->nbasis; j++) {
          printf("OEI host O: %d %d %f %f \n", i, j, LOC2(gpu->gpu_calculated->o->_hostData,i,j,gpu->nbasis, gpu->nbasis), o[idxf90++]);
          }
          }
          */
    gpu -> gpu_calculated -> o    -> DownloadSum(o);

    //    SAFE_DELETE(gpu -> gpu_calculated -> o);

    //#if defined(LEGACY_ATOMIC_ADD)
    //    SAFE_DELETE(gpu -> gpu_calculated -> oULL);
    //#endif
}


extern "C" void gpu_get_lri_grad_(QUICKDouble* grad, QUICKDouble* ptchg_grad)
{
    upload_sim_to_constant_lri(gpu);

    upload_para_to_const_lri();

    get_lri_grad(gpu);

    // download gradients
#if defined(USE_LEGACY_ATOMICS)
    gpu->gradULL->Download();
    gpuMemsetAsync(gpu->gradULL->_devData, 0, sizeof(QUICKULL) * 3 * gpu->natom, 0);
    for (int i = 0; i < 3 * gpu->natom; i++) {
        gpu->grad->_hostData[i] = ULLTODOUBLE(gpu->gradULL->_hostData[i]) * ONEOVERGRADSCALE;
    }
#else
    gpu->grad->Download();
    gpuMemsetAsync(gpu->grad->_devData, 0, sizeof(QUICKDouble) * 3 * gpu->natom, 0);
#endif

    gpu->grad->DownloadSum(grad);

    /*    for(int i=0; i<3*gpu->natom; ++i){
          printf("grad: %d %f %f \n", i, grad[i], gpu->grad->_hostData[i]);

          }
          */
    // download point charge gradients
    if (gpu->nextatom > 0) {
#if defined(USE_LEGACY_ATOMICS)
        gpu->ptchg_gradULL->Download();

        for (int i = 0; i < 3 * gpu->nextatom; i++) {
            gpu->ptchg_grad->_hostData[i] = ULLTODOUBLE(gpu->ptchg_gradULL->_hostData[i]) * ONEOVERGRADSCALE;
        }
#else
        gpu->ptchg_grad->Download();
#endif

        /*      for(int i=0; i<3*gpu->nextatom; ++i){
                printf("ptchg_grad: %d %f \n", i, gpu->ptchg_grad->_hostData[i]);
                }
                */
        gpu->ptchg_grad->DownloadSum(ptchg_grad);
    }

    // ptchg_grad is no longer needed. reclaim the memory.
    if (gpu->nextatom > 0) {
        SAFE_DELETE(gpu->ptchg_grad);
#if defined(USE_LEGACY_ATOMICS)
        SAFE_DELETE(gpu->ptchg_gradULL);
#endif
    }
}


extern "C" void gpu_getcew_grad_quad_(QUICKDouble* grad)
{
#if defined(USE_LEGACY_ATOMICS)
    memset(gpu->grad->_hostData, 0, sizeof(QUICKDouble) * 3 * gpu->natom);
#else
    gpu->cew_grad = new gpu_buffer_type<QUICKDouble>(3 * gpu->natom);
#endif

    // calculate smem size
    gpu->gpu_xcq->smem_size =  sizeof(QUICKULL) * gpu->natom * 3;

    //compute xc quad potential
    upload_sim_to_constant_dft(gpu);

    getcew_quad_grad(gpu);

    // download gradients
#if defined(USE_LEGACY_ATOMICS)
    gpu->gradULL->Download();
    gpuMemsetAsync(gpu->gradULL->_devData, 0, sizeof(QUICKULL) * 3 * gpu->natom, 0);

    for (int i = 0; i < 3 * gpu->natom; i++) {
        // make sure to add rather than assign. we already computed one part of the cew
        // gradients on host asynchronously.
        gpu->grad->_hostData[i] += ULLTODOUBLE(gpu->gradULL->_hostData[i]) * ONEOVERGRADSCALE;
    }
#else
    gpu->grad->Download();
    gpuMemsetAsync(gpu->grad->_devData, 0, sizeof(QUICKDouble) * 3 * gpu->natom, 0);
#endif

    gpu->grad->DownloadSum(grad);

#if !defined(USE_LEGACY_ATOMICS)
    gpu->cew_grad->DownloadSum(grad);
    SAFE_DELETE(gpu->cew_grad);
#endif
}
#endif
#endif
