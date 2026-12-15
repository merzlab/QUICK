#include "util.fh"

  subroutine scf_operatordc(deltaO)
  !-------------------------------------------------------
  !  The purpose of this subroutine is to form the operator matrix
  !  for a full Hartree-Fock/DFT calculation, i.e. the Fock matrix.  The
  !  Fock matrix is as follows:  O(I,J) =  F(I,J) = KE(I,J) + IJ attraction
  !  to each atom + repulsion_prim
  !  with each possible basis  - 1/2 exchange with each
  !  possible basis. Note that the Fock matrix is symmetric.
  !  This code now also does all the HF energy calculation. Ed.
  !-------------------------------------------------------
     use quick_calculated_module, only: quick_qm_struct
     use quick_method_module, only: quick_method
     use quick_scratch_module, only: quick_scratch
     use quick_basis_module, only: nbasis, jshell, cutmatrix, dense_prim_tables
#if defined(MPIV)
     use quick_basis_module, only: mpi_jshelln, mpi_jshell
#endif
     use quick_timer_module, only: timer_begin, timer_end, timer_cumer
     use quick_cutoff_module, only: cshell_density_cutoff
     use quick_dnc_screen_module, only: scr_on, scr_update, scr_check, screen_check_on
     use quick_eri_cshell_module, only: getCshellEriDC, getCshellEriEnergy, getCshellEriDCPairs
     use quick_oei_module, only:get1eEnergy,get1e
     use quick_shellpair_module, only: quick_spl
     use quick_dnc_pattern_module, only: patP, patF, dnc_patterns_setup, dnc_pattern_find
     use quick_files_module, only: iOutFile
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     use quick_divcon_module, only: GPUUseCompactO, GPUCompactOBuf, GPUFragOffset
#endif

#if defined(MPIV)
     use quick_mpi_module, only: bMPI, master, quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
     use mpi
#else
     use quick_mpi_module, only: master
#endif

     implicit none
  !   double precision oneElecO(nbasis,nbasis)
     logical :: deltaO
     logical :: cfmm_prod = .false.
     integer(kind=8) :: cfmm_nq0 = 0
     ! far field already added this cycle (QUICK_CFMM_OVERLAP), and its time
     logical :: cfmm_far_done = .false.
     double precision :: cfmm_tfar = 0.0d0
     integer II,JJ,KK,LL,NBI1,NBI2,NBJ1,NBJ2,NBK1,NBK2,NBL1,NBL2, I, J
     common /hrrstore/II,JJ,KK,LL,NBI1,NBI2,NBJ1,NBJ2,NBK1,NBK2,NBL1,NBL2
     double precision tst, te, tred
#ifdef MPIV
     integer ierror
     double precision :: Eelsum, Excsum, aelec, belec

     quick_scratch%osum=0.0d0
     Eelsum=0.0d0
     Excsum=0.0d0
     aelec=0.0d0
     belec=0.0d0
#endif

     quick_qm_struct%o = 0.0d0
     quick_qm_struct%Eel=0.0d0

  !-----------------------------------------------------------------
  !  Step 1. evaluate 1e integrals
  !-----------------------------------------------------------------

  !  if only calculate operation difference
     if (deltaO) then
  !     save density matrix
        quick_qm_struct%denseSave(:,:) = quick_qm_struct%dense(:,:)
        quick_qm_struct%dense=quick_qm_struct%dense-quick_qm_struct%denseOld

        ! FIX: restore oSave on master only under MPI. quick_qm_struct%o was
        ! already zeroed above (every rank); each rank then accumulates only
        ! its own partial slice of the fresh two-electron contributions
        ! (get1e/gpu_get_cshell_eri below), and the MPI_REDUCE(SUM) further
        ! down sums every rank's O together. Restoring the complete oSave on
        ! EVERY rank here (as a non-MPI build correctly does, since it has
        ! only one rank) made that reduce sum nranks copies of oSave instead
        ! of one -- the operator (and total energy) was growing by ~nranks
        ! every cycle once this deltaO path activates (jscf>=ncyc, default
        ! cycle 3), which is exactly the ~4x-per-cycle blowup measured on a
        ! 4-rank job. Restoring it on master only, and leaving non-master
        ! ranks at the zero set above, makes the reduce sum oSave exactly
        ! once (from master) plus every rank's own fresh partial delta --
        ! matching the non-MPI/single-rank result.
#if defined(MPIV)
        if (bMPI .and. .not.master) then
           ! leave quick_qm_struct%o at the zero set above
        else
#endif
        if(quick_method%dft) then
          quick_qm_struct%o = quick_qm_struct%oSave-quick_qm_struct%oxc
        else
          quick_qm_struct%o(:,:) = quick_qm_struct%oSave(:,:)
        endif
#if defined(MPIV)
        endif
#endif
     endif

  !  Delta density matrix cutoff
     ! Pair-list screening data: on the DnC patterns when scr_on, else the
     ! dense cutmatrix. QUICK_SCREEN_CHECK keeps both and compares them.
     if (scr_on) then
        call scr_update(quick_qm_struct%dense)
        ! the dense cutmatrix exists only for the check modes that keep the
        ! old tables (QUICK_SCREEN_CHECK, QUICK_PAIR_ERI_CHECK, ...); keep
        ! it current for them, and compare when asked
        if (allocated(cutmatrix)) then
           call cshell_density_cutoff
           if (screen_check_on()) call scr_check(iOutFile)
        endif
     else
        call cshell_density_cutoff
     endif

#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif


#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     if (quick_method%bGPU) then

        if (quick_method%DivCon .and. quick_method%densdiis .and. &
            .not.quick_method%dcmp2only .and. .not.quick_method%MP2 .and. &
            .not.quick_method%grad .and. .not.quick_method%opt .and. &
            .not.quick_method%freq .and. master) then
           write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point]: uploading dense O+P(density) to &
              &GPU this iteration, nbasis=",i0,", ~",f10.3," GB each (~",f10.3," GB combined)")') &
              nbasis, dble(nbasis)*dble(nbasis)*8.0d0/1024.0d0**3, &
              2.0d0*dble(nbasis)*dble(nbasis)*8.0d0/1024.0d0**3
           call flush(iOutfile)
        endif

        call gpu_upload_calculated(quick_qm_struct%o,quick_qm_struct%co, &
        quick_qm_struct%vec,quick_qm_struct%dense)
        call gpu_upload_cutoff(cutmatrix,quick_method%integralCutoff,quick_method%primLimit,quick_method%DMCutoff, &
                                quick_method%coreIntegralCutoff)

     endif
#endif

     call get1e(deltaO)

     if(quick_method%printEnergy) call get1eEnergy(deltaO)

!write(*,*) "1e energy:", quick_qm_struct%Eel

!     if (quick_method%nodirect) then
!#ifdef CUDA
!        call gpu_addint(quick_qm_struct%o, intindex, intFileName)
!#else
!#ifndef MPI
!        call addInt
!#endif
!#endif
!     else
  !-----------------------------------------------------------------
  ! Step 2. evaluate 2e integrals
  !-----------------------------------------------------------------
  !
  ! The previous two terms are the one electron part of the Fock matrix.
  ! The next two terms define the two electron part.
  !-----------------------------------------------------------------
  !  Start the timer for 2e-integrals
     RECORD_TIME(timer_begin%T2e)

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
        if (quick_method%bGPU) then
           ! QUICK_CFMM: the GPU kernels skip the far quartets (atom-pair
           ! near mask) and the far-field J is added on the CPU afterwards
           call dnc_cfmm_begin()
           call dnc_cfmm_gpu_mask(.true.)
           ! QUICK_CFMM_OVERLAP=1: start the GPU kernels, add the CPU far
           ! field into o while they run, then wait for the GPU result
           ! (gpu_get_cshell_eri adds it into o and does not launch again)
           if (dnc_cfmm_overlap()) then
              call gpu_launch_cshell_eri()
              call dnc_cfmm_far()
           endif
           call gpu_get_cshell_eri(deltaO, quick_qm_struct%o)

           ! O-compaction (9.14): when active, gpu_get_cshell_eri just
           ! downloaded the compact per-fragment-block O buffer on the C++
           ! side (gpu->gpu_calculated->oCompact) instead of folding a dense
           ! O into quick_qm_struct%o. Retrieve it and scatter+fold it in
           ! here. GPUUseCompactO reflects the actual per-build outcome
           ! (inidivcon.f90), not just the upload request, so this is a
           ! no-op dense-O build/open-shell/legacy-atomics.
           if (quick_method%DivCon .and. quick_method%densdiis .and. &
               .not.quick_method%dcmp2only .and. .not.quick_method%MP2 .and. &
               .not.quick_method%grad .and. .not.quick_method%opt .and. &
               .not.quick_method%freq .and. GPUUseCompactO) then
              call gpu_download_compact_o(GPUCompactOBuf)
              call gpu_release_compact_o()
              call GatherCompactO(GPUCompactOBuf, GPUFragOffset)
           endif

           ! QUICK_CFMM: skip off again; the far-field J goes into the dense
           ! Fock matrix after the compact-O fold above
           call dnc_cfmm_gpu_mask(.false.)
           call dnc_cfmm_end()
        else
#endif
  !  Schwartz cutoff is implemented here. (ab|cd)**2<=(ab|ab)*(cd|cd)
  !  Reference: Strout DL and Scuseria JCP 102(1995),8448.

#if defined MPIV && !defined CUDA_MPIV && !defined HIP_MPIV
  !  Every nodes will take about jshell/nodes shells integrals such as 1 water,
  !  which has
  !  4 jshell, and 2 nodes will take 2 jshell respectively.
     if(bMPI) then
        if (quick_spl%npair > 0) then
           ! pair-list build, bra pairs dealt round-robin over the ranks;
           ! the far field (QUICK_CFMM): each rank adds that of its own atoms
           ! (dnc_cfmm_end), summed with the Fock matrix afterwards
           call dnc_cfmm_begin()
           call getCshellEriDCPairs(quick_comm_rank+1, quick_comm_size)
           call dnc_cfmm_end()
        else
           if (.not. dense_prim_tables) then
              call PrtErr(iOutFile, 'DnC Fock build: empty shell-pair list and no dense tables')
              call quick_exit(iOutFile, 1)
           endif
           do i=1,mpi_jshelln(quick_comm_rank)
              ii=mpi_jshell(quick_comm_rank,i)
              call getCshellEriDC(II)
           enddo
        endif
     else
        call dnc_two_electron_serial()
     endif
#else
        call dnc_two_electron_serial()
#endif

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
        endif
#endif
 !    endif

  !  Remember the operator is symmetric
     call copySym(quick_qm_struct%o,nbasis)

  !  recover density if calculate difference
     if (deltaO) quick_qm_struct%dense(:,:) = quick_qm_struct%denseSave(:,:)

  !  Give the energy, E=1/2*sigma[i,j](Pij*(Fji+Hcoreji))
  if(quick_method%printEnergy) call getCshellEriEnergy

!write(*,*) "2e Energy added", quick_qm_struct%Eel


#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif

  !  Terminate the timer for 2e-integrals
     RECORD_TIME(timer_end%T2e)

  !  add the time to cumer
     timer_cumer%T2e=timer_cumer%T2e+timer_end%T2e-timer_begin%T2e

  !-----------------------------------------------------------------
  !  Step 3. If DFT, evaluate the exchange/correlation contribution
  !          to the operator
  !-----------------------------------------------------------------

#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif

     if (quick_method%DFT) then

  !  Start the timer for exchange correlation calculation
        RECORD_TIME(timer_begin%TEx)

  !  Calculate exchange correlation contribution & add to operator
!        call get_xc(deltaO)

  !  Remember the operator is symmetric
        call copySym(quick_qm_struct%o,nbasis)

#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif

  !  Stop the exchange correlation timer
        RECORD_TIME(timer_end%TEx)

  !  Add time total time
        timer_cumer%TEx=timer_cumer%TEx+timer_end%TEx-timer_begin%TEx
     endif

#ifdef MPIV
  !  MPI reduction operations

     call MPI_BARRIER(quick_comm,quick_mpi_error)

     RECORD_TIME(timer_begin%TEred)

     if (quick_method%DFT) then
     call MPI_REDUCE(quick_qm_struct%Exc, Excsum, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     call MPI_REDUCE(quick_qm_struct%aelec, aelec, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     call MPI_REDUCE(quick_qm_struct%belec, belec, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     !call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%Exc, Excsum, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
     !call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%aelec, aelec, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
     !call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%belec, belec, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)

     if(master) then
       quick_qm_struct%Exc = Excsum
       quick_qm_struct%aelec  = aelec
       quick_qm_struct%belec  = belec
     endif
     endif

     !call MPI_REDUCE(quick_qm_struct%o, quick_scratch%osum, nbasis*nbasis, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     !call MPI_REDUCE(quick_qm_struct%Eel, Eelsum, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%o, nbasis*nbasis, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
     call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%Eel, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
     !if(master) then
     !  quick_qm_struct%o(:,:) = quick_scratch%osum(:,:)
     !  quick_qm_struct%Eel    = Eelsum
     !endif

     ! FIX: broadcast the fully-combined operator to every rank. Without
     ! this, only master ever holds the true, complete Fock matrix after
     ! the reduce above -- non-master ranks keep just their own GPU/MPI
     ! partition slice. oSave (saved below) is used by the deltaO
     ! acceleration path to restore O at the top of the *next* cycle
     ! (quick_qm_struct%o(:,:) = quick_qm_struct%oSave(:,:) above), which
     ! only gives the correct result if oSave holds the complete previous
     ! Fock matrix on every rank -- exactly as it naturally does on a
     ! single-GPU/non-MPI build. Without the broadcast, every rank's oSave
     ! held only that rank's own small partial slice, so the next cycle's
     ! deltaO restore + fresh per-rank delta build effectively double-counted
     ! each rank's own contribution once reduced, which is the root cause of
     ! the ~2x operator-trace divergence between GPU+MPI DnC and single-GPU.
     !call MPI_BCAST(quick_qm_struct%o, nbasis*nbasis, mpi_double_precision, 0, quick_comm, quick_mpi_error)

     RECORD_TIME(timer_end%TEred)
     timer_cumer%TEred=timer_cumer%TEred+timer_end%TEred-timer_begin%TEred

#endif

     ! Save the fully-combined operator for the deltaO acceleration path's
     ! restore at the top of the next cycle. On an MPI build this is now
     ! the broadcast value above (correct on every rank); on a non-MPI
     ! build quick_qm_struct%o is already the complete Fock matrix, so this
     ! is unchanged from before.
     quick_qm_struct%oSave(:,:) = quick_qm_struct%o(:,:)

  return

  contains

  !-----------------------------------------------------------------
  ! Two-electron part of the DnC Fock build on one process: over the
  ! shell-pair list when it exists (built for DnC by the master), else
  ! the four loops over shells. With QUICK_PAIR_ERI_CHECK set in the
  ! environment, the four-loop result is computed as well and the
  ! largest difference printed, for validating the pair-list path.
  !-----------------------------------------------------------------
  subroutine dnc_two_electron_serial()
     integer :: ish_first, stat
     double precision :: t0, t1, t2
     double precision, allocatable :: obefore(:,:), oref(:,:)
     character(len=8) :: env
     logical :: check

     if (quick_spl%npair == 0) then
        if (.not. dense_prim_tables) then
           call PrtErr(iOutFile, 'DnC Fock build: empty shell-pair list and no dense tables')
           call quick_exit(iOutFile, 1)
        endif
        do ish_first = 1, jshell
           call getCshellEriDC(ish_first)
        enddo
        return
     endif

     call dnc_cfmm_check()

     call get_environment_variable('QUICK_PAIR_ERI_CHECK', env, status=stat)
     check = (stat == 0 .or. stat == -1)
     if (check) then
        allocate(obefore(nbasis,nbasis), oref(nbasis,nbasis))
        obefore = quick_qm_struct%o
        call cpu_time(t0)
        do ish_first = 1, jshell
           call getCshellEriDC(ish_first)
        enddo
        call cpu_time(t1)
        oref = quick_qm_struct%o
        quick_qm_struct%o = obefore
     endif

     call dnc_cfmm_begin()
     call dnc_screen_stats_begin()
     call getCshellEriDCPairs(1, 1)
     call dnc_screen_stats_end()
     call dnc_cfmm_end()

     if (check) then
        call cpu_time(t2)
        write(iOutFile,'(" PAIR ERI CHECK: max |F(pair list) - F(shell loops)| = ",es10.3, &
             &"   max |F| = ",es10.3,"   cpu s: shell loops ",f9.2,", pair list ",f9.2)') &
             maxval(abs(quick_qm_struct%o - oref)), maxval(abs(oref)), t1-t0, t2-t1
        deallocate(obefore, oref)
     endif
  end subroutine dnc_two_electron_serial


  !-----------------------------------------------------------------
  ! QUICK_CFMM (stage 3): far quartets are skipped in the real Fock
  ! build and their Coulomb part is added from the multipole far field.
  ! With the exchange safety on (default), a far quartet has no exchange
  ! because P is exactly zero between its atom groups; the largest |P|
  ! outside the density pattern is reported every cycle to confirm it.
  !-----------------------------------------------------------------
  ! QUICK_SCREEN_STATS: count what the pair-list loop visits and computes
  subroutine dnc_screen_stats_begin()
     use quick_dnc_screen_module, only: scr_stats, scr_n_visit, scr_n_schwarz, scr_n_comp, &
          scr_n_jonly, scr_n_konly, scr_n_both
     integer :: stat
     call get_environment_variable('QUICK_SCREEN_STATS', status=stat)
     scr_stats = (stat == 0 .or. stat == -1)
     scr_n_visit = 0; scr_n_schwarz = 0; scr_n_comp = 0
     scr_n_jonly = 0; scr_n_konly = 0; scr_n_both = 0
  end subroutine dnc_screen_stats_begin


  subroutine dnc_screen_stats_end()
     use quick_dnc_screen_module, only: scr_stats, scr_n_visit, scr_n_schwarz, scr_n_comp, &
          scr_n_jonly, scr_n_konly, scr_n_both
     if (.not. scr_stats) return
     write(iOutFile,'(" SCREEN STATS: kets visited ",i0,", pass Schwarz ",i0,", computed ",i0, &
          &" (Coulomb only ",i0,", exchange only ",i0,", both ",i0,")")') &
          scr_n_visit, scr_n_schwarz, scr_n_comp, scr_n_jonly, scr_n_konly, scr_n_both
  end subroutine dnc_screen_stats_end


  subroutine dnc_cfmm_begin()
     use quick_cfmm_module, only: cfmm_setup, cfmm_report_setup, cfmm_filter, cfmm_nquart, cfmm_ready, cfmm_stats_reset
     integer :: stat, ierr
     logical, save :: reported = .false., noted_off = .false.

     ! on with the input keyword CFMM (read once, broadcast to every MPI
     ! rank) or, for compatibility, the environment variable QUICK_CFMM
     call get_environment_variable('QUICK_CFMM', status=stat)
     cfmm_prod = quick_method%cfmm .or. (stat == 0 .or. stat == -1)
     if (.not. cfmm_prod) return
     ! CFMM serves closed-shell DnC HF single-point energies, built on the
     ! shell-pair list. Without the list (e.g. geometry optimizations), or
     ! with gradients/frequencies (computed from exact integrals), it is off.
     if (quick_spl%npair == 0 .or. quick_method%grad .or. quick_method%opt .or. quick_method%freq) then
        if (master .and. .not. noted_off) write(iOutFile,'(" CFMM: not used in this job (it serves", &
             &" divide and conquer HF single-point energies); exact integrals throughout")')
        noted_off = .true.
        cfmm_prod = .false.
        return
     endif
     ierr = 0
     call cfmm_setup(ierr)
     if (ierr /= 0) then
        call PrtErr(iOutFile, 'CFMM: setup failed (the order CFMM_L / QUICK_CFMM_L must be 0..20; or no spherical basis, CFMM_SPH)')
        call quick_exit(iOutFile, 1)
     endif
     if (.not. reported) then
        if (master) call cfmm_report_setup(iOutFile)
        if (master) call dump_subsystems()
        reported = .true.
     endif
     cfmm_nq0 = cfmm_nquart
     cfmm_filter = .true.
     call cfmm_stats_reset()
  end subroutine dnc_cfmm_begin

  ! diagnostic, with QUICK_CFMM_DUMP=1 (next to the CFMM dump files):
  ! cfmm_dnc.dat, one line per subsystem: k, number of atoms, then the
  ! atoms, core atoms given as negative numbers
  subroutine dump_subsystems()
     use quick_divcon_module, only: np, dcsub, dcsubn, dccore, dccoren
     integer :: st, k, i, a, u
     character(len=16) :: s
     call get_environment_variable('QUICK_CFMM_DUMP', s, status=st)
     if (st /= 0 .or. len_trim(s) == 0 .or. trim(s) == '0') return
     open(newunit=u, file='cfmm_dnc.dat', status='replace')
     do k = 1, np
        write(u,'(i8,i8)', advance='no') k, dcsubn(k)
        do i = 1, dcsubn(k)
           a = dcsub(k,i)
           if (any(dccore(k,1:dccoren(k)) == a)) a = -a
           write(u,'(i8)', advance='no') a
        enddo
        write(u,*)
     enddo
     close(u)
  end subroutine dump_subsystems


  subroutine dnc_cfmm_end()
     use quick_cfmm_module, only: cfmm_jfar, cfmm_filter, cfmm_nquart, cfmm_lmax, cfmm_pout, &
          cfmm_nint_node, cfmm_nint_atom, cfmm_ladapt, cfmm_nterm, cfmm_cost_full, cfmm_cost_used, cfmm_stats_print, &
          cfmm_stats, cfmm_st_n, cfmm_st_kb, cfmm_st_kmax
     use iso_fortran_env, only: int64
     double precision :: t0, t1
     integer, save :: ncall = 0
     integer :: stat, pcheck
     character(len=16) :: sval

     integer(kind=8) :: nq, nqsum
     character(len=24) :: cnq, cpout
#ifdef MPIV
     integer :: ierr
     integer(int64) :: stn(6)
     double precision :: stkb(2), stkm(2)
#endif

     if (.not. cfmm_prod) return
     cfmm_filter = .false.
     nq = cfmm_nquart - cfmm_nq0
     nqsum = nq
#if defined MPIV && !defined CUDA_MPIV && !defined HIP_MPIV
     ! each rank computed its share of the exact quartets
     if (bMPI) call MPI_REDUCE(nq, nqsum, 1, MPI_INTEGER8, MPI_SUM, 0, quick_comm, ierr)
     ! QUICK_CFMM_STATS: totals over the ranks (counters are reset each cycle)
     if (bMPI .and. cfmm_stats) then
        call MPI_REDUCE(cfmm_st_n, stn, 6, MPI_INTEGER8, MPI_SUM, 0, quick_comm, ierr)
        call MPI_REDUCE(cfmm_st_kb, stkb, 2, MPI_DOUBLE_PRECISION, MPI_SUM, 0, quick_comm, ierr)
        call MPI_REDUCE(cfmm_st_kmax, stkm, 2, MPI_DOUBLE_PRECISION, MPI_MAX, 0, quick_comm, ierr)
        if (master) then
           cfmm_st_n = stn
           cfmm_st_kb = stkb
           cfmm_st_kmax = stkm
        endif
     endif
#endif
     ! Every rank adds the far field of its own atoms' pairs to its part of
     ! the Fock matrix; the parts are summed with the Fock matrix afterwards.
     call dnc_cfmm_far()
     t0 = 0.0d0
     t1 = cfmm_tfar
     cfmm_far_done = .false.
     if (.not. master) return
     ! |P| outside the density pattern (exactly 0 by construction): a dense
     ! nbasis^2 scan, so done in the first cycle only, or every cycle with
     ! QUICK_CFMM_PCHECK=1 (a nonzero value)
     ncall = ncall + 1
     pcheck = 0
     call get_environment_variable('QUICK_CFMM_PCHECK', sval, status=stat)
     if (stat == 0) read(sval, *, iostat=stat) pcheck
     if (ncall == 1 .or. pcheck /= 0) then
        write(cpout,'(es10.3)') cfmm_pout(quick_qm_struct%dense)
     else
        cpout = '(not checked)'
     endif
     write(cnq,'(i0)') nqsum
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     if (quick_method%bGPU) cnq = 'on the GPU'
#endif
     write(iOutFile,'(" CFMM: exact quartets ",a,", far-field J cpu s ",f8.3, &
          &" (this rank: ",i0," box and ",i0," atom interactions), max |P| outside the density pattern = ",a)') &
          trim(cnq), t1 - t0, cfmm_nint_node, cfmm_nint_atom, trim(adjustl(cpout))
     call cfmm_stats_print(iOutFile)
     if (cfmm_ladapt .and. ncall == 1) write(iOutFile,'(" CFMM: order per term (QUICK_CFMM_LADAPT): ",i0, &
          &" terms on this rank at ",f5.1," % of the full-order cost")') cfmm_nterm, &
          100.0d0*dble(cfmm_cost_used)/dble(max(cfmm_cost_full,1_8))
  end subroutine dnc_cfmm_end


  !-----------------------------------------------------------------
  ! The far-field J of this cycle, added straight into the Fock matrix
  ! (no nbasis x nbasis temporary); once per cycle. Called by
  ! dnc_cfmm_end, or earlier, while the GPU kernels run (QUICK_CFMM_OVERLAP).
  !-----------------------------------------------------------------
  subroutine dnc_cfmm_far()
     use quick_cfmm_module, only: cfmm_jfar, cfmm_lmax, cfmm_nterm, cfmm_cost_full, cfmm_cost_used
     double precision :: t0, t1
     if (.not. cfmm_prod .or. cfmm_far_done) return
     cfmm_nterm = 0
     cfmm_cost_full = 0
     cfmm_cost_used = 0
     call cpu_time(t0)
     call cfmm_jfar(quick_qm_struct%dense, cfmm_lmax, quick_qm_struct%o, add=.true.)
     call cpu_time(t1)
     cfmm_tfar = t1 - t0
     cfmm_far_done = .true.
  end subroutine dnc_cfmm_far


  ! QUICK_CFMM_OVERLAP=1 (default 0): far field on the CPU while the GPU
  ! computes the near field. Closed shell, CFMM on.
  logical function dnc_cfmm_overlap() result(yes)
     integer :: stat, v
     character(len=16) :: sval
     yes = .false.
     if (.not. cfmm_prod) return
     call get_environment_variable('QUICK_CFMM_OVERLAP', sval, status=stat)
     if (stat /= 0) return
     v = 0
     read(sval, *, iostat=stat) v
     yes = (stat == 0 .and. v /= 0)
  end function dnc_cfmm_overlap


  !-----------------------------------------------------------------
  ! QUICK_CFMM on the GPU: the kernels read an atom-pair near mask (one
  ! bit per atom pair, uploaded once) and skip a quartet whose two home
  ! atoms (the atoms of the first shell of each pair) are far apart --
  ! exactly the quartets the CPU pair-list loop leaves out.
  !-----------------------------------------------------------------
  subroutine dnc_cfmm_gpu_mask(on)
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     use quick_cfmm_module, only: cfmm_near_mask
#endif
     logical, intent(in) :: on
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     integer, allocatable :: mask(:)
     integer :: nwords, ion

     if (.not. cfmm_prod) return
     ion = merge(1, 0, on)
     call gpu_set_cfmm(ion)
     if (on .and. ion == 0) then
        ! no mask on this GPU yet: upload it once
        call cfmm_near_mask(mask, nwords)
        call gpu_upload_cfmm_near(mask, nwords)
        deallocate(mask)
        ion = 1
        call gpu_set_cfmm(ion)
        if (ion == 0) then
           call PrtErr(iOutFile, 'QUICK_CFMM: the near mask could not be set on the GPU')
           call quick_exit(iOutFile, 1)
        endif
     endif
#else
     if (on) continue
#endif
  end subroutine dnc_cfmm_gpu_mask


  !-----------------------------------------------------------------
  ! QUICK_CFMM_CHECK: validate the multipole far field (CFMM stages 1-2).
  ! From the density of this cycle, builds the exact Coulomb matrix J
  ! (pair-list build with the exchange coefficient set to zero), the
  ! exact J of the near quartets only, and the far-field J from
  ! multipoles at several truncation orders, and prints how far the
  ! multipole far field is from the exact far field. Restores o and the
  ! exchange coefficient, so the SCF is not affected.
  !-----------------------------------------------------------------
  subroutine dnc_cfmm_check()
     use quick_cfmm_module, only: cfmm_setup, cfmm_report_setup, cfmm_jfar, cfmm_filter, &
          cfmm_nquart, cfmm_lmax, cfmm_sph, cfmm_hred
     use quick_basis_module, only: quick_basis
     use iso_fortran_env, only: int64
     integer :: stat, ierr, lt, i, j
     integer(int64) :: nq0, nq_all, nq_near
     double precision, allocatable :: o0(:,:), jex(:,:), jnear(:,:), jfex(:,:), jmp(:,:)
     double precision :: xsave, t0, t1, t2, t3, t4, ejfar, de, dmax, dout
     logical, allocatable :: infpat(:,:)
     logical, save :: reported = .false.
     integer, save :: ndone = 0
     integer :: nmax
     character(len=16) :: sval

     call get_environment_variable('QUICK_CFMM_CHECK', status=stat)
     if (.not.(stat == 0 .or. stat == -1)) return
     ! QUICK_CFMM_NCHECK: check only the first n SCF cycles (default: all)
     nmax = huge(1)
     call get_environment_variable('QUICK_CFMM_NCHECK', sval, status=stat)
     if (stat == 0) read(sval,*,iostat=stat) nmax
     if (ndone >= nmax) return
     ndone = ndone + 1
     ierr = 0
     call cfmm_setup(ierr)
     if (ierr /= 0) then
        write(iOutFile,'(" CFMM CHECK: setup failed (QUICK_CFMM_L must be 0..20; or no spherical basis, CFMM_SPH)")')
        return
     endif
     if (.not. reported) then
        call cfmm_report_setup(iOutFile)
        reported = .true.
     endif

     allocate(o0(nbasis,nbasis), jex(nbasis,nbasis), jnear(nbasis,nbasis), &
              jfex(nbasis,nbasis), jmp(nbasis,nbasis))
     o0 = quick_qm_struct%o
     xsave = quick_method%x_hybrid_coeff
     quick_method%x_hybrid_coeff = 0.0d0

     nq0 = cfmm_nquart
     call cpu_time(t0)
     call getCshellEriDCPairs(1, 1)
     call cpu_time(t1)
     nq_all = cfmm_nquart - nq0
     jex = quick_qm_struct%o - o0
     quick_qm_struct%o = o0

     cfmm_filter = .true.
     nq0 = cfmm_nquart
     call getCshellEriDCPairs(1, 1)
     call cpu_time(t2)
     nq_near = cfmm_nquart - nq0
     cfmm_filter = .false.
     jnear = quick_qm_struct%o - o0
     quick_qm_struct%o = o0
     quick_method%x_hybrid_coeff = xsave

     ! the digestion's lower triangle is authoritative (copySym copies it up)
     do j = 1, nbasis
        do i = 1, j-1
           jex(i,j) = jex(j,i)
           jnear(i,j) = jnear(j,i)
        enddo
     enddo
     jfex = jex - jnear
     ejfar = 0.5d0 * sum(quick_qm_struct%dense * jfex)

     ! Compare only on the Fock pattern, the blocks the subsystems read.
     ! Elsewhere plain DnC never computes J (no subsystem uses it), while
     ! the multipoles do; those elements are reported separately.
     call dnc_patterns_setup()
     allocate(infpat(nbasis,nbasis))
     do j = 1, nbasis
        do i = 1, nbasis
           infpat(i,j) = dnc_pattern_find(patF, patF%ao_atom(i), patF%ao_atom(j)) > 0
        enddo
     enddo

     write(iOutFile,'(" CFMM CHECK: quartets exact ",i0,", near ",i0," (",f6.2," % moved to the far field)", &
          &"   max |J| = ",es10.3,", max |J far| = ",es10.3,", E_J far = ",es12.5," Ha", &
          &"   cpu s: exact J ",f8.2,", near J ",f8.2,"   density = ",a)') &
          nq_all, nq_near, 100.0d0*dble(nq_all-nq_near)/dble(max(nq_all,1_int64)), &
          maxval(abs(jex)), maxval(abs(jfex)), ejfar, t1-t0, t2-t1, trim(merge('delta P','P      ',deltaO))
     do lt = 0, cfmm_lmax, 2
        call cpu_time(t3)
        call cfmm_jfar(quick_qm_struct%dense, lt, jmp)
        call cpu_time(t4)
        dmax = maxval(abs(jmp - jfex), mask=infpat)
        dout = maxval(abs(jmp - jfex), mask=.not.infpat)
        de = 0.5d0 * sum(quick_qm_struct%dense * (jmp - jfex))
        write(iOutFile,'(" CFMM CHECK:   L = ",i2,"   max |J far(multipole) - J far(exact)| = ",es10.3, &
             &" on the Fock pattern (",es9.2," on unused elements)   energy error = ",es11.3, &
             &" Ha (",es10.3," kcal/mol)   cpu s ",f8.3)') &
             lt, dmax, dout, de, de*627.5095d0, t4-t3
     enddo
     ! spherical stored moments: the same far field from the Cartesian moments
     if (cfmm_sph) then
        block
           double precision, allocatable :: jc(:,:), js(:,:)
           allocate(jc(nbasis,nbasis), js(nbasis,nbasis))
           call cfmm_jfar(quick_qm_struct%dense, cfmm_lmax, jc, cart=.true.)
           call cfmm_jfar(quick_qm_struct%dense, cfmm_lmax, js)
           write(iOutFile,'(" CFMM CHECK:   spherical vs Cartesian far field, L = ",i0,": max difference ",es10.3, &
                &" (max |J far| ",es10.3,")")') cfmm_lmax, maxval(abs(js - jc)), maxval(abs(jc))
           deallocate(jc, js)
        end block
     endif
     ! harmonic-reduced interactions: the same far field with the full ones
     if (cfmm_hred) then
        block
           double precision, allocatable :: jc(:,:), js(:,:)
           double precision :: tc0, tc1, ts0, ts1
           allocate(jc(nbasis,nbasis), js(nbasis,nbasis))
           cfmm_hred = .false.
           call cpu_time(tc0)
           call cfmm_jfar(quick_qm_struct%dense, cfmm_lmax, jc)
           call cpu_time(tc1)
           cfmm_hred = .true.
           call cpu_time(ts0)
           call cfmm_jfar(quick_qm_struct%dense, cfmm_lmax, js)
           call cpu_time(ts1)
           write(iOutFile,'(" CFMM CHECK:   harmonic-reduced vs full interactions, L = ",i0,": max difference ",es10.3, &
                &" (max |J far| ",es10.3,"); cpu s full ",f8.3,", reduced ",f8.3)') cfmm_lmax, maxval(abs(js - jc)), &
                maxval(abs(jc)), tc1 - tc0, ts1 - ts0
           deallocate(jc, js)
        end block
     endif
     ! where the largest difference sits (last order)
     block
        integer :: loc(2)
        loc = maxloc(abs(jmp - jfex), mask=infpat)
        write(iOutFile,'(" CFMM CHECK:   largest difference on the Fock pattern at (",i0,",",i0,"), atoms ",i0," and ",i0, &
             &": J far exact ",es12.4,", multipole ",es12.4,", J exact total ",es12.4,", P there ",es12.4)') &
             loc(1), loc(2), quick_basis%ncenter(loc(1)), quick_basis%ncenter(loc(2)), &
             jfex(loc(1),loc(2)), jmp(loc(1),loc(2)), jex(loc(1),loc(2)), quick_qm_struct%dense(loc(1),loc(2))
     end block
     deallocate(o0, jex, jnear, jfex, jmp, infpat)
  end subroutine dnc_cfmm_check

  end subroutine scf_operatordc
