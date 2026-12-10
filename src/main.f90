!
!---------------------------------------------------------------------!
!                           QUICK                                     !
!                                                                     !
!                      Copyright (c) 2022                             !
!       Regents of the University of California San Diego             !
!                  & Michigan State University                        !
!                      All Rights Reserved.                           !
!                                                                     !
! Copyright (C) 2022-2023 Merz lab                                    !
! Copyright (C) 2022-2023 Götz lab                                    !
!                                                                     !
! This Source Code Form is subject to the terms of the Mozilla Public !
! License, v. 2.0. If a copy of the MPL was not distributed with this !
! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
!_____________________________________________________________________!

!---------------------------------------------------------------------!
! This module contains all one electron integral (oei) & oei gradient !
! code.                                                               !
!---------------------------------------------------------------------!

#include "util.fh"

     program quick

     use quick_cutoff_module, only: schwarzoff, build_shell_pair_list, check_shell_pair_list
     use quick_exception_module, only: RaiseException

    use quick_eri_cshell_module, only: getEriPrecomputables
    use quick_grad_cshell_module, only: cshell_gradient
    use quick_grad_oshell_module, only: oshell_gradient
    use quick_oeproperties_module, only: compute_oeprop
    use quick_optimizer_module, only: lopt
    use quick_sad_guess_module, only: getSadGuess
    use quick_calculated_module, only: quick_qm_struct
    use quick_molden_module, only : quick_molden, initializeExport, exportCoordinates, exportBasis, &
         exportMO, exportSCF, exportOPT
    use quick_io_module, only: chk_init, chk_close, chk_write, &
                               chk_create_opt_traj
    use quick_timer_module, only : timer_end, timer_cumer, timer_begin
    use quick_method_module, only : quick_method
     use quick_files_module, only: ioutfile, outFileName
    use quick_molspec_module, only: quick_molspec, natom, alloc
    use quick_basis_module, only: nbasis, dense_prim_tables
    use quick_dnc_screen_module, only: scr_setup, scr_on, scr_report
    use quick_files_module, only: write_molden, set_quick_files, print_quick_io_file
    use quick_files_module, only: mfccXyzFileName, mfccRptXyzFileName
    ! DNCFRAG's summary names the subsystem geometry files it wrote.
    use quick_files_module, only: fragPreFileName, fragPostFileName
    use quick_mfcc_module, only: npmfcc, nmfccextra, nmfcccap, kxiaoconnect
    ! mfcc_reordered tells DNCFRAG whether to point the user at the
    ! reordered files, which is what a later MMEMBED run must be built on.
    use quick_mfcc_module, only: mfcc_reordered
    ! np is the subsystem count DNCFRAG reports. Taken outside the GPU
    ! guard below, which is where quick_divcon_module was otherwise only used.
    use quick_divcon_module, only: np
    use quick_molsurface_module, only: generate_MKS_surfaces
#if defined(GPU) || defined(MPIV_GPU)
    use quick_basis_module, only: quick_basis, aexp, cutprim, dcoeff, itype, &
            jbasis, jshell, maxcontract, ncontract, nprim, nshell, Ycutoff, gpu_eri_onthefly
    use quick_molspec_module, only : xyz
    use quick_method_module, only: delete, upload
    use quick_divcon_module, only: DCConnect
#endif
    use quick_mpi_module, only: master
#if defined(MPIV)
    use quick_mpi_module, only: bMPI, print_quick_mpi
    use quick_molspec_module, only: broadcast
#  if defined(MPIV_GPU)
    use quick_mpi_module, only: mpi_world_rank, quick_comm, quick_comm_rank, &
            quick_comm_size, mgpu_id, mgpu_ids
#  endif
#endif

    implicit none

    integer :: fail
    logical :: failed = .false.         ! flag to indicates SCF fail or OPT fail
#if defined(GPU) || defined(MPIV_GPU)
    logical :: gpuOnTheFly              ! gpu_eri_onthefly(), passed to gpu_upload_onthefly
#endif
    integer :: ierr                     ! return error info
    integer :: i,j,k
    double precision :: t1_t, t2_t
    common /timer/ t1_t, t2_t

    !------------------------------------------------------------------
    ! 1. The first thing that must be done is to initialize and prepare files
    !------------------------------------------------------------------
    ierr = 0
    SAFE_CALL(initialize1(ierr))

    masterwork_readInput: if (master) then
      call set_quick_files(.false., ierr)
      CHECK_ERROR(ierr)

      call quick_open(iOutFile, outFileName, 'U', 'F', 'R', .false., ierr)
      CHECK_ERROR(ierr)

      SAFE_CALL(outputCopyright(iOutFile,ierr))

      SAFE_CALL(PrtDate(iOutFile, 'TASK STARTS ON:', ierr))
      call print_quick_io_file(iOutFile, ierr)

      !call check_quick_mpi(iOutFile, ierr)

#ifdef MPIV
      if (bMPI) call print_quick_mpi(iOutFile, ierr)
#endif
    endif masterwork_readInput

#if defined(GPU)
    SAFE_CALL(gpu_new(ierr))
    SAFE_CALL(gpu_init_device(ierr))
    SAFE_CALL(gpu_write_info(iOutFile, ierr))
#elif defined(MPIV_GPU)
    SAFE_CALL(gpu_new(quick_comm_rank, ierr))
    SAFE_CALL(mgpu_query(mpi_world_rank, mgpu_id, ierr))
    SAFE_CALL(mgpu_setup(ierr))
    if (master) SAFE_CALL(mgpu_write_info(iOutFile, quick_comm_size, mgpu_ids, ierr))
    SAFE_CALL(mgpu_init_device(quick_comm, quick_comm_rank, quick_comm_size, mgpu_id, ierr))
#endif

    !------------------------------------------------------------------
    ! 2. Next step is to read job and initial guess
    !------------------------------------------------------------------
    !read job spec and mol spec
    call read_Job_and_Atom(ierr)

    !allocate essential variables
    call alloc(quick_molspec, quick_method%readxyz, ierr)
    !if (quick_method%MFCC) call allocate_MFCC()

    ! read_Job_and_Atom's molecule read (read_quick_molspec) runs master-only,
    ! and nothing ever broadcast its results -- iAtomType/atom_type_sym/
    ! iattype/chg all stayed at their init_quick_molspec defaults (iAtomType=0)
    ! on every other rank for the whole job. Invisible for a normal SCF, which
    ! only ever consumes the SAD density master already broadcasts downstream,
    ! but MFCC's per-fragment SAD guess (mfcc_sad_fragment_density) runs fully
    ! self-contained per rank under MPI_COMM_SELF with no further broadcast,
    ! so a non-master rank could never match an atom to the (empty) atom-type
    ! table there and silently fell back to a flat-diagonal guess --
    ! convergence-killing for a hard fragment (root cause of an MPI-only
    ! "ierr=44 SCF did not converge" in mfcc_run_submol, traced via the
    ! MFCC-SAD/SADGUESS-ENTRY diagnostics in mfcc_fragment_scf.f90 and
    ! quick_sad_guess_module.f90). Placed after alloc(quick_molspec,...) above
    ! so self%iattype/self%chg are already allocated on every rank -- any
    ! earlier and broadcast_quick_molspec's MPI_BCAST into them would be
    ! writing into unallocated arrays on non-master ranks.
#if defined(MPIV)
    if (bMPI) call broadcast(quick_molspec,ierr)
#endif

    RECORD_TIME(timer_end%TInitialize)
    timer_cumer%TInitialize = timer_cumer%TInitialize + timer_end%TInitialize - timer_begin%TInitialize

    ! Then do inital guess
    RECORD_TIME(timer_begin%TIniGuess)

    ! a. SAD intial guess
    ! quick_method%SAD is cleared when MFCC is requested, so this is skipped
    ! for MFCC runs and the MFCC guess is used instead.
    if (quick_method%SAD) SAFE_CALL(getSadGuess(ierr))
    if (quick_method%writeSAD) then
       call quick_exit(iOutFile,ierr)
    end if

    ! b. MFCC initial guess: fragment the system, then converge each fragment
    ! and cap. The resulting blocks are assembled into the global density by
    ! MFCC_initial_guess once getMol has built the global basis below.
    if (quick_method%MFCC) then
        ! MFCC needs every hydrogen adjacent to its heavy atom, because it cuts
        ! fragments mid residue using contiguous atom index ranges. Check and
        ! reorder before any fragmentation reads the geometry.
#ifdef MPIV
        ! mfcc_start writes its fragmentation report to iOutFile from every
        ! rank, and the per fragment SCF tables come out of electdiis the same
        ! way, but only the master has that unit connected. Point everyone else
        ! at /dev/null for the whole MFCC phase: otherwise each rank implicitly
        ! connects the unit and drops a fort.NNNN copy of the report into the
        ! run directory.
        if (bMPI .and. .not.master) open(iOutFile,file='/dev/null',status='UNKNOWN')
#endif
        SAFE_CALL(mfcc_check_atom_order(ierr))
        call mfcc(quick_molspec%natom)

        ! MFCCFRAG stops here. The point is to look at the fragmentation before
        ! committing to anything expensive: no basis is read, no fragment SCF is
        ! run and no guess is assembled, so this costs seconds on a system that
        ! would otherwise take hours. mfcc() has already written the fragment
        ! and cap geometries, since MFCCFRAG turns FRAGXYZ on.
        if (quick_method%mfccfrag) then
            if (master) then
                if (quick_method%dncfrag) then
                    call PrtAct(ioutfile,"MFCC fragmentation only, continuing to DnC fragmentation")
                else
                    call PrtAct(ioutfile,"MFCC fragmentation only, stopping here")
                endif
                write(ioutfile,'(" Fragments:",i6,"   caps:",i6,"   standalone:",i6, &
                      &"   contacts kept:",i6)') npmfcc, nmfcccap, nmfccextra, kxiaoconnect
                write(ioutfile,'(" Geometries written to ",a)') trim(mfccXyzFileName)
                if (quick_method%mfccrpt .and. nmfccextra .gt. 0) &
                      write(ioutfile,'(" Repeats collapsed in       ",a)') trim(mfccRptXyzFileName)
                write(ioutfile,'(" No SCF and no initial guess were performed.")')
                call flush(ioutfile)
            endif
            ! With DNCFRAG as well, carry on to build and write the DnC
            ! subsystems before stopping, so one run yields the reordered
            ! geometry, the MFCC sub-molecules and the DnC fragments. The
            ! fragment SCFs and the guess assembly below are still skipped --
            ! those are the expensive part, and the point of both keywords is
            ! to inspect the partitioning without paying for them. getMol does
            ! run, because inidivcon needs the global basis to map shells onto
            ! atoms.
            if (.not.quick_method%dncfrag) call quick_exit(iOutFile,0)
        endif

        ! Skipped for MFCCFRAG, which has either exited just above or is
        ! continuing to the DnC fragmentation with DNCFRAG. Expressed as a
        ! condition rather than a jump so the MPI output-unit cleanup below
        ! still runs on every rank.
        if (.not.quick_method%mfccfrag) SAFE_CALL(mfcc_fragment_scf(ierr))
#ifdef MPIV
        if (bMPI .and. .not.master) close(iOutFile)
#endif
    endif

    !------------------------------------------------------------------
    ! 3. Read Molecule Structure
    !-----------------------------------------------------------------
    ! A serial divide and conquer energy builds its Fock matrix from the
    ! shell-pair list alone, so the dense primitive-pair tables and Ycutoff
    ! are not allocated (after the MFCC fragment SCFs above, which use them).
    dense_prim_tables = .not. pair_list_only()
    SAFE_CALL(getMol(ierr))

    ! Assemble the MFCC guess now that the global basis exists. getMol is what
    ! fills matombases/matombasef, the global half of the index mapping the
    ! assembly needs; the fragment-local half came from the fragment SCFs.
    ! Not for MFCCFRAG: no fragment SCF was run, so there are no converged
    ! blocks to assemble, and with DNCFRAG this run stops before any SCF needs
    ! a guess at all.
    if (quick_method%MFCC .and. master .and. .not.quick_method%mfccfrag) call MFCC_initial_guess

    if (master .and. quick_method%writechk) then
        call chk_init(natom, nbasis)
        if (quick_method%opt) then
            call chk_create_opt_traj(natom)
            call chk_write('iattype', natom, quick_molspec%iattype)
        endif
    endif

#if defined(GPU) || defined(MPIV_GPU)
    call gpu_allocate_scratch(quick_method%grad .or. quick_method%opt)
    call upload(quick_method, ierr)

    if(.not.quick_method%opt)then
      call gpu_setup(natom, nbasis, quick_molspec%nElec, quick_molspec%imult, &
                     quick_molspec%molchg, quick_molspec%iAtomType)
      call gpu_upload_xyz(xyz)
      call gpu_upload_atom_and_chg(quick_molspec%iattype, quick_molspec%chg)
    endif
#endif

    ! Molden export
    ! initialize exporting
    if(write_molden .and. master) then
       call initializeExport(quick_molden, ierr)
    endif

    !------------------------------------------------------------------
    ! 4. SCF single point calculation. DFT if wanted. If it is OPT job
    !    ignore this part and go to opt part. We will get variationally determined Energy.
    !-----------------------------------------------------------------

    ! if it is div&con method, begin fragmetation step, initial and setup
    ! div&con variables
    if (quick_method%DIVCON .or. quick_method%DCMP2only) call inidivcon(quick_molspec%natom)

    ! DNCFRAG stops here, the divide-and-conquer counterpart of MFCCFRAG.
    ! inidivcon has already built the core/buffer subsystems, written their
    ! geometries (FRAGXYZ is implied by the keyword) and, with MMEMBED, run the
    ! QM/MM partition report, so everything this mode exists to show has been
    ! produced. Nothing beyond this point is needed to inspect a partitioning,
    ! and skipping it is what keeps the mode cheap on a system that would
    ! otherwise run for hours.
    if (quick_method%dncfrag) then
        if (master) then
            call PrtAct(ioutfile,"Divide and conquer fragmentation only, stopping here")
            write(ioutfile,'(" Subsystems after elimination:",i6)') np
            write(ioutfile,'(" Geometries written to ",a)') trim(fragPostFileName)
            write(ioutfile,'("   and, before elimination, to ",a)') trim(fragPreFileName)
            if (mfcc_reordered) then
                write(ioutfile,'(" Atom order was NOT MFCC compatible and was reordered;")')
                write(ioutfile,'(" use <stem>_reordered.pdb / .xyz for any later run, and")')
                write(ioutfile,'(" generate MM charges from those files if MMEMBED is next.")')
            endif
            write(ioutfile,'(" No SCF was performed.")')
            call flush(ioutfile)
        endif
        call quick_exit(iOutFile,0)
    endif

    ! if it is not opt job, begin single point calculation
    if(.not.quick_method%opt)then
!      if(.NOT.PBSOL)then
!        call getEnergy(failed)
!      else
!        HF=.true.
!        DFT=.false.
!        call getEnergy(failed)
!      endif
!   else
        if (dense_prim_tables) then
            call getEriPrecomputables   ! pre-calculate 2 indices coeffecient to save time
            call schwarzoff ! pre-calculate schwarz cutoff criteria
        endif

        ! List of significant shell pairs for divide and conquer, built
        ! without the dense tables; checked against them when they exist.
        ! Every MPI rank builds the same list (and the screening data), so
        ! that each can take its share of the pair-list Fock build. Only
        ! with PAIRLIST or CFMM (use_pair_list).
        if ((quick_method%DIVCON .or. quick_method%DCMP2only) .and. use_pair_list()) then
            SAFE_CALL(build_shell_pair_list(ierr))
            if (dense_prim_tables .and. master) call check_shell_pair_list(iOutFile)
            ! integral screening on the DnC patterns instead of the dense
            ! cutmatrix/dcconnect tables (quick_dnc_screen_module)
            if (screen_eligible()) then
                call scr_setup()
                scr_on = .true.
                if (master) call scr_report(iOutFile)
            endif
        endif
    endif

#if defined(GPU) || defined(MPIV_GPU)
    if (.not.quick_method%opt) then
      gpuOnTheFly = gpu_eri_onthefly()
      call gpu_upload_onthefly(gpuOnTheFly)
      call gpu_upload_basis(nshell, nprim, jshell, jbasis, maxcontract, &
        ncontract, itype, aexp, dcoeff, &
        quick_basis%first_basis_function, quick_basis%last_basis_function, &
        quick_basis%first_shell_basis_function, quick_basis%last_shell_basis_function, &
        quick_basis%ncenter, quick_basis%kstart, quick_basis%katom, &
        quick_basis%ktype, quick_basis%kprim, quick_basis%kshell,quick_basis%Ksumtype, &
        quick_basis%Qnumber, quick_basis%Qstart, quick_basis%Qfinal, quick_basis%Qsbasis, quick_basis%Qfbasis, &
        quick_basis%gccoeff, quick_basis%cons, quick_basis%gcexpo, quick_basis%KLMN)
      call gpu_upload_cutoff_matrix(Ycutoff, cutPrim)
      if (quick_method%DIVCON .or. quick_method%DCMP2only) call gpu_upload_dcconnect(DCConnect)
      call gpu_upload_oei(quick_molspec%nExtAtom, quick_molspec%extxyz, quick_molspec%extchg, ierr)
    endif
#endif

#if defined(MPIV_GPU)
    timer_begin%T2elb = timer_end%T2elb
    call mgpu_get_2elb_time(timer_end%T2elb)
    timer_cumer%T2elb = timer_cumer%T2elb+timer_end%T2elb-timer_begin%T2elb
#endif

    RECORD_TIME(timer_end%TIniGuess)
    timer_cumer%TIniGuess=timer_cumer%TIniGuess+timer_end%TIniGuess-timer_begin%TIniGuess &
                          -(timer_end%T2elb-timer_begin%T2elb)

    if (.not.quick_method%opt .and. .not.quick_method%grad) then
        SAFE_CALL(getEnergy(.false.,ierr))

        ! One electron properties (ESP, EField)
        call compute_oeprop()

        if (master .and. quick_method%writechk) then
            call chk_write('xyz', 3, natom, quick_molspec%xyz)
            call chk_write('iattype', natom, quick_molspec%iattype)
#if !defined(RESTART_HDF5)
            call chk_write('dense', nbasis, nbasis, quick_qm_struct%dense)
            if (quick_method%UNRST) then
                call chk_write('denseb', nbasis, nbasis, quick_qm_struct%denseb)
            end if
            call chk_close()
#endif
        endif
        if (master .and. quick_method%writeqmdata) call wrtQMData
    endif

    !------------------------------------------------------------------
    ! 5. OPT Geometry if wanted
    !-----------------------------------------------------------------
    ! Geometry optimization. Currently, only cartesian version is
    ! available. A improvement is in optimzenew, which is based on
    ! internal coordinates, but is under coding.
    if (quick_method%opt) then
        if (quick_method%usedlfind) then
#ifdef MPIV
            SAFE_CALL(dl_find(ierr, master))   ! DLC
#else
            SAFE_CALL(dl_find(ierr, .true.))
#endif
        else
            SAFE_CALL(lopt(ierr))         ! Cartesian
        endif

#if !defined(RESTART_HDF5)
        if (master .and. quick_method%writechk) then
            call chk_write('xyz', 3, natom, quick_molspec%xyz)
            call chk_write('dense', nbasis, nbasis, quick_qm_struct%dense)
            if (quick_method%UNRST) then
                call chk_write('denseb', nbasis, nbasis, quick_qm_struct%denseb)
            end if
            call chk_close()
        endif
#endif
        if (master .and. quick_method%writeqmdata) call wrtQMData
    endif

    if (.not.quick_method%opt .and. quick_method%grad) then
        if (quick_method%UNRST) then
            SAFE_CALL(oshell_gradient(ierr))
        else
            SAFE_CALL(cshell_gradient(ierr))
        endif

        ! One electron properties (ESP, EField)
        call compute_oeprop()

        if (master .and. quick_method%writechk) then
            call chk_write('xyz', 3, natom, quick_molspec%xyz)
            call chk_write('iattype', natom, quick_molspec%iattype)
#if !defined(RESTART_HDF5)
            call chk_write('dense', nbasis, nbasis, quick_qm_struct%dense)
            if (quick_method%UNRST) then
              call chk_write('denseb', nbasis, nbasis, quick_qm_struct%denseb)
            end if
            call chk_close()
#endif
        endif
        if (master .and. quick_method%writeqmdata) call wrtQMData

    endif

    ! Now at this point we have an energy and a geometry.  If this is
    ! an optimization job, we now have the optimized geometry.

    ! Molden output
    if(write_molden .and. master) then
       call exportCoordinates(quick_molden, ierr)
       call exportBasis(quick_molden, ierr)
       call exportMO(quick_molden, ierr)
       if (quick_method%opt) then
          call exportSCF(quick_molden, ierr)
          call exportOPT(quick_molden, ierr)
       end if
    endif

    !------------------------------------------------------------------
    ! 6. Other job options
    !-----------------------------------------------------------------
    ! 6.a PB Solvent Model
    ! 11/03/2010 Blocked by Yiao Miao
!   if (PBSOL) then
!       call initialize_DivPBVars()
!       call pPBDriver(ierror)
!   endif

    ! 6.b MP2,2nd order Møller–Plesset perturbation theory
    if(quick_method%MP2) then
        if(.not. quick_method%DIVCON .and. .not. quick_method%DCMP2only) then
#ifdef MPIV
           if (master) then
!             call mpi_calmp2    ! MPI-MP2
!           else
#endif
             call calmp2()      ! none-MPI MP2
#ifdef MPIV
           endif
#endif
        else
            call calmp2divcon   ! DIV&CON MP2
        endif
    endif   !(quick_method%MP2)

    ! 6.c Freqency calculation and mode analysis
    ! note the analytical calculation is broken and needs to be fixed
    if (quick_method%freq) then
        call calcHessian(failed)
        if (failed) call quick_exit(iOutFile,1)     ! If Hessian matrix fails
        call frequency
    endif

    ! 6.d clean spin for unrestricted calculation
    ! If this is an unrestricted calculation, check out the S^2 value to
    ! see if this is a reasonable wave function.  If not, modify it.
!    if (quick_method%unrst) then
!        if (quick_method%debug) call debugCleanSpin
!        if (quick_method%unrst) call spinclean
!        if (quick_method%debug) call debugCleanSpin
!    endif

    if (master) then
        ! Convert Cartesian coordinator to internal coordinator
        if (quick_method%zmat) call zmake

        ! Calculate Dipole Moment
        if (quick_method%dipole) call dipole
    endif
    ! Now at this point we have an energy and a geometry.  If this is
    ! an optimization job, we now have the optimized geometry.

    !-----------------------------------------------------------------
    ! 7.The final job is to output energy and many other infos
    !-----------------------------------------------------------------
#if defined(GPU) || defined(MPIV_GPU)
    call delete(quick_method, ierr)
    call gpu_deallocate_scratch(quick_method%grad .or. quick_method%opt)
#if defined(MPIV_GPU)
    SAFE_CALL(delete_mgpu_setup(ierr))
#endif
    SAFE_CALL(gpu_delete(ierr))
#endif

    call finalize(iOutFile,ierr,0)

contains

    ! True for a run whose only two-electron integrals are the divide and
    ! conquer HF Fock builds of the pair-list driver (serial or MPI): no
    ! gradients, optimization, frequencies, MP2, DFT, conventional SCF or
    ! GPU, all of which use the dense tables. QUICK_PAIR_ERI_CHECK
    ! (compare with the shell loops) also needs them.
    ! The shell-pair list and pattern screening are used when asked for:
    ! keyword PAIRLIST, or CFMM (keyword, or QUICK_CFMM=1), which needs
    ! them, or one of the diagnostics that test them (QUICK_CFMM_CHECK,
    ! QUICK_SCREEN_CHECK, QUICK_PAIR_ERI_CHECK, QUICK_SCREEN_STATS; they
    ! would otherwise be ignored). Otherwise DnC runs exactly as before,
    ! over the shell loops.
    logical function use_pair_list()
        character(len=20), parameter :: vars(5) = [character(len=20) :: 'QUICK_CFMM', &
             'QUICK_CFMM_CHECK', 'QUICK_SCREEN_CHECK', 'QUICK_PAIR_ERI_CHECK', 'QUICK_SCREEN_STATS']
        integer :: stat, i
        use_pair_list = quick_method%pairlist .or. quick_method%cfmm
        do i = 1, size(vars)
            call get_environment_variable(trim(vars(i)), status=stat)
            if (stat == 0 .or. stat == -1) use_pair_list = .true.
        enddo
    end function use_pair_list

    logical function pair_list_only()
        integer :: stat

        pair_list_only = use_pair_list() .and. quick_method%DIVCON .and. quick_method%HF .and. &
             .not. (quick_method%DCMP2only .or. quick_method%MP2 .or. quick_method%DFT .or. &
                    quick_method%opt .or. quick_method%grad .or. quick_method%freq .or. &
                    quick_method%nodirect)
#if defined(GPU) || defined(MPIV_GPU)
        pair_list_only = .false.
#endif
        call get_environment_variable('QUICK_PAIR_ERI_CHECK', status=stat)
        if (stat == 0 .or. stat == -1) pair_list_only = .false.
        ! the screening check and the old screening need the dense tables
        call get_environment_variable('QUICK_SCREEN_CHECK', status=stat)
        if (stat == 0 .or. stat == -1) pair_list_only = .false.
        call get_environment_variable('QUICK_SCREEN_OLD', status=stat)
        if (stat == 0 .or. stat == -1) pair_list_only = .false.
    end function pair_list_only

    ! The pattern-based pair screening serves the CPU DnC HF pair-list
    ! build, serial or MPI (each rank holds the same data); the GPU kernels
    ! read the dense cutmatrix. QUICK_SCREEN_OLD=1 keeps the dense tables.
    logical function screen_eligible()
        integer :: stat

        screen_eligible = use_pair_list() .and. quick_method%DIVCON .and. quick_method%HF .and. &
             .not. (quick_method%DCMP2only .or. quick_method%MP2 .or. quick_method%DFT .or. &
                    quick_method%opt .or. quick_method%grad .or. quick_method%freq .or. &
                    quick_method%nodirect)
#if defined(GPU) || defined(MPIV_GPU)
        screen_eligible = .false.
#endif
        call get_environment_variable('QUICK_SCREEN_OLD', status=stat)
        if (stat == 0 .or. stat == -1) screen_eligible = .false.
    end function screen_eligible

    end program quick
