#include "util.fh"


!*******************************************************
! electdiisdc
!-------------------------------------------------------
! 10/25/2010 YIPU MIAO Successful run on mpi, begin to test
! 10/20/2010 YIPU MIAO Add MPI option to DIIS div&con
! this is dii for div & con
subroutine electdiisdc(jscf,ierr)
     use quick_constants_module, only: AU_TO_EV
     use quick_size_module, only: MIN_SCF
     use quick_divcon_module, only: np, nbasisdc, ODCSub, XDCSub, coDCSub, coDCSubtran, eValDCSub, &
                                    ODCSubtemp, VECtemp, Vtemp, EVAL1temp, IDEGEN1temp, nElecMP2Sub, &
                                    mpi_dc_fragn, mpi_dc_frag, NNMax
     use quick_basis_module, only: nbasis
     use quick_method_module, only: quick_method, adjust_Cutoff
     use quick_molspec_module, only: quick_molspec
     use quick_calculated_module, only: quick_qm_struct
     use quick_scratch_module, only: quick_scratch
     use quick_files_module, only: iOutFile, write_molden
     use quick_timer_module, only: timer_begin, timer_end, timer_cumer
     use quick_gridpoints_module
     use quick_scf_operator_module, only: scf_operator
     use quick_oei_module, only: bCalc1e
     use quick_lri_module, only: computeLRI
     use quick_molden_module, only: quick_molden
     use quick_mpi_module, only: bMPI, master
     use quick_mm_embed_module, only: ndcbas, dnc_report_cap_electrons
#if defined(MPIV)
     use quick_mpi_module, only: quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
#endif

#ifdef CEW
     use quick_cew_module, only : quick_cew
#endif

#if defined HIP || defined HIP_MPIV
     use quick_rocblas_module, only: rocDGEMM
#if defined WITH_MAGMA
     use quick_magma_module, only: magmaDIAG
#else
#if defined WITH_ROCSOLVER
     use quick_rocsolver_module, only: rocDIAG
#endif
#endif
#endif

#ifdef MPIV
     use mpi
#endif

   implicit none

     ! variable inputed to return
     integer :: jscf                ! scf interation
     integer, intent(inout) :: ierr
     integer :: ierr1
     logical :: diisdone = .false.  ! flag to indicate if diis is done
     logical :: deltaO   = .false.  ! delta Operator
     logical :: fermi_ok            ! did the Fermi level search satisfy nelec?
     integer :: idiis = 0           ! diis iteration
     integer :: IDIISfinal,iidiis,current_diis
     integer :: lsolerr = 0
     integer :: IDIIS_Error_Start, IDIIS_Error_End
     double precision :: BIJ,DENSEJI,errormax,OJK,temp
     double precision :: Sum2Mat,rms
     integer :: I,J,K,L,IERROR,nbasissave,itt,NtempN,itrc,jtrc
     ! Per-fragment dimension actually diagonalised: nbasisdc(itt) normally,
     ! ndcbas(itt) once DNCCAPOP lets the caps into the operator (step 4b).
     integer :: nkcap

     double precision :: oldEnergy=0.0d0,E1e ! energy for last iteriation, and 1e-energy
     double precision :: PRMS,PCHANGE, tmp,Ttmp,trdens

     double precision :: c_coords(3),c_zeta,c_chg

   double precision, dimension(quick_method%maxdiisscf+1,quick_method%maxdiisscf+1) :: B,BSAVE
   double precision, dimension(quick_method%maxdiisscf+1,quick_method%maxdiisscf+1) :: BCOPY
   double precision, dimension(quick_method%maxdiisscf+1) :: W
   double precision, dimension(quick_method%maxdiisscf+1) :: COEFF,RHS
   ! On the heap, not as automatic arrays. Sized (nbasis,nbasis,maxdiis) each,
   ! the pair is 27 MB for gly6/6-31G* (415 functions) and 135 MB for Trp-cage
   ! at STO-3G (919), which is well past a default 8 MB stack; whether it lands
   ! there at all is left to the compiler. The conventional SCF already keeps
   ! these on the heap, via allocate_quick_scf.
   double precision, allocatable :: allerror(:,:,:), alloperator(:,:,:)
   ! DENSDIIS history bookkeeping (Pulay mixing on the density).
   integer :: ndd, islot, nddfinal
   double precision,allocatable :: dcco(:,:), holddc(:,:)

   logical templog1,templog2
   logical :: diisoff=.false.
   integer elecs,itemp
   double precision efermi(10),oneElecO(nbasis,nbasis)
   character(len=80) :: FileName = ''

   ! Former implicit locals, declared explicitly with no change to their
   ! original implicit types. iDataFile/dataFileName are only ever used
   ! inside "#ifdef USEDAT", which no build in this tree ever defines --
   ! declared anyway so this subroutine stays implicit-none-clean even if
   ! that dead branch is ever revived.
   integer :: natt, iDataFile
   character(len=80) :: dataFileName = ''
   integer :: myrank, ifrag
   ! TEMPORARY: checksums for the DBGDC diagnostic below. Delete with it.
   double precision :: dbg_osum, dbg_odc, dbg_evl

   !---------------------------------------------------------------------------
   ! The purpose of this subroutine is to utilize Pulay's accelerated
   ! scf convergence as detailed in J. Comp. Chem, Vol 3, #4, pg 566-60, 1982.
   ! At the beginning of this process, their is an approximate density
   ! matrix.
   ! The step in the procedure are:
   ! 1)  Form the operator matrix for step i, O(i).
   ! 2)  Form error matrix for step i.
   ! e(i) = ODS - Sdo
   ! 3)  Move e to an orthogonal basis.  e'(i) = Transpose[X] .e(i). X
   ! 4)  Store the e'(I) and O(i)
   ! 5)  Form matrix B, which is:
   !      _                                                 _
   !     |                                                   |
   !     |  B(1,1)      B(1,2)     . . .     B(1,J)      -1  |
   !     |  B(2,1)      B(2,2)     . . .     B(2,J)      -1  |
   !     |  .            .                     .          .  |
   ! B = |  .            .                     .          .  |
   !     |  .            .                     .          .  |
   !     |  B(I,1)      B(I,2)     . . .     B(I,J)      -1  |
   !     | -1            -1        . . .      -1          0  |
   !     |_                                                 _|
   ! Where B(i,j) = Trace(e(i) Transpose(e(j)) )
   ! 6)  Solve B*COEFF = RHS which is:
   ! _                                             _  _  _     _  _
   ! |                                               ||    |   |    |
   ! |  B(1,1)      B(1,2)     . . .     B(1,J)  -1  ||  C1|   |  0 |
   ! |  B(2,1)      B(2,2)     . . .     B(2,J)  -1  ||  C2|   |  0 |
   ! |  .            .                     .      .  ||  . |   |  0 |
   ! |  .            .                     .      .  ||  . | = |  0 |
   ! |  .            .                     .      .  ||  . |   |  0 |
   ! |  B(I,1)      B(I,2)     . . .     B(I,J)  -1  ||  Ci|   |  0 |
   ! | -1            -1        . . .      -1      0  || -L |   | -1 |
   ! |_                                             _||_  _|   |_  _|
   ! 7) Form a new operator matrix based on O(new) = [Sum over i] c(i)O(i)
   ! 8) Diagonalize the operator matrix to form a new density matrix.
   ! As in scf.F, each step wil be reviewed as we pass through the code.
   !===========================================================

!     call allocate_quick_scf(ierr)

     if(master) then
        write(ioutfile,'(40x," SCF ENERGY")')
        if (quick_method%printEnergy) then
           write(ioutfile,'("| ",120("-"))')
        else
           write(ioutfile,'("| ",90("-"))')
        endif
        write(ioutfile,'("| ","NCYC",6x)',advance="no")
        if (quick_method%printEnergy) write(ioutfile,'(" ENERGY ",12x,"DELTA_E",5x)',advance="no")
        write(ioutfile,'(" SCF_TIME",2x,"DII_CYC",2x," DII_TIME ",2x,"O_TIME",2x, &
              "DIAG_TIME",4x,"MAX_ERR",4x,"RMS_CHG",4x,"MAX_CHG")')
        if (quick_method%printEnergy) then
           write(ioutfile,'("| ",120("-"))')
        else
           write(ioutfile,'("| ",90("-"))')
        endif
     endif

#ifdef MPIV
     !-------------- MPI / ALL NODE ---------------
     ! Setup MPI integral configuration
     if (bMPI) call MPI_setup_hfoperator
     !-------------- END MPI / ALL NODE -----------
#endif

   myrank = 0
#ifdef MPIV
     if (bMPI) then
        myrank =quick_comm_rank
        ! dnc_scf_operator.f90's MPI_REDUCE of quick_qm_struct%o lands the
        ! fully-summed operator on master only (MPI_REDUCE, not Allreduce);
        ! every other rank is left holding its own local, partial
        ! contribution. dense/co/E and the cutoffs below are all rebroadcast
        ! to resync non-master ranks, but o itself was not -- this call was
        ! commented out since src/dnc/dncscf.f90 was first split into its
        ! own file (commit 78dcdd6c, 2021), carried forward unchanged through
        ! every rebase since. Restoring it keeps every rank's operator
        ! consistent for the rest of the cycle (per-fragment diagonalization
        ! included), instead of non-master ranks working from a stale,
        ! un-reduced o.
        call MPI_BCAST(quick_qm_struct%o,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%dense,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%co,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%E,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_method%integralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_method%primLimit,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
        ! Now Xdcsub has been distributed on each MPI process
!        call MPI_BCAST(Xdcsub,np*NNMax*NNMax,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BARRIER(quick_comm,quick_mpi_error)
     endif
#endif

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     if(quick_method%bGPU) then

        if (quick_method%DFT &
#ifdef CEW
        .or. quick_cew%use_cew &
#endif
        )then

        call gpu_upload_dft_grid(quick_dft_grid%gridxb, quick_dft_grid%gridyb,quick_dft_grid%gridzb, &
        quick_dft_grid%gridb_sswt, quick_dft_grid%gridb_weight, quick_dft_grid%gridb_atm, &
        quick_dft_grid%bin_locator, quick_dft_grid%basf, quick_dft_grid%primf, quick_dft_grid%basf_counter, &
        quick_dft_grid%primf_counter, quick_dft_grid%bin_counter,quick_dft_grid%gridb_count, quick_dft_grid%nbins, &
        quick_dft_grid%nbtotbf, quick_dft_grid%nbtotpf, quick_method%isg, sigrad2, quick_method%DMCutoff, &
        quick_method%XCCutoff)

#if defined CUDA_MPIV || defined HIP_MPIV
        call mgpu_get_xclb_time(timer_cumer%TDFTlb)
#endif

        endif
     endif
#endif

!-----------------------------------------------
!     c_chg=2.0000000000D+00
!     c_zeta=7.5000000000D-01
!     c_coords(1)=1.5000000000D+00
!     c_coords(2)=2.5000000000D+00
!     c_coords(3)=3.5000000000D+00
!
!     call computeLRI(c_coords,c_zeta,c_chg)
!-----------------------------------------------

   allocate(allerror(nbasis,nbasis,quick_method%maxdiisscf), stat=ierr1)
   if (ierr1 /= 0) then
      call PrtErr(iOutFile,'Could not allocate the divide and conquer DIIS error history.')
      ierr = 34
      return
   endif
   allocate(alloperator(nbasis,nbasis,quick_method%maxdiisscf), stat=ierr1)
   if (ierr1 /= 0) then
      call PrtErr(iOutFile,'Could not allocate the divide and conquer DIIS operator history.')
      ierr = 34
      return
   endif

   bCalc1e = .true.
   diisdone=.false.
   deltaO = .false.
   idiis=0
   ndd=0
  ! Now Begin DIIS
   do while (.not.diisdone)

   ! Only the master evaluates the Fermi level, so give every rank a defined
   ! value before the convergence test below reads it.
   fermi_ok = .true.

   RECORD_TIME(timer_begin%TSCF)
  !--------------------------------------------
  ! 1)  Form the operator matrix for step i, O(i).
  !--------------------------------------------
  !temp=Sum2Mat(quick_qm_struct%dense,quick_qm_struct%s,nbasis)

  ! Determine dii cycle and scf cycle
   idiis=idiis+1
   jscf=jscf+1

   if(idiis.le.quick_method%maxdiisscf)then
      IDIISfinal=idiis; iidiis=idiis
   else
      IDIISfinal=quick_method%maxdiisscf; iidiis=1
   endif

  !-----------------------------------------------
  ! Before Delta Densitry Matrix, normal operator is implemented here
  !-----------------------------------------------
  ! Triger Operator timer
   RECORD_TIME(timer_begin%TOp)

  ! if want to calculate operator difference?
   if(jscf.ge.quick_method%ncyc) deltaO = .true.
   if(quick_method%dcmp2only) deltaO = .false.

   if (quick_method%debug)  call debug_SCF(jscf)

   call scf_operatordc(deltaO)

   ! How many electrons does the starting density actually hold?
   !
   ! This is the first point at which the question can be asked: the overlap is
   ! only built by get1e inside the operator build just above, so a trace taken
   ! any earlier -- in MFCC_initial_guess, say -- sees an overlap of zeros and
   ! reports nothing. The density here is still the guess, because forming the
   ! operator does not change it.
   !
   ! An MFCC guess is a sum of fragment blocks minus cap blocks that must
   ! telescope to the whole molecule exactly once. If a block is scattered to
   ! the wrong offset the trace is the cheapest thing that notices, and it
   ! separates a misassembled guess from a poor but well formed one. A guess
   ! that is merely approximate still holds nelec electrons to within a little.
   if (jscf .eq. 1) then
      trdens = 0.0d0
      do itrc=1,nbasis
         do jtrc=1,nbasis
            trdens = trdens + quick_qm_struct%dense(jtrc,itrc)*quick_qm_struct%s(jtrc,itrc)
         enddo
      enddo
      ! Reported only when it is wrong, and in debug. This runs inside the SCF,
      ! which puts anything printed here between the "Begin Energy Calculation"
      ! and "End Energy calculation" markers -- the window the regression suite
      ! extracts as a test's energy record. An unconditional line there shifts
      ! every following line by one and fails every DIVCON energy test on a
      ! purely cosmetic diff.
      if (quick_method%debug) &
            write(ioutfile,'(" Starting density holds ",f16.6," electrons (expected ",i0,")")') &
            trdens, quick_molspec%nelec
      if (abs(trdens - dble(quick_molspec%nelec)) .gt. 0.01d0*dble(quick_molspec%nelec)) then
         call PrtWrn(iOutFile,'The starting density does not hold the right number of electrons.')
         write(ioutfile,'("|          recovered ",f16.6," against ",i0," expected, ",f9.2," % off.")') &
               trdens, quick_molspec%nelec, &
               100.0d0*(trdens-dble(quick_molspec%nelec))/dble(quick_molspec%nelec)
         write(ioutfile,'("|          Too much density makes the Coulomb term swamp the nuclear")')
         write(ioutfile,'("|          attraction, which drives every orbital energy positive and")')
         write(ioutfile,'("|          the energy with it. Suspect how the guess was assembled.")')
         write(ioutfile,'(a)')
      endif
      call flush(ioutfile)
   endif

!   if (quick_method%QCint) then
!   if (jscf .eq. 2) then
!      call Onedivided
!      do itt=1, np
!         write(filename,'(a,I0,a)')'1eint',itt,'.txt'
!         call quick_open(iOneIntFile,filename,'U','F','R',.false.,ierr1)
!         write(ioneintfile,'(" 1E INTEGRALS")')
!         call PriSym(ioneintfile,nbasisdc(itt),Onedcsub(:,:,itt),'f14.8')
!      enddo
!      close(ioneintfile)
!      call quick_open(iTwoIntFile,TwoIntFileName,'U','F','R',.false.,ierr1)
!      write(itwointfile,'(" 2E INTEGRALS")')
!      npair = (nbasis*(nbasis+1))/2
!      ns8 = (npair*(npair+1))/2
!      do ijkl=1,ns8
!         write(itwointfile,*)quick_qm_struct%aoint2e(ijkl)
!      enddo
!      close(itwointfile)
!   endif
!   endif


   quick_qm_struct%denseOld(:,:) = quick_qm_struct%dense(:,:)

   if (quick_method%debug)  call debug_SCF(jscf)

   ! Terminate Operator timer
   RECORD_TIME(timer_end%TOp)
   !------------- MASTER NODE -------------------------------
   if (master) then

! DENSDIIS replaces this whole block with Pulay mixing on the density, done
! after the subsystem diagonalisation where the residual actually exists.
if (.not.diisoff .and. .not.quick_method%densdiis) then

      !-----------------------------------------------
      ! End of Delta Matrix
      !-----------------------------------------------
      RECORD_TIME(timer_begin%TDII)

      !if (quick_method%debug)  write(ioutfile,*) "hehe hf"
      !if (quick_method%debug)  call debug_SCF(jscf)

      !-----------------------------------------------
      ! 2)  Form error matrix for step i.
      ! e(i) = ODS - SDO
      !-----------------------------------------------
      ! The matrix multiplier comes from Steve Dixon. It calculates
      ! C = Transpose(A) B.  Thus to utilize this we have to make sure that
      ! the
      ! A matrix is symetric. First, calculate DENSE*S and store in the
      ! scratch
      ! matrix hold.Then calculate O*(DENSE*S).  As the operator matrix is
      ! symmetric, the
      ! above code can be used. Store this (the ODS term) in the all error
      ! matrix.

      ! The first part is ODS

      call MAT_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%dense, &
            nbasis, quick_qm_struct%s, nbasis, 0.0d0, quick_scratch%hold,nbasis)

      call MAT_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%o, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)

      ! Then subtract SDO in place, the way the conventional SCF does it: one
      ! accumulating multiply with alpha=-1 and beta=1 rather than a second
      ! product followed by an element loop.
      call MAT_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%dense, &
            nbasis, quick_qm_struct%o, nbasis, 0.0d0, quick_scratch%hold,nbasis)
      call MAT_DGEMM ('n', 'n', nbasis, nbasis, nbasis, -1.0d0, quick_qm_struct%s, &
                 nbasis, quick_scratch%hold, nbasis, 1.0d0, quick_scratch%hold2,nbasis)

      ! hold2 now holds e(i) = ODS - SDO
      allerror(:,:,iidiis) = quick_scratch%hold2(:,:)

      errormax = 0.d0
      do I=1,nbasis
         do J=1,nbasis
            errormax = max(allerror(J,I,iidiis),errormax)
         enddo
      enddo

      !-----------------------------------------------
      ! 3)  Move e to an orthogonal basis.  e'(i) = Transpose[X] .e(i). X
      ! X is symmetric, but we do not know anything about the symmetry of  e.
      ! The easiest way to do this is to calculate e(i) . X , store
      ! this in HOLD, and then calculate Transpose[X] (.e(i) . X)
      !-----------------------------------------------
      quick_scratch%hold2(:,:) = allerror(:,:,iidiis)


      call MAT_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_scratch%hold2, &
            nbasis, quick_qm_struct%x, nbasis, 0.0d0, quick_scratch%hold,nbasis)

      call MAT_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%x, &
            nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
      allerror(:,:,iidiis) = quick_scratch%hold2(:,:)
      !-----------------------------------------------
      ! 4)  Store the e'(I) and O(i).
      ! e'(i) is already stored.  Simply store the operator matrix in
      ! all operator.
      !-----------------------------------------------

      if(idiis.le.quick_method%maxdiisscf)then
         alloperator(:,:,iidiis) = quick_qm_struct%o(:,:)
      else
         do K=1,quick_method%maxdiisscf-1
            alloperator(:,:,K) = alloperator(:,:,K+1)
         enddo
         alloperator(:,:,quick_method%maxdiisscf) = quick_qm_struct%o(:,:)
      endif

      !-----------------------------------------------
      ! 5)  Form matrix B, which is:
      !       _                                                 _
      !       |                                                   |
      !       |  B(1,1)      B(1,2)     . . .     B(1,J)      -1  |
      !       |  B(2,1)      B(2,2)     . . .     B(2,J)      -1  |
      !       |  .            .                     .          .  |
      ! B =   |  .            .                     .          .  |
      !       |  .            .                     .          .  |
      !       |  .            .                     .          .  |
      !       |  B(I,1)      B(I,2)     . . .     B(I,J)      -1  |
      !       | -1            -1        . . .      -1          0  |
      !       |_                                                 _|

      ! Where B(i,j) = Trace(e(i) Transpose(e(j)))
      ! According to an example done in mathematica, B12 = B21.  Note that
      ! the rigorous proof of this phenomenon is left as an exercise for the
      ! reader.  Thus the first step is copying BCOPY to B.  In this way we
      ! only have to recalculate the new elements.
      !-----------------------------------------------
      do I=1,IDIISfinal
         do J=1,IDIISfinal
            B(J,I) = BCOPY(J,I)
         enddo
      enddo

      if(IDIIS.gt.quick_method%maxdiisscf)then
         do I=1,IDIISfinal-1
            do J=1,IDIISfinal-1
               B(J,I) = BCOPY(J+1,I+1)
            enddo
         enddo
      endif

      ! Now copy the current matrix into HOLD2 transposed.  This will be the
      ! Transpose[ej] used in B(i,j) = Trace(e(i) Transpose(e(j)))
      quick_scratch%hold2(:,:) = allerror(:,:,iidiis)

      do I=1,IDIISfinal
         ! Copy the transpose of error matrix I into HOLD.
         quick_scratch%hold(:,:) = allerror(:,:,I)

         ! Calculate and sum together the diagonal elements of e(i)
         ! Transpose(e(j))).
         BIJ=Sum2Mat(quick_scratch%hold2,quick_scratch%hold,nbasis)

         ! Now place this in the B matrix.
         if(idiis.le.quick_method%maxdiisscf)then
            B(iidiis,I) = BIJ
            B(I,iidiis) = BIJ
         else
            if(I.gt.1)then
               B(quick_method%maxdiisscf,I-1)=BIJ
               B(I-1,quick_method%maxdiisscf)=BIJ
            else
               B(quick_method%maxdiisscf,quick_method%maxdiisscf)=BIJ
            endif
         endif
      enddo

      if(idiis.gt.quick_method%maxdiisscf)then
         quick_scratch%hold(:,:) = allerror(:,:,1)
         do J=1,quick_method%maxdiisscf-1
            allerror(:,:,J) = allerror(:,:,J+1)
         enddo
         allerror(:,:,quick_method%maxdiisscf) = quick_scratch%hold(:,:)
      endif

      ! Now that all the BIJ elements are in place, fill in all the column
      ! and row ending -1, and fill up the rhs matrix.

      do I=1,IDIISfinal
         B(I,IDIISfinal+1) = -1.d0
         B(IDIISfinal+1,I) = -1.d0
      enddo
      do I=1,IDIISfinal
         RHS(I) = 0.d0
      enddo
      RHS(IDIISfinal+1) = -1.d0
      B(IDIISfinal+1,IDIISfinal+1) = 0.d0

      ! Now save the B matrix in Bcopy so it is available for subsequent
      ! iterations.
      do I=1,IDIISfinal
         do J=1,IDIISfinal
            BCOPY(J,I)=B(J,I)
         enddo
      enddo

      !-----------------------------------------------
      ! 6)  Solve B*COEFF = RHS which is:
      ! _                                             _  _  _     _  _
      ! |                                               ||    |   |    |
      ! |  B(1,1)      B(1,2)     . . .     B(1,J)  -1  ||  C1|   |  0 |
      ! |  B(2,1)      B(2,2)     . . .     B(2,J)  -1  ||  C2|   |  0 |
      ! |  .            .                     .      .  ||  . |   |  0 |
      ! |  .            .                     .      .  ||  . | = |  0 |
      ! |  .            .                     .      .  ||  . |   |  0 |
      ! |  B(I,1)      B(I,2)     . . .     B(I,J)  -1  ||  Ci|   |  0 |
      ! | -1            -1        . . .      -1      0  || -L |   | -1 |
      ! |_                                             _||_  _|   |_  _|
      !
      !-----------------------------------------------

      BSAVE(:,:) = B(:,:)
      call LSOLVE(IDIISfinal+1,quick_method%maxdiisscf+1,B,RHS,W,quick_method%DMCutoff,COEFF,LSOLERR)

      IDIIS_Error_Start = 1
      IDIIS_Error_End   = IDIISfinal
      111     IF (LSOLERR.ne.0 .and. IDIISfinal > 0)then
         IDIISfinal=Idiisfinal-1
         do I=1,IDIISfinal+1
            do J=1,IDIISfinal+1
               B(I,J)=BSAVE(I+IDIIS_Error_Start,J+IDIIS_Error_Start)
            enddo
         enddo
         IDIIS_Error_Start = IDIIS_Error_Start + 1

         do i=1,IDIISfinal
            RHS(i)=0.0d0
         enddo

         RHS(IDIISfinal+1)=-1.0d0

         call LSOLVE(IDIISfinal+1,quick_method%maxdiisscf+1,B,RHS,W,quick_method%DMCutoff,COEFF,LSOLERR)

         goto 111
      endif

      !-----------------------------------------------
      ! 7) Form a new operator matrix based on O(new) = [Sum over i]
      ! c(i)O(i)
      ! If the solution to step eight failed, skip this step and revert
      ! to a standard scf cycle.
      !-----------------------------------------------
      ! Xiao HE 07/20/2007,if the B matrix is ill-conditioned, remove the
      ! first,second... error vector
      if (LSOLERR == 0) then
         do J=1,nbasis
            do K=1,nbasis
               OJK=0.d0
               do I=IDIIS_Error_Start, IDIIS_Error_End
                  OJK = OJK + COEFF(I-IDIIS_Error_Start+1) * alloperator(K,J,I)
               enddo
               quick_qm_struct%o(J,K) = OJK
            enddo
         enddo

      endif

      ! TDII Timer needs to be checked when start MPI implementation
      RECORD_TIME(timer_end%TDII)

endif
   endif
   ! if (master)

#ifdef MPIV
   if (bMPI .and. .not.(quick_method%mmembed .and. quick_method%mmscope .eq. 1)) then
      call MPI_BCAST(quick_qm_struct%o,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
   endif
#endif

      !-----------------------------------------------
      ! 8) Diagonalize the operator matrix to form a new density matrix.
      ! First you have to transpose this into an orthogonal basis, which
      ! is accomplished by calculating Transpose[X] . O . X.
      !-----------------------------------------------

  ! Original DnC implementation above used HF and deltaHF
  ! subroutines and had different structure.
  ! Need to carefully think about how MPI can be implemented
  ! in new structure of the DnC code.

         !--------------------------------------------
         ! Form extract subsystem operator from full system
         !--------------------------------------------
         ! Under MMEMBED each fragment's operator is built on its own rather
         ! than sliced out of a shared global one, because the same basis pair
         ! carries a different value in different fragments once the fragments
         ! have different QM regions. See mm_embed_operator.f90.
         ! Under MMEMBED, ODCSub was filled by mm_embed_build_operators inside
         ! scf_operatordc, which replaced the global build rather than running
         ! after it. There is no global operator to slice.
         ! Only MMSUBSYS fills ODCSub itself (inside scf_operatordc). The pair
         ! and distance boundaries leave a global operator to slice, exactly as
         ! plain DnC does.
         ! Odivided slices only the fragments this rank will diagonalize
         ! below, selecting them with the same "myrank = 0; if (bMPI) myrank =
         ! quick_comm_rank" rule as that loop. The two must keep agreeing: if
         ! the slicer ever picks fragments from quick_comm_rank directly while
         ! the loop here picks them from myrank, then on any path that sets
         ! bMPI = .false. without resetting the rank every fragment of rank
         ! 0's share goes unsliced and every one of rank r's share
         ! undiagonalized, which shows up as a wrong answer and not a crash.
         !
         ! NOTE: dnc_uscf.f90:599 also calls Odivided, but its own subsystem
         ! loops (dnc_uscf.f90:613, :759) are still "do itt = 1, np". Under
         ! MPI the open-shell path therefore slices 1/nranks of the fragments
         ! and then diagonalizes all of them, so it needs either the same
         ! distribution as here or a slicer that is told which fragments to do.
         if (.not.(quick_method%mmembed .and. quick_method%mmscope .eq. 1)) call Odivided

      !============================================
      ! Now begin to diag O of subsystems:
      ! which is to do DIV part
      !============================================

      Ttmp=0.0d0

      allocate(holddc(NNMax,NNMax))
      allocate(dcco(NNMax,NNMax))
      allocate(VECtemp(NNMax,NNMax))

#ifdef MPIV
      ! Nothing to pre-zero or reduce here any more. eValDCSub and coDCSub are
      ! allocated per rank (NNMax x nfrags) and the loop below fills every one
      ! of this rank's entries, so each rank ends up with its own complete
      ! local table. The zero-then-MPI_SUM dance that used to live here only
      ! made sense while the arrays were global; with local indexing the sum
      ! would be adding unrelated fragments together.
      !
      ! DC-MP2 still wants all np subsystems, which no rank has. That is
      ! refused up front in inidivcon rather than papered over here.
      do ifrag=1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt=1,np
         ifrag=itt
#endif
         ! DNCCAPOP (route (a) step 4b): diagonalise the fragment's FULL
         ! capped index space. ODCSub carries the capped operator from
         ! mm_embed_build_operators_frag and XDCSub the capped
         ! orthogonalisation from divideX, so this is the one bound that
         ! decides whether the cap functions are variational degrees of
         ! freedom or dead rows. Without DNCCAPOP it is nbasisdc(itt), the
         ! real block alone, and nothing changes.
         if (quick_method%dnccapop) then
            nkcap = ndcbas(itt)
         else
            nkcap = nbasisdc(itt)
         endif
         ! pass value for convience reason
         !nbasis=nkcap    ! basis set for fragment

         NtempN=nkcap

#if (defined(CUDA) || defined(CUDA_MPIV)) && !defined(HIP)

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Odcsub(1,1,ifrag), &
                 NNMax, Xdcsub(1,1,ifrag), NNMax, 0.0d0, holddc,NNMax)

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, holddc, NNMax, 0.0d0, Odcsub(1,1,ifrag),NNMax)

#elif defined HIP || defined HIP_MPIV

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Odcsub(1,1,ifrag), &
                 NNMax, Xdcsub(1,1,ifrag), NNMax, 0.0d0, holddc,NNMax)

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, holddc, NNMax, 0.0d0, Odcsub(1,1,ifrag),NNMax)

#else
           call DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Odcsub(1,1,ifrag), &
                 NNMax, Xdcsub(1,1,ifrag), NNMax, 0.0d0, holddc,NNMax)

           call DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, holddc, NNMax, 0.0d0, Odcsub(1,1,ifrag),NNMax)
#endif


           ! Now diagonalize the operator matrix. MAT_DIAG is the architecture
           ! agnostic wrapper; it dispatches to MAGMA/rocSOLVER/LAPACK as
           ! appropriate for the current build.
           !
           ! The CUDA branch used to call a 9-argument "cuda_diag" meant to
           ! fuse both DGEMMs and the diagonalization into one GPU routine.
           ! That routine (fortran_thunking.c, ~line 6465) was never finished
           ! and is entirely commented out, so the call silently linked
           ! against the unrelated 5-parameter CUDA_DIAG in quick_cusolver.c
           ! (used by MAT_DIAG/divideX): Fortran passed 9 arguments, the C
           ! function read only 5, so its dim1/dim2 parameters received the
           ! addresses of Xdcsubtemp/quick_scratch%hold (double arrays) and
           ! read raw bytes of their contents as integers -- the astronomical
           ! garbage dims ("cudaMalloc failed in CUDA_DIAG: dim=-61644975...")
           ! seen once the real job's DnC SCF ran deep enough to reach this
           ! per-subsystem re-diagonalization on a system big enough to need
           ! it (gly6 6-31G*, GPU MFCC+DIVCON, 2026-10-09; the first call
           ! that also failed, "holddc", was used before anything wrote to
           ! it, since the fused kernel never did the first DGEMM either).
           ! Fixed by giving CUDA the same explicit two-DGEMM + MAT_DIAG
           ! sequence already used (and already test-covered) by HIP/CPU.
           ! Reads this fragment's block of ODCSub in place (LDA = NNMax, order
           ! NtempN) and writes the eigenvalues straight into column itt of
           ! eValDCSub, which is contiguous now that it is (NNMax,np). The
           ! staging copies into Odcsubtemp and EVAL1temp that used to bracket
           ! this call are gone: ODCSub already holds the transformed operator
           ! from the second DGEMM above, and MAT_DIAG takes A as intent(in),
           ! so copying it out again afterwards was writing back what was
           ! already there.
           RECORD_TIME(timer_begin%TDiag)
           call MAT_DIAG(Odcsub(1,1,ifrag), NNMax, NtempN, eValDCSub(1,ifrag), VECtemp)
           RECORD_TIME(timer_end%TDiag)

         Ttmp=Ttmp+timer_end%TDiag-timer_begin%TDiag
         timer_cumer%TDiag=timer_cumer%TDiag+timer_end%TDiag-timer_begin%TDiag   ! Global dc diag time

         !---------------------------------------------
         ! Calculate C = XC' and form a new density matrix.
         ! The C' is from the above diagonalization.
         !---------------------------------------------

           ! VECtemp's leading dimension is NNMax now that MAT_DIAG writes it
           ! with LDA = NNMax, so LDB must follow.
           call MAT_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, VECtemp, NNMax, 0.0d0, dcco,NNMax)

         do I=1,nkcap
            do J=1,nkcap
               codcsub(I,J,ifrag)=dcco(I,J)
               codcsubtran(I,J,ifrag)=dcco(I,J)
            enddo
         enddo
      enddo
      if (allocated(holddc)) deallocate(holddc)
      if (allocated(dcco)) deallocate(dcco)
      if (allocated(VECtemp)) deallocate(VECtemp)

#ifdef MPIV
      ! No reduction of eValDCSub / coDCSub here. Once those arrays became
      ! per-rank (NNMax x nfrags) there is nothing to reassemble: each rank's
      ! copy is already complete for the fragments it owns, and MPI_SUM over
      ! them would add fragment k of one rank to fragment k of another, which
      ! are different subsystems. The element counts np*NNMax and
      ! NNMax*NNMax*np that the old calls used are also now larger than the
      ! allocations, so leaving them in would have overrun the buffers.
      !
      ! DC-MP2, the one consumer that needs all np subsystems, is refused in
      ! inidivcon when the arrays are distributed.

      ! TEMPORARY DIAGNOSTIC (stage 3 of 3) -- delete once the parallel DnC
      ! SCF matches. See the DBGDC block before the loop for how to read it.
      if (quick_method%debug) then
#ifdef MPIV
         do ifrag=1, mpi_dc_fragn(myrank)
            itt = mpi_dc_frag(myrank, ifrag)
#else
         do itt=1,np
            ifrag=itt
#endif
            dbg_evl = 0.0d0
            do I=1,nbasisdc(itt)
               dbg_evl = dbg_evl + abs(evaldcsub(I,ifrag))
            enddo
            write(ioutfile,'("DBGDC cyc",i4," frag",i6," EVL ",es22.14)') jscf, itt, dbg_evl
         enddo
         call flush(ioutfile)
      endif
#endif

      quick_scratch%hold(:,:) = quick_qm_struct%dense(:,:)

      !nbasis=nbasissave
      !--------------------------------------------
      ! Next step is to calculate fermi energy and renormalize
      ! the density matrix
      !--------------------------------------------

   call fermiSCF(efermi,jscf,fermi_ok)

   if (master) then
      ! A failed Fermi search past the initial cycles means the density matrix is
      ! not converging onto the right electron count. Stop rather than iterate on
      ! a meaningless density; ALLOW_BAD_SCF overrides, as it does elsewhere.
      if (.not.fermi_ok .and. jscf.gt.MIN_SCF .and. .not.quick_method%allow_bad_scf) then
         ierr = 43
         if (allocated(allerror))    deallocate(allerror)
         if (allocated(alloperator)) deallocate(alloperator)
         return
      endif

      ! Now check for convergence. pchange is the max change
      ! and prms is the rms
      PCHANGE=0.d0
      do I=1,nbasis
         do J=1,nbasis
            PCHANGE=max(PCHANGE,abs(quick_qm_struct%dense(J,I)-quick_scratch%hold(J,I)))
         enddo
      enddo
      PRMS = rms(quick_qm_struct%dense,quick_scratch%hold,nbasis)

      !-----------------------------------------------
      ! DENSDIIS: Pulay (Anderson) mixing on the density.
      !
      ! This is the point the Fock-space DIIS above cannot reach. Divide and
      ! conquer defines a map P -> A(P): build the Fock from P, diagonalise the
      ! subsystems, renormalise to the electron count. Right here, hold is the
      ! density that went into that map this cycle and dense is what came out,
      ! so R = dense - hold is the residual of A at that point. It is the
      ! quantity that actually goes to zero at self consistency, unlike FDS-SDF,
      ! which keeps a floor set by the inter-subsystem blocks the partition
      ! throws away (0.2247 on gly6/6-31G*, from cycle two to the last one).
      !
      ! Extrapolating the density needs no pairing with a Fock at all, which is
      ! what makes it well defined here: mixing the Fock requires knowing which
      ! Fock produced which residual, and after the first extrapolation the Fock
      ! being diagonalised is a combination that is not H of any single density.
      !
      ! The history reuses allerror for the residuals and alloperator for the
      ! output densities; both are already (nbasis,nbasis,maxdiisscf).
      !-----------------------------------------------
      if (quick_method%densdiis) then
         ndd = ndd + 1
         if (ndd .le. quick_method%maxdiisscf) then
            islot = ndd
         else
            do K=1,quick_method%maxdiisscf-1
               allerror(:,:,K)    = allerror(:,:,K+1)
               alloperator(:,:,K) = alloperator(:,:,K+1)
            enddo
            islot = quick_method%maxdiisscf
         endif
         nddfinal = min(ndd,quick_method%maxdiisscf)

         allerror(:,:,islot)    = quick_qm_struct%dense(:,:) - quick_scratch%hold(:,:)
         alloperator(:,:,islot) = quick_qm_struct%dense(:,:)

         ! Report the residual, which now decays, in place of the stagnant
         ! commutator norm the default path prints.
         errormax = maxval(abs(allerror(:,:,islot)))

         do I=1,nddfinal
            do J=I,nddfinal
               BIJ = Sum2Mat(allerror(:,:,I),allerror(:,:,J),nbasis)
               B(J,I) = BIJ
               B(I,J) = BIJ
            enddo
         enddo
         do I=1,nddfinal
            B(I,nddfinal+1) = -1.d0
            B(nddfinal+1,I) = -1.d0
            RHS(I) = 0.d0
         enddo
         B(nddfinal+1,nddfinal+1) = 0.d0
         RHS(nddfinal+1) = -1.d0

         if (nddfinal .gt. 1) then
            call LSOLVE(nddfinal+1,quick_method%maxdiisscf+1,B,RHS,W, &
                  quick_method%DMCutoff,COEFF,LSOLERR)
            ! A singular B means the residuals are linearly dependent, which is
            ! what happens once they are converged. Keep the plain iterate then.
            if (LSOLERR .eq. 0) then
               quick_qm_struct%dense(:,:) = 0.0d0
               do I=1,nddfinal
                  quick_qm_struct%dense(:,:) = quick_qm_struct%dense(:,:) &
                        + COEFF(I)*alloperator(:,:,I)
               enddo
            endif
         endif
      endif

      tmp = quick_method%integralCutoff
      call adjust_cutoff(PRMS,PCHANGE,quick_method,ierr)  !from quick_method_module
   endif
   ! end if (master)

      !------ MPI/ALL NODES --------------------------------------------
      RECORD_TIME(timer_end%TSCF)
      timer_cumer%TSCF=timer_cumer%TSCF+timer_end%TSCF-timer_begin%TSCF
      timer_cumer%TDII=timer_cumer%TDII+timer_end%TDII-timer_begin%TDII
      timer_cumer%TOp=timer_cumer%TOp+timer_end%TOp-timer_begin%TOp
      !------ END MPI/ALL NODES ----------------------------------------


      ! The assigment of nelecmp2sub is essential for correct work
      ! of DC-MP2 calculations
      if(quick_method%MP2)then
#ifdef MPIV
      nelecmp2sub(:)=0
      do ifrag=1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt=1,np
         ifrag=itt
#endif
            natt=0
            do k=1,nbasisdc(itt)
               if (evaldcsub(k,ifrag).lt.efermi(1)) then
                  natt=natt+1
               endif
            enddo
            nelecmp2sub(itt)=natt*2
         enddo
#ifdef MPIV
      if (bMPI) then
         call MPI_ALLREDUCE(MPI_IN_PLACE, nelecmp2sub, np, mpi_integer, MPI_SUM, quick_comm, IERROR)
      endif
#endif
      endif


   if (master) then

#ifdef USEDAT
      ! open data file then write calculated info to dat file
      SAFE_CALL(quick_open(iDataFile, dataFileName, 'R', 'U','R',.true.,ierr)
      rewind(iDataFile)
      call dat(quick_qm_struct, iDataFile)
      close(iDataFile)
#endif
      current_diis=mod(idiis-1,quick_method%maxdiisscf)
      current_diis=current_diis+1

      write (ioutfile,'("|",I3,1x)',advance="no") jscf
      if(quick_method%printEnergy)then
         write (ioutfile,'(F20.9,2x)',advance="no") quick_qm_struct%Eel+quick_qm_struct%Ecore
         if (jscf.ne.1) then
            write(ioutFile,'(E12.6,2x)',advance="no") oldEnergy-quick_qm_struct%Eel-quick_qm_struct%Ecore
         else
            write(ioutFile,'(4x,"------",4x)',advance="no")
         endif
         oldEnergy=quick_qm_struct%Eel+quick_qm_struct%Ecore
      endif
      write (ioutfile,'(F10.3,2x)',advance="no") timer_end%TSCF-timer_begin%TSCF
      if (.not.diisoff) then
         write (ioutfile,'(2x,I2,2x)',advance="no") current_diis
      else
         write (ioutfile,'(2x,"--",2x)',advance="no")
      endif
      write (ioutfile,'(2x,F8.2,2x,F8.2,2x)',advance="no") timer_end%TDII-timer_begin%TDII, &
            timer_end%TOp-timer_begin%TOp
      write (ioutfile,'(F8.2,4x)',advance="no") Ttmp
      write (ioutfile,'(E10.4,2x)',advance="no") errormax
      write (ioutfile,'(E10.4,2x,E10.4)')  PRMS,PCHANGE

      if (lsolerr /= 0) write (ioutfile,'(" DIIS FAILED !!", &
            & " PERFORM NORMAL SCF. (NOT FATAL.)")')

      ! fermi_ok guards against declaring convergence on a density that failed the
      ! normalization constraint: if it collapses, PRMS and PCHANGE both go to zero
      ! and the run would otherwise report a converged nuclear-repulsion energy.
      if (PRMS < quick_method%pmaxrms .and. pchange < quick_method%pmaxrms*100.d0 .and. jscf.gt.MIN_SCF &
            .and. fermi_ok)then
         if (quick_method%printEnergy) then
            write(ioutfile,'("| ",120("-"))')
         else
            write(ioutfile,'("| ",90("-"))')
         endif
         write (ioutfile,'("| REACH CONVERGENCE AFTER ",i3," CYCLES")') jscf
         write (ioutfile,'("| MAX ERROR = ",E12.6,2x," RMS CHANGE = ",E12.6,2x," MAX CHANGE = ",E12.6)') &
               errormax,prms,pchange
         write (ioutfile,'("| -----------------------------------------------")')
         if (quick_method%DFT .or. quick_method%SEDFT) then
            write (ioutfile,'(" ALPHA ELECTRON DENSITY    = ",F16.10)') quick_qm_struct%aelec
            write (ioutfile,'(" BETA ELECTRON DENSITY     = ",F16.10)') quick_qm_struct%belec
         endif

         if (quick_method%prtgap) write (ioutfile,'(" HOMO-LUMO GAP (EV) =",11x,F12.6)') &
               (quick_qm_struct%E((quick_molspec%nelec/2)+1) - quick_qm_struct%E(quick_molspec%nelec/2))*AU_TO_EV
         diisdone=.true.
         quick_method%scf_conv=.true.

         ! Route (a) step 4b's cap population used to be reported here. It moved
         ! below, past the diisdone broadcast: PDCSub and SMatrixDCSub are
         ! allocated per rank, so the total is a sum over all of them and the
         ! routine is collective -- which it cannot be from inside this
         ! master-only block.

!         if (quick_method%QCint) then
!            do itt=1, np
!               write(filename,'(a,I0,a)')'coeff',itt,'.txt'
!               call quick_open(iCoeffFile,filename,'U','F','R',.false.,ierr1)
!               write(icoefffile,'(" MO COEFFECIENTS")')
!               call PriSym(icoefffile,nbasisdc(itt),Codcsub(:,:,itt),'f14.8')
!            enddo
!            close(icoefffile)
!         endif

      endif
      ! The default path has to switch DIIS off here because its error vector
      ! stops carrying information once the density is close. Under DENSDIIS the
      ! residual keeps decaying, so mixing stays on for the whole run.
      if (PRMS < 1.0d-4 .and. .not.quick_method%densdiis) then
         diisoff=.true.
      endif
      if(jscf >= quick_method%iscf-1) then
         write (ioutfile,'(" RAN OUT OF CYCLES.  NO CONVERGENCE.")')
         write (ioutfile,'(" PERFORM FINAL NO INTERPOLATION ITERATION")')
         diisdone=.true.
         quick_method%scf_conv=.false.
      endif

      if((tmp .ne. quick_method%integralCutoff).and. .not.diisdone) then
         write(ioutfile, '("| -------------- 2E-INT CUTOFF CHANGE TO ", E10.4, " ------------")') quick_method%integralCutoff
      endif

      if(quick_method%dcmp2only) then
         diisdone=.true.
         quick_method%scf_conv=.true.
      endif

      if(write_molden) quick_molden%e_snapshots(jscf, quick_molden%iexport_snapshot) &
                       = quick_qm_struct%Eel+quick_qm_struct%Ecore

      flush(ioutfile)

   endif

#ifdef MPIV
   if (bMPI) then
      call MPI_BCAST(diisdone,1,mpi_logical,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_method%scf_conv,1,mpi_logical,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_qm_struct%dense,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_qm_struct%co,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_qm_struct%E,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_method%integralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_method%primLimit,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BARRIER(quick_comm,quick_mpi_error)
   endif
#endif

   ! Route (a) step 4b: how many electrons the caps ended up holding. Reported
   ! on the last cycle, whichever way the loop ends -- at convergence because
   ! that is the only point at which the number means anything, and on a
   ! failure to converge because then it is the first thing to look at, so it
   ! must not be the one number a failure hides.
   !
   ! Outside if(master) and after diisdone has been broadcast, because PDCSub
   ! and SMatrixDCSub are allocated per rank: the cap population is a sum over
   ! every rank's fragments, so the routine is collective. This single site
   ! replaces the two inside the master-only block above, which between them
   ! covered exactly the same two exits.
   if (diisdone .and. quick_method%dnccapop) call dnc_report_cap_electrons(iOutFile)

   if (quick_method%debug)  call debug_SCF(jscf)
  enddo

#if (defined CUDA || defined CUDA_MPIV) && !defined(HIP)
    if(master .and. write_molden) then
        quick_molden%nscf_snapshots(quick_molden%iexport_snapshot)=jscf
    endif
#endif

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
   if (quick_method%DFT &
#ifdef CEW
      .or. quick_cew%use_cew &
#endif
      )then
      if(quick_method%grad) then
        call gpu_delete_dft_dev_grid()
      else
        call gpu_delete_dft_grid()
      endif
   endif
#endif

!    call deallocate_quick_scf(ierr)

    if (allocated(allerror))    deallocate(allerror)
    if (allocated(alloperator)) deallocate(alloperator)

    return
end subroutine electdiisdc



!*******************************************************
! fermiSCF(fermidone
!-------------------------------------------------------
! Use iteriation method to calculate fermi energy
!
!
subroutine fermiSCF(efermi,jscf,fermi_ok)
   use quick_divcon_module, only: np, NNMax, dcsubn, dcsub, nbasisdc, eValDCSub, PDCSub, PDCSubtran, coDCSubtran, &
                                   coDCSub, DCLogic, invDCOverlap, mpi_dc_fragn, mpi_dc_frag
   use quick_basis_module, only: quick_basis, nbasis
   use quick_method_module, only: quick_method
   use quick_molspec_module, only: quick_molspec
   use quick_calculated_module, only: quick_qm_struct
   use quick_files_module, only: iOutFile
   use quick_mpi_module, only: bMPI, master
#if defined(MPIV)
   use quick_mpi_module, only: quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
   use mpi
#endif
   use quick_mm_embed_module, only: ndcbas
   implicit none
   logical fermidone
   integer jscf
   double precision :: efermi(10)
   ! .false. if the normalization constraint could not be satisfied, i.e. the
   ! assembled density does not hold quick_molspec%nelec electrons.
   logical, intent(out) :: fermi_ok

   ! Former implicit locals, declared explicitly with no change to their
   ! original implicit types.
   double precision :: arg, betah, boltz, deltae, denseji, diff, elecs, &
                        emax, emin, etoler, etotal, fermitemp, temp, &
                        temp1, temp2, tempk
   integer :: i, ii, iblockatom, imax, imin, itemp, itt, ittmax, ittmin, j, &
              jblockatom, jj, jtemp, jtt, jtt2, k, kstart1, kstart2, maxit, niter
   ! Per-fragment dimension of the MO and density blocks: nbasisdc(itt)
   ! normally, ndcbas(itt) once DNCCAPOP is on (route (a) step 4b). The GLOBAL
   ! density gather further down deliberately does NOT use this.
   integer :: nkcap

   ! Ef-independent weights of the factorized electron count, and the
   ! per-subsystem scratch used to build them. See the block below.
   double precision, allocatable :: gksub(:,:), aloc(:,:), bloc(:,:), cloc(:,:)
   double precision :: wocc
   integer :: nnmaxl, ntt, alloc_stat, myrank, ierror, ifrag
   ! (value,index) pairs for the MINLOC/MAXLOC reduction of the Fermi bracket.
   double precision :: ebuf_in(2), ebuf_out(2)

   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
      call MPI_BCAST(quick_qm_struct%s,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
!     already on each process
!      call MPI_BCAST(eValDCSub,np*NNMax,mpi_double_precision,0,quick_comm,quick_mpi_error)
!      call MPI_BCAST(coDCSub,NNMax*NNMax*np,mpi_double_precision,0,quick_comm,quick_mpi_error)
!      call MPI_BCAST(coDCSubtran,NNMax*NNMax*np,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BARRIER(quick_comm,quick_mpi_error)
   endif
#endif

   ! Boltzmann constant in eV/Kelvin:
   boltz = 8.617335408d0*0.00001d0/27.2116d0
   tempk=1000.0d0
   betah = 1.0d0/(boltz*tempk)
   etoler = 1.0d-8
   maxit = 100
   elecs=quick_molspec%nelec

   ! Determine the observed range of eigenvalues for all subsystems.
   ! This must run for np == 1 as well. Fragment elimination legitimately
   ! collapses the system to a single subsystem, and skipping this left the
   ! bracket at its sentinels, i.e. inverted (emin > emax), so the bisection
   ! below walked off to one end and saturated the occupations instead of
   ! finding the Fermi level.
   emin = 10000000.0d0
   emax =-10000000.0d0
   ! Remember which subsystem owns each end of the bracket. The Fermi level can
   ! only ever land inside it, so an implausible bracket is the earliest and
   ! clearest sign that a subsystem diagonalization returned nonsense -- and
   ! without naming the subsystem there is no way to tell one bad block from a
   ! genuinely broken operator.
   ittmin = 0
   ittmax = 0
   ! Scanned over this rank's own subsystems only, because the diagonalization
   ! in electdiisdc is split across ranks and eValDCSub holds valid entries
   ! only for the fragments this rank solved. The two ends are reduced below.
   ! Running this as do itt=1,np instead reads other ranks' stale (or on the
   ! first cycle uninitialised) eigenvalues into the bracket, which is silent:
   ! the bisection still converges, just onto the wrong Fermi level.
#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      imin = 1!nelecdcsub(itt)/2
      ! With the caps in the operator the fragment has more orbitals, and the
      ! highest of them is a cap virtual. The Fermi level has to be bracketed
      ! by the eigenvalues that actually exist, so this follows the capped
      ! dimension too.
      if (quick_method%dnccapop) then
         imax = ndcbas(itt)
      else
         imax = nbasisdc(itt)!nelecdcsub(itt)/2+1
      endif
!      if(mod(nelecdcsub(itt),2).eq.1)imax = nelecdcsub(itt)/2+2
      if (evaldcsub(imin,ifrag) .lt. emin) then
         emin = evaldcsub(imin,ifrag)
         ittmin = itt
      endif
      if (evaldcsub(imax,ifrag) .gt. emax) then
         emax = evaldcsub(imax,ifrag)
         ittmax = itt
      endif
   enddo

#ifdef MPIV
   if (bMPI) then
      ! MINLOC/MAXLOC rather than plain MIN/MAX so the subsystem index that
      ! owns each end survives the reduction -- that index is the whole point
      ! of the implausible-eigenvalue warning below, and a rank-local one
      ! would name a fragment that is not the global extremum.
      ebuf_in(1) = emin
      ebuf_in(2) = dble(ittmin)
      call MPI_ALLREDUCE(ebuf_in, ebuf_out, 1, MPI_2DOUBLE_PRECISION, MPI_MINLOC, quick_comm, IERROR)
      emin   = ebuf_out(1)
      ittmin = nint(ebuf_out(2))

      ebuf_in(1) = emax
      ebuf_in(2) = dble(ittmax)
      call MPI_ALLREDUCE(ebuf_in, ebuf_out, 1, MPI_2DOUBLE_PRECISION, MPI_MAXLOC, quick_comm, IERROR)
      emax   = ebuf_out(1)
      ittmax = nint(ebuf_out(2))
   endif
#endif

   ! A valence basis cannot produce orbital energies of this size. In STO-3G the
   ! deepest core is about -90 Hartree (sulfur 1s) and the highest virtual only a
   ! few Hartree, so anything past this bound means the eigenvalues themselves
   ! are wrong, not that the molecule is unusual. Saying so here, with the
   ! subsystem named, turns a run that merely fails to converge into one that
   ! points at the block to look at.
   if (emax .gt. 10.0d0 .or. emin .lt. -200.0d0) then
      if (master) then
         call PrtWrn(iOutFile,'A divide and conquer subsystem returned implausible orbital energies.')
         write(ioutfile,'("|          highest eigenvalue ",es16.8," in subsystem ",i6, &
               &" (",i6," basis functions)")') emax, ittmax, nbasisdc(max(ittmax,1))
         write(ioutfile,'("|          lowest  eigenvalue ",es16.8," in subsystem ",i6, &
               &" (",i6," basis functions)")') emin, ittmin, nbasisdc(max(ittmin,1))
         write(ioutfile,'("|          The Fermi level is bracketed by these, so it cannot come out")')
         write(ioutfile,'("|          sane either, and the assembled density will not be meaningful.")')
         write(ioutfile,'("|          Suspect the per-subsystem diagonalization or the operator it")')
         write(ioutfile,'("|          was handed, not the Fermi search below.")')
         write(ioutfile,'(a)')
         call flush(ioutfile)
      endif
   endif

   ! Use a bisection technique to determine the fermi energy.
   !        emax =emax+2.0d0
   elecs = quick_molspec%nelec
   niter = 0
   fermidone = .false.

   ! Occupation of a fully filled subsystem orbital.
   if (quick_method%UNRST) then
      wocc = 1.0d0
   else
      wocc = 2.0d0
   endif

   !------------------------------------------------------------------
   ! Precompute the Ef-independent weights g_K of the electron count.
   !
   ! The quantity the bisection drives to nelec is Tr(PS), and it factorizes
   ! exactly. Writing A for the partition-weighted overlap expressed in one
   ! subsystem's own numbering,
   !
   !     A^k_IJ = invdcoverlap(atom_I,atom_J) * S(I_global,J_global)  (dclogic=0)
   !            = 0                                                   (otherwise)
   !
   ! the assembled density satisfies
   !
   !     Tr(PS) = sum_k sum_K  w f(eps^k_K - Ef) g^k_K
   !     g^k_K  = sum_IJ A^k_IJ C^k_IK C^k_JK  =  C^k(:,K)^T A^k C^k(:,K)
   !
   ! and g^k_K carries no Ef dependence. So the Fermi search becomes a scalar
   ! root find costing O(total MOs) per step, instead of rebuilding every
   ! subsystem density and taking an O(nbasis^2) trace on every step. The
   ! density is assembled once, after Ef has converged, by the block that
   ! follows the loop.
   !
   ! This is the same sum grouped differently, not an approximation. The
   ! |f| >= 1e-11 screen is applied here as well, so the count the search
   ! converges on is the one the assembled density actually holds.
   !
   ! COdcsub and COdcsubtran are the same matrix: both are assigned dcco at
   ! the subsystem diagonalization above and nothing else ever writes them,
   ! which is what makes Pdcsub symmetric and lets one of them stand for both
   ! here. If that ever stops being true, this factorization needs revisiting
   ! and not just renaming.
   !------------------------------------------------------------------

   nnmaxl = 0
#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
#endif
      ! Has to follow the capped dimension, because that is what the bisection
      ! below indexes gksub with. Sizing this from nbasisdc while the search
      ! runs do K=1,ndcbas(itt) leaves the cap entries of gksub unwritten and
      ! past the end of the allocation. inidivcon already raises the global
      ! NNmax the same way (quick_mm_embed_module.f90:1467).
      if (quick_method%dnccapop) then
         nnmaxl = max(nnmaxl,ndcbas(itt))
      else
         nnmaxl = max(nnmaxl,nbasisdc(itt))
      endif
   enddo

#ifdef MPIV
   allocate(gksub(nnmaxl, mpi_dc_fragn(myrank)))
#else
   allocate(gksub(nnmaxl, np))
#endif
   allocate(aloc(nnmaxl,nnmaxl), bloc(nnmaxl,nnmaxl), &
            cloc(nnmaxl,nnmaxl), stat=alloc_stat)
   if (alloc_stat /= 0) then
      call PrtErr(iOutFile,'fermiSCF could not allocate the Fermi search weights.')
      write(ioutfile,'("          subsystems = ",i8,", largest subsystem = ",i8)') np, nnmaxl
      ! A multi-array allocate that fails may still have taken some of them,
      ! and this routine is re-entered every SCF cycle, so release whatever
      ! did get through rather than leaking it once per cycle.
      if (allocated(gksub)) deallocate(gksub)
      if (allocated(aloc))  deallocate(aloc)
      if (allocated(bloc))  deallocate(bloc)
      if (allocated(cloc))  deallocate(cloc)
      fermi_ok = .false.
      return
   endif

#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      ! Same capped dimension as the occupation loops that consume gksub. With
      ! this left at nbasisdc(itt) the cap orbitals get no weight computed but
      ! are still summed over during the search.
      if (quick_method%dnccapop) then
         ntt = ndcbas(itt)
      else
         ntt = nbasisdc(itt)
      endif

      ! Build A. Deliberately the same loop nest, the same Kstart bookkeeping
      ! and the same dclogic mask as the density assembly further down, so the
      ! local-to-global index mapping is identical by construction rather than
      ! by a second, independently written derivation of it.
      aloc(1:ntt,1:ntt) = 0.0d0
      Kstart1=0
      do jtt=1,dcsubn(itt)
         Iblockatom=dcsub(itt,jtt)
         do itemp=quick_basis%first_basis_function(Iblockatom),quick_basis%last_basis_function(Iblockatom)
            Kstart2=0
            do jtt2=1,dcsubn(itt)
               Jblockatom=dcsub(itt,jtt2)
               if(dclogic(itt,jtt,jtt2).eq.0)then
                  do jtemp=quick_basis%first_basis_function(Jblockatom),quick_basis%last_basis_function(Jblockatom)
                     i = Kstart1+itemp-quick_basis%first_basis_function(Iblockatom)+1
                     j = Kstart2+jtemp-quick_basis%first_basis_function(Jblockatom)+1
                     aloc(i,j) = aloc(i,j) &
                           + invdcoverlap(Iblockatom,Jblockatom)*quick_qm_struct%s(itemp,jtemp)
                  enddo
               endif
               Kstart2=Kstart2+quick_basis%last_basis_function(Jblockatom)-quick_basis%first_basis_function(Jblockatom)+1
            enddo
         enddo
         Kstart1=Kstart1+quick_basis%last_basis_function(Iblockatom)-quick_basis%first_basis_function(Iblockatom)+1
      enddo

      ! g^k_K = sum_I C_IK (A C)_IK, one DGEMM plus an O(n^2) contraction.
      cloc(1:ntt,1:ntt) = COdcsub(1:ntt,1:ntt,ifrag)
      call MAT_DGEMM('n','n',ntt,ntt,ntt,1.0d0,aloc,nnmaxl,cloc,nnmaxl,0.0d0,bloc,nnmaxl)
      do K=1,ntt
         temp1=0.0d0
         do I=1,ntt
            temp1=temp1+cloc(I,K)*bloc(I,K)
         enddo
         gksub(k,ifrag)=temp1
      enddo
   enddo

   ! Use iteriation method to calculate fermi energy
   do while ((niter .le. maxit).and.(.not.fermidone))

      efermi(1) = (emax + emin)/2.0d0

      ! Set fermi occupation numbers and contract them with the precomputed
      ! weights to get the number of electrons.
      niter = niter + 1

      temp = 0.0d0
#ifdef MPIV
      do ifrag=1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt=1,np
         ifrag = itt
#endif
         if (quick_method%dnccapop) then
            nkcap = ndcbas(itt)
         else
            nkcap = nbasisdc(itt)
         endif

         do K=1,nkcap
            deltae = evaldcsub(k,ifrag) - efermi(1)
            arg = betah*deltae
            ! Fermi Function part
            if(arg > 25.0d0)then
               fermitemp = 0.0d0
               elseif(arg < -25.0d0)then
               fermitemp = 1.0d0
            else
               fermitemp = 1.0d0/(1.0d0 + exp(arg))
            endif

            if(dabs(fermitemp).ge.0.00000000001d0)then
               temp = temp + wocc*fermitemp*gksub(k,ifrag)
            endif
         enddo
      enddo

#ifdef MPIV
      if (bMPI) then
         call MPI_ALLREDUCE(MPI_IN_PLACE, temp, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
      endif
#endif
      diff = abs(temp - elecs)

      !------------------------------------------------
      ! Throw away lower or upper half of interval, depending upon whether
      ! the computed number of electrons is too low or too high.  Note that
      ! raising the fermi energy increases the number of electrons because
      ! more mo's become fully occupied.
      !------------------------------------------------

      if (temp < elecs) then
         emin = efermi(1)
      else
         emax = efermi(1)
      endif

      if(diff < etoler) fermidone=.true.
   enddo

   deallocate(gksub, aloc, bloc, cloc)

   !------------------------------------------------------------------
   ! Assemble the density once, at the converged Ef. This is what the old
   ! loop left behind on its final pass, so Pdcsubtran, Pdcsub and dense all
   ! still hold exactly what the rest of the SCF reads.
   !------------------------------------------------------------------
   etotal = 0.0d0

   do ii=1,nbasis
      do jj=1,nbasis
         quick_qm_struct%dense(ii,jj)=0.0d0
      enddo
   enddo

   !--------------------------------------------
   ! Now Begin to transfer DENSE of subsystem to full system
   ! Puv(a)=2puv*sigma(fb(Ef-ei)*Cui(sub a)*Cvi(sub a)
   ! where puv is partion matrix=1,1/2 or 0
   ! fb is Fermi function
   ! Ef is the eigen energy
   ! Ei is Fermi energy which is unknow but can be get from normlization constraint
   !--------------------------------------------

#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      ! nkcap has to be set here too, not just before the two loop nests that
      ! follow. The merge kept upstream's assignment for those two and dropped
      ! the one belonging to this nest, which left nkcap undefined on the first
      ! fragment of the first cycle and stale afterwards. With it reading 0 the
      ! zeroing never happens, and since the nest below ACCUMULATES into
      ! Pdcsubtran the fragment density carries over from cycle to cycle --
      ! Tr(P S) then drifts away from nelec and the Fermi search cannot
      ! converge, which is the symptom this caused.
      if (quick_method%dnccapop) then
         nkcap = ndcbas(itt)
      else
         nkcap = nbasisdc(itt)
      endif

      do I=1,nkcap
         do J=1,nkcap
            Pdcsubtran(I,J,ifrag)=0.0d0
         enddo
      enddo
   enddo
#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      if (quick_method%dnccapop) then
         nkcap = ndcbas(itt)
      else
         nkcap = nbasisdc(itt)
      endif

      do K=1,nkcap
         deltae = evaldcsub(K,ifrag) - efermi(1)
         arg = betah*deltae
         ! Fermi Function part
         if(arg > 25.0d0)then
            fermitemp = 0.0d0
            elseif(arg < -25.0d0)then
            fermitemp = 1.0d0
         else
            fermitemp = 1.0d0/(1.0d0 + exp(arg))
         endif

         if(dabs(fermitemp).ge.0.00000000001d0)then
            do I=1,nkcap
               if (quick_method%UNRST) then
                  temp1=COdcsub(I,K,ifrag)*fermitemp
               else
                  temp1=COdcsub(I,K,ifrag)*fermitemp*2.0d0
               endif
               do J=I,nkcap
                  temp2=COdcsubtran(J,K,ifrag)
                  DENSEJI=temp1*temp2
                  Pdcsubtran(J,I,ifrag)=Pdcsubtran(J,I,ifrag)+DENSEJI
               enddo
            enddo
         endif
      enddo
   enddo

   ! And Puv are symmatry
#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      if (quick_method%dnccapop) then
         nkcap = ndcbas(itt)
      else
         nkcap = nbasisdc(itt)
      endif
      do I=1,nkcap
         do J=I,nkcap
            Pdcsub(I,J,ifrag)=Pdcsubtran(J,I,ifrag)
            Pdcsub(J,I,ifrag)=Pdcsub(I,J,ifrag)
         enddo
      enddo
   enddo

   !------------------------------------------------
   ! At this step, now we have Density matrix for subsystems for this cycle
   ! What we want to do is to transfer them to full-system density matrix
   !------------------------------------------------
   ! Xiao HE reconsider buffer area 07/17/2008
#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      Kstart1=0
      do jtt=1,dcsubn(itt)
         Iblockatom=dcsub(itt,jtt)
         do itemp=quick_basis%first_basis_function(Iblockatom),quick_basis%last_basis_function(Iblockatom)
            Kstart2=0
            do jtt2=1,dcsubn(itt)
               Jblockatom=dcsub(itt,jtt2)
               if(dclogic(itt,jtt,jtt2).eq.0)then
                  do jtemp=quick_basis%first_basis_function(Jblockatom),quick_basis%last_basis_function(Jblockatom)
                     quick_qm_struct%dense(itemp,jtemp)= quick_qm_struct%dense(itemp,jtemp)+ &
                           invdcoverlap(Iblockatom,Jblockatom)* &
                           Pdcsub(Kstart1+itemp-quick_basis%first_basis_function(Iblockatom)+1, &
                           Kstart2+jtemp-quick_basis%first_basis_function(Jblockatom)+1,ifrag)
                  enddo
               endif
               Kstart2=Kstart2+quick_basis%last_basis_function(Jblockatom)-quick_basis%first_basis_function(Jblockatom)+1
            enddo
         enddo
         Kstart1=Kstart1+quick_basis%last_basis_function(Iblockatom)-quick_basis%first_basis_function(Iblockatom)+1
      enddo
   enddo


   !------------------------------------------------
   ! The accuracy of this step is depend on the fermi energy with under normalization constraint
   ! Now calculate normalization and compare with no. of elections to rule the accurate of fermi energy
   !------------------------------------------------
   ! Measured once, from the density that was actually assembled, rather than
   ! carried over from the factorized count that drove the search. The two are
   ! the same sum and must agree, so taking the verdict from the density means
   ! a mistake in the g_K index mapping surfaces as a loud "did not converge"
   ! below instead of a quietly wrong density.
#ifdef MPIV
   if (bMPI) then
     call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%dense, nbasis*nbasis, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
   endif
#endif

   temp=0.0d0
   do i=1,nbasis
      do j=1,nbasis
         temp=temp+quick_qm_struct%dense(j,i)*quick_qm_struct%s(j,i)
      enddo
   enddo

   diff = abs(temp - elecs)
   fermidone = (diff < etoler)

   ! Report whether the normalization constraint was satisfied. Failure is not
   ! unusual on the first couple of SCF cycles and usually clears by itself, but
   ! if it persists the assembled density is not an nelec-electron density and
   ! every quantity derived from it is meaningless. The caller decides what to do;
   ! it must not report such a cycle as converged.
   fermi_ok = fermidone

   if (master) then
      if (.not.fermidone) then
         write(ioutfile,'(" WARNING: Fermi level search did not converge in ",i4," cycles.")') niter
         write(ioutfile,'("          electrons expected  = ",f16.8)') dble(elecs)
         write(ioutfile,'("          electrons recovered = ",f16.8)') temp
         write(ioutfile,'("          E(Fermi)            = ",es16.8)') efermi(1)
         write(ioutfile,'("          search bracket      = [",es16.8,",",es16.8,"]")') emin,emax
         write(ioutfile,'("          The density matrix does not hold the correct number of")')
         write(ioutfile,'("          electrons. Results from this cycle are not meaningful.")')
      endif

      ! At this point we get the fermi energy (Ei) and store for next cycle.
      ! es16.8 rather than f12.7: a diverged search overflows a fixed-width field
      ! and prints only asterisks, which hides the very number needed to debug it.
      ! Deliberately left as it was: this exact line appears in the saved outputs of
      ! the DIVCON regression tests. The bracket that confines the Fermi level is
      ! reported by the implausible-eigenvalue warning above instead, which costs
      ! nothing on a healthy run and says everything on a broken one.
      write (ioutfile,'("E(Fermi)    = ",es16.8,"  AFTER ",i3, " N.C. Cycles")') efermi(1),niter
      call flush(ioutfile)
   endif

end subroutine fermiSCF
