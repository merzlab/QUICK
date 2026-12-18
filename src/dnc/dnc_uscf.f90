#include "util.fh"

  ! electdiis
  !-------------------------------------------------------
  ! 11/02/2010 Yipu Miao: Add paralle option for HF calculation
  subroutine uelectdiisdc(jscf,ierr)

     use quick_size_module, only: MIN_SCF
     ! ODCSubtemp, Vtemp, EVAL1temp and IDEGEN1temp are deliberately NOT
     ! imported. They are divideX's per-fragment scratch, allocated and freed
     ! inside its own loop, so they are unallocated for the whole of the SCF --
     ! the beta loop's staging copy wrote into ODCSubtemp regardless. Keeping
     ! them out of scope is what stops that coming back.
     use quick_divcon_module, only: np, nbasisdc, ODCSub, XDCSub, coDCSub, coDCSubtran, eValDCSub, &
                                    VECtemp, &
                                    OBDCSub, cobDCSub, cobDCSubtran, eValbDCSub, &
                                    mpi_dc_fragn, mpi_dc_frag, NNMax
     use quick_basis_module, only: nbasis
     use quick_method_module, only: quick_method, adjust_Cutoff
     use quick_molspec_module, only: quick_molspec
     use quick_calculated_module, only: quick_qm_struct
     use quick_scratch_module, only: quick_scratch
     use quick_uscf_module, only: allocate_quick_uscf, deallocate_quick_uscf
     use quick_files_module, only: iOutFile, write_molden
     use quick_timer_module, only: timer_begin, timer_end, timer_cumer
     use quick_gridpoints_module
     use quick_uscf_operator_module, only: uscf_operator
!     use quick_scf_module
     use quick_oei_module, only: bCalc1e
     use quick_molden_module, only: quick_molden
     use quick_mpi_module, only: bMPI, master
#if defined(MPIV)
     use quick_mpi_module, only: quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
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

     logical :: diisdone = .false.  ! flag to indicate if diis is done
     logical :: deltaO   = .false.  ! delta Operator
     logical :: fermi_ok_a          ! did the alpha Fermi level search satisfy nelec?
     logical :: fermi_ok_b          ! did the beta Fermi level search satisfy nelecb?
     integer :: idiis = 0           ! diis iteration
     integer :: IDIISfinal,iidiis,current_diis
     integer :: lsolerr = 0
     integer :: IDIIS_Error_Start, IDIIS_Error_End
     double precision :: BIJ,DENSEJI,errormax,OJK,temp
     double precision :: Sum2Mat,rms
     ! nbasissave dropped with the nbasis save/restore it served; the
     ! per-fragment loops index by nbasisdc(itt) and never touch nbasis.
     integer :: I,J,K,L,IERRORi,itt,NtempN,ierr1

     double precision :: oldEnergy=0.0d0,E1e ! energy for last iteriation, and 1e-energy
     double precision :: PRMS,PRMS2,PCHANGE, tmp,Ttmp

   double precision, dimension(quick_method%maxdiisscf+1,quick_method%maxdiisscf+1) :: B,BSAVE
   double precision, dimension(quick_method%maxdiisscf+1,quick_method%maxdiisscf+1) :: BCOPY
   double precision, dimension(quick_method%maxdiisscf+1) :: W
   double precision, dimension(quick_method%maxdiisscf+1) :: COEFF,RHS
   ! On the heap rather than as automatic arrays: at (nbasis,nbasis,maxdiis)
   ! each these run to tens or hundreds of MB on a real system, which is well
   ! past a default stack. allerrorB and dInA are only used by DENSDIIS.
   double precision, allocatable :: allerror(:,:,:), alloperator(:,:,:)
   double precision, allocatable :: alloperatorB(:,:,:), allerrorB(:,:,:)
   double precision, allocatable :: dInA(:,:)
   integer :: ndd, islot, nddfinal
   ! Xdcsubtemp is gone with the staging copy in the beta loop that was its
   ! only use; the DGEMMs read XDCSub in place.
   double precision,allocatable :: dcco(:,:), holddc(:,:)

   logical templog1,templog2
   logical :: diisoff=.false.
   integer elecs,itemp
   double precision efermi(10),oneElecO(nbasis,nbasis)

   ! Former implicit locals, declared explicitly with no change to their
   ! original implicit types. iDataFile/dataFileName are only ever used
   ! inside "#ifdef USEDAT", which no build in this tree ever defines --
   ! declared anyway so this subroutine stays implicit-none-clean even if
   ! that dead branch is ever revived.
   integer :: iDataFile
   character(len=80) :: dataFileName = ''
   integer :: myrank, ifrag

     !---------------------------------------------------------------------------
     ! The purpose of this subroutine is to utilize Pulay's accelerated
     ! scf convergence as detailed in J. Comp. Chem, Vol 3, #4, pg 566-60, 1982.
     ! At the beginning of this process, their is an approximate density
     ! matrix.
     ! The step in the procedure are:
     ! 1)  Form the operator matrix for step i, O(i).
     ! 2)  Form error matrix for step i.
     ! e(i) = ODS - SDO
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
     !  _                                             _  _  _     _  _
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
     !---------------------------------------------------------------------------

!     call allocate_quick_uscf(ierr)

     if(master) then
        write(ioutfile,'(40x," USCF ENERGY")')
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
        call MPI_BCAST(quick_qm_struct%dense,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%denseb,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%co,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%cob,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%E,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_qm_struct%Eb,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_method%integralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(quick_method%primLimit,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BARRIER(quick_comm,quick_mpi_error)
     endif
#endif

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     if(quick_method%bGPU) then

        if (quick_method%DFT) then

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


     allocate(allerror(nbasis,nbasis,quick_method%maxdiisscf), &
              alloperator(nbasis,nbasis,quick_method%maxdiisscf), &
              alloperatorB(nbasis,nbasis,quick_method%maxdiisscf), stat=ierr1)
     if (ierr1 /= 0) then
        call PrtErr(iOutFile,'Could not allocate the divide and conquer DIIS history.')
        ierr = 34
        return
     endif
     if (quick_method%densdiis) then
        allocate(allerrorB(nbasis,nbasis,quick_method%maxdiisscf), &
                 dInA(nbasis,nbasis), stat=ierr1)
        if (ierr1 /= 0) then
           call PrtErr(iOutFile,'Could not allocate the divide and conquer density mixing history.')
           ierr = 34
           return
        endif
     endif

     bCalc1e = .true.
     diisdone = .false.
     deltaO = .false.
     idiis = 0
     ndd = 0
     ! Now Begin DIIS
     do while (.not.diisdone)

        ! Only the master evaluates the Fermi levels, so give every rank a defined
        ! value before the convergence test below reads them.
        fermi_ok_a = .true.
        fermi_ok_b = .true.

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

        !if (quick_method%debug)  call debug_SCF(jscf)

        call uscf_operatordc(deltaO)

        quick_qm_struct%denseOld(:,:) = quick_qm_struct%dense(:,:)
        quick_qm_struct%densebOld(:,:) = quick_qm_struct%denseb(:,:)

        !if (quick_method%debug)  call debug_SCF(jscf)

        ! Terminate Operator timer
        RECORD_TIME(timer_end%TOp)
        !------------- MASTER NODE -------------------------------
        if (master) then

! DENSDIIS replaces this block with Pulay mixing on the alpha and beta density
! residuals, done below where both residuals actually exist.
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
           ! C = Transpose(A) B.  Thus to utilize this we have to make sure that the
           ! A matrix is symetric. First, calculate DENSE*S and store in the scratch
           ! matrix hold.Then calculate O*(DENSE*S).  As the operator matrix is symmetric, the
           ! above code can be used. Store this (the ODS term) in the all error
           ! matrix.

           ! The first part is ODS

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%dense, &
                 nbasis, quick_qm_struct%s, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%o, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#else
           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%dense, &
                 nbasis, quick_qm_struct%s, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%o, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#endif

           allerror(:,:,iidiis) = quick_scratch%hold2(:,:)

           ! Calculate D O. then calculate S (do) and subtract that from the allerror matrix.
           ! This means we now have the e(i) matrix.
           ! allerror=ODS-SDO
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%dense, &
                 nbasis, quick_qm_struct%o, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%s, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#else
           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%dense, &
                 nbasis, quick_qm_struct%o, nbasis, 0.0d0, quick_scratch%hold,nbasis)
           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%s, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#endif

           do I=1,nbasis
              do J=1,nbasis
                 allerror(J,I,iidiis) = allerror(J,I,iidiis) - quick_scratch%hold2(J,I) !e=ODS=SDO
              enddo
           enddo

           ! 3)  Form the beta operator matrix for step i, O(i).  (Store in alloperatorb array.)

           ! 4)  Form beta error matrix for step i.
           ! e(i) = e(i,alpha part)+Ob Db S - S Db Ob

           ! First, calculate quick_qm_struct%denseb*S and store in the scratch
           ! matrix hold. Then calculate O*(quick_qm_struct%denseb*S).  As the operator matrix is
           ! symmetric, the above code can be used. Add this (the ODS term) into the allerror
           ! matrix.

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%denseb, &
                 nbasis, quick_qm_struct%s, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%ob, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#else
           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%denseb, &
                    nbasis, quick_qm_struct%s, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%ob, &
                    nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#endif

           do I=1,nbasis
              do J=1,nbasis
                 allerror(J,I,iidiis) = allerror(J,I,iidiis) + quick_scratch%hold2(J,I) !e=ODS=SDO
              enddo
           enddo

           ! Calculate Db O.Then calculate S (DbO) and subtract that from the allerror matrix.
           ! This means we now have the complete e(i) matrix.

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%denseb, &
                 nbasis, quick_qm_struct%ob, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%s, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#else
           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%denseb, &
                 nbasis, quick_qm_struct%ob, nbasis, 0.0d0, quick_scratch%hold,nbasis)
           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%s, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#endif

           errormax = 0.d0
           do I=1,nbasis
              do J=1,nbasis
                 allerror(J,I,iidiis) = allerror(J,I,iidiis) - quick_scratch%hold2(J,I) !e=ODS=SDO
                 errormax = max(allerror(J,I,iidiis),errormax)
              enddo
           enddo

           !-----------------------------------------------
           ! 5)  Move e to an orthogonal basis.  e'(i) = Transpose[X] .e(i). X
           ! X is symmetric, but we do not know anything about the symmetry of e.
           ! The easiest way to do this is to calculate e(i) . X , store
           ! this in HOLD, and then calculate Transpose[X] (.e(i) . X)
           !-----------------------------------------------
           quick_scratch%hold2(:,:) = allerror(:,:,iidiis)

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_scratch%hold2, &
                 nbasis, quick_qm_struct%x, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call GPU_DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%x, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#else

           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_scratch%hold2, &
                 nbasis, quick_qm_struct%x, nbasis, 0.0d0, quick_scratch%hold,nbasis)

           call DGEMM ('n', 'n', nbasis, nbasis, nbasis, 1.0d0, quick_qm_struct%x, &
                 nbasis, quick_scratch%hold, nbasis, 0.0d0, quick_scratch%hold2,nbasis)
#endif
           allerror(:,:,iidiis) = quick_scratch%hold2(:,:)
           !-----------------------------------------------
           ! 6)  Store the e'(I) and O(i).
           ! e'(i) is already stored.  Simply store the operator matrix in
           ! all operator.
           !-----------------------------------------------

           if(idiis.le.quick_method%maxdiisscf)then
              alloperator(:,:,iidiis) = quick_qm_struct%o(:,:)
              alloperatorB(:,:,iidiis) = quick_qm_struct%ob(:,:)
           else
              do K=1,quick_method%maxdiisscf-1
                 alloperator(:,:,K) = alloperator(:,:,K+1)
                 alloperatorB(:,:,K) = alloperatorB(:,:,K+1)
              enddo
              alloperator(:,:,quick_method%maxdiisscf) = quick_qm_struct%o(:,:)
              alloperatorB(:,:,quick_method%maxdiisscf) = quick_qm_struct%ob(:,:)
           endif

           !-----------------------------------------------
           ! 7)  Form matrix B, which is:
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

              ! Calculate and sum together the diagonal elements of e(i) Transpose(e(j))).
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
           ! 8)  Solve B*COEFF = RHS which is:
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
           ! 9) Form a new operator matrix based on O(new) = [Sum over i] c(i)O(i)
           ! If the solution to step eight failed, skip this step and revert
           ! to a standard scf cycle.
           !-----------------------------------------------
           ! Xiao HE 07/20/2007,if the B matrix is ill-conditioned, remove the first,second... error vector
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

           if (LSOLERR == 0) then
              do J=1,nbasis
                 do K=1,nbasis
                    OJK=0.d0
                    do I=IDIIS_Error_Start, IDIIS_Error_End
                       OJK = OJK + COEFF(I-IDIIS_Error_Start+1) * alloperatorB(K,J,I)
                    enddo
                    quick_qm_struct%ob(J,K) = OJK
                 enddo
              enddo

           endif

endif
   endif
   ! if (master)

#ifdef MPIV
   ! Both spin operators, not just alpha. uscf_operator leaves %o and %ob
   ! identical on every rank (it reduces to master and broadcasts both back),
   ! but the DIIS block above then re-forms BOTH from the extrapolation --
   ! %o at its own site and %ob at "quick_qm_struct%ob(J,K) = OJK" -- and it
   ! runs on master alone. Broadcasting only %o left every other rank slicing
   ! the PRE-extrapolation beta operator into OBDCSub in OBdivided below, so
   ! the beta channel converged on a different operator on each rank while
   ! the alpha channel was right. Silent: the run still converges.
   if (bMPI) then
      call MPI_BCAST(quick_qm_struct%o,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_qm_struct%ob,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
   endif
#endif

           !-----------------------------------------------
           ! 10) Diagonalize the operator matrix to form a new density matrix.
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
         call Odivided

         !--------------------------------------------
         ! recover basis number
         !--------------------------------------------
         !nbasissave=nbasis

      !============================================
      ! Now begin to diag O of subsystems:
      ! which is to do DIV part
      !============================================

      Ttmp=0.0d0

      allocate(holddc(NNMax,NNMax))
      allocate(dcco(NNMax,NNMax))
      allocate(VECtemp(NNMax,NNMax))
#ifdef MPIV
      do ifrag=1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt=1,np
         ifrag=itt
#endif
         ! pass value for convience reason
         !nbasis=nbasisdc(itt)    ! basis set for fragment

         NtempN=nbasisdc(itt)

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
           ! appropriate for the current build. See dnc_scf.f90's matching
           ! fix (gly6 6-31G*, GPU MFCC+DIVCON, 2026-10-09) for why the CUDA
           ! branch used to call a broken 9-argument "cuda_diag" that
           ! silently linked against the unrelated 5-parameter CUDA_DIAG.
           RECORD_TIME(timer_begin%TDiag)
           call MAT_DIAG(Odcsub(1,1,ifrag), NNMax, NtempN, eValDCSub(1,ifrag), VECtemp)
           RECORD_TIME(timer_end%TDiag)

           Ttmp=Ttmp+timer_end%TDiag-timer_begin%TDiag
           timer_cumer%TDiag=timer_end%TDiag-timer_begin%TDiag

           ! Calculate C = XC' and form a new density matrix.
           ! The C' is from the above diagonalization.  Also, save the previous

           call MAT_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, VECtemp, NNMax, 0.0d0, dcco,NNMax)

         do I=1,nbasisdc(itt)
            do J=1,nbasisdc(itt)
               codcsub(I,J,ifrag)=dcco(I,J)
               codcsubtran(I,J,ifrag)=dcco(I,J)
            enddo
         enddo
      enddo

      quick_scratch%hold(:,:) = quick_qm_struct%dense(:,:)
      ! hold is reused for the beta density further down, so keep the alpha
      ! input separately until both residuals can be formed together.
      if (quick_method%densdiis) dInA(:,:) = quick_qm_struct%dense(:,:)

      !nbasis=nbasissave
      !--------------------------------------------
      ! Next step is to calculate fermi energy and renormalize
      ! the density matrix
      !--------------------------------------------
      call fermiSCF(efermi,jscf,fermi_ok_a)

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
           ! 11) Diagonalize the beta operator matrix to form a new beta density matrix.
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
         call OBdivided

         !--------------------------------------------
         ! recover basis number
         !--------------------------------------------
         !nbasissave=nbasis

      !============================================
      ! Now begin to diag O of subsystems:
      ! which is to do DIV part
      !============================================

      Ttmp=0.0d0

#ifdef MPIV
      do ifrag=1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt=1,np
         ifrag=itt
#endif

         ! pass value for convience reason
         !nbasis=nbasisdc(itt)    ! basis set for fragment

         NtempN=nbasisdc(itt)

         ! The staging copy into Odcsubtemp/Xdcsubtemp that used to sit here is
         ! gone, as it is in the alpha loop above and in dnc_scf.f90. The DGEMMs
         ! below read OBdcsub and Xdcsub in place at LDA = NNMax, so the copy
         ! was dead -- and it was three kinds of wrong at once: it indexed two
         ! per-rank arrays with the GLOBAL subsystem number itt, and it wrote
         ! into Odcsubtemp (a module array that divideX allocates and frees per
         ! fragment, so unallocated by the time the SCF runs) and Xdcsubtemp
         ! (a local allocatable with no allocate anywhere in this routine).

#if (defined(CUDA) || defined(CUDA_MPIV)) && !defined(HIP)

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, OBdcsub(1,1,ifrag), &
                 NNMax, Xdcsub(1,1,ifrag), NNMax, 0.0d0, holddc,NNMax)

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, holddc, NNMax, 0.0d0, OBdcsub(1,1,ifrag),NNMax)

#elif defined HIP || defined HIP_MPIV

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, OBdcsub(1,1,ifrag), &
                 NNMax, Xdcsub(1,1,ifrag), NNMax, 0.0d0, holddc,NNMax)

           call GPU_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, holddc, NNMax, 0.0d0, OBdcsub(1,1,ifrag),NNMax)

#else
           call DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, OBdcsub(1,1,ifrag), &
                 NNMax, Xdcsub(1,1,ifrag), NNMax, 0.0d0, holddc,NNMax)

           call DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, holddc, NNMax, 0.0d0, OBdcsub(1,1,ifrag),NNMax)
#endif
           ! Now diagonalize the operator matrix. MAT_DIAG is the architecture
           ! agnostic wrapper; it dispatches to MAGMA/rocSOLVER/LAPACK as
           ! appropriate for the current build. See dnc_scf.f90's matching
           ! fix (gly6 6-31G*, GPU MFCC+DIVCON, 2026-10-09) for why the CUDA
           ! branch used to call a broken 9-argument "cuda_diag" that
           ! silently linked against the unrelated 5-parameter CUDA_DIAG.
           RECORD_TIME(timer_begin%TDiag)
           call MAT_DIAG(OBdcsub(1,1,ifrag), NNMax, NtempN, evalbdcsub(1,ifrag), VECtemp)
           RECORD_TIME(timer_end%TDiag)

         Ttmp=Ttmp+timer_end%TDiag-timer_begin%TDiag
         timer_cumer%TDiag=timer_cumer%TDiag+timer_end%TDiag-timer_begin%TDiag

           ! Calculate C = XC' and form a new density matrix.
           ! The C' is from the above diagonalization.  Also, save the previous
           call MAT_DGEMM ('n', 'n', NtempN, NtempN, NtempN, 1.0d0, Xdcsub(1,1,ifrag), &
                 NNMax, VECtemp, NNMax, 0.0d0, dcco,NNMax)

         do I=1,nbasisdc(itt)
            do J=1,nbasisdc(itt)
               cobdcsub(I,J,ifrag)=dcco(I,J)
               cobdcsubtran(I,J,ifrag)=dcco(I,J)
            enddo
         enddo
      enddo
      if (allocated(holddc)) deallocate(holddc)
      if (allocated(dcco)) deallocate(dcco)
      if (allocated(VECtemp)) deallocate(VECtemp)

      quick_scratch%hold(:,:) = quick_qm_struct%denseb(:,:)

      ! "nbasis=nbasissave" used to be here and had to go with the two
      ! "nbasissave=nbasis" assignments it undid (both now commented out above,
      ! as in dnc_scf.f90): the per-fragment loops no longer shrink the global
      ! nbasis, they say nbasisdc(itt) outright. Left in on its own it
      ! overwrote nbasis with an undefined nbasissave on every SCF cycle,
      ! which is the same defect that broke divideX. Nothing restores nbasis
      ! now because nothing changes it.

      !--------------------------------------------
      ! Next step is to calculate fermi energy and renormalize
      ! the density matrix
      !--------------------------------------------

      call fermiUSCF(efermi,jscf,fermi_ok_b)

      ! Both spin channels must satisfy the normalization constraint. A failure
      ! past the initial cycles means the density is not converging onto the right
      ! electron count; stop rather than iterate on it. ALLOW_BAD_SCF overrides.
      if ((.not.fermi_ok_a .or. .not.fermi_ok_b) .and. jscf.gt.MIN_SCF &
            .and. .not.quick_method%allow_bad_scf) then
         ierr = 43
         if (allocated(allerror))     deallocate(allerror)
         if (allocated(allerrorB))    deallocate(allerrorB)
         if (allocated(alloperator))  deallocate(alloperator)
         if (allocated(alloperatorB)) deallocate(alloperatorB)
         if (allocated(dInA))         deallocate(dInA)
         return
      endif
   if (master) then

           ! Now check for convergence. pchange is the max change
           ! and prms is the rms
           do I=1,nbasis
              do J=1,nbasis
                 PCHANGE=max(PCHANGE,abs(quick_qm_struct%denseb(J,I)-quick_scratch%hold(J,I)))
              enddo
           enddo
           PRMS2 = rms(quick_qm_struct%denseb,quick_scratch%hold,nbasis)
           PRMS = MAX(PRMS,PRMS2)

           !-----------------------------------------------
           ! DENSDIIS: Pulay mixing on the density residual, the unrestricted
           ! counterpart of the restricted version in dnc_scf.f90. Alpha and
           ! beta share one set of coefficients, obtained from the combined
           ! inner product <Ra,Ra> + <Rb,Rb>, because they are coupled through
           ! the same Fock build and must be extrapolated consistently.
           !
           ! dInA holds the alpha density that went into this cycle's map and
           ! hold holds the beta one, so both residuals are available here and
           ! nowhere earlier.
           !-----------------------------------------------
           if (quick_method%densdiis) then
              ndd = ndd + 1
              if (ndd .le. quick_method%maxdiisscf) then
                 islot = ndd
              else
                 do K=1,quick_method%maxdiisscf-1
                    allerror(:,:,K)     = allerror(:,:,K+1)
                    allerrorB(:,:,K)    = allerrorB(:,:,K+1)
                    alloperator(:,:,K)  = alloperator(:,:,K+1)
                    alloperatorB(:,:,K) = alloperatorB(:,:,K+1)
                 enddo
                 islot = quick_method%maxdiisscf
              endif
              nddfinal = min(ndd,quick_method%maxdiisscf)

              allerror(:,:,islot)     = quick_qm_struct%dense(:,:)  - dInA(:,:)
              allerrorB(:,:,islot)    = quick_qm_struct%denseb(:,:) - quick_scratch%hold(:,:)
              alloperator(:,:,islot)  = quick_qm_struct%dense(:,:)
              alloperatorB(:,:,islot) = quick_qm_struct%denseb(:,:)

              errormax = max(maxval(abs(allerror(:,:,islot))), &
                             maxval(abs(allerrorB(:,:,islot))))

              do I=1,nddfinal
                 do J=I,nddfinal
                    BIJ = Sum2Mat(allerror(:,:,I),allerror(:,:,J),nbasis) &
                        + Sum2Mat(allerrorB(:,:,I),allerrorB(:,:,J),nbasis)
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
                 ! A singular B means the residuals have gone linearly
                 ! dependent, which is what convergence looks like. Keep the
                 ! plain iterate in that case.
                 if (LSOLERR .eq. 0) then
                    quick_qm_struct%dense(:,:)  = 0.0d0
                    quick_qm_struct%denseb(:,:) = 0.0d0
                    do I=1,nddfinal
                       quick_qm_struct%dense(:,:)  = quick_qm_struct%dense(:,:) &
                             + COEFF(I)*alloperator(:,:,I)
                       quick_qm_struct%denseb(:,:) = quick_qm_struct%denseb(:,:) &
                             + COEFF(I)*alloperatorB(:,:,I)
                    enddo
                 endif
              endif
           endif

           RECORD_TIME(timer_end%TDII)

           tmp = quick_method%integralCutoff
           call adjust_cutoff(PRMS,PCHANGE,quick_method,ierr)  !from quick_method_module

        !do I=1,nbasis; do J=1,nbasis
        !  write(*,*) jscf,i,j,quick_qm_struct%dense(j,i),quick_qm_struct%denseb(j,i),&
        !  quick_qm_struct%co(j,i), quick_qm_struct%cob(j,i)
        !enddo; enddo

        endif

        !--------------- MPI/ALL NODES -----------------------------------------
        RECORD_TIME(timer_end%TSCF)
        timer_cumer%TOp=timer_end%TOp-timer_begin%TOp+timer_cumer%TOp
        timer_cumer%TSCF=timer_end%TSCF-timer_begin%TSCF+timer_cumer%TSCF
        timer_cumer%TDII=timer_end%TDII-timer_begin%TDII+timer_cumer%TDII
        !--------------- END MPI/ALL NODES -------------------------------------

        if (master) then

#ifdef USEDAT
           ! open data file then write calculated info to dat file
           SAFE_CALL(quick_open(iDataFile, dataFileName, 'R', 'U', 'R',.true.,ierr)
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
           write (ioutfile,'(F10.3,4x)',advance="no") timer_end%TSCF-timer_begin%TSCF
           if (.not.diisoff) then
              write (ioutfile,'(2x,I2,2x)',advance="no") current_diis
           else
              write (ioutfile,'(2x,"--",2x)',advance="no")
           endif
           write (ioutfile,'(2x,F8.2,2x,F8.2,2x)',advance="no") timer_end%TDII-timer_begin%TDII, &
                 timer_end%TOp-timer_begin%TOp
           write (ioutfile,'(F8.2,4x)',advance="no")Ttmp
           write (ioutfile,'(E10.4,2x)',advance="no") errormax
           write (ioutfile,'(E10.4,2x,E10.4)')  PRMS,PCHANGE

           if (lsolerr /= 0) write (ioutfile,'(" DIIS FAILED !!", &
                 & " PERFORM NORMAL SCF. (NOT FATAL.)")')

           ! The fermi_ok guards stop a density that failed the normalization
           ! constraint from being reported as converged: if it collapses, PRMS and
           ! PCHANGE both go to zero and the run would otherwise claim convergence.
           if (PRMS < quick_method%pmaxrms .and. pchange < quick_method%pmaxrms*100.d0 .and. jscf.gt.MIN_SCF &
                 .and. fermi_ok_a .and. fermi_ok_b)then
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
                 write (ioutfile,'(" ALPHA ELECTRON DENSITY    =",F16.10)') quick_qm_struct%aelec
                 write (ioutfile,'(" BETA ELECTRON DENSITY     =",F16.10)') quick_qm_struct%belec
              endif

              !if (quick_method%prtgap) write (ioutfile,'(" HOMO-LUMO GAP (EV) =",11x,F12.6)') &
              !      (quick_qm_struct%E((quick_molspec%nelec/2)+1) - quick_qm_struct%E(quick_molspec%nelec/2))*AU_TO_EV
              diisdone=.true.
              quick_method%uscf_conv=.true.

           endif
           ! Under DENSDIIS the residual keeps decaying, so mixing stays on.
           if (PRMS < 1.0d-4 .and. .not.quick_method%densdiis) then
              diisoff=.true.
           endif
           if(jscf >= quick_method%iscf-1) then
              write (ioutfile,'(" RAN OUT OF CYCLES.  NO CONVERGENCE.")')
              write (ioutfile,'(" PERFORM FINAL NO INTERPOLATION ITERATION")')
              diisdone=.true.
              quick_method%uscf_conv=.false.
           endif

           if((tmp .ne. quick_method%integralCutoff).and. .not.diisdone) then
              write(ioutfile, '("| -------------- 2E-INT CUTOFF CHANGE TO ", E10.4, " ------------")') quick_method%integralCutoff
           endif

           if(write_molden) quick_molden%e_snapshots(jscf, quick_molden%iexport_snapshot) &
                            = quick_qm_struct%Eel+quick_qm_struct%Ecore

           flush(ioutfile)

        endif

#ifdef MPIV
        if (bMPI) then
           call MPI_BCAST(diisdone,1,mpi_logical,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_method%uscf_conv,1,mpi_logical,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_qm_struct%dense,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_qm_struct%denseb,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_qm_struct%co,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_qm_struct%cob,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_qm_struct%E,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_qm_struct%Eb,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_method%integralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BCAST(quick_method%primLimit,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
           call MPI_BARRIER(quick_comm,quick_mpi_error)
        endif
#endif
        !if (quick_method%debug)  call debug_SCF(jscf)
     enddo

#if (defined CUDA || defined CUDA_MPIV) && !defined(HIP)
     if(master .and. write_molden) then
         quick_molden%nscf_snapshots(quick_molden%iexport_snapshot)=jscf
     endif
#endif

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
    if (quick_method%DFT) then
       if(quick_method%grad) then
         call gpu_delete_dft_dev_grid()
       else
         call gpu_delete_dft_grid()
       endif
    endif
#endif

!     call deallocate_quick_uscf(ierr)

     if (allocated(allerror))     deallocate(allerror)
     if (allocated(allerrorB))    deallocate(allerrorB)
     if (allocated(alloperator))  deallocate(alloperator)
     if (allocated(alloperatorB)) deallocate(alloperatorB)
     if (allocated(dInA))         deallocate(dInA)

     return
  end subroutine uelectdiisdc

!*******************************************************
! fermiUSCF(fermidone
!-------------------------------------------------------
! Use iteriation method to calculate fermi energy
!
!
subroutine fermiUSCF(efermi,jscf,fermi_ok)
   use quick_divcon_module, only: np, dcsubn, dcsub, nbasisdc, eValbDCSub, PBDCSub, PBDCSubtran, coBDCSubtran, coBDCSub, &
                                   DCLogic, invDCOverlap, mpi_dc_fragn, mpi_dc_frag
   use quick_basis_module, only: quick_basis, nbasis
   ! quick_method for the %UNRST test in the density assembly, and bMPI/master
   ! for the rank guards: both were used below without being imported, which
   ! under implicit none is a compile error rather than anything subtle.
   ! Mirrors fermiSCF's own use block, deliberately -- the two routines are
   ! the same algorithm on the two spin channels.
   use quick_method_module, only: quick_method
   use quick_molspec_module, only: quick_molspec
   use quick_calculated_module, only: quick_qm_struct
   use quick_files_module, only: iOutFile
   use quick_mpi_module, only: bMPI, master
#if defined(MPIV)
   use quick_mpi_module, only: quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
   use mpi
#endif
   implicit none
   logical fermidone
   integer jscf
   double precision :: efermi(10)
   ! .false. if the normalization constraint could not be satisfied, i.e. the
   ! assembled beta density does not hold quick_molspec%nelecb electrons.
   logical, intent(out) :: fermi_ok

   ! Former implicit locals, declared explicitly with no change to their
   ! original implicit types.
   double precision :: arg, betah, boltz, deltae, denseji, diff, elecs, &
                        emax, emin, etoler, etotal, fermitemp, temp, &
                        temp1, temp2, tempk
   integer :: i, ii, iblockatom, imax, imin, itemp, itt, j, jblockatom, jj, &
              jtemp, jtt, jtt2, k, kstart1, kstart2, maxit, niter
   ! Ef-independent weights of the factorized electron count, and the
   ! per-subsystem scratch used to build them. See the block below.
   double precision, allocatable :: gksub(:,:), aloc(:,:), bloc(:,:), cloc(:,:)
   integer :: nnmaxl, ntt, alloc_stat, myrank, ierror, ifrag

   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
      call MPI_BCAST(quick_qm_struct%s,nbasis*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
   endif
#endif

   ! Boltzmann constant in eV/Kelvin:
   boltz = 8.617335408d0*0.00001d0/27.2116d0
   tempk=1000.0d0
   betah = 1.0d0/(boltz*tempk)
   etoler = 1.0d-8
   maxit = 100
   elecs=quick_molspec%nelecb

   ! Determine the observed range of eigenvalues for all subsystems.
   ! This must run for np == 1 as well. Fragment elimination legitimately
   ! collapses the system to a single subsystem, and skipping this left the
   ! bracket at its sentinels, i.e. inverted (emin > emax), so the bisection
   ! below walked off to one end and saturated the occupations instead of
   ! finding the Fermi level.
   emin = 10000000.0d0
   emax =-10000000.0d0
   ! No ittmin/ittmax here, unlike fermiSCF. That routine keeps the subsystem
   ! that owns each end of the bracket so it can name it in the
   ! implausible-eigenvalue warning, and reduces the ends with MINLOC/MAXLOC to
   ! carry the index across ranks. This one takes the plain MIN/MAX below and
   ! prints no such warning, so the two were assigned and then never read --
   ! and, not being declared, would not compile under implicit none. Mirroring
   ! the alpha warning here would be a worthwhile addition, but it is an
   ! addition, not part of making this loop rank-local.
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
      imax = nbasisdc(itt)!nelecdcsub(itt)/2+1
!      if(mod(nelecdcsub(itt),2).eq.1)imax = nelecdcsub(itt)/2+2
      emin = min(emin,evalbdcsub(imin,ifrag))
      emax = max(emax,evalbdcsub(imax,ifrag))
   enddo

#ifdef MPIV
   if (bMPI) then
      call MPI_ALLREDUCE(MPI_IN_PLACE, emin, 1, MPI_DOUBLE_PRECISION, MPI_MIN, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, emax, 1, MPI_DOUBLE_PRECISION, MPI_MAX, quick_comm, IERROR)
   endif
#endif

   ! Use a bisection technique to determine the fermi energy.
   !        emax =emax+2.0d0
   elecs = quick_molspec%nelecb
   niter = 0
   fermidone = .false.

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
      nnmaxl = max(nnmaxl,nbasisdc(itt))
   enddo

#ifdef MPIV
   allocate(gksub(nnmaxl, mpi_dc_fragn(myrank)))
#else
   allocate(gksub(nnmaxl, np))
#endif
   allocate(aloc(nnmaxl,nnmaxl), bloc(nnmaxl,nnmaxl), &
            cloc(nnmaxl,nnmaxl), stat=alloc_stat)
   if (alloc_stat /= 0) then
      call PrtErr(iOutFile,'fermiUSCF could not allocate the beta Fermi search weights.')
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
      ntt = nbasisdc(itt)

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
               if(dclogic(jtt,jtt2,ifrag).eq.0)then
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
      cloc(1:ntt,1:ntt) = COBdcsub(1:ntt,1:ntt,ifrag)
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
         do K=1,nbasisdc(itt)
            deltae = evalbdcsub(k,ifrag) - efermi(1)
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
               temp = temp + fermitemp*gksub(k,ifrag)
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
         quick_qm_struct%denseb(ii,jj)=0.0d0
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
      do I=1,nbasisdc(itt)
         do J=1,nbasisdc(itt)
            PBdcsubtran(I,J,ifrag)=0.0d0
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
      do K=1,nbasisdc(itt)
         deltae = evalbdcsub(K,ifrag) - efermi(1)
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
            do I=1,nbasisdc(itt)
               if (quick_method%UNRST) then
                  temp1=COBdcsub(I,K,ifrag)*fermitemp
               else
                  temp1=COBdcsub(I,K,ifrag)*fermitemp*2.0d0
               endif
               do J=I,nbasisdc(itt)
                  temp2=COBdcsubtran(J,K,ifrag)
                  DENSEJI=temp1*temp2
                  Pbdcsubtran(J,I,ifrag)=Pbdcsubtran(J,I,ifrag)+DENSEJI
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
      do I=1,nbasisdc(itt)
         do J=I,nbasisdc(itt)
            PBdcsub(I,J,ifrag)=Pbdcsubtran(J,I,ifrag)
            PBdcsub(J,I,ifrag)=PBdcsub(I,J,ifrag)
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
               if(dclogic(jtt,jtt2,ifrag).eq.0)then
                  do jtemp=quick_basis%first_basis_function(Jblockatom),quick_basis%last_basis_function(Jblockatom)
                     quick_qm_struct%denseb(itemp,jtemp)= quick_qm_struct%denseb(itemp,jtemp)+ &
                           invdcoverlap(Iblockatom,Jblockatom)* &
                           PBdcsub(Kstart1+itemp-quick_basis%first_basis_function(Iblockatom)+1, &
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
     call MPI_ALLREDUCE(MPI_IN_PLACE, quick_qm_struct%denseb, nbasis*nbasis, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
   endif
#endif

   temp=0.0d0
   do i=1,nbasis
      do j=1,nbasis
         temp=temp+quick_qm_struct%denseb(j,i)*quick_qm_struct%s(j,i)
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
         write(ioutfile,'(" WARNING: Beta Fermi level search did not converge in ",i4," cycles.")') niter
         write(ioutfile,'("          beta electrons expected  = ",f16.8)') dble(elecs)
         write(ioutfile,'("          beta electrons recovered = ",f16.8)') temp
         write(ioutfile,'("          Eb(Fermi)                = ",es16.8)') efermi(1)
         write(ioutfile,'("          search bracket           = [",es16.8,",",es16.8,"]")') emin,emax
         write(ioutfile,'("          The beta density matrix does not hold the correct number")')
         write(ioutfile,'("          of electrons. Results from this cycle are not meaningful.")')
      endif

      ! At this point we get the fermi energy (Ei) and store for next cycle.
      ! es16.8 rather than f12.7: a diverged search overflows a fixed-width field
      ! and prints only asterisks, which hides the very number needed to debug it.
      write (ioutfile,'("Eb(Fermi)    = ",es16.8,"  AFTER ",i3, " N.C. Cycles")') efermi(1),niter
      ! Restored with the master guard: fermiSCF flushes here too, and without
      ! it the alpha and beta Fermi lines can reach the file out of order.
      call flush(ioutfile)
   endif

end subroutine fermiUSCF
