#include "util.fh"
#ifdef MPIV
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup MPI environment
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!
    subroutine initialize_quick_mpi()
    use quick_mpi_module, only: bMPI, libMPImode, master, mpi_world_rank, mpi_world_size, &
        quick_comm, quick_comm_rank, quick_comm_size, &
        quick_mpi_error, namelen, pname, quick_mpi_status
    use quick_timer_module, only: mpi_setup_timer
    use mpi

    implicit none

    ! Initinalize MPI evironment, and determind master node
    if (bMPI) then
      if (.not. libMPIMode) then
        call MPI_INIT(quick_mpi_error)
        call MPI_Comm_dup(MPI_COMM_WORLD, quick_comm, quick_mpi_error)
        call MPI_COMM_RANK(quick_comm, quick_comm_rank, quick_mpi_error)
        call MPI_COMM_SIZE(quick_comm, quick_comm_size, quick_mpi_error)
        call MPI_COMM_RANK(MPI_COMM_WORLD, mpi_world_rank, quick_mpi_error)
        call MPI_COMM_SIZE(MPI_COMM_WORLD, mpi_world_size, quick_mpi_error)
      endif

      call MPI_GET_PROCESSOR_NAME(pname, namelen, quick_mpi_error)

      if (.not. allocated(QUICK_MPI_STATUS)) allocate(QUICK_MPI_STATUS(MPI_STATUS_SIZE))

      if (quick_comm_rank.eq.0) then
        master = .true.
      else
        master = .false.
      endif
    else
      master = .true.
    endif

    call mpi_setup_timer

    end subroutine


!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup Job specs
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!
     subroutine mpi_setup_job(ierr)
     use quick_basis_module, only: nbasis
     use quick_method_module, only: quick_method, broadcast
     use quick_molspec_module, only: quick_molspec, natom
     use quick_ecp_module, only: tolecp, thrshecp
     use quick_mpi_module, only: quick_comm, quick_mpi_error
     use quick_files_module, only: PDBFileName, baseinFileName, basisDir, sadGuessDir, &
           basisFileName, basisSetName, basisCustName, ECPDir, ECPFileName, inFileName, &
           outFileName, dmxFileName, rstFileName, CPHFFileName, dataFileName, intFileName, &
           moldenFileName, espFileName, efieldFileName, VdwSurfFileName, fragPreFileName, &
           fragPostFileName, mfccXyzFileName, mfccRptXyzFileName, mfccChgFileName
     use mpi

     implicit none

    integer, intent(inout) :: ierr

    call Broadcast(quick_method,ierr)
    call MPI_BCAST(natom,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_molspec%nextpoint,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(nbasis,1,mpi_integer,0,quick_comm,quick_mpi_error)

    ! set_quick_files runs on the master only, so every other rank starts with
    ! these as empty strings. Anything that opens a file by name outside a
    ! master block then fails: mfcc() reads the pdb on every rank and died on
    ! "Cannot open file ''" for any run with more than one rank. inidivcon
    ! avoids it only because it guards its own pdb read with if(master).
    call MPI_BCAST(PDBFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(baseinFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(basisDir,240,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(sadGuessDir,240,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(basisFileName,320,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(basisSetName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(basisCustName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(ECPDir,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(ECPFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    ! The rest of the set too. mfcc_fragment_scf makes every rank act as its own
    ! master so that each can drive a complete sub-molecule SCF, which means any
    ! file operation that used to be master-only now runs everywhere. quick_open
    ! takes the effective character range of the name it is given, and for an
    ! all-blank name that range starts at zero, so an unset name is an
    ! out-of-bounds substring rather than a clean error.
    call MPI_BCAST(inFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(outFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(dmxFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(rstFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(CPHFFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(dataFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(intFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(moldenFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(espFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(efieldFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(VdwSurfFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(fragPreFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(fragPostFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(mfccXyzFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(mfccRptXyzFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(mfccChgFileName,80,mpi_character,0,quick_comm,quick_mpi_error)
    if (quick_method%ecp) then
        call MPI_BCAST(tolecp,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(thrshecp,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
    endif

    call MPI_BCAST(quick_molspec%nextatom,1,mpi_integer,0,quick_comm,quick_mpi_error)

    end

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup Mol specs part 1
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!
    subroutine mpi_setup_mol1(ierr)
    use quick_molspec_module, only: quick_molspec, xyz, natom, broadcast
    use quick_mpi_module, only: master, quick_comm, quick_comm_rank, &
            quick_comm_size, quick_mpi_error
    use mpi

    implicit none

    integer, intent(inout) :: ierr

    integer :: i

    ! mols specs
    call Broadcast(quick_molspec,ierr)
    call MPI_BCAST(natom,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(xyz,natom*3,mpi_double_precision,0,quick_comm,quick_mpi_error)
    end


!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup Mol specs part 2
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!
  subroutine mpi_setup_mol2(ierr)
    use quick_basis_module, only: dcoeff, nprim, nbasis, maxcontract
    use quick_method_module, only: quick_method
    use quick_molspec_module, only: quick_molspec, broadcast
    use quick_mpi_module, only: quick_mpi_error, quick_comm
    use quick_ecp_module, only: eta
    use quick_params_module, only: At1prm, bndprm
    use mpi

    implicit none

    integer, intent(inout) :: ierr

    call Broadcast(quick_molspec,ierr)

    call MPI_BCAST(dcoeff,nbasis*maxcontract,mpi_double_precision,0,quick_comm,quick_mpi_error)
    if (quick_method%ecp) then
      call MPI_BCAST(eta,nprim,mpi_double_precision,0,quick_comm,quick_mpi_error)
    endif

! SEDFT Parameters
    if (quick_method%SEDFT) then
      call MPI_BCAST(At1prm,3*3*3*84,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(bndprm,3*3*3*84,mpi_double_precision,0,quick_comm,quick_mpi_error) ! bndprm not defined
    endif
  end subroutine mpi_setup_mol2


    subroutine mpi_bcast_grid_vars
      use quick_gridpoints_module, only: RGRID, RWT
      use quick_size_module, only: MAXRADGRID
      use quick_mpi_module, only: quick_comm, quick_mpi_error
      use mpi

      implicit none

      call MPI_BCAST(RGRID,MAXRADGRID,mpi_double_precision,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(RWT,MAXRADGRID,mpi_double_precision,0,quick_comm,quick_mpi_error)
    end subroutine mpi_bcast_grid_vars

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup Mol Basis
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine mpi_setup_basis
    use quick_basis_module, only: quick_basis, ncontract, itype, aexp, dcoeff, nshell, nprim, &
                                   jshell, jbasis, nbasis, maxcontract
    use quick_method_module, only: quick_method
    use quick_molspec_module, only: quick_molspec, natom
    use quick_mpi_module, only: quick_mpi_error, quick_comm
    use quick_ecp_module, only: kmin, kmax, ktypecp
    use mpi

    implicit none

    integer :: i, j

    call MPI_BCAST(jshell,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(jbasis,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(nshell,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(nprim,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(nbasis,1,mpi_integer,0,quick_comm,quick_mpi_error)

    call MPI_BCAST(quick_basis%kshell,93,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%ktype,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%katom,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%kstart,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%kprim,nshell,mpi_integer,0,quick_comm,quick_mpi_error)

    call MPI_BCAST(quick_basis%Qnumber,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%Qstart,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%Qfinal,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%Qsbasis,nshell*4,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%Qfbasis,nshell*4,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%ksumtype,nshell+1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%cons,nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)

    if (quick_method%ecp) then
        call MPI_BCAST(kmin,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(kmax,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(ktypecp,nshell,mpi_integer,0,quick_comm,quick_mpi_error)
    endif

!    call MPI_BCAST(aexp,nprim,mpi_double_precision,0,quick_comm,quick_mpi_error)
!    call MPI_BCAST(gcs,nprim,mpi_double_precision,0,quick_comm,quick_mpi_error)
!    call MPI_BCAST(quick_basis%gccoeff,6*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
!    call MPI_BCAST(quick_basis%gcexpo,6*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
!    call MPI_BCAST(quick_basis%gcexpomin,nshell,mpi_double_precision,0,quick_comm,quick_mpi_error)

    !Madu: 05/01/2019
    call MPI_BCAST(quick_basis%gccoeff,size(quick_basis%gccoeff),mpi_double_precision, &
            0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%gcexpo,size(quick_basis%gcexpo),mpi_double_precision, &
            0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_molspec%chg,size(quick_molspec%chg),mpi_double_precision, &
            0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_method%iopt,1,mpi_integer,0,quick_comm,quick_mpi_error)

    call MPI_BCAST(quick_basis%KLMN,3*nbasis,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(itype,3*nbasis,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%ncenter,nbasis,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(ncontract,nbasis,mpi_integer,0,quick_comm,quick_mpi_error)

!    call MPI_BCAST(maxcontract,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(aexp,maxcontract*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(dcoeff,maxcontract*nbasis,mpi_double_precision,0,quick_comm,quick_mpi_error)

    call MPI_BCAST(quick_basis%first_basis_function,natom,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(quick_basis%last_basis_function,natom,mpi_integer,0,quick_comm,quick_mpi_error)
    end subroutine mpi_setup_basis


!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup iniDivCon specs
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!
     subroutine mpi_setup_inidivcon(natomt)
     use quick_files_module, only: iOutFile
     ! Pared down to what this routine still touches: the fragment work split
     ! and the three scalars it re-sends. Everything else it used to broadcast
     ! either moved to the STEP 2/STEP 3 boundary in inidivcon.f90 or is now
     ! computed on every rank there -- see the note below. DCOverlap,
     ! invDCOverlap, DCConnect, DCLogic and the DCCore/DCBuffer/DCSub family
     ! are deliberately OUT of scope here so that a broadcast of them cannot be
     ! reintroduced by accident.
     use quick_divcon_module, only: nBasisDC, np, NNMax, npsaved, &
                                     mpi_dc_fragn, mpi_dc_frag, mpi_dc_nbasis
     use quick_mpi_module, only: master, quick_mpi_error, quick_comm_size, quick_comm
     use mpi

     implicit none

    integer natomt,i,k1,k2,j,k,tempinteger,tempinteger2

    ! This routine no longer carries the fragment description or the
    ! per-atom-pair tables. What changed and why:
    !
    !   MOVED EARLIER, to the STEP 2/STEP 3 boundary in inidivcon.f90:
    !     kshells, kshellf, dccore, dcbuffer1, dcbuffer2, dcsub,
    !     dccoren, dcbuffer1n, dcbuffer2n, dcsubn, nbasisdc, nelecdcsub
    !   These are STEP 3's inputs. Sending them before STEP 3 instead of after
    !   it is what lets STEP 3 run on every rank. Same bytes, earlier.
    !
    !   NO LONGER SENT AT ALL:
    !     dcoverlap (natomt^2 int), invdcoverlap (natomt^2 dp),
    !     dcconnect (jshell^2 int)
    !   STEP 3 is these three's only producer and every rank now runs it, so
    !   they are built locally. This is the whole point of the change: they are
    !   the quadratic terms, and at the scale this code already documents
    !   (natomt=11608) dcoverlap+invdcoverlap alone are ~1.6 GB per broadcast.
    !   Recomputing them costs a few local integer passes and one divide per
    !   atom pair, once per job.
    !
    !   NOT SENT, for a different reason:
    !     dclogic. It is per-rank now, (ndcmax,ndcmax,nfrags), and inidivcon
    !     allocates and fills it from dcsub/dcsubn/dcbuffer1/dcbuffer1n after
    !     this routine returns. A broadcast here also ran BEFORE that allocate,
    !     handing an unallocated allocatable to MPI.
    !
    ! np/npsaved/NNmax are re-sent below: they are three integers, and keeping
    ! them makes this routine safe to call without assuming the caller already
    ! distributed them.
    call MPI_BCAST(np,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(npsaved,1,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(NNmax,1,mpi_integer,0,quick_comm,quick_mpi_error)

    !-------------------MPI/MASTER ------------------------------------
    ! Distrubute fragment to nodes for calculation
    if (master) then
        ! re-initial mpi dc frag infos
        do i=0,quick_comm_size-1
            mpi_dc_fragn(i)=0
            mpi_dc_nbasis=0
            do j=1,np
                mpi_dc_frag(i,j)=0
            enddo
        enddo

        write(iOutfile,'("-----------------------------------------------------------")')
        write(iOutfile,'("         MPI INFORMATION")')
        write(iOutfile,'("-----------------------------------------------------------")')
        write(iOutfile,'(" MPI SIZE =",i4)') quick_comm_size
        write(iOutfile,'(" NODE",2x,"TotFrag",5x,"NBasis",2x,"Frag")')

        ! use greedy algrithm to obtain the distrubution
        call greedy_distrubute(nbasisdc,np,quick_comm_size,mpi_dc_fragn,mpi_dc_frag)

        do i=0,quick_comm_size-1
            do j=1,mpi_dc_fragn(i)
                mpi_dc_nbasis(i)=mpi_dc_nbasis(I)+nbasisdc(mpi_dc_frag(i,j))
            enddo
        enddo

        do i=0,quick_comm_size-1
            write(iOutfile,'(i4,4x,i4,5x,i4,2x)',advance="no") i,mpi_dc_fragn(i),mpi_dc_nbasis(i)
            do j=1,mpi_dc_fragn(i)
                write(iOutfile,'(i4)',advance="no") mpi_dc_frag(i,j)
            enddo
            write(iOutfile,*)
        enddo
        write(iOutfile,'("-----------------------------------------------------------")')

        call flush(iOutfile)
    endif
    !-------------------END MPI/MASTER --------------------------------

    ! Broadcast mpi_dc variables
    call MPI_BCAST(mpi_dc_fragn,quick_comm_size,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(mpi_dc_frag,quick_comm_size*np,mpi_integer,0,quick_comm,quick_mpi_error)
    call MPI_BCAST(mpi_dc_nbasis,quick_comm_size,mpi_integer,0,quick_comm,quick_mpi_error)
    end subroutine mpi_setup_inidivcon


!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup operator duties
! Yipu Miao 08/03/2010
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine MPI_setup_hfoperator()
    use quick_basis_module, only: jshell, nbasis, mpi_jshelln, mpi_jshell, mpi_nbasisn, mpi_nbasis
    use quick_molspec_module, only: quick_molspec, natom
#if defined(CEW)
    use quick_mpi_module, only: mpi_distribute_atoms
#endif
    use quick_mpi_module, only: bMPI, master, quick_mpi_error, quick_comm_size, quick_comm
    use mpi

    implicit none

    integer i,k1,k2,j,k,tempinteger,tempinteger2
    integer temp1d(nbasis)

    if (MASTER) then
        ! The first part is to distrubute jshell
        ! re-initial mpi jshell info
        do i=0,quick_comm_size-1
            mpi_jshelln(i)=0
            do j=1,jshell
                mpi_jshell(i,j)=0
            enddo
        enddo

        do i=1,jshell
            temp1d(i)=jshell-i
        enddo
        ! here we use greed method to obtain the optimized distrubution
        ! please note the algrithm is not the most optimized but is almost is
        call greedy_distrubute(temp1d(1:jshell),jshell,quick_comm_size,mpi_jshelln,mpi_jshell)

        ! The second part is to distrubute nbasis
        ! re-initial mpi nbasis info
        do i=0,quick_comm_size-1
            mpi_nbasisn(i)=0
            do j=1,nbasis
                mpi_nbasis(i,j)=0
            enddo
        enddo

        do i=1,nbasis
            temp1d(i)=nbasis-i
        enddo
        ! here we use greed method to obtain the optimized distrubution
        ! please note the algrithm is not the most optimized but is almost is
        call greedy_distrubute(temp1d,nbasis,quick_comm_size,mpi_nbasisn,mpi_nbasis)
    endif

    if (bMPI) then
        call MPI_BCAST(mpi_jshelln,quick_comm_size,mpi_integer,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(mpi_jshell,quick_comm_size*jshell,mpi_integer,0,quick_comm,quick_mpi_error)

        call MPI_BCAST(mpi_nbasisn,quick_comm_size,mpi_integer,0,quick_comm,quick_mpi_error)
        call MPI_BCAST(mpi_nbasis,quick_comm_size*nbasis,mpi_integer,0,quick_comm,quick_mpi_error)
    endif

#if defined(CEW)
    call mpi_distribute_atoms(quick_molspec%natom, quick_molspec%nextatom)
#endif
    end subroutine MPI_setup_hfoperator


#if defined(MPIV_GPU)
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Setup multi GPUs
! Madu Manathunga 07/22/2020
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine mgpu_setup()
      use quick_mpi_module, only: allocate_mgpu, master, mgpu_id, mgpu_ids, &
              quick_comm_rank, quick_comm_size, quick_comm, quick_mpi_status
      use mpi

      implicit none

      integer :: i, IERROR

      ! allocate memory for device ids
      if (master) call allocate_mgpu

      ! get slave device ids and save them for printing device info
      if (.not. master) then
        call MPI_SEND(mgpu_id,1,mpi_integer,0,quick_comm_rank,quick_comm,IERROR)
      else
        mgpu_ids(1) = mgpu_id

        do i = 1, quick_comm_size - 1
          call MPI_RECV(mgpu_ids(i+1),1,mpi_integer,i,i,quick_comm,QUICK_MPI_STATUS,IERROR)
        enddo
      endif
    end subroutine mgpu_setup


!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
! Delete multi GPU setup
! Madu Manathunga 07/22/2020
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine delete_mgpu_setup(ierr)
      use quick_mpi_module, only: deallocate_mgpu

      implicit none

      integer, intent(inout) :: ierr

      call deallocate_mgpu()
    end subroutine delete_mgpu_setup
#endif


 subroutine setup_xc_mpi_1
   use quick_method_module, only: quick_method
   use quick_gridpoints_module, only: quick_dft_grid
   use quick_mpi_module, only: quick_mpi_error, quick_comm
   use mpi

   implicit none

   call MPI_BCAST(quick_dft_grid%gridb_count,1,mpi_integer,0,quick_comm,quick_mpi_error)
   call MPI_BCAST(quick_dft_grid%nbtotbf,1,mpi_integer,0,quick_comm,quick_mpi_error)
   call MPI_BCAST(quick_dft_grid%nbtotpf,1,mpi_integer,0,quick_comm,quick_mpi_error)
   call MPI_BCAST(quick_dft_grid%nbins,1,mpi_integer,0,quick_comm,quick_mpi_error)
   call MPI_BCAST(quick_method%nof_functionals,1,mpi_integer,0,quick_comm,quick_mpi_error)
 end subroutine setup_xc_mpi_1


 subroutine setup_xc_mpi_new_imp
!-----------------------------------------------------------------------------
!  This subroutine sets the mpi environment required for exchange correlation
!  energy/gradient computations (i.e. get_xc & get_xc_grad methods).
!  Madu Manathunga 01/03/2020
!-----------------------------------------------------------------------------
   use quick_basis_module, only: quick_basis
   use quick_molspec_module, only: quick_molspec
   use quick_gridpoints_module, only: quick_dft_grid
   use quick_mpi_module, only: bMPI, master, quick_mpi_error, quick_comm_size, quick_comm
   use mpi

   implicit none

   integer, dimension(1:quick_comm_size) :: itotgridspn
   integer :: impi, itmpgriddist, itmpgridptul

#if !defined(MPIV_GPU)
   if(master) then
      do impi=1, quick_comm_size
         itotgridspn(impi)=0
         quick_dft_grid%igridptul(impi)=0
         quick_dft_grid%igridptll(impi)=0
      enddo

      itmpgriddist=quick_dft_grid%nbins
      do while(itmpgriddist .gt. 0)
         do impi=1, quick_comm_size
            itotgridspn(impi)=itotgridspn(impi)+1
            itmpgriddist=itmpgriddist-1
            if (itmpgriddist .lt. 1) exit
         enddo
      enddo

      itmpgridptul=0
      do impi=1, quick_comm_size
         itmpgridptul=itmpgridptul+itotgridspn(impi)
         quick_dft_grid%igridptul(impi)=itmpgridptul
         if(impi .eq. 1) then
            quick_dft_grid%igridptll(impi)=1
         else
            quick_dft_grid%igridptll(impi)=quick_dft_grid%igridptul(impi-1)+1
         endif
      enddo
   endif
#endif

   if(bMPI) then
      call MPI_BCAST(quick_basis%gccoeff,size(quick_basis%gccoeff),mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_basis%gcexpo,size(quick_basis%gcexpo),mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_molspec%chg,size(quick_molspec%chg),mpi_double_precision, &
              0,quick_comm,quick_mpi_error)

#if defined(MPIV_GPU)
      call MPI_BCAST(quick_dft_grid%bin_locator,quick_dft_grid%gridb_count,mpi_integer, &
              0,quick_comm,quick_mpi_error)
#else
      call MPI_BCAST(quick_dft_grid%igridptll,quick_comm_size,mpi_integer, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%igridptul,quick_comm_size,mpi_integer, &
              0,quick_comm,quick_mpi_error)
#endif
      call MPI_BCAST(quick_dft_grid%bin_counter,quick_dft_grid%nbins+1,mpi_integer, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%basf_counter,quick_dft_grid%nbins+1,mpi_integer, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%primf_counter,quick_dft_grid%nbtotbf+1,mpi_integer, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%basf,quick_dft_grid%nbtotbf,mpi_integer, &
              0,quick_comm,quick_mpi_error)

      call MPI_BCAST(quick_dft_grid%primf,quick_dft_grid%nbtotpf,mpi_integer, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%gridxb,quick_dft_grid%gridb_count,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%gridyb,quick_dft_grid%gridb_count,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%gridzb,quick_dft_grid%gridb_count,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%gridb_sswt,quick_dft_grid%gridb_count,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%gridb_weight,quick_dft_grid%gridb_count,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%gridb_atm,quick_dft_grid%gridb_count,mpi_integer, &
              0,quick_comm,quick_mpi_error)
   endif
 end subroutine setup_xc_mpi_new_imp


   subroutine setup_ssw_mpi
   use quick_gridpoints_module, only: quick_dft_grid, quick_xcg_tmp
   use quick_mpi_module, only: bMPI, master, quick_mpi_error, quick_comm_size, quick_comm
   use mpi

   implicit none

   integer, dimension(1:quick_comm_size) :: itotgridspn
   integer :: j, impi, itmpgriddist, itmpgridptul

   if(master) then
      do impi=1, quick_comm_size
         itotgridspn(impi)=0
         quick_dft_grid%igridptul(impi)=0
         quick_dft_grid%igridptll(impi)=0
      enddo

      itmpgriddist=quick_dft_grid%init_ngpts

      do while(itmpgriddist .gt. 0)
         do impi=1, quick_comm_size
            itotgridspn(impi)=itotgridspn(impi)+1
            itmpgriddist=itmpgriddist-1
            if (itmpgriddist .lt. 1) exit
         enddo
      enddo

      itmpgridptul=0
      do impi=1, quick_comm_size
         itmpgridptul=itmpgridptul+itotgridspn(impi)
         quick_dft_grid%igridptul(impi)=itmpgridptul
         if(impi .eq. 1) then
            quick_dft_grid%igridptll(impi)=1
         else
            quick_dft_grid%igridptll(impi)=quick_dft_grid%igridptul(impi-1)+1
         endif
      enddo
   endif

    do j=1,quick_dft_grid%init_ngpts
        quick_xcg_tmp%sswt(j) = 0.0d0
        quick_xcg_tmp%tmp_sswt(j) = 0.0d0
        quick_xcg_tmp%weight(j) = 0.0d0
        quick_xcg_tmp%tmp_weight(j) = 0.0d0
    enddo

   if(bMPI) then
      call MPI_BCAST(quick_dft_grid%init_ngpts, 1, mpi_integer, 0, quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%igridptll,quick_comm_size,mpi_integer,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_dft_grid%igridptul,quick_comm_size,mpi_integer,0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%init_grid_ptx,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%init_grid_pty,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%init_grid_ptz,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%init_grid_atm,quick_dft_grid%init_ngpts,mpi_integer, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%arr_wtang,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%arr_rwt,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
      call MPI_BCAST(quick_xcg_tmp%arr_rad3,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm,quick_mpi_error)
   endif
   end subroutine setup_ssw_mpi


   subroutine get_mpi_ssw
   use quick_gridpoints_module, only: quick_dft_grid, quick_xcg_tmp
   use quick_mpi_module, only: master, quick_mpi_error, quick_comm_rank, &
           quick_comm_size, quick_comm, quick_mpi_status
   use mpi

   implicit none

   integer :: i, j, ierror

   if(.not. master) then
      call MPI_SEND(quick_xcg_tmp%sswt,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm_rank,quick_comm,IERROR)
      call MPI_SEND(quick_xcg_tmp%weight,quick_dft_grid%init_ngpts,mpi_double_precision, &
              0,quick_comm_rank,quick_comm,IERROR)
   else

      do i=1,quick_comm_size-1
         call MPI_RECV(quick_xcg_tmp%tmp_sswt,quick_dft_grid%init_ngpts,mpi_double_precision,i,i,quick_comm,&
                 QUICK_MPI_STATUS,IERROR)
         call MPI_RECV(quick_xcg_tmp%tmp_weight,quick_dft_grid%init_ngpts,mpi_double_precision,i,i,quick_comm,&
                 QUICK_MPI_STATUS,IERROR)

         do j=1,quick_dft_grid%init_ngpts
            quick_xcg_tmp%sswt(j)=quick_xcg_tmp%sswt(j)+quick_xcg_tmp%tmp_sswt(j)
            quick_xcg_tmp%weight(j)=quick_xcg_tmp%weight(j)+quick_xcg_tmp%tmp_weight(j)
         enddo
      enddo
   endif
   end subroutine get_mpi_ssw
#endif
