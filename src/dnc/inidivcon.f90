#include "util.fh"
!*******************************************************
! inidivcon
!------------------------------------------------------
! Preparation for divide-and-conquers method
!
! Yipu Miao 10/01/2010:
! Add parallazation option
!
! Yipu Miao 05/21/2010:
! change the output in elegent way. Add 'atombasis' and 'residuebasis' keyword
! if in residue basis mode, pdb file is needed. In atom basis mode, every atom
! is treated as residue.
!
! Yipu Miao 05/20/2010:
! This subroutine is to initialize div and con method.
! Frag or residue will read from pdb file. Some refine will
! do in future so we can get rid of pdb file.
! note: pdb file must contain the same information with in file
!
! Xiao He 07/12/2008 Reset the allocatable arrays
!
!
! Please send all comment or queries to
! miao@qtp.ufl.edu
!-------------------------------------------------------
!
!
! np is the fragment number
! ifragbasis =1 Atom Basis (default)
!            =2 Residue Basis (Need extra pdb file to spcify residue, not suggest, test only)
!            =3 Non-Hydrogen Atom Basis (Please use it carefully)
!
!-------------------------------------------------------

subroutine inidivcon(natomsaved)
  use quick_constants_module, only: BOHR
  use quick_divcon_module, only: DCCore, DCBuffer1, DCBuffer2, DCSub, wtospoint, &
                                 DCCoren, DCBuffer1n, DCBuffer2n, DCSubn, nBasisDC, &
                                 nElecDCSub, selectNN, nElecMP2Sub, DCSubn1, &
                                 DCOverlap, DCConnect, kShellS, kShellF, DCLogic, &
                                 invDCOverlap, ODCSub, PDCSub, XDCSub, SMatrixDCSub, &
                                 coDCSub, PDCSubtran, coDCSubtran, OneDCSub, &
                                 OBDCSub, PBDCSub, cobDCSub, PBDCSubtran, cobDCSubtran, &
                                 eValDCSub, eValbDCSub, disDivMFCC, np, NNMax, npsaved, &
                                 selectC, charge, spin, selectN, selectCA, ccharge, &
                                 mpi_dc_fragn, mpi_dc_frag, mpi_dc_nbasis, BasisFragMaxOverlap, &
                                 BasisFragCount, BasisFragList, BasisFragLocalIdx, &
                                 GPUFragOffset, GPUUseCompactO, GPUCompactOBuf
  use quick_basis_module, only: quick_basis, nbasis, jshell, dense_prim_tables
  use quick_method_module, only: quick_method
  use quick_molspec_module, only: quick_molspec, natom, xyz
  use quick_files_module, only: iOutFile, iPDBFile, PDBFileName, &
                                 iFragPreFile, iFragPostFile, fragPreFileName, fragPostFileName, &
                                 iMmChgFile, mmChgFileName
  use quick_mm_embed_module, only: mm_embed_read, mm_embed_alloc_scratch, mm_embed_report, &
                                   mm_embed_check_order, mm_embed_build_bonds, &
                                   dnc_build_caps, dnc_build_cap_basis_map, &
                                   dnc_build_submols, dnc_check_frag_basis, &
                                   dnc_cap_in_operator, dnc_cap_z, &
                                   mm_bond_count, mm_bond_at, &
                                   mm_embed_build_pairmap, mm_pair_active, &
                                   mm_embed_build_distmap, mm_dist_active
  use quick_mfcc_module, only: Ftmp, linetmp
  use quick_mpi_module, only: master
#if defined(MPIV)
  use quick_mpi_module, only: bMPI, quick_comm, quick_comm_size, quick_comm_rank, quick_mpi_error
  use mpi
#endif

  implicit none

  ! Former implicit locals, declared explicitly with no change to their
  ! original implicit types.
  double precision :: dis, rmin
  integer :: i, icc, ii, iiii, io, itemp, itt, j, j2, jblockatom, jj, jnum, &
             jtemp, jtt, jtt2, k1, k2, kk, nntemp, iblockatom

  integer :: mmierr                           ! MMEMBED charge-file/partition status
  integer :: mmnadd, mmbefore                 ! MMEMBED bond-completion bookkeeping
  logical, allocatable :: mmgrow(:)           ! MMEMBED subsystem membership scratch

  double precision rbuffer1,rbuffer2
  ! Dual buffer (DNCRB2 > DNCRB): dcbuffer1 is the inner buffer, the only one
  ! paired with the core in the density, Fermi level and energy; dcbuffer2 is
  ! the outer shell, which joins the subsystem SCF and nothing else.
  logical :: dualbuf
  integer :: nouter
  integer, allocatable :: dcrole(:)           ! 1 core, 2 inner buffer, 0 otherwise
  logical, allocatable :: ininner(:)          ! inner-subsystem membership scratch

  character*6,allocatable:: sn(:)             ! series no.
  double precision,allocatable::coord(:,:)    ! cooridnates
  integer,allocatable::class(:),ttnumber(:)   ! class and residue number
  character*4,allocatable::atomname(:)        ! atom name
  character*3,allocatable::residue(:)         ! residue name

  character*80 :: pdbline                     ! raw PDB record buffer
  integer :: ipdbstat                         ! iostat for PDB record reads

  logical templog
  logical,allocatable:: templog2(:)
  logical,allocatable:: divconmfcc(:,:)
  logical,allocatable:: buffer2log(:,:)
  logical,allocatable:: embedded(:,:)
  integer,allocatable:: temp1d(:),temp2d(:,:)
  integer :: itt_gpu_upload                   ! loop var for GPUFragOffset, kept distinct from the itt used elsewhere in this subroutine
  integer,allocatable:: isurv(:)              ! subsystems surviving elimination
  integer nsurv                               ! how many of them
  integer ndcmax                              ! max atoms in any one fragment's dcsub, for dclogic
  integer tempinteger,tempinteger2
  integer natomt,natomsaved
  logical bEliminate  ! if elimination step needed (absolute must for large systems)
  integer:: nlines = 0
  integer, PARAMETER :: ownmax = 15
  integer,dimension (ownmax) :: incore,inbuff ! Reads DNC files line by line
  integer :: nfrags

  ! ownmax limits number of atoms in OWNFRAG-defined fragments to 15.
  ! ownmax can be increased if needed, but for larger fragments
  ! the current read-in code of OWNFRAG is inefficient.

  natomt=natomsaved ! avoid modification of important variable natomsaved

  ! BEoff is to be used only if fragments have to be small.
  ! BEoff is primarly designed for usage with OWNFRAG.

  if (quick_method%beoff) then
     bEliminate=.false.
  else
     bEliminate=.true.
  endif

  allocate(sn(natomt))                     ! ="ATOM"
  allocate(coord(3,natomt))                ! Coordinates, equalance with xyz, but with bohr unit
  allocate(class(natomt))                  ! Residue Name
  allocate(ttnumber(natomt))               ! Atom Serial Number
  allocate(atomname(natomt))               ! AtomName
  allocate(residue(natomt))                ! Residue Serial Number


  !===================================================================
  ! STEP 1. Read Mol Info, including atoms, coorinates, and fragment type
  !         read fragment depending on fragment method
  !===================================================================

  !-------------------MPI/MASTER--------------------------------------
  masterwork_inidivcon_readmol: if (master) then
     !--------------------End MPI/MASTER---------------------------------

     !----------------------------------------------
     ! Read Moleculer information. The residue information also can be read from the pdb file.
     !----------------------------------------------
     if (quick_method%ifragbasis.eq.2) then
        ! Only ATOM/HETATM records are coordinate records. Skip everything
        ! else (COMPND, AUTHOR, REMARK, TER, CONECT, ...) so that PDB files
        ! written by common tools can be read as-is. Record i must still
        ! correspond to atom i of the input file.
        open(iPDBFile,file=PDBFileName)
        i=0
        do while (i.lt.natomt)
           read(iPDBFile,'(a80)',iostat=ipdbstat) pdbline
           if (ipdbstat.ne.0) exit
           if (pdbline(1:4).ne.'ATOM'.and.pdbline(1:6).ne.'HETATM') cycle
           i=i+1
           read(pdbline,100)sn(i),ttnumber(i),atomname(i),residue(i),class(i),(coord(j,i),j=1,3)
! Residue sequence number is columns 23-26 of a pdb ATOM record. Reading it as
! 3x,I3 skips column 23 and takes only 24-26, so anything past residue 999 comes
! back silently truncated to its last three digits: T4-Lysozyme's last water,
! residue 9382, was read as 382. Every residue above 999 then collapses onto a
! wrong, already-occupied residue index. 2x,I4 skips the blank and the chain id
! and reads the whole field. Files with 999 residues or fewer parse identically
! either way, since column 23 is blank for them.
100        format(a6,1x,I4,1x,a4,1x,a3,2x,I4,4x,3f8.3)
        enddo
        close(iPDBFile)

        if (i.ne.natomt) then
           call PrtErr(iOutFile,'PDB file does not contain one ATOM/HETATM record per atom of the input file.')
           call quick_exit(iOutFile,1)
        endif
     else
        do i=1,natomt
           coord(1,i)=xyz(1,I)*bohr
           coord(2,i)=xyz(2,I)*bohr
           coord(3,i)=xyz(3,I)*bohr
        enddo
     endif

     !----------------------------------------------
     ! Distribute parameters for corresponding fragment method
     !----------------------------------------------

     select case (quick_method%ifragbasis)    ! define buffer region for different fragment method and number of fragment
     case (1)
        rbuffer1=7.0d0
        rbuffer2=0.0d0
        np=natomt               ! Atom basis
     case (2)
        rbuffer1=5.0d0
        rbuffer2=0.0d0
        ! Residue basis: one fragment per residue of the pdb file.
        !
        ! This used to be np=class(natomt), the residue number of the last atom,
        ! which assumes the residue numbers run 1..n with no gaps and that the
        ! last atom belongs to the last residue. Neither holds for a solvated
        ! structure: waters and ions usually carry their own numbering, often
        ! starting well above the protein's. More importantly np has to agree
        ! with the number of core groups the scan below actually produces,
        ! because every loop from here on runs 1..np. Counting the runs of equal
        ! residue number gives exactly that, and reduces to the old value for a
        ! bare peptide numbered from one.
        np=1
        do i=2,natomt
           if (class(i).ne.class(i-1)) np=np+1
        enddo
     case (3)
        rbuffer1=6.0d0
        rbuffer2=0.0d0
        np=quick_molspec%nNonHAtom            ! Non-H Atom basis
     case (4)
        rbuffer1=0.0d0          ! For OWNFRAG buffer is extracted from BUFFER.DNC file,
        rbuffer2=0.0d0          ! which means rbuffer1 and rbuffer2 are not used

      ! For OWNFRAG number of fragments is defined
      ! based on number of lines in CORE.DNC file
        open (10, file = 'CORE.DNC')
        do
          read(10,*,iostat=io)
          if (io/=0) exit
          nlines = nlines + 1
        enddo
        close (10)
        np = nlines
     end select

     ! Save atoms based on case 1, 2 or 3 (above)
     npsaved=np

     ! Assign rbuffer1 to DNCRB, if size of buffer is expicitly specified by user
     if (quick_method%isDefaultDNCRB .eqv. .false.) then
        rbuffer1 = quick_method%DNCRB
     else
        rbuffer1 = rbuffer1
     endif

     ! Assign rbuffer2 to DNCRB2, if size of buffer is expicitly specified by user
     if (quick_method%isDefaultDNCRB2 .eqv. .false.) then
        rbuffer2 = quick_method%DNCRB2
     else
        rbuffer2 = rbuffer2
     endif

     ! Output basic div-con information
     call PrtAct(iOutfile,"Now Begin Div & Con Fragment")
     ! This is the count before fragment elimination. Elimination may merge
     ! subsystems and lower it; the surviving count is reported as "Total Frag"
     ! once the core and buffer table has been rebuilt.
     write(iOutfile,'("NUMBER OF FRAG (BEFORE ELIMINATION)=",i3)') np

     ! RBuffer is not used when OWNFRAG is on.
     ! All atoms are defined by user input.

     if(quick_method%ifragbasis.lt.4) then
     write(iOutfile,'("RBuffer=",f7.2," A")') rbuffer1
     endif

     dualbuf = (quick_method%ifragbasis.lt.4) .and. (rbuffer2.gt.0.0d0)
     if (dualbuf) then
        if (rbuffer2.le.rbuffer1) then
           call PrtErr(iOutFile,'DNCRB2 is the outer buffer radius and must be larger than DNCRB.')
           call quick_exit(iOutFile,1)
        endif
        write(iOutfile,'("RBuffer2=",f7.2," A  (dual buffer: SCF to RBuffer2, density/Fermi/energy from RBuffer)")') rbuffer2
     endif

     !-------------------MPI/MASTER---------------------------------------
  endif masterwork_inidivcon_readmol
  !--------------------End MPI/MASTER----------------------------------

#ifdef MPIV
  !-------------------MPI/ALL NODES------------------------------------
  if (bMPI) then
     call MPI_BCAST(np,1,mpi_integer,0,quick_comm,quick_mpi_error)
     call MPI_BCAST(npsaved,1,mpi_integer,0,quick_comm,quick_mpi_error)
     call MPI_BCAST(NNmax,1,mpi_integer,0,quick_comm,quick_mpi_error)
     call MPI_BARRIER(quick_comm,quick_mpi_error)
  endif
  !-------------------END MPI/ALL NODES--------------------------------
#endif

  ! Allocate Varibles

  allocate(selectC(np+2),charge(np),spin(np))
  allocate(selectN(0:np+2),selectCA(np+2),ccharge(np))
  allocate(divconmfcc(np,np))
  allocate(buffer2log(np,np))
  ! A fragment's core+buffer region can in principle include any atom in the
  ! system, so natomt is the only bound on dccore/dcbuffer1/dcbuffer2/dcsub
  ! that is guaranteed correct rather than guessed. temp2d below (also sized
  ! natomt) already assumed as much for its own copy of dcsub's contents
  ! during fragment-elimination compaction; dcsub itself just never matched.
  ! A hardcoded 500 here silently corrupted memory for any solvated system
  ! whose buffer sphere happened to hold more than 500 atoms, with no check
  ! anywhere catching it (T4 Lysozyme, 2026-10-20). Costs ~585MB total for
  ! this system's scale (np~3151, natomt=11608) -- trivial next to the node
  ! memory this run already needs.
  allocate(dccore(np,natomt))
  allocate(dcbuffer1(np,natomt))
  allocate(dcbuffer2(np,natomt))
  allocate(dcsub(np,natomt))
  allocate(dcsubn(np))
  allocate(dcsubn1(np))
  allocate(dccoren(np))
  allocate(dcbuffer1n(np))
  allocate(dcbuffer2n(np))
  allocate(dcoverlap(natomt,natomt))
  allocate(invdcoverlap(natomt,natomt))
  allocate(nbasisdc(np))
  allocate(nelecdcsub(np))
  allocate(disdivmfcc(np,np))
  allocate(selectNN(np+1))
  ! dclogic is allocated later (STEP 2, once dcsubn's final per-fragment counts
  ! are known after elimination) sized exactly to the true largest fragment,
  ! not a guess -- see the ndcmax computation and allocate below. Sizing it
  ! np*natomt*natomt here instead, to match dcsub above, is exactly the 1.58TB
  ! allocation failure this was fixed to avoid (T4 Lysozyme, 2026-10-20):
  ! dclogic(itt,.,.) is squared in natomt where dcsub/dccore/etc. are only
  ! linear, so the natomt bound that is cheap for those is not cheap here.
  allocate(embedded(np,np))
  allocate(templog2(np))
  allocate(temp1d(natomt))
  allocate(temp2d(natomt,natomt))
  allocate(isurv(np))
  if (allocated(Ftmp)) deallocate(Ftmp)
  allocate(Ftmp(natomt))
  allocate(kshells(natom))
  allocate(kshellf(natom))
  ! not needed when the pair-list build screens on the DnC patterns
  if (dense_prim_tables) allocate(dcconnect(jshell,jshell))
  if (quick_method%mp2) allocate(nelecmp2sub(np))

  !===================================================================
  ! STEP 2. Building fragment and subsystems
  !===================================================================

  !-------------------MPI/MASTER---------------------------------------
  masterwork_inidivcon_buildsystem: if (master) then
     !--------------------End MPI/MASTER---------------------------------

     !---------------------------------------------------------------
     ! initial some varibles
     !---------------------------------------------------------------

     kshells(1)=1
     j=0

     ! kshell : show shell type for atoms
     do i=1,natom
        j=j+quick_basis%kshell(quick_molspec%iattype(i))
        kshellf(i)=j
        if(i.ne.natom)then
           kshells(i+1)=j+1
        endif
     enddo

     ! dcconnect : flag to show the connectivity of fragments
     if (allocated(dcconnect)) dcconnect = 0

     ! divconmfcc and buffer2log : flag to show appliable method
     do i=1,np
        do j=1,np
           divconmfcc(i,j)=.false.
           buffer2log(i,j)=.false.
        enddo
     enddo

     !---------------------------------------------------------------
     ! Mark Nitrogen Atoms.
     !###############################################################
     ! It can treat as residue marker in residue-based
     ! fragment method and will be dummy in atom-based fragment method
     ! j2=amount of N +1
     ! selectN indicates no. of N
     !---------------------------------------------------------------

     ! If OWNFRAG is used this section of code is skipped
     if(quick_method%ifragbasis.lt.4) then

     j2=1
     selectN(1)=1

     do i=2,natomt
        if(quick_method%ifragbasis.eq.2) then            ! Residue-based method
           ! A new fragment starts wherever the pdb residue number changes.
           !
           ! This used to test atomname(i).eq.' N  ', i.e. it cut the system at
           ! every backbone nitrogen. For a protein the two agree, since a pdb
           ! residue begins with its N and only the backbone nitrogen carries
           ! that name. But water is O,H,H and a metal ion is a single atom:
           ! neither has a nitrogen, so neither could ever start a fragment, and
           ! every solvent atom was swallowed into whichever residue preceded
           ! it. A solvated protein therefore produced one enormous subsystem
           ! holding the last residue plus the entire solvent box, while the
           ! remaining np-j2 fragments stayed empty with zero core atoms, which
           ! PrtLab then indexed as Ftmp(1) of an empty slice.
           if(class(i).ne.class(i-1))then
              j2=j2+1
              selectN(j2)=i
           endif
        else if(quick_method%ifragbasis.eq.3) then
           if(quick_molspec%iattype(i).ne.1) then     ! Atom-based method
              j2=j2+1
              selectN(j2)=i
           endif
        else
           j2=j2+1                          ! Non-H Atom based method (in test)
           selectN(j2)=i
        endif
     enddo

     ! Mark the last atom as the last N atom even it was not
     selectN(j2+1)=natomt+1

     do i=1,j2+1
        selectNN(i)=selectN(i)
     enddo

     !---------------------------------------------------------------
     ! Generate core region contents
     !---------------------------------------------------------------
     do i=1,j2
        icc=0
        do j=selectN(i),selectN(i+1)-1
           icc=icc+1
           !dccore(i,j) stands for the no. of atom for the jth atom in fragment i
           dccore(i,j-selectN(i)+1)=j
        enddo
        !dccoren(i) stands for the amount of atoms for fragment i.
        dccoren(i)=icc
     enddo

     !-----------------------------------------------------------------
     !Searching for the buffer groups.
     !#################################################################
     !Here dcbuffer(i) and dcbuffer1(i,j) stands for the amount of buffer atoms and no. of jth atoms
     !buffer1 means atom distance less than rbuffer1
     !buffer2 means atom distance less than rbuffer2 but larger than rbuffer1
     !-----------------------------------------------------------------
     do i=1,j2
        dcbuffer1n(i)=0
        dcbuffer2n(i)=0
        do ii=1,natomt
           rmin=99.0d0
           templog=.true.
           do j=selectN(i),selectN(i+1)-1
              if(ii.eq.j)then
                 templog=.false.
              endif
           enddo
           if(templog)then
              do j=selectN(i),selectN(i+1)-1
                 dis=dsqrt((coord(1,j)-coord(1,ii))**2.0d0 + &
                      (coord(2,j)-coord(2,ii))**2.0d0 + &
                      (coord(3,j)-coord(3,ii))**2.0d0)
                 rmin=min(rmin,dis)  ! the closest distant between two fragment
              enddo
              !-----------------------------------------------------------------
              ! if rmin<rbuffer1
              !-----------------------------------------------------------------
              if(rmin.le.rbuffer1)then
                 do iiii=1,j2
                    if(ii.ge.selectN(iiii).and.ii.le.(selectN(iiii+1)-1))then
                       divconmfcc(i,iiii)=.true. ! Conjucated atoms
                    endif
                 enddo
              endif

              !-----------------------------------------------------------------
              ! if rbuffer1<rmin<rbuffer2
              !-----------------------------------------------------------------
              if((rmin.le.rbuffer2).and.(rmin.gt.rbuffer1))then
                 do iiii=1,j2
                    if(ii.ge.selectN(iiii).and.ii.le.(selectN(iiii+1)-1))then
                       buffer2log(i,iiii)=.true. ! Buffered atoms
                    endif
                 enddo
              endif
           endif
        enddo
     enddo

     !-----------------------------------------------------------------
     ! generates all the buffer atoms
     !#################################################################
     ! dcbuffer1n stands for the buffer atom number for fragment i  r < rbuffer1
     ! dcbuffer1  stands for buffer atom for fragment i for         r < rbuffer1
     ! dcbuffer2n stands for the buffer atom number for fragment i  rbuffer1 < r < rbuffer2
     ! dcbuffer2  stands for buffer atom for fragment i             rbuffer1 < r < rbuffer2
     !-----------------------------------------------------------------
     do i=1,j2
        dcbuffer1n(i)=0
        dcbuffer2n(i)=0
        do ii=1,j2
           if(divconmfcc(i,ii).eqv..true.)then
              nntemp=selectN(ii+1)-1
              if(ii.eq.np)nntemp=natomt
              do jnum=selectN(ii),nntemp
                 dcbuffer1n(i)=dcbuffer1n(i)+1
                 dcbuffer1(i,dcbuffer1n(i))=jnum
              enddo
           endif
        enddo

        do ii=1,j2
           if((buffer2log(i,ii).eqv..true.).and.(divconmfcc(i,ii).eqv..false.))then
              nntemp=selectN(ii+1)-1
              if(ii.eq.np)nntemp=natomt
              do jnum=selectN(ii),nntemp
                 dcbuffer2n(i)=dcbuffer2n(i)+1
                 dcbuffer2(i,dcbuffer2n(i))=jnum
              enddo
           endif
        enddo
     enddo
    ! The assigment of core and buffer as defined above is skiped
    ! when OWNFRAG is used. Extracted from CORE.DNC and BUFFER.DNC files instead.
     else
     write(ioutfile,*) '  '
     write(iOutfile,*) 'Reading fragments from CORE.DNC and BUFFER.DNC files'
     write(ioutfile,*) '  '
    endif

    ! Read CORE.DNC and BUFFER.DNC only if OWNFRAG is used
    if(quick_method%ifragbasis.eq.4) then

    ! Assigment of core in OWNFRAG
    open (10, file = 'CORE.DNC',access="sequential", form="formatted")

    do i=1,np
     read (10, '( *(i3) )' ) incore
        dccoren(i)=0
        do j=1,ownmax
           if (incore(j).ne.0) then
           dccore(i,j)=incore(j)
           dccoren(i)=dccoren(i)+1
           endif
        enddo
     rewind (20)
    enddo
    close (10)

    ! Assigment of buffer in OWNFRAG
    open (10, file = 'BUFFER.DNC',access="sequential", form="formatted")

    do i=1,np
     read (10, '( *(i3) )' ) inbuff
        dcbuffer1n(i)=0
        do j=1,ownmax
           if (inbuff(j).ne.0) then
           dcbuffer1(i,j)=inbuff(j)
           dcbuffer1n(i)=dcbuffer1n(i)+1
           endif
        enddo
     rewind (20)
    enddo
    close (10)
    endif

     !-----------------------------------------------------------------
     ! Now combine core and buffer regions to generate subsystems
     !#################################################################
     ! dcsubn stands for subsystem atom number for fragment i
     ! dcsub  stands for subsystem atom for fragment i
     !-----------------------------------------------------------------
     do i=1,np
        dcsubn(i)=0
        do j=1,dccoren(i)
           dcsubn(i)=dcsubn(i)+1
           dcsub(i,dcsubn(i))=dccore(i,j)
        enddo

        do j=1,dcbuffer1n(i)
           dcsubn(i)=dcsubn(i)+1
           dcsub(i,dcsubn(i))=dcbuffer1(i,j)
        enddo

        dcsubn1(i)=dcsubn(i)

     ! If OWNFRAG is used this section of code is skipped
       if(quick_method%ifragbasis.lt.4) then
        do j=1,dcbuffer2n(i)
           dcsubn(i)=dcsubn(i)+1
           dcsub(i,dcsubn(i))=dcbuffer2(i,j)
        enddo
       endif
     enddo

     !-----------------------------------------------------------------
     ! Now we are going to make an important step, which we called elimination.
     ! bEliminate is the flag to indicate if it will be taken.
     ! We will eliminate some embedded subsystem to save calculation cost and avoid
     ! double calculation.
     !-----------------------------------------------------------------

     ! Dump the subsystems as they stand before any elimination. Written
     ! unconditionally of bEliminate so the pre file always reflects the true
     ! starting partition; with BEOFF it simply matches the post file.
     if (quick_method%fragxyz) call write_frag_xyz(iFragPreFile,fragPreFileName,coord,natomt,.false.)

     divcon_elimination: if (bEliminate) then


        !-----------------------------------------------------------------
        ! Before that we output core and buffer infos before elimiantion
        !-----------------------------------------------------------------
        write(iOutfile,'("============================================================")')
        write(iOutfile,'("The Core and Buffer Atoms before elimination")')
        write(iOutfile,'("============================================================")')
        write(iOutfile,'("Frag",7x,"CoreAtom",5x,"CoreTot",5x,"BufAtom",7x,"BufTot",2x,"SubTot")')

        do i=1,np
           write(iOutfile,'(1x,i4)',advance="no") i
           Ftmp(1:dccoren(i))=dccore(i,1:dccoren(i))
           call PrtLab(linetmp,dccoren(i),Ftmp)
           call EffChar(linetmp,1,20,k1,k2)
           write(iOutfile,'(2x,a)',advance="no") linetmp(k1:k1+15)
           write(iOutfile,'(i4)',advance="no") dccoren(i)
           Ftmp(1:dcbuffer1n(i))=dcbuffer1(i,1:dcbuffer1n(i))
           call PrtLab(linetmp,dcbuffer1n(i),Ftmp)
           call EffChar(linetmp,1,20,k1,k2)
           write(iOutfile,'(7x,a)',advance="no") linetmp(k1:k1+15)
           write(iOutfile,'(i4,5x,i4,5x)') dcbuffer1n(i),dcsubn(i)
        enddo
        write(iOutfile,'("-----------------------------------------------------------")')
        write(iOutfile,'("Total Frag=",i4)') np
        write(iOutfile,'("===========================================================")')


        !-----------------------------------------------------------------
        ! First, let's search the embedded subsystems
        !-----------------------------------------------------------------
        do i=1,np
           do j=1,np
              Embedded(i,j)=.true.
              if (i.eq.j) cycle
              do jj=1,dcsubn1(i)
                 if ((Any(dcsub(j,1:dcsubn1(j)).eq.dcsub(i,jj))).eqv..false.) then
                    Embedded(i,j)=.false.
                 endif
              enddo
           enddo
        enddo

        !-----------------------------------------------------------------
        ! then begin to move them
        !
        ! A merge target must still be alive. Without that check the tie-break
        ! below picks j=i-1 when all subsystems are the same size, which builds
        ! a chain (2->1, 3->2, 4->3, ...) instead of collapsing everything onto
        ! one root. Each link resurrects a subsystem whose core was just zeroed,
        ! so dccoren and dcsubn end up with different surviving index sets and
        ! cores are silently lost. Seen with ATOMBASIS, where every core is a
        ! single atom and every subsystem is therefore identical.
        !-----------------------------------------------------------------
        do i=1,np
           ! if the embedded number equals 2, then there will be an possibility that two subsystems are
           ! entirely same. In that case just remove any one.
           if (count(embedded(i,1:np).eqv..true.).eq.2) then
              do j=1,np
                 if (i==j) cycle ! don't consider itself
                 if (dcsubn(j)==0) cycle ! target already merged away, would resurrect it
                 if ((dcsubn1(j)==dcsubn1(i)).and.(j>i)) cycle ! elimiate the subsystem with smaller serier no.
                 if (embedded(i,j)) then
                    ! Move process
                    dcsubn(i)=0
                    dccore(j,dccoren(j)+1:dccoren(j)+dccoren(i))=dccore(i,1:dccoren(i))
                    dccoren(j)=dccoren(j)+dccoren(i)
                    dccoren(i)=0
                    write(iOutfile,*) "move the subsystem ",i," into ",j
                 endif
              enddo
           endif
           ! if the embedded number larger than 3, just try to combine small embedding subsystem
           ! into largest embedded one
           if (count(embedded(i,1:np).eqv..true.)>2) then
              jj=i
              do j=1,np
                 if (i==j) cycle
                 if (dcsubn(j)==0) cycle ! target already merged away, would resurrect it
                 if ((dcsubn1(j)==dcsubn1(i)).and.(j>i)) cycle
                 if(embedded(i,j)) then
                    if (dcsubn1(j)>=dcsubn1(jj)) jj=j ! pick up the largest embedded subsystem
                 endif
              enddo
              if (jj.ne.i) then
                 ! Move process
                 dcsubn(i)=0
                 dccore(jj,dccoren(jj)+1:dccoren(jj)+dccoren(i))=dccore(i,1:dccoren(i))
                 dccoren(jj)=dccoren(jj)+dccoren(i)
                 dccoren(i)=0
                 write(iOutfile,*) "move the subsystem ",i," into ",jj
              endif
           endif
        enddo
        call flush(iOutfile)

        !-----------------------------------------------------------------!
        ! Now rebuild and rearrange core and subsystems
        !
        ! dccore and dcsub are compacted onto the SAME surviving index set.
        ! Counting dccoren and dcsubn separately lets the two disagree, and the
        ! fragment count taken from one of them then silently discards the cores
        ! held by the other.
        !-----------------------------------------------------------------

        nsurv=0 ! fragment number after elimination
        do i=1,np
           if(dcsubn(i).ne.0) then
              nsurv=nsurv+1
              isurv(nsurv)=i
           endif
        enddo

        ! store new dccore and dccoren
        do i=1,nsurv
           temp1d(i)=dccoren(isurv(i))
           temp2d(i,1:dccoren(isurv(i)))=dccore(isurv(i),1:dccoren(isurv(i)))
        enddo

        ! format dccore and dccoren
        do i=1,np
           dccoren(i)=0
           do j=1,natomt
              dccore(i,j)=0
           enddo
        enddo

        ! pass value to new dccoren and dccore
        do i=1,nsurv
           dccoren(i)=temp1d(i)
           do j=1,dccoren(i)
              dccore(i,j)=temp2d(i,j)
           enddo
        enddo

        ! doesn't have much meaning, but just reorder the dccore
        do i=1,nsurv
           do j=1,dccoren(i)
              temp1d(j)=dccore(i,j)
           enddo
           call iOrder(dccoren(i),temp1d)
           do j=1,dccoren(i)
              dccore(i,j)=temp1d(j)
           enddo
        enddo

        ! Park each survivor's inner subsystem (core + inner buffer, the
        ! first dcsubn1 entries before sorting) in dcbuffer2, which is
        ! rebuilt below anyway. The sort that follows loses the split.
        do i=1,nsurv
           dcbuffer2n(i)=dcsubn1(isurv(i))
           dcbuffer2(i,1:dcbuffer2n(i))=dcsub(isurv(i),1:dcsubn1(isurv(i)))
        enddo
        do i=1,nsurv
           dcsubn1(i)=dcbuffer2n(i)
        enddo

        ! we finish dccore, now we will work on dcsub
        do i=1,nsurv
           temp1d(i)=dcsubn(isurv(i))
           temp2d(i,1:dcsubn(isurv(i)))=dcsub(isurv(i),1:dcsubn(isurv(i)))
        enddo

        ! format dcsub and dcsubn
        do i=1,np
           dcsubn(i)=0
           do j=1,natomt
              dcsub(i,j)=0
           enddo
        enddo

        ! pass value to dcsub and dcsubn
        do i=1,nsurv
           dcsubn(i)=temp1d(i)
           do j=1,dcsubn(i)
              dcsub(i,j)=temp2d(i,j)
           enddo
        enddo

        do i=1,nsurv
           do j=1,dcsubn(i)
              temp1d(j)=dcsub(i,j)
           enddo
           call iOrder(dcsubn(i),temp1d)
           do j=1,dcsubn(i)
              dcsub(i,j)=temp1d(j)
           enddo
        enddo

        ! finally it's time to rebuild buffers
        np=nsurv ! get new fragment number

        !-----------------------------------------------------------------!
        ! The surviving cores must still tile the molecule: every atom in
        ! exactly one core. If they do not, the density assembled in fermiSCF
        ! cannot hold the right number of electrons, and the failure would only
        ! surface much later as a diverged Fermi level search.
        !-----------------------------------------------------------------
        tempinteger=0
        do i=1,np
           tempinteger=tempinteger+dccoren(i)
        enddo
        if (tempinteger.ne.natomt) then
           write(iOutfile,'("Core atoms after elimination =",i6,", expected",i6)') tempinteger,natomt
           call PrtErr(iOutFile,'Divide and conquer fragment elimination lost atoms: the &
                 &surviving cores do not cover the molecule.')
           call quick_exit(iOutFile,1)
        endif

        !-----------------------------------------------------------------!
        ! Elimination can merge every subsystem into one. That is a correct
        ! result, not an error, but the run is then a full SCF carrying the
        ! divide and conquer overhead, so say so plainly rather than let the
        ! user read "DIV & CON" in the header and assume otherwise.
        !-----------------------------------------------------------------
        if (np.eq.1) then
           call PrtWrn(iOutFile,'Fragment elimination merged every subsystem into one.')
           write(iOutfile,'("|          This calculation is effectively UNFRAGMENTED: the single")')
           write(iOutfile,'("|          subsystem spans the whole molecule, so the result should")')
           write(iOutfile,'("|          match a plain SCF and none of the expected divide and")')
           write(iOutfile,'("|          conquer savings are delivered.")')
           write(iOutfile,'("|")')
           write(iOutfile,'("|          This happens when the buffer radius reaches every atom,")')
           write(iOutfile,'("|          which is common for small molecules. It is useful for")')
           write(iOutfile,'("|          checking divide and conquer against a full SCF. To")')
           write(iOutfile,'("|          fragment for real, reduce the buffer with the DNCRB")')
           write(iOutfile,'("|          keyword or choose a coarser fragmentation.")')
           write(iOutfile,'(a)')
           call flush(iOutfile)
        endif
        ! Split each buffer into inner (in the parked inner subsystem) and
        ! outer. Without DNCRB2 the inner subsystem is the whole subsystem, so
        ! dcbuffer2 comes out empty and dcbuffer1 is dcsub minus the core.
        allocate(ininner(natomt))
        ininner = .false.
        do i=1,np
           do j=1,dcbuffer2n(i)
              ininner(dcbuffer2(i,j)) = .true.
           enddo
           dcbuffer1n(i)=0
           dcbuffer2n(i)=0
           do j=1,dcsubn(i)
              if(Any(dccore(i,1:dccoren(i)).eq.dcsub(i,j))) cycle ! that atom belongs to core, so cycle
              if (ininner(dcsub(i,j))) then
                 dcbuffer1n(i)=dcbuffer1n(i)+1
                 dcbuffer1(i,dcbuffer1n(i))=dcsub(i,j)
              else
                 dcbuffer2n(i)=dcbuffer2n(i)+1
                 dcbuffer2(i,dcbuffer2n(i))=dcsub(i,j)
              endif
           enddo
           ininner = .false.
        enddo
        deallocate(ininner)

     endif divcon_elimination

     !-----------------------------------------------------------------!
     ! MMEMBED: bond-complete every subsystem.
     !
     ! The MM-embedded method truncates the two-electron term at the
     ! subsystem boundary, which silently cuts any covalent bond that
     ! boundary crosses and discards the Coulomb and exchange of that
     ! bond's shared density. Measured cost on glycine hexamer: 20-40
     ! kcal/mol per cut bond, the energy of a broken bond.
     !
     ! Extending the subsystem by one covalent shell closes every cut
     ! bond. It has to be the SUBSYSTEM and not merely the integral
     ! screen: widening only the screen leaves atoms that are quantum for
     ! the integrals but absent from the energy sum, which then collect
     ! their full nuclear attraction and only half their electron
     ! repulsion -- that was measured at 10-14x worse than doing nothing.
     !
     ! Placed here, after elimination and before nbasisdc, nelecdcsub,
     ! dcoverlap, dclogic and the operator sizing, so every one of those
     ! is built from the completed lists and nothing downstream needs to
     ! know. Gated on BONDCOMPLETE, which MMEMBED implies but which plain
     ! divide and conquer can also request -- that is what allows a
     ! like-for-like reference with the same partition.
     !-----------------------------------------------------------------!
     ! The bond lists themselves are needed by two independent features, so
     ! they are built for either: BONDCOMPLETE grows the subsystems with them,
     ! and the MMANNIH diagnostic walks them outward from the QM region to find
     ! the boundary charges to delete. Built once, here, because mm_embed_free
     ! deliberately does not release them.
     if (quick_method%bondcomplete .or. quick_method%mmannih .gt. 0 .or. &
         quick_method%dnccap .or. quick_method%mmcomp) then
        ! mm_embed_build_bonds takes ierr as intent(inout) and writes it only
        ! on failure, so it must start at zero.
        mmierr = 0
        call mm_embed_build_bonds(iOutFile, mmierr)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'Could not build the MM embedding covalent bond lists.')
           call quick_exit(iOutFile,1)
        endif
     endif

     if (quick_method%bondcomplete) then
        allocate(mmgrow(natomt))
        mmnadd = 0
        do i=1,np
           mmgrow = .false.
           do j=1,dcsubn(i)
              mmgrow(dcsub(i,j)) = .true.
           enddo
           ! Walk the original list, not the growing mask, so exactly one
           ! covalent shell is added rather than a cascade.
           mmbefore = dcsubn(i)
           do j=1,mmbefore
              iblockatom = dcsub(i,j)
              do k1=1,mm_bond_count(iblockatom)
                 jtemp = mm_bond_at(iblockatom,k1)
                 if (.not.mmgrow(jtemp)) then
                    mmgrow(jtemp) = .true.
                    dcsubn(i) = dcsubn(i) + 1
                    dcsub(i,dcsubn(i)) = jtemp
                 endif
              enddo
           enddo
           mmnadd = mmnadd + dcsubn(i) - mmbefore
           ! Keep dcsub sorted, as the elimination step leaves it: the
           ! Kstart walks in divideS, Odivided and GatherCompactO all define
           ! a fragment's local numbering by this order.
           do j=1,dcsubn(i)
              temp1d(j) = dcsub(i,j)
           enddo
           call iOrder(dcsubn(i),temp1d)
           do j=1,dcsubn(i)
              dcsub(i,j) = temp1d(j)
           enddo
           ! buffer1 is dcsub minus the core, so it has to be rebuilt. With a
           ! dual buffer the added atoms lie beyond the outer shell, so the
           ! inner buffer is unchanged and only the outer one is rebuilt.
           if (dualbuf) then
              dcbuffer2n(i) = 0
              do j=1,dcsubn(i)
                 if(Any(dccore(i,1:dccoren(i)).eq.dcsub(i,j))) cycle
                 if(Any(dcbuffer1(i,1:dcbuffer1n(i)).eq.dcsub(i,j))) cycle
                 dcbuffer2n(i) = dcbuffer2n(i) + 1
                 dcbuffer2(i,dcbuffer2n(i)) = dcsub(i,j)
              enddo
              cycle
           endif
           dcbuffer1n(i) = dcsubn(i) - dccoren(i)
           tempinteger = 0
           do j=1,dcsubn(i)
              if(Any(dccore(i,1:dccoren(i)).eq.dcsub(i,j))) cycle
              tempinteger = tempinteger + 1
              dcbuffer1(i,tempinteger) = dcsub(i,j)
           enddo
        enddo
        deallocate(mmgrow)
        write(iOutfile,'(" MMEMBED: subsystems bond-completed, ",i0, &
           &" atom(s) added across ",i0," fragments (mean ",f6.2,")")') &
           mmnadd, np, dble(mmnadd)/dble(max(np,1))
        call flush(iOutfile)
     endif

     ! DNCCAP: cap every bond that crosses a subsystem boundary. Placed here
     ! because dcsub is final -- elimination has run and BONDCOMPLETE, if it
     ! was asked for, has already grown the subsystems, so the crossings being
     ! capped are the ones the method will actually cut.
     if (quick_method%dnccap) then
        mmierr = 0
        call dnc_build_caps(iOutFile, mmierr)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'Could not build the DnC subsystem cap geometry.')
           call quick_exit(iOutFile,1)
        endif
        call flush(iOutFile)
     endif

     !-----------------------------------------------------------------!
     ! Now we finish the elimination step, and calculate elec number and basis set number of frags
     !-----------------------------------------------------------------!
     do i=1,np
        nbasisdc(i)=0
        nelecdcsub(i)=0
        do j=1,dcsubn(i)
           nbasisdc(i)=nbasisdc(i)+quick_basis%last_basis_function(dcsub(i,j))-quick_basis%first_basis_function(dcsub(i,j))+1
           nelecdcsub(i)=nelecdcsub(i)+quick_molspec%iattype(dcsub(i,j))
        enddo
     enddo

     ! Max basis no. of subsystmes
     NNmax=0
     do i=1,np
        NNmax=max(NNmax,nbasisdc(i))
     enddo

     ! DNCCAP step 2: build the extended per-fragment index space and let it
     ! raise NNmax, so the per-fragment arrays allocated below are big enough
     ! for the cap block. Placed here because nbasisdc and NNmax have just
     ! been computed from the final partition and the allocations have not
     ! happened yet.
     if (quick_method%dnccap) then
        ! Route (a) step 4b switch. Mirrored into the module from the keyword
        ! here, once, so the operator build has one flag to read and does not
        ! have to reach for quick_method in the inner loop.
        dnc_cap_in_operator = quick_method%dnccapop
        dnc_cap_z           = quick_method%dnccapz
        if (quick_method%dnccapz .ne. 1.0d0) &
           write(iOutFile,'(" DNCCAP: cap nuclear charge set to ",f10.6, &
              &" (1.0 is a real hydrogen; 0.0 is a ghost atom)")') quick_method%dnccapz
        mmierr = 0
        call dnc_build_cap_basis_map(iOutFile, mmierr)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'Could not build the DnC cap basis index space.')
           call quick_exit(iOutFile,1)
        endif
        mmierr = 0
        call dnc_build_submols(iOutFile, mmierr)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'Could not build the DnC capped sub-molecule atom lists.')
           call quick_exit(iOutFile,1)
        endif
        ! DNCCAP step 2c: build each fragment's own basis over its capped
        ! sub-molecule and check it against the global basis. Done here, once,
        ! rather than inside the SCF loop, and the global basis is restored
        ! before this returns -- so a failure is caught before any fragment
        ! operator is built on a wrong basis.
        mmierr = 0
        call dnc_check_frag_basis(iOutFile, mmierr)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'The DnC per-fragment basis failed its check against the global basis.')
           call quick_exit(iOutFile,1)
        endif
        call flush(iOutFile)
     endif

     ! Max atoms in any one fragment's dcsub, now that elimination has settled
     ! and dcsubn holds its final values -- sizes dclogic (below) to exactly
     ! what the largest surviving fragment needs instead of guessing a cap.
     ndcmax=0
     do i=1,np
        ndcmax=max(ndcmax,dcsubn(i))
     enddo

     !-----------------------------------------------------------------!
     ! Finally, Time to output them
     !-----------------------------------------------------------------!

     write(iOutfile,'("============================================================")')
     write(iOutfile,'("The Core and Buffer Atoms")')
     write(iOutfile,'("============================================================")')
     write(iOutfile,'("Frag",7x,"CoreAtom",5x,"CoreTot",5x,"BufAtom",7x,"BufTot",5x,"SubAtom",5x,"SubTot",4x,"Elec",4x,"NBasis")')
     do i=1,np
        write(iOutfile,'(1x,i4)',advance="no") i
        Ftmp(1:dccoren(i))=dccore(i,1:dccoren(i))
        call PrtLab(linetmp,dccoren(i),Ftmp)
        call EffChar(linetmp,1,20,k1,k2)
        write(iOutfile,'(2x,a)',advance="no") linetmp(k1:k1+15)
        write(iOutfile,'(i4)',advance="no") dccoren(i)
        Ftmp(1:dcbuffer1n(i))=dcbuffer1(i,1:dcbuffer1n(i))
        call PrtLab(linetmp,dcbuffer1n(i),Ftmp)
        call EffChar(linetmp,1,20,k1,k2)
        write(iOutfile,'(7x,a)',advance="no") linetmp(k1:k1+15)
        write(iOutfile,'(i4)',advance="no") dcbuffer1n(i)
        Ftmp(1:dcsubn(i))=dcsub(i,1:dcsubn(i))
        call PrtLab(linetmp,dcsubn(i),Ftmp)
        call EffChar(linetmp,1,20,k1,k2)
        write(iOutfile,'(7x,a)',advance="no") linetmp(k1:k1+15)
        write(iOutfile,'(i4,2x,i4,2x,i4)') dcsubn(i),nelecdcsub(i),nbasisdc(i)
        call flush(iOutfile)
     enddo

     write(iOutfile,'("-----------------------------------------------------------")')
     write(iOutfile,'("Total Frag=",i4)') np
     write(iOutfile,'("NBasis Max=",i4)') NNmax
     write(iOutfile,'("===========================================================")')

     ! Dump the surviving subsystems. Electron and basis counts exist by now,
     ! so these frames carry more metadata than the pre-elimination ones.
     if (quick_method%fragxyz) call write_frag_xyz(iFragPostFile,fragPostFileName,coord,natomt,.true.)

     !-------------------MPI/MASTER---------------------------------------
  endif masterwork_inidivcon_buildsystem
  !--------------------End MPI/MASTER----------------------------------

#ifdef MPIV
  !-------------------MPI/ALL NODES------------------------------------
  if (bMPI) then
     call MPI_BCAST(np,1,mpi_integer,0,quick_comm,quick_mpi_error)
     call MPI_BCAST(NNmax,1,mpi_integer,0,quick_comm,quick_mpi_error)
     call MPI_BCAST(ndcmax,1,mpi_integer,0,quick_comm,quick_mpi_error)
     call MPI_BARRIER(quick_comm,quick_mpi_error)
  endif
  !-------------------END MPI/ALL NODES--------------------------------
#endif

  ! dclogic(itt,.,.) only ever holds a flag between two atoms that are both in
  ! fragment itt's own dcsub list (see the local-index fix in the "block and
  ! find connection matrix" loop below), so ndcmax -- the true largest
  ! fragment, now known on every rank -- is the exact bound, not a guess.
  ! Every rank allocates here (not just master): the broadcast above makes
  ! ndcmax available everywhere, and STEP 4 below broadcasts dclogic's actual
  ! contents the same way as every other per-fragment array.
  allocate(dclogic(np,ndcmax,ndcmax))

!  allocate(Odcsub(NNmax,NNmax,np))
!  allocate(Onedcsub(NNmax,NNmax,np))
!  allocate(Pdcsub(NNmax,NNmax,np))
!  allocate(Pdcsubtran(NNmax,NNmax,np))
!  allocate(Xdcsub(NNmax,NNmax,np))
!  allocate(Smatrixdcsub(NNmax,NNmax,np))
!  allocate(evaldcsub(NNmax,np))
!  allocate(codcsub(NNmax,NNmax,np))
!  allocate(codcsubtran(NNmax,NNmax,np))

  ! NOTE: the PDCSub / PDCSubtran zeroing that upstream put here has moved
  ! down to the allocation block below. It arrived in the merge sitting
  ! directly after upstream's "allocate(Pdcsub(np,NNmax,NNmax))" on this line,
  ! but those allocations are now deferred until nfrags is known, so leaving
  ! the zeroing here assigned to two unallocated allocatables.

   if (quick_method%UNRST) then
      ! Moved below, next to the alpha set: these are sized by this rank's
      ! fragment count, which is not known until mpi_setup_inidivcon has run.
!      allocate(evalbdcsub(NNmax,np))
!      allocate(Obdcsub(NNmax,NNmax,np))
!      allocate(Pbdcsub(NNmax,NNmax,np))
!      allocate(Pbdcsubtran(NNmax,NNmax,np))
!      allocate(cobdcsub(NNmax,NNmax,np))
!      allocate(cobdcsubtran(NNmax,NNmax,np))
   endif

  !===================================================================
  ! STEP 3. Set varibles since we know everything about fragment
  !===================================================================

  !-------------------MPI/MASTER---------------------------------------
  masterwork_inidivcon_setvar: if (master) then
     !--------------------End MPI/MASTER---------------------------------

     !-----------------------------------------------------------------
     ! Fisrt, is overlap. Notice, it's not overlap integral
     !
     do i=1,natomt
        do j=1,natomt
           dcoverlap(i,j)=0
        enddo
     enddo

     do i=1,np
        do j=1,dccoren(i)
           itemp=dccore(i,j)
           do j2=1,dccoren(i)
              jtemp=dccore(i,j2)
              dcoverlap(itemp,jtemp)=dcoverlap(itemp,jtemp)+1
           enddo
           do j2=1,dcbuffer1n(i)
              jtemp=dcbuffer1(i,j2)
              dcoverlap(itemp,jtemp)=dcoverlap(itemp,jtemp)+1
              dcoverlap(jtemp,itemp)=dcoverlap(jtemp,itemp)+1
           enddo
        enddo
     enddo

     ! to handle an error which is overlap(i,j) not equals to overlap (j,i)
     do i=1,natomt
        do j=1,natomt
           if(dcoverlap(i,j).ne.dcoverlap(j,i))then
              print*,'error',dcoverlap(i,j),i,j
           endif
        enddo
     enddo

     ! But foundmantally, we need 1/overlap, that is invdcoverlap
     do i=1,natomt
        do j=1,natomt
           if(dcoverlap(i,j).le.0.01d0)then
              invdcoverlap(i,j)=0.0d0
           else
              invdcoverlap(i,j)=1.0d0/real(dcoverlap(i,j))
           endif
        enddo
     enddo

     ! try to block and find connection matrix
     do kk=1,np
        do i=1,dcsubn(kk)
           do j=1,dcsubn(kk)
              dclogic(kk,i,j)=0
           enddo
        enddo
     enddo

     ! dclogic(itt,a,b)=1 excludes the pair from the density and the energy.
     ! A pair is kept only if one atom is core and the other is core or inner
     ! buffer -- exactly the pairs dcoverlap counts. Without DNCRB2 dcsub is
     ! core + buffer1, so this reduces to excluding buffer1-buffer1 pairs.
     allocate(dcrole(natomt))
     dcrole = 0
     do itt=1,np
        do j=1,dcbuffer1n(itt)
           dcrole(dcbuffer1(itt,j)) = 2
        enddo
        do j=1,dccoren(itt)
           dcrole(dccore(itt,j)) = 1
        enddo
        do jtt=1,dcsubn(itt)
           Iblockatom=dcsub(itt,jtt)
           do jtt2=1,dcsubn(itt)
              Jblockatom=dcsub(itt,jtt2)
              if ((dcrole(Iblockatom).eq.1 .and. dcrole(Jblockatom).ge.1) .or. &
                  (dcrole(Jblockatom).eq.1 .and. dcrole(Iblockatom).ge.1)) then
                 dclogic(itt,jtt,jtt2)=0
              else
                 dclogic(itt,jtt,jtt2)=1
              endif

              if (allocated(dcconnect)) then
                 do itemp=kshells(Iblockatom),kshellf(Iblockatom)
                    do jtemp=kshells(Jblockatom),kshellf(Jblockatom)
                       dcconnect(itemp,jtemp)=1
                       dcconnect(jtemp,itemp)=1
                    enddo
                 enddo
              endif
           enddo
        enddo
        do jtt=1,dcsubn(itt)
           dcrole(dcsub(itt,jtt)) = 0
        enddo
     enddo
     deallocate(dcrole)

     if (dualbuf) then
        nouter = 0
        do itt=1,np
           nouter = nouter + dcbuffer2n(itt)
        enddo
        write(iOutfile,'(" DUAL BUFFER: ",i0," outer-shell atoms over ",i0, &
           &" subsystems (mean ",f7.2,"); they enter the SCF only")') &
           nouter, np, dble(nouter)/dble(max(np,1))
     endif

     !-------------------MPI/MASTER---------------------------------------
  endif masterwork_inidivcon_setvar
  !--------------------End MPI/MASTER----------------------------------

  !===================================================================
  ! STEP 4. broadcast all the info and variables to other nodes
  !===================================================================

#ifdef MPIV
  allocate(mpi_dc_fragn(0:quick_comm_size-1))       ! frag no. a node has
  allocate(mpi_dc_frag(0:quick_comm_size-1,np)) ! frag a node has
  allocate(mpi_dc_nbasis(0:quick_comm_size-1))  ! total basis set a node has

  ! make it compatible for non-mpi calculation
  mpi_dc_fragn(0)=np
  do i=1,np
     mpi_dc_frag(0,i)=i
  enddo

  !-------------------MPI/ALL NODES------------------------------------
  if (bMPI) then
     call mpi_setup_inidivcon(natomt)
     call MPI_BARRIER(quick_comm,quick_mpi_error)
  endif
  !-------------------END MPI/ALL NODES--------------------------------
#endif

   nfrags = np
#ifdef MPIV
   if (bMPI) then
      nfrags = mpi_dc_fragn(quick_comm_rank)
   endif
#endif
   allocate(Odcsub(NNmax,NNmax,nfrags))
   allocate(codcsub(NNmax,NNmax,nfrags))
   allocate(codcsubtran(NNmax,NNmax,nfrags))
   allocate(Pdcsub(NNmax,NNmax,nfrags))
   allocate(Pdcsubtran(NNmax,NNmax,nfrags))
   allocate(Xdcsub(NNmax,NNmax,nfrags))
   allocate(Smatrixdcsub(NNmax,NNmax,nfrags))
   allocate(evaldcsub(NNmax,nfrags))
   allocate(Onedcsub(NNmax,NNmax,nfrags))

   ! Zero the per-fragment density. The plain path overwrites every element it
   ! ever reads before reading it, so this changes nothing there. Under
   ! DNCCAPOP it matters: the first operator build runs before the first Fermi
   ! search, and it reads the cap block of PDCSub for the cap rows and columns
   ! of its density. Without this that first read is of uninitialised memory.
   !
   ! Has to be here, not at upstream's original spot further up: these two are
   ! only allocated on the line above now.
   Pdcsub = 0.0d0
   Pdcsubtran = 0.0d0

   ! The beta set has to be distributed on the same footing as the alpha set.
   ! Leaving it global while the alpha arrays are local would mean uelectdiisdc
   ! indexing one half of its own loop with the local position and the other
   ! half with the global subsystem number -- and whichever half kept the
   ! global index would only ever have 1/nranks of its fragments filled.
   if (quick_method%unrst) then
      allocate(evalbdcsub(NNmax,nfrags))
      allocate(Obdcsub(NNmax,NNmax,nfrags))
      allocate(Pbdcsub(NNmax,NNmax,nfrags))
      allocate(Pbdcsubtran(NNmax,NNmax,nfrags))
      allocate(cobdcsub(NNmax,NNmax,nfrags))
      allocate(cobdcsubtran(NNmax,NNmax,nfrags))
   endif

#ifdef MPIV
   ! These arrays are now indexed 1..nfrags, i.e. by this rank's position in
   ! mpi_dc_frag, not by the global subsystem number. Two consumers were never
   ! converted and still walk them with "do itt = 1, np":
   !
   !   calmp2divcon.f90:71,394-419   COdcsub(:,:,itt), eValDCSub(:,itt)
   !   mm_embed_operator.f90:92,200  ODCSub(li,lj,itt)
   !
   ! With nfrags < np that reads and writes past the end of the allocation.
   ! Fortran does not check, so the symptom is corrupted memory or a quietly
   ! wrong energy rather than a crash -- which is exactly the failure mode
   ! worth refusing up front. Stop here instead, with the reason named.
   if (bMPI .and. nfrags .lt. np) then
      if (quick_method%MP2 .or. quick_method%DCMP2only) then
         call PrtErr(iOutFile,'DC-MP2 is not supported with distributed divide and conquer under MPI.')
         write(iOutfile,'("          calmp2divcon reads COdcsub and eValDCSub for every subsystem,")')
         write(iOutfile,'("          but this rank only holds ",i6," of ",i6,".")') nfrags, np
         write(iOutfile,'("          Run DC-MP2 on a single MPI rank, or gather those two arrays")')
         write(iOutfile,'("          before calmp2divcon and distribute its own subsystem loop.")')
         call quick_exit(iOutFile,1)
      endif
!      if (quick_method%mmembed .and. quick_method%mmscope .eq. 1) then
!         call PrtErr(iOutFile,'MMEMBED/MMSUBSYS is not supported with distributed divide and conquer under MPI.')
!         write(iOutfile,'("          mm_embed_build_operators fills ODCSub for every subsystem,")')
!         write(iOutfile,'("          but this rank only holds ",i6," of ",i6,".")') nfrags, np
!         write(iOutfile,'("          Run MMEMBED on a single MPI rank until that loop is distributed.")')
!         call quick_exit(iOutFile,1)
!      endif
      if (quick_method%unrst) then
         call PrtErr(iOutFile,'Open-shell divide and conquer is not supported with distributed arrays under MPI.')
         write(iOutfile,'("          uelectdiisdc (dnc_uscf.f90:258-969) is still entirely inside")')
         write(iOutfile,'("          if(master) and indexes ODCSub, XDCSub, coDCSub and eValDCSub with")')
         write(iOutfile,'("          the global subsystem number over do itt = 1, np, but this rank")')
         write(iOutfile,'("          only holds ",i6," of ",i6,".")') nfrags, np
         write(iOutfile,'("          Run UHF/UKS divide and conquer on a single MPI rank until")')
         write(iOutfile,'("          dnc_uscf.f90 gets the same treatment as dnc_scf.f90.")')
         call quick_exit(iOutFile,1)
      endif
   endif
#endif

  if (master) then
     call PrtAct(iOutfile,"Now End Div & Con Fragment")
  endif

  ! Deallocate some varibles
  if (allocated(templog2)) deallocate(templog2)
  if (allocated(divconmfcc)) deallocate(divconmfcc)
  if (allocated(buffer2log)) deallocate(buffer2log)
  if (allocated(embedded)) deallocate(embedded)
  if (allocated(temp1d)) deallocate(temp1d)
  if (allocated(temp2d)) deallocate(temp2d)
  if (allocated(isurv)) deallocate(isurv)
  if (allocated(Ftmp)) deallocate(Ftmp)

  ! dcsub/dcsubn/np are now consistent on every rank (STEP 4's broadcast
  ! above), so every rank can build this lookup locally -- cheap integer
  ! bookkeeping, no new communication needed. Gated exactly like the
  ! fullX skip (quick_overlap_module.f90) it exists to support: this
  ! lookup is currently unused by anything outside the single-point
  ! DnC+DENSDIIS energy path that rewrite targets, so building it outside
  ! that scope would just be dead work on every other DnC job (DC-MP2,
  ! gradient, optimization, frequency, plain DIIS).
  !
  ! DFT is excluded as well, and that exclusion is load-bearing rather than
  ! an efficiency choice: gpu_get_cshell_xc_ (gpu_get2e_getxc_drivers.h)
  ! downloads, symmetrizes and DownloadSums gpu->gpu_calculated->o with no
  ! use_compact_o guard anywhere in it, so the XC driver would dereference
  ! the dense O buffer that compact mode never allocates. Gating here rather
  ! than in gpu_upload_fragmap_ because quick_method%DFT is unambiguous at
  ! this point, whereas gpu_sim.method depends on gpu_upload_method having
  ! run first. Lift this once the XC driver learns the compact layout.
  !
  ! MMEMBED/MMSUBSYS is excluded for a different reason than DFT, and it is a
  ! correctness exclusion rather than a capability one. Every part of this
  ! apparatus -- the basis/fragment map, the compact O buffer, the kernel's
  ! redirected Fock writes -- exists to produce the global operator that
  ! Odivided then slices into ODCSub. MMSUBSYS does not slice a global
  ! operator: it builds each fragment's operator on its own on the host
  ! (mm_embed_operator.f90) and skips Odivided altogether, because once each
  ! fragment has its own QM region the same basis pair carries a different
  ! value in different fragments and no single matrix can hold them all. So
  ! nothing downstream ever reads the compact buffer on this path, while
  ! compact mode still NULLs gpu_calculated->o and gpu_sim.o by design, leaving
  ! a null device pointer armed for whichever O write site was not converted.
  ! That is what an MMSUBSYS GPU run hits in dnc_scf_operator.f90's two-electron
  ! window; the matching guard on the call itself is there.
  ! Cleared on every entry, so that it is the outcome for THIS geometry and
  ! not a value left over from a previous one. The block below sets it from
  ! gpu_get_use_compact_o when it runs; when the gate rejects the job it must
  ! read false, because GPUFragOffset and GPUCompactOBuf are then left
  ! unallocated and dnc_scf_operator.f90 keys its gather on this flag alone.
  ! A sticky true from an earlier call (an MFCC phase ends in
  ! gpu_cleanup_fragment, which turns the DEVICE flag off and frees oCompact
  ! without this one knowing) would hand those unallocated arrays to C.
  GPUUseCompactO = .false.

  if (quick_method%DivCon .and. quick_method%densdiis .and. &
      .not.quick_method%dcmp2only .and. .not.quick_method%MP2 .and. &
      .not.quick_method%grad .and. .not.quick_method%opt .and. &
      .not.quick_method%freq .and. .not.quick_method%DFT .and. &
      .not.(quick_method%mmembed .and. quick_method%mmscope .eq. 1)) then
     call BuildBasisFragMap
     if (master) then
        write(iOutfile,'(a)')
        write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point]: BuildBasisFragMap built")')
        write(iOutfile,'("   nbasis=",i0,"  np(fragments)=",i0,"  BasisFragMaxOverlap=",i0)') &
           nbasis, np, BasisFragMaxOverlap
        write(iOutfile,'("   BasisFragList+BasisFragLocalIdx storage: ~",f10.3," GB &
           &(2 x nbasis x BasisFragMaxOverlap x 4-byte int)")') &
           2.0d0*dble(nbasis)*dble(BasisFragMaxOverlap)*4.0d0/1024.0d0**3
        write(iOutfile,'("   per-fragment O/P compact-block equivalent (sum nbasisdc(itt)^2): ~", &
           &f10.3," GB each, vs dense (nbasis,nbasis): ~",f10.3," GB each")') &
           sum(dble(nBasisDC(1:np))**2)*8.0d0/1024.0d0**3, &
           dble(nbasis)*dble(nbasis)*8.0d0/1024.0d0**3
        call flush(iOutfile)
     endif

     ! Upload the fragment map to GPU so the 2e-integral kernel can write O
     ! into a compact per-fragment-block buffer instead of a dense
     ! (nbasis,nbasis) one -- see 9.14 / FOCK_ATOMIC_ADD_O. Only for GPU
     ! builds; gated identically to BuildBasisFragMap above. P/dense is NOT
     ! compacted (Coulomb terms read cross-fragment density pairs), so this
     ! only shrinks O's GPU footprint, not P's.
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     if (quick_method%bGPU) then
        if (allocated(GPUFragOffset)) deallocate(GPUFragOffset)
        allocate(GPUFragOffset(0:np))
        GPUFragOffset(0) = 0
        do itt_gpu_upload = 1, np
           GPUFragOffset(itt_gpu_upload) = GPUFragOffset(itt_gpu_upload-1) + &
              nBasisDC(itt_gpu_upload)*nBasisDC(itt_gpu_upload)
        enddo
        if (master) then
           write(iOutfile,'("   compact O GPU buffer actually allocated: ~",f10.3,&
              &" GB (",i0," elements)")') &
              dble(GPUFragOffset(np))*8.0d0/1024.0d0**3, GPUFragOffset(np)
           call flush(iOutfile)
        endif
        call gpu_upload_fragmap(nbasis, np, BasisFragMaxOverlap, BasisFragCount, &
           BasisFragList, BasisFragLocalIdx, GPUFragOffset, nBasisDC)

        if (master) then
           write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point]: gpu_upload_fragmap returned")')
           call flush(iOutfile)
        endif

        ! gpu_upload_fragmap_ can force compact-O off on a build it doesn't
        ! support (legacy fixed-point atomics or open-shell -- see gpu.cu).
        ! Read the actual outcome back once here so dnc_scf_operator.f90
        ! knows whether to gather from the compact buffer each iteration or
        ! rely on the ordinary dense-O path.
        call gpu_get_use_compact_o(GPUUseCompactO)

        if (master) then
           write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point]: gpu_get_use_compact_o &
              &returned, GPUUseCompactO=",l1)') GPUUseCompactO
           call flush(iOutfile)
        endif

        if (GPUUseCompactO) then
           if (allocated(GPUCompactOBuf)) deallocate(GPUCompactOBuf)
           allocate(GPUCompactOBuf(GPUFragOffset(np)))
           if (master) then
              write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point]: GPUCompactOBuf allocated, &
                 &",i0," elements")') GPUFragOffset(np)
              call flush(iOutfile)
           endif
        else if (master) then
           write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point]: compact-O not supported &
              &on this GPU build (legacy atomics and/or open-shell); falling back to dense O")')
           call flush(iOutfile)
        endif
     endif
#endif
  endif

  !===================================================================
  ! STEP 6. MM embedding charges (MMEMBED), if requested
  !===================================================================
  ! Placed here because it needs dcsub/dcsubn/np in their FINAL state --
  ! after fragment elimination and after the STEP 4 broadcast -- so the
  ! QM/MM split is taken against the same subsystem lists that divideS
  ! and Odivided slice against. Every rank reads the file: it is one
  ! number per atom, so broadcasting it would cost more than re-reading,
  ! and having every rank hold the full array keeps the later
  ! per-fragment list construction rank-local.
  !
  ! Without MMEMBED nothing here runs and standard DnC is unaffected.
  if (quick_method%mmembed) then
     mmierr = 0

     ! Ordering first: a charge list read against a permuted geometry is
     ! worse than no charge list, because it converges to a wrong answer
     ! instead of failing. Master only -- it reads the pdb, and every rank
     ! would otherwise race on the same unit.
     if (master) then
        call mm_embed_check_order(iOutFile, mmierr)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'MMEMBED cannot run on this atom ordering.')
           call quick_exit(iOutFile,1)
        endif
     endif

     call mm_embed_read(iMmChgFile, mmChgFileName, natom, iOutFile, mmierr)
     if (mmierr /= 0) then
        call PrtErr(iOutFile,'Could not read the MM embedding charge file.')
        call quick_exit(iOutFile,1)
     endif

     call mm_embed_alloc_scratch(natom, mmierr)
     if (mmierr /= 0) then
        call PrtErr(iOutFile,'Could not allocate the MM embedding scratch arrays.')
        call quick_exit(iOutFile,1)
     endif

     ! DEACTIVATED: the MMPAIR atom-fragment map and the distance neighbour
     ! lists. See the note in quick_mm_embed_module.f90 -- both boundaries were
     ! implemented, measured, and confirmed not viable, and the keywords that
     ! reached this code are now refused in quick_method_module.f90.
     !
     ! if (quick_method%mmscope .eq. 2 .or. quick_method%mmcutoff .gt. 0.0d0) then
     !    mmierr = 0
     !    call mm_embed_build_pairmap(iOutFile, mmierr)
     !    if (mmierr /= 0) then
     !       call PrtErr(iOutFile,'Could not build the MMPAIR atom-fragment map.')
     !       call quick_exit(iOutFile,1)
     !    endif
     !    mm_pair_active = .true.
     ! endif
     !
     ! if (quick_method%mmcutoff .gt. 0.0d0) then
     !    mmierr = 0
     !    call mm_embed_build_distmap(quick_method%mmcutoff, iOutFile, mmierr)
     !    if (mmierr /= 0) then
     !       call PrtErr(iOutFile,'Could not build the MMEMBED distance neighbour lists.')
     !       call quick_exit(iOutFile,1)
     !    endif
     !    mm_dist_active = .true.
     ! endif

     if (master) then
        call mm_embed_report(iOutFile, mmierr)
        call flush(iOutFile)
        if (mmierr /= 0) then
           call PrtErr(iOutFile,'The MM embedding QM/MM partition failed its consistency checks.')
           call quick_exit(iOutFile,1)
        endif
     endif
  endif

  !===================================================================
  ! End of inidivcon
  !===================================================================
  return
end subroutine inidivcon

!*******************************************************
! Onedivided
!-------------------------------------------------------
! To get O matrix from D&C
!

subroutine Onedivided
  use quick_divcon_module, only: np, dcsubn, dcsub, OneDCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
  use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp

  integer :: ifrag, myrank
   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif

   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Onedcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1,&
                        kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                      =quick_qm_struct%oneElecO(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo

end subroutine Onedivided


!*******************************************************
! Xdivided
!-------------------------------------------------------
! To get X matrix from D&C
!
subroutine Xdivided
  use quick_divcon_module, only: np, dcsubn, dcsub, XDCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
     use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp

  integer :: ifrag, myrank
   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif

   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Xdcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                        kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                      =quick_qm_struct%x(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo
end subroutine Xdivided

!*******************************************************
! Odivided
!-------------------------------------------------------
! To get O matrix from D&C
!

subroutine Odivided
  use quick_divcon_module, only: np, dcsubn, dcsub, ODCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
     use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp

  integer :: ifrag, myrank
   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif

   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Odcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1,&
                        kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                      =quick_qm_struct%o(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo

end subroutine Odivided

!*******************************************************
! Obdivided
!-------------------------------------------------------
! To get O matrix from D&C
!

subroutine OBdivided
  use quick_divcon_module, only: np, dcsubn, dcsub, OBDCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
   use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp
  integer :: ifrag, myrank

   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif
#endif

#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Obdcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1,&
                        kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                      =quick_qm_struct%ob(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo

end subroutine OBdivided

!*******************************************************
! pdcdivided
!-------------------------------------------------------
! pdc model for D&C
!
subroutine Pdcdivided
  use quick_divcon_module, only: np, dcsubn, dcsub, PDCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
     use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp

  integer :: ifrag, myrank
   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif

   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Pdcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                      kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                      =quick_qm_struct%dense(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo

end subroutine Pdcdivided

!*******************************************************
! pbdcdivided
!-------------------------------------------------------
! pbdc model for D&C
!
subroutine PBdcdivided
  use quick_divcon_module, only: np, dcsubn, dcsub, PBDCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
   use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp
  integer :: ifrag, myrank

   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif

   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Pbdcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                      kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                      =quick_qm_struct%denseb(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo

end subroutine PBdcdivided


!*******************************************************
! divideS
!-------------------------------------------------------
! To get S matrix from D&C
!
subroutine divideS
  use quick_divcon_module, only: np, dcsubn, dcsub, SMatrixDCSub, mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: quick_basis
  use quick_calculated_module, only: quick_qm_struct
#if defined(MPIV)
   use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  implicit none
  integer :: i, kstart1, jxiao, j, itemp, kstart2, jxiao2, j2, jtemp
  integer :: ifrag, myrank

   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank =quick_comm_rank
   endif

   do ifrag=1, mpi_dc_fragn(myrank)
      i = mpi_dc_frag(myrank, ifrag)
#else
   do i=1,np
     ifrag=i
#endif
     kstart1=0
     do jxiao=1,dcsubn(i)
        j=dcsub(i,jxiao)
        do itemp=quick_basis%first_basis_function(j),quick_basis%last_basis_function(j)
           kstart2=0
           do jxiao2=1,dcsubn(i)
              j2=dcsub(i,jxiao2)
              do jtemp=quick_basis%first_basis_function(j2),quick_basis%last_basis_function(j2)
                 Smatrixdcsub(Kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                    kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag)=quick_qm_struct%s(itemp,jtemp)
              enddo
              Kstart2=Kstart2+quick_basis%last_basis_function(j2)-quick_basis%first_basis_function(j2)+1
           enddo
        enddo
        Kstart1=Kstart1+quick_basis%last_basis_function(j)-quick_basis%first_basis_function(j)+1
     enddo
  enddo
end subroutine divideS

!*******************************************************
! divideX
!-------------------------------------------------------
! To get X matrix from D&C (new_method)
!

subroutine divideX
  use quick_divcon_module, only: np, dcsubn, nBasisDC, SMatrixDCSub, XDCSub, &
                                 ODCSubtemp, VECtemp, Vtemp, EVAL1temp, IDEGEN1temp, &
                                 mpi_dc_fragn, mpi_dc_frag
  use quick_basis_module, only: nbasis
  use quick_scratch_module, only: quick_scratch
#if defined(MPIV)
   use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
  use quick_method_module, only: quick_method
  use quick_mm_embed_module, only: ndcbas
  implicit none

  ! Former implicit locals, declared explicitly with no change to their
  ! original implicit types. "sum" shadows the SUM intrinsic within this
  ! scope, exactly as it did implicitly before.
  integer :: nbasissave, itt, iixiao, jjxiao, i, j, k, nk
  double precision :: sum
  double precision :: Sminhalf(nbasis), &
       V(3,nbasis)
  integer :: IDEGEN1(nbasis)
  integer :: ifrag, myrank

  ! The purpose of this subroutine is to calculate the transformation
  ! matrix X.  The first step is forming the overlap matrix (Smatrix).

  ! Now diagonalize HOLD to generate the eigenvectors and eigenvalues.

  nbasissave=nbasis

   myrank = 0
#ifdef MPIV
   if (bMPI) then
      myrank = quick_comm_rank
   endif
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
     ! XIAO HE reconsider

     ! DNCCAPOP (route (a) step 4b): orthogonalise the fragment's FULL capped
     ! index space. SMatrixDCSub holds the capped overlap by then
     ! (dnc_fill_capped_overlap, called from getEnergy just above), and every
     ! per-fragment array here is sized by NNmax, which step 2 raised to
     ! ndcbas_max. Without DNCCAPOP this is nbasisdc(itt) and nothing changes.
     if (quick_method%dnccapop) then
        nk = ndcbas(itt)
     else
        nk = nbasisdc(itt)
     endif
     nbasis=nk

     allocate(Odcsubtemp(nk,nk))
     allocate(VECtemp(nk,nk))
     allocate(Vtemp(3,nk))
     allocate(EVAL1temp(nk))
     allocate(IDEGEN1temp(nk))

     do iixiao=1,nbasis
        do jjxiao=1,nbasis
           Odcsubtemp(iixiao,jjxiao)=Smatrixdcsub(iixiao,jjxiao,ifrag)
        enddo
     enddo

     call MAT_DIAG(Odcsubtemp, NBASIS, NBASIS, EVAL1temp, VECtemp)

     ! Consider the following:

     ! X = U * s^(-.5) * transpose(U)

     ! s^-.5 is a diagonal matrix filled with the eigenvalues of S taken to
     ! to the 1/square root.  If we define an intermediate matrix A for the
     ! purposes of this discussion:

     ! A   = U * s^(-.5)
     ! or Aij = Sum(k=1,m) Uik * s^(-.5)kj

     ! s^(-.5)kj = 0 unless k=j so

     ! Aij = Uij * s^(-.5)jj

     ! X   = A * transpose(U)
     ! Xij = Sum(k=1,m) Aik * transpose(U)kj
     ! Xij = Sum(k=1,m) Uik * s^(-.5)kk * transpose(U)kj
     ! Xij = Sum(k=1,m) Uik * s^(-.5)kk * Ujk

     ! Similarly:
     ! Xji = Sum(k=1,m) Ajk * transpose(U)ki
     ! Xji = Sum(k=1,m) Ujk * s^(-.5)kk * transpose(U)ki
     ! Xji = Sum(k=1,m) Ujk * s^(-.5)kk * Uik

     ! This aggravating little demonstration contains two points:
     ! 1)  X can be calculated without crossing columns in the array
     ! which adds to speed.
     ! 2)  X has to be symmetric. Thus we only have to fill the bottom
     ! half. (Lower Diagonal)

     do I=1,nbasis
        Sminhalf(I) = EVAL1temp(I)**(-.5d0)
        !        print*,'test',I,Sminhalf(I)
     enddo

     ! Transpose U onto X then copy on to U.  Now U contains U transpose.

     do I = 1,nbasis
        do J = 1,nbasis
           quick_scratch%hold(I,J) = VECtemp(J,I)
        enddo
     enddo
     do I = 1,nbasis
        do J = 1,nbasis
           VECtemp(J,I) = quick_scratch%hold(J,I)
        enddo
     enddo

     ! Now calculate X.
     ! Xij = Sum(k=1,m) Transpose(U)kj * s^(-.5)kk * Transpose(U)ki

     do I = 1,nbasis
        do J=I,nbasis
           sum = 0.d0
           do K=1,nbasis
              sum = VECtemp(K,I)*VECtemp(K,J)*Sminhalf(K)+sum
           enddo
           Xdcsub(I,J,ifrag) = sum
           Xdcsub(J,I,ifrag) = Xdcsub(I,J,ifrag)
        enddo
     enddo


     ! At this point we have the transformation matrix (X) which is necessary
     ! to orthogonalize the operator matrix, and the overlap matrix (S) which
     ! is used in the DIIS-SCF procedure.

     if (allocated(Odcsubtemp)) deallocate(Odcsubtemp)
     if (allocated(VECtemp)) deallocate(VECtemp)
     if (allocated(Vtemp)) deallocate(Vtemp)
     if (allocated(EVAL1temp)) deallocate(EVAL1temp)
     if (allocated(IDEGEN1temp)) deallocate(IDEGEN1temp)

  enddo

  nbasis=nbasissave

  return
end subroutine dividex


subroutine wtoscorr
  use quick_divcon_module, only: np, dcsubn, dcsub, wtospoint
  use quick_basis_module, only: quick_basis
  implicit none
  integer :: itt, itempcount, jtt, k, iii

  do itt=1,np
     itempcount=0
     do jtt=1,dcsubn(itt)
        k=dcsub(itt,jtt)
        do iii=quick_basis%first_basis_function(k),quick_basis%last_basis_function(k)
           wtospoint(itt,iii)=itempcount+iii-quick_basis%first_basis_function(k)+1
        enddo
        itempcount=itempcount+quick_basis%last_basis_function(k)-quick_basis%first_basis_function(k)+1
     enddo
  enddo

end subroutine wtoscorr

!-------------------------------------------------------
! write_frag_xyz
!-------------------------------------------------------
! Dump the divide and conquer subsystems as a multi-frame xyz file, one
! frame per fragment. Each frame holds the whole subsystem (core atoms
! followed by buffer atoms, which is the order dcsub is built in), so the
! comment line can record where the core ends and a viewer can select it
! by index. Coordinates in coord are already in Angstrom.
!
! lpost selects the richer comment line used after elimination, where the
! per-subsystem electron and basis function counts have been computed.
!-------------------------------------------------------

subroutine write_frag_xyz(iunit,fname,coord,natomt,lpost)
  use quick_files_module, only: iOutFile
  use quick_divcon_module, only: np, dcsubn, dcsub, dccoren, nelecdcsub, nbasisdc
  use quick_constants_module, only: symbol
  use quick_molspec_module, only: quick_molspec
  implicit none

  integer, intent(in) :: iunit,natomt
  character(len=*), intent(in) :: fname
  double precision, intent(in) :: coord(3,natomt)
  logical, intent(in) :: lpost

  integer :: i,j,iat,ierr1

  ! 'R' (REPLACE) rather than 'U': a re-run with fewer fragments must not
  ! leave the tail of a longer previous dump behind.
  ierr1 = 0
  call quick_open(iunit,fname,'R','F','R',.true.,ierr1)
  if (ierr1 /= 0) then
     call PrtWrn(iOutFile,'Could not open fragment xyz file, skipping the dump.')
     return
  endif

  do i=1,np
     write(iunit,'(i8)') dcsubn(i)
     if (lpost) then
        write(iunit,'("fragment ",i0,"/",i0," | core ",i0," | buffer ",i0, &
              &" | sub ",i0," | elec ",i0," | nbasis ",i0)') &
              i,np,dccoren(i),dcsubn(i)-dccoren(i),dcsubn(i),nelecdcsub(i),nbasisdc(i)
     else
        write(iunit,'("fragment ",i0,"/",i0," | core ",i0," | buffer ",i0, &
              &" | sub ",i0)') i,np,dccoren(i),dcsubn(i)-dccoren(i),dcsubn(i)
     endif
     do j=1,dcsubn(i)
        iat=dcsub(i,j)
        write(iunit,'(a2,3(2x,f14.8))') symbol(quick_molspec%iattype(iat)), &
              coord(1,iat),coord(2,iat),coord(3,iat)
     enddo
  enddo

  close(iunit)

end subroutine write_frag_xyz

!*******************************************************
! BuildBasisFragMap
!-------------------------------------------------------
! Builds, once per geometry, an O(nbasis) reverse lookup from each global
! basis index to the (small, buffer-overlap-bounded) list of fragments
! that contain it, together with its LOCAL index within each such
! fragment's own ODCSub/PDCSub numbering (same Kstart convention as
! divideS/Odivided, so it stays compatible with them). This is the
! opposite shape from wtospoint (np x nbasis, allocated only by the DC-MP2
! path): BasisFragMaxOverlap is bounded by how many fragments' buffer
! regions can overlap at one atom, not by np, so this does not grow
! quadratically with system size.
!
subroutine BuildBasisFragMap
  use quick_divcon_module, only: np, dcsubn, dcsub, BasisFragCount, BasisFragList, &
                                 BasisFragLocalIdx, BasisFragMaxOverlap
  use quick_basis_module, only: quick_basis, nbasis
  implicit none

  integer :: itt, jtt, iblockatom, itemp, a, kstart1

  ! Pass 1: count, per basis index, how many fragments contain it.
  if (.not. allocated(BasisFragCount)) allocate(BasisFragCount(nbasis))
  BasisFragCount = 0

  do itt=1,np
     do jtt=1,dcsubn(itt)
        iblockatom = dcsub(itt,jtt)
        do itemp=quick_basis%first_basis_function(iblockatom), &
                 quick_basis%last_basis_function(iblockatom)
           BasisFragCount(itemp) = BasisFragCount(itemp) + 1
        enddo
     enddo
  enddo

  BasisFragMaxOverlap = maxval(BasisFragCount)

  ! Pass 2: size to the actual max overlap found (not a guessed constant),
  ! then fill both the fragment id and this basis index's local offset
  ! within that fragment's own ODCSub/PDCSub block.
  if (allocated(BasisFragList)) deallocate(BasisFragList)
  if (allocated(BasisFragLocalIdx)) deallocate(BasisFragLocalIdx)
  allocate(BasisFragList(nbasis,BasisFragMaxOverlap))
  allocate(BasisFragLocalIdx(nbasis,BasisFragMaxOverlap))
  BasisFragList = 0
  BasisFragLocalIdx = 0
  BasisFragCount = 0

  do itt=1,np
     kstart1=0
     do jtt=1,dcsubn(itt)
        iblockatom = dcsub(itt,jtt)
        do itemp=quick_basis%first_basis_function(iblockatom), &
                 quick_basis%last_basis_function(iblockatom)
           a = itemp
           BasisFragCount(a) = BasisFragCount(a) + 1
           BasisFragList(a,BasisFragCount(a)) = itt
           BasisFragLocalIdx(a,BasisFragCount(a)) = &
              kstart1 + itemp - quick_basis%first_basis_function(iblockatom) + 1
        enddo
        kstart1 = kstart1 + quick_basis%last_basis_function(iblockatom) - &
                            quick_basis%first_basis_function(iblockatom) + 1
     enddo
  enddo

end subroutine BuildBasisFragMap

! Gathers the GPU's compact per-fragment-block O buffer (written by
! FOCK_ATOMIC_ADD_O in the 2e-integral kernel, see 9.14 design notes) back
! into the dense Fortran-side quick_qm_struct%o, ADDing it (matching the
! dense path's DownloadSum semantics -- quick_qm_struct%o may already hold
! an oSave baseline from the deltaO optimization).
!
! Mirrors Odivided's own per-fragment loop exactly (source/target swapped):
! walks each fragment's own atom list once, so this is O(np * avg fragment
! size^2), the same cost class as Odivided itself -- NOT an O(nbasis^2) scan.
! Uses plain SET into a zeroed temporary dense array first, then one single
! array-level ADD into quick_qm_struct%o: every fragment containing a given
! (I,J) holds the identical value (by construction -- the GPU write fans
! the same running total out to every common fragment), so revisiting (I,J)
! via more than one fragment and re-SETting it is harmless; only final
! fold-in needs ADD semantics, done once, not per-visit (visited more than
! once with += would double-count).
!
! Validated (scatter+gather round trip, flattened column-major offset
! arithmetic base+(lc-1)*nb+lr, matching LOC2's convention) bit-for-bit
! against a real local DnC+DENSDIIS run before this was written.
subroutine GatherCompactO(compactO, fragOffsetArr)
  use quick_divcon_module, only: np, dcsubn, dcsub, nBasisDC
  use quick_basis_module, only: quick_basis, nbasis
  use quick_calculated_module, only: quick_qm_struct
  use iso_fortran_env, only: error_unit
  implicit none

  double precision, intent(in) :: compactO(*)
  integer, intent(in) :: fragOffsetArr(0:np)

  integer :: itt, nb, base, jxiao, jtemp2, jxiao2, j, j2, itemp, kstart1, kstart2, li, lj
  double precision, allocatable :: oDelta(:,:)

  ! Part of the compact-O crash trace (see COMPACT_O_TRACE in gpu_common.h).
  ! On stderr rather than iOutfile deliberately: it keeps these lines out of
  ! the energy block that runtest extracts from the .out file, which a plain
  ! print inside this window has broken twice before. This routine is only
  ! reached when compact-O is active, so no extra gate is needed.
  write(error_unit,'(a,i0,a,i0)') '[COMPACT-O TRACE] GatherCompactO: entry, np=', np, &
     ' nbasis=', nbasis
  flush(error_unit)

  allocate(oDelta(nbasis,nbasis))
  oDelta = 0.0d0
  write(error_unit,'(a)') '[COMPACT-O TRACE] GatherCompactO: oDelta allocated and zeroed'
  flush(error_unit)

  do itt = 1, np
     nb = nBasisDC(itt)
     base = fragOffsetArr(itt-1)
     kstart1 = 0
     do jxiao = 1, dcsubn(itt)
        j = dcsub(itt,jxiao)
        do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
           li = kstart1 + itemp - quick_basis%first_basis_function(j) + 1
           kstart2 = 0
           do jxiao2 = 1, dcsubn(itt)
              j2 = dcsub(itt,jxiao2)
              do jtemp2 = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
                 lj = kstart2 + jtemp2 - quick_basis%first_basis_function(j2) + 1
                 oDelta(itemp,jtemp2) = compactO(base + (lj-1)*nb + li)
              enddo
              kstart2 = kstart2 + quick_basis%last_basis_function(j2) - &
                                   quick_basis%first_basis_function(j2) + 1
           enddo
        enddo
        kstart1 = kstart1 + quick_basis%last_basis_function(j) - &
                             quick_basis%first_basis_function(j) + 1
     enddo
  enddo

  write(error_unit,'(a)') '[COMPACT-O TRACE] GatherCompactO: scatter loop done'
  flush(error_unit)

  quick_qm_struct%o = quick_qm_struct%o + oDelta
  deallocate(oDelta)

  write(error_unit,'(a)') '[COMPACT-O TRACE] GatherCompactO: folded into o, returning'
  flush(error_unit)
end subroutine GatherCompactO
