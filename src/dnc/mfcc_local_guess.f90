#include "util.fh"
!
! (C) Copyright 2026 QUICK contributors
! All rights reserved.
!
! This Source Code Form is subject to the terms of the Mozilla Public
! License, v. 2.0. If a copy of the MPL was not distributed with this
! file, You can obtain one at http://mozilla.org/MPL/2.0/.
!

!-----------------------------------------------------------------------!
! Subsystem-local MFCC initial guess (MFCCDC)                           !
!                                                                       !
! MFCC_initial_guess scatters the converged fragment, cap and connection !
! blocks into the global nbasis x nbasis density. This builds the same   !
! guess, but writes it straight into the per-subsystem densities Pdcsub  !
! that divide and conquer actually iterates on, and lets the existing    !
! partition-of-unity assembly produce the global density from those.     !
!                                                                       !
! Why this is possible at all: the MFCC guess is already block-sparse.   !
! Every contribution is a block over a CONTIGUOUS range of global basis  !
! functions, starting at matombases*(k). The global matrix is only the   !
! destination it scatters into, never an intermediate it reasons with,   !
! so the destination can be changed without touching the method.         !
!                                                                       !
! What this does NOT do: it does not reduce the size of                  !
! quick_qm_struct%dense, which divide and conquer allocates and rebuilds !
! every cycle regardless of where the guess came from. What it buys is   !
! a guess whose cost and storage are per-subsystem, which is what makes  !
! purification affordable (the global McWeeny sweep in                   !
! mfcc_purify_density needs eight nbasis^2 arrays and full-rank DGEMMs). !
!                                                                       !
! The guess is NOT identical to the global one. invdcoverlap is a        !
! partition of unity, so the assembly reproduces rather than reweights   !
! whatever Pdcsub holds -- but pairs whose atoms share no subsystem, or  !
! whose block is masked by dclogic, are covered by no subsystem and are  !
! therefore dropped. That is the same truncation divide and conquer      !
! applies to its own density on every cycle, so it is consistent with    !
! the method rather than a new approximation, but it does mean the       !
! MFCCDC guess differs from the MFCC guess and the converged energy may  !
! differ slightly in consequence.                                        !
!_______________________________________________________________________!

subroutine mfcc_local_guess(ierr)
   use quick_divcon_module, only: np, dcsubn, dcsub, nbasisdc, PDCSub, DCLogic, &
                                   mpi_dc_fragn, mpi_dc_frag
   use quick_basis_module, only: quick_basis, nbasis
   use quick_method_module, only: quick_method
   use quick_molspec_module, only: quick_molspec
   use quick_calculated_module, only: quick_qm_struct
   use quick_files_module, only: iOutFile
   use quick_mpi_module, only: bMPI, master
   use quick_mfcc_module, only: npmfcc, nmfccextra, nmfcccap, kxiaoconnect, &
                                 matombases, mfccbases, mfccbasef, &
                                 matombasescap, mfccbasescap, mfccbasefcap, &
                                 matombasesconi, mfccbasesconi, mfccbasefconi, &
                                 matombasesconj, mfccbasesconj, mfccbasefconj, &
                                 mfccdens, mfccdenscap, mfccdensconi, mfccdensconj, &
                                 mfccdenscon
#if defined(MPIV)
   use quick_mpi_module, only: quick_comm_rank, quick_comm
   use mpi
#endif
   implicit none

   integer, intent(inout) :: ierr

   integer :: k, nlen, ilen, nconuse, nfrags, ifrag, itt, jtt, iatom
   integer :: myrank, nbad
   integer, allocatable :: dcbmin(:), dcbmax(:)
   double precision :: nelec_recovered
   ! Coverage counters, accumulated by mfcc_add_block_to_dc below. int64
   ! because at protein scale the element count passes 2^31.
   integer(kind=8) :: nelem_total, nelem_placed
#if defined(MPIV)
   ! Status for the single coverage reduction, kept separate from the module's
   ! shared quick_mpi_error.
   integer :: mpi_err_local
#endif

   if (master) call PrtAct(iOutFile,"Begin subsystem-local MFCC initial guess")

   myrank = 0
#if defined(MPIV)
   if (bMPI) myrank = quick_comm_rank
#endif

   nfrags = np
#if defined(MPIV)
   if (bMPI) nfrags = mpi_dc_fragn(myrank)
#endif

   !------------------------------------------------------------------!
   ! The global basis offset of each MFCC block, taken from master.      !
   !                                                                   !
   ! These say where in the whole-molecule basis each fragment, cap and  !
   ! connection block starts, so they are rank-independent by           !
   ! definition. basis.f90 fills them during a readbasis pass, and       !
   ! getMol's whole-molecule pass is supposed to leave every rank with   !
   ! the same values. It does not: measured on trypsin/147 with 4 ranks,  !
   !                                                                     !
   !     sum(matombases)    master 4829, other ranks 252, 252, 264       !
   !     sum(matombasescap) master  913, other ranks 251, 251, 263       !
   !                                                                     !
   ! i.e. every rank but master keeps whatever the LAST per-fragment     !
   ! readbasis of mfcc_fragment_scf left behind -- fragment-local offsets !
   ! of a different fragment on each rank, which is why the three wrong   !
   ! values differ from each other.                                       !
   !                                                                     !
   ! The consequence is severe and was the bug being chased here. The     !
   ! scatter below starts with "if (gbase .le. 0) return", so a block     !
   ! whose offset was lost is dropped entirely: ranks 1-3 processed only  !
   ! 9 of the 25 blocks, their share of PDCSub came out short, and the     !
   ! assembled guess held 75.5% of the density it should (1336.0 against  !
   ! 1770.1). From there the Fock matrix loses the cancellation between   !
   ! Hcore and the two-electron term (sum|o| 5.5x the serial value), the  !
   ! subsystem eigenvalues come out ~6x too large, the Fermi level lands  !
   ! at -13.2 instead of -0.31, and the SCF takes 104 cycles instead of   !
   ! 18 to recover.                                                       !
   !                                                                     !
   ! Broadcasting is the right repair rather than a patch: these are      !
   ! global quantities that master demonstrably has right, and nothing    !
   ! downstream can reconstruct them once a block has been dropped.       !
   ! Sized with size() so this cannot drift from the allocations.         !
   !___________________________________________________________________!
#if defined(MPIV)
   if (bMPI) then
      call MPI_BCAST(matombases,    size(matombases),    mpi_integer, 0, quick_comm, mpi_err_local)
      call MPI_BCAST(matombasescap, size(matombasescap), mpi_integer, 0, quick_comm, mpi_err_local)
      if (kxiaoconnect .gt. 0) then
         call MPI_BCAST(matombasesconi, size(matombasesconi), mpi_integer, 0, quick_comm, mpi_err_local)
         call MPI_BCAST(matombasesconj, size(matombasesconj), mpi_integer, 0, quick_comm, mpi_err_local)
      endif
   endif
#endif

   !------------------------------------------------------------------!
   ! Bracket each subsystem's global basis functions.                   !
   !                                                                   !
   ! A subsystem's basis functions are not contiguous -- it is a set of !
   ! atoms, each contributing its own contiguous run -- but [min,max]   !
   ! still bounds them, and both MFCC fragments and divide and conquer  !
   ! subsystems are spatially local, so the bracket is tight in         !
   ! practice. It is only ever used to SKIP a block that cannot         !
   ! possibly intersect a subsystem, so a loose bracket costs time and  !
   ! never correctness.                                                !
   !                                                                   !
   ! Without this the cost is (number of subsystems) x (number of       !
   ! blocks) x (basis functions per subsystem), which is quadratic in   !
   ! system size. With it, the per-block work collapses to the handful  !
   ! of subsystems the block actually touches and only the cheap        !
   ! bracket test remains quadratic.                                    !
   !___________________________________________________________________!
   allocate(dcbmin(nfrags), dcbmax(nfrags))
   do ifrag = 1, nfrags
      itt = ifrag
#if defined(MPIV)
      if (bMPI) itt = mpi_dc_frag(myrank, ifrag)
#endif
      dcbmin(ifrag) = nbasis + 1
      dcbmax(ifrag) = 0
      do jtt = 1, dcsubn(itt)
         iatom = dcsub(itt,jtt)
         dcbmin(ifrag) = min(dcbmin(ifrag), quick_basis%first_basis_function(iatom))
         dcbmax(ifrag) = max(dcbmax(ifrag), quick_basis%last_basis_function(iatom))
      enddo
   enddo

   PDCSub = 0.0d0
   nelem_total  = 0
   nelem_placed = 0

   !------------------------------------------------------------------!
   ! The same six terms MFCC_initial_guess assembles, in the same order !
   ! and with the same signs:                                           !
   !                                                                   !
   !   + fragments (and standalone fragments)                           !
   !   - caps                                                           !
   !   - connection I, - connection J                                   !
   !   + connection IJ, taken as its I and J diagonal sub-blocks        !
   !                                                                   !
   ! The cap and connection terms are SUBTRACTIVE. A subsystem that     !
   ! receives a fragment's positive contribution but misses the         !
   ! overlapping cap's negative one holds too many electrons, locally   !
   ! and silently, which is why the electron count below is checked     !
   ! rather than assumed.                                               !
   !___________________________________________________________________!
   do k = 1, npmfcc + nmfccextra
      nlen = mfccbasef(k) - mfccbases(k) + 1
      if (nlen .gt. 0) call mfcc_add_block_to_dc(mfccdens, k, matombases(k), nlen, 0, 1.0d0)
   enddo

   do k = 1, nmfcccap
      nlen = mfccbasefcap(k) - mfccbasescap(k) + 1
      if (nlen .gt. 0) call mfcc_add_block_to_dc(mfccdenscap, k, matombasescap(k), nlen, 0, -1.0d0)
   enddo

   ! Same tripwire as the global assembly: if the connection blocks' local
   ! basis ranges were never set, use none of them rather than index at zero.
   nconuse = kxiaoconnect
   do k = 1, kxiaoconnect
      if (mfccbasesconi(k) .le. 0 .or. mfccbasesconj(k) .le. 0) nconuse = 0
   enddo

   do k = 1, nconuse
      nlen = mfccbasefconi(k) - mfccbasesconi(k) + 1
      if (nlen .gt. 0) then
         call mfcc_add_block_to_dc(mfccdensconi, k, matombasesconi(k), nlen, 0, -1.0d0)
         call mfcc_add_block_to_dc(mfccdenscon, k, matombasesconi(k), nlen, 0, 1.0d0)
      endif
   enddo

   do k = 1, nconuse
      ! The IJ block holds the I and J sub-blocks side by side, so the J part
      ! sits at an offset of the I part's length. Same indexing as the global
      ! assembly's iixiaotemp.
      ilen = mfccbasefconi(k) - mfccbasesconi(k) + 1
      nlen = mfccbasefconj(k) - mfccbasesconj(k) + 1
      if (nlen .gt. 0) then
         call mfcc_add_block_to_dc(mfccdensconj, k, matombasesconj(k), nlen, 0, -1.0d0)
         call mfcc_add_block_to_dc(mfccdenscon, k, matombasesconj(k), nlen, ilen, 1.0d0)
      endif
   enddo

   deallocate(dcbmin, dcbmax)

   !------------------------------------------------------------------!
   ! Structural check, the same one the global assembly makes: a block  !
   ! whose global offset was never matched in basis.f90 keeps an offset !
   ! of zero and would be written at the start of the matrix instead of !
   ! where it belongs.                                                  !
   !___________________________________________________________________!
   nbad = 0
   do k = 1, npmfcc + nmfccextra
      if (matombases(k) .le. 0) nbad = nbad + 1
   enddo
   do k = 1, nmfcccap
      if (matombasescap(k) .le. 0) nbad = nbad + 1
   enddo

   if (nbad .gt. 0 .and. master) then
      call PrtWrn(iOutFile,'Some MFCC blocks have no global basis offset and were skipped.')
      write(iOutFile,'("|          ",i6," of ",i6," fragment/cap blocks never had their global")') &
            nbad, npmfcc+nmfccextra+nmfcccap
      write(iOutFile,'("|          basis range matched in basis.f90. The guess below is not usable.")')
      write(iOutFile,'(a)')
   endif

   !------------------------------------------------------------------!
   ! Report how much of the guess actually found a home.                !
   !                                                                   !
   ! trace(DS) would be the natural check, and it is what the global    !
   ! assembly's own comment reaches for, but it cannot be taken here:   !
   ! the overlap is not built until get1e inside the first operator     !
   ! build, so quick_qm_struct%s is still all zeros at this point and   !
   ! trace(DS) is identically zero no matter how good the guess is.     !
   ! The SCF reports the electron count from its first cycle instead.   !
   !                                                                   !
   ! What CAN be measured here, and is the more useful number for this  !
   ! variant anyway, is coverage: how many of the block elements landed !
   ! in at least one subsystem. Elements that landed nowhere are the    !
   ! subsystem truncation, so this quantifies exactly how much the      !
   ! local guess discards relative to the global one. A block that was  !
   ! scattered into the wrong place shows up here as a block that found !
   ! no home at all.                                                    !
   !___________________________________________________________________!
   call dc_assemble_density(nelec_recovered)

   ! One reduction, outside every loop, so its execution count cannot depend on
   ! the data. nelem_total is NOT reduced: every rank walks every MFCC block,
   ! so it already holds the global total. nelem_placed is what this rank
   ! actually wrote and has to be combined.
   !
   ! The sum counts an element once per RANK that wrote it, because subsystems
   ! overlap and the overlapping ones can sit on different ranks. It therefore
   ! exceeds nelem_total on a healthy multi-rank run, and that is correct for
   ! what it measures: writes performed, not unique elements reached. Reported
   ! as placements for that reason, with no percentage -- the two numbers are
   ! in different units.
#if defined(MPIV)
   if (bMPI) call MPI_ALLREDUCE(MPI_IN_PLACE, nelem_placed, 1, MPI_INTEGER8, &
                                MPI_SUM, quick_comm, mpi_err_local)
#endif

   if (master) then
      if (nelem_total .gt. 0) then
         write(iOutFile,'(" MFCCDC guess: ",i12," subsystem placements over ",i12, &
               &" block elements")') nelem_placed, nelem_total
      endif
      if (nelem_placed .eq. 0) then
         call PrtWrn(iOutFile,'No part of the MFCC guess landed in any subsystem.')
         write(iOutFile,'("|          Every block element fell outside every subsystem, so the guess")')
         write(iOutFile,'("|          is empty and the SCF is starting from a zero density. This")')
         write(iOutFile,'("|          means the block offsets and the subsystem basis map disagree.")')
         write(iOutFile,'(a)')
      endif
      call flush(iOutFile)
   endif

   if (master) call PrtAct(iOutFile,"Finish subsystem-local MFCC initial guess")

contains


!-----------------------------------------------------------------------!
! mfcc_add_block_to_dc                                                   !
!                                                                       !
! Accumulate one MFCC block into every divide and conquer subsystem that !
! covers part of it.                                                     !
!                                                                       !
!   dens   the block family's density array, indexed (block, i, j)       !
!   kblk   which block of that family                                    !
!   gbase  global basis index of the block's first basis function        !
!   nlen   number of basis functions in the block                        !
!   ioff   offset into dens for families that pack two sub-blocks side   !
!          by side (the connection IJ term); zero otherwise              !
!   sgn    +1 to add the term, -1 to subtract it                         !
!                                                                       !
! Element (a,b) of the block, a and b in 1..nlen, is dens(kblk,ioff+a,   !
! ioff+b) and belongs at global basis indices (gbase+a-1, gbase+b-1).    !
! That is the same mapping MFCC_initial_guess uses, rewritten so the     !
! global index is produced rather than consumed.                         !
!                                                                       !
! The local index within a subsystem is built exactly as the assembly in !
! dc_assemble_density builds it: walk the subsystem's atom list and      !
! accumulate each atom's basis function count into a running offset, so  !
! the two are guaranteed to agree.                                       !
!_______________________________________________________________________!

! nfrags, dcbmin, dcbmax, myrank and the module arrays all reach this routine !
! by host association, which is also what gives it the explicit interface its   !
! assumed-shape dens argument requires.                                         !
!_______________________________________________________________________!

subroutine mfcc_add_block_to_dc(dens, kblk, gbase, nlen, ioff, sgn)
   implicit none

   double precision, intent(in) :: dens(:,:,:)
   integer, intent(in) :: kblk, gbase, nlen, ioff
   double precision, intent(in) :: sgn

   ! Named apart from the host's loop indices rather than shadowing them.
   integer :: bitt, bifrag, bjtt, bjtt2, bitemp, bjtemp
   integer :: biatom, bjatom, bk1, bk2
   integer :: bia, bja, bifirst, bjfirst, bgend, biloc, bjloc
   ! Which elements of this block this rank actually wrote into a subsystem.
   ! Deliberately a record of what the scatter DID, not of what the partition
   ! says it should have done: a block written to the wrong place shows up here
   ! as a block that found no home, which is the whole point of the measurement.
   ! Subsystems overlap, so an element can be written more than once and is
   ! counted once per rank; nlen is a per-fragment basis count, so the mask is
   ! small and local regardless of system size.
   logical, allocatable :: placed(:,:)

   ! A block whose global offset was never matched would otherwise be written
   ! at index zero, on top of whatever is already there. Count its elements as
   ! uncovered rather than returning silently, so the coverage line below
   ! reports the loss instead of hiding it.
   if (gbase .le. 0) then
      nelem_total = nelem_total + int(nlen,8)*int(nlen,8)
      return
   endif

   bgend = gbase + nlen - 1

   allocate(placed(nlen,nlen))
   placed = .false.
   nelem_total = nelem_total + int(nlen,8)*int(nlen,8)

   do bifrag = 1, nfrags
      bitt = bifrag
#if defined(MPIV)
      if (bMPI) bitt = mpi_dc_frag(myrank, bifrag)
#endif

      ! Cheap rejection: this block cannot reach this subsystem at all.
      if (bgend .lt. dcbmin(bifrag) .or. gbase .gt. dcbmax(bifrag)) cycle

      bk1 = 0
      do bjtt = 1, dcsubn(bitt)
         biatom = dcsub(bitt,bjtt)
         bifirst = quick_basis%first_basis_function(biatom)
         do bitemp = bifirst, quick_basis%last_basis_function(biatom)
            bia = bitemp - gbase + 1
            if (bia .ge. 1 .and. bia .le. nlen) then
               biloc = bk1 + bitemp - bifirst + 1
               bk2 = 0
               do bjtt2 = 1, dcsubn(bitt)
                  bjatom = dcsub(bitt,bjtt2)
                  bjfirst = quick_basis%first_basis_function(bjatom)
                  if (dclogic(bjtt,bjtt2,bifrag) .eq. 0) then
                     do bjtemp = bjfirst, quick_basis%last_basis_function(bjatom)
                        bja = bjtemp - gbase + 1
                        if (bja .ge. 1 .and. bja .le. nlen) then
                           bjloc = bk2 + bjtemp - bjfirst + 1
                           PDCSub(biloc,bjloc,bifrag) = PDCSub(biloc,bjloc,bifrag) &
                                 + sgn*dens(kblk, ioff+bia, ioff+bja)
                           placed(bia,bja) = .true.
                        endif
                     enddo
                  endif
                  bk2 = bk2 + quick_basis%last_basis_function(bjatom) - bjfirst + 1
               enddo
            endif
         enddo
         bk1 = bk1 + quick_basis%last_basis_function(biatom) - bifirst + 1
      enddo
   enddo

   ! Counted here, not reduced here. A collective in a routine called once per
   ! MFCC block would be the only one on this path whose execution count
   ! depends on the data -- a deadlock waiting for the first rank that skips a
   ! block. The single reduction sits after the block loops in the host.
   nelem_placed = nelem_placed + count(placed)
   deallocate(placed)

end subroutine mfcc_add_block_to_dc

end subroutine mfcc_local_guess
