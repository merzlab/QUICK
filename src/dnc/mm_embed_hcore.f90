!
! (C) Copyright 2026 QUICK contributors
! All rights reserved.
!
! This Source Code Form is subject to the terms of the Mozilla Public
! License, v. 2.0. If a copy of the MPL was not distributed with this
! file, You can obtain one at http://mozilla.org/MPL/2.0/.
!

#include "util.fh"

!---------------------------------------------------------------------!
! mm_embed_hcore_delta                                                !
!                                                                     !
! Builds each DnC fragment's own one-electron Hamiltonian under MM     !
! embedding and reports how far it sits from the global one.           !
!                                                                     !
! For fragment k the embedded Hamiltonian is                           !
!                                                                     !
!     H_k = T + sum_{i in k} (-Z_i) V_i + sum_{i not in k} (-q_i) V_i  !
!                                                                     !
! with Z_i the nuclear charge and q_i the MM charge. Since the kinetic !
! term is the same for every fragment, the whole fragment dependence   !
! is in the attraction, and                                            !
!                                                                     !
!     dH_k = H_k - H_global = sum_{i not in k} (Z_i - q_i) V_i         !
!                                                                     !
! No new integral code is needed to get this. attrashell already sums  !
! over every atom with weight -chg(i), and every MM site in this       !
! method sits ON an atom of the system, so H_k is just the ordinary    !
! attraction with chg temporarily set to q_i outside the fragment.     !
! chg is saved and restored around each fragment.                      !
!                                                                     !
! WHY NOTHING IS APPLIED HERE                                          !
!                                                                     !
! Substituting q_i for Z_i is only half of one approximation. In plain !
! DnC an outside atom contributes its bare nucleus through Hcore and   !
! its electrons through the inter-fragment two-electron term. An MM    !
! partial charge stands for nucleus AND electrons together, so using   !
! it while those two-electron terms are still present counts the       !
! outside electrons twice -- and for carbon that is q ~ -0.03 against  !
! Z = +6, so the error is gross, not marginal. The matching ERI        !
! truncation has to land in the same change before any of this may be  !
! fed to the SCF. See section 6.5 of                                   !
! DnC_MM_Coulomb/DESIGN_DnC_MM_Embedded_ERI.md.                        !
!                                                                     !
! So this routine measures dH_k and reports it. Nothing it computes    !
! reaches the operator, the density or the energy.                     !
!                                                                     !
! COST                                                                 !
!                                                                     !
! One full attraction pass per fragment, O(np * jshell^2 * natom).     !
! That is fine for validation and far too slow for production, where   !
! the pass must be restricted to the fragment's own shell pairs. The   !
! report prints the measured cost so the difference is visible.        !
!_____________________________________________________________________!

subroutine mm_embed_hcore_delta(io, ierr)
   use quick_molspec_module, only: quick_molspec, natom
   use quick_basis_module, only: quick_basis, nbasis, jshell
   use quick_calculated_module, only: quick_qm_struct
   use quick_divcon_module, only: np, dcsub, dcsubn, OneDCSub, &
                                  mpi_dc_fragn, mpi_dc_frag
   use quick_method_module, only: quick_method
   use quick_oei_module, only: attrashell
   use quick_mm_embed_module, only: mm_atom_chg, mm_embed_ready, &
                                    mm_embed_qm_mask, mm_qm_mask, &
                                    mm_embed_annihilate
   use quick_timer_module, only: timer_begin, timer_end
   use quick_mpi_module, only: bMPI, master
#if defined(MPIV)
   use mpi
   use quick_mpi_module, only: quick_comm, quick_comm_rank
#endif
   implicit none

   integer, intent(in) :: io
   integer, intent(inout) :: ierr

   double precision, allocatable :: osave(:,:), chgsave(:), href(:,:), qfrag(:)
   logical, allocatable :: inqm(:)
   integer :: itt, i, j, iish, jjsh, nexact
   double precision :: dmax, dfrob, dmax_all, dfrob_max, qdiff_max
   integer :: itt_worst
   double precision :: t0, t1
   ! MMANNIH diagnostic tallies, reported once at the end.
   integer :: nkill, nkill_min, nkill_max, nkill_tot
   double precision :: qmoved, qmoved_absmax
   ! This routine is the ONLY writer of OneDCSub on the MMEMBED path (Onedivided,
   ! the other one, is never called), and OneDCSub is now allocated per rank as
   ! (NNmax,NNmax,mpi_dc_fragn(rank)) rather than (NNmax,NNmax,np). So the loop
   ! below has to walk this rank's own share and store into the LOCAL slot,
   ! exactly like Odivided and the diagonalization loop in electdiisdc, and the
   ! routine has to run on every rank instead of only on master -- otherwise
   ! every rank but master leaves its whole OneDCSub uninitialised.
   integer :: myrank, ifrag, nfrag_loc
#if defined(MPIV)
   integer :: ierror
   double precision :: rbuf_in(2), rbuf_out(2)
#endif

   if (.not.quick_method%mmembed) return

   myrank = 0
   nfrag_loc = np
#if defined(MPIV)
   if (bMPI) myrank = quick_comm_rank
   nfrag_loc = mpi_dc_fragn(myrank)
#endif

   if (.not.mm_embed_ready) then
      if (master) &
      write(io,'(" MMEMBED: mm_embed_hcore_delta called before the charge file was read.")')
      ierr = 52
      return
   endif

   allocate(osave(nbasis,nbasis), chgsave(natom), href(nbasis,nbasis), &
            inqm(natom), qfrag(natom), stat=i)
   if (i /= 0) then
      ierr = 34
      return
   endif

   ! quick_qm_struct%o currently holds Hcore (get1e cached it as oneElecO just
   ! before the DnC setup runs). Keep it: every fragment pass below overwrites
   ! o, and the SCF still needs it afterwards.
   osave = quick_qm_struct%o
   chgsave = quick_molspec%chg(1:natom)

   !-----------------------------------------------------------------
   ! Reference: the attraction alone, with the true nuclear charges.
   ! Taken through exactly the same path as every fragment below, so the
   ! comparison isolates the charge substitution and nothing else.
   !-----------------------------------------------------------------
   ! attrashell fills the LOWER triangle only -- get1e mirrors it with
   ! copySym immediately afterwards, and so must every other consumer. Without
   ! the mirror the stored dH_k would carry the correction on one triangle and
   ! zero on the other, which is not a Hamiltonian of anything. It survived
   ! until now only because every consumer rebuilds the upper triangle from
   ! the lower one before using the operator, so the zeros were discarded
   ! before they could do harm -- but they also made the measurement below
   ! understate dH_k, and they make any element-by-element check against a
   ! symmetric build fail for a reason that has nothing to do with the check.
   call cpu_time(t0)
   quick_qm_struct%o = 0.0d0
   do iish = 1, jshell
      do jjsh = iish, jshell
         call attrashell(iish, jjsh)
      enddo
   enddo
   call copySym(quick_qm_struct%o, nbasis)
   href = quick_qm_struct%o

   dmax_all = 0.0d0
   dfrob_max = 0.0d0
   itt_worst = 0
   nexact = 0

   nkill_tot = 0
   nkill_min = huge(1)
   nkill_max = 0
   qmoved_absmax = 0.0d0

   qdiff_max = 0.0d0
   do i = 1, natom
      qdiff_max = max(qdiff_max, abs(mm_atom_chg(i) - chgsave(i)))
   enddo

#if defined(MPIV)
   do ifrag = 1, nfrag_loc
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt = 1, np
      ifrag = itt
#endif

      ! Mark the fragment's QM region, then swap in MM charges outside it.
      ! Nuclear charges inside the bond-completed QM region, MM charges
      ! outside it -- the same region the integral screen and the MM charge
      ! list use, via the one routine that defines it.
      call mm_embed_qm_mask(itt, ierr)
      if (ierr /= 0) then
         quick_molspec%chg(1:natom) = chgsave
         quick_qm_struct%o = osave
         deallocate(osave, chgsave, href, inqm, qfrag)
         return
      endif
      ! MMANNIH diagnostic: delete the boundary charges before they are
      ! applied. Works on a copy, so mm_atom_chg stays the file's values and
      ! every fragment starts from the same table.
      qfrag(1:natom) = mm_atom_chg(1:natom)
      if (quick_method%mmannih .gt. 0) then
         call mm_embed_annihilate(itt, qfrag, nkill, qmoved, ierr)
         if (ierr /= 0) then
            quick_molspec%chg(1:natom) = chgsave
            quick_qm_struct%o = osave
            deallocate(osave, chgsave, href, inqm, qfrag)
            return
         endif
         nkill_tot = nkill_tot + nkill
         nkill_min = min(nkill_min, nkill)
         nkill_max = max(nkill_max, nkill)
         qmoved_absmax = max(qmoved_absmax, abs(qmoved))
      endif

      do i = 1, natom
         if (mm_qm_mask(i)) then
            quick_molspec%chg(i) = chgsave(i)
         else
            quick_molspec%chg(i) = qfrag(i)
         endif
      enddo

      quick_qm_struct%o = 0.0d0
      do iish = 1, jshell
         do jjsh = iish, jshell
            call attrashell(iish, jjsh)
         enddo
      enddo
      call copySym(quick_qm_struct%o, nbasis)

      ! Compare over this fragment's own block only: elements outside it are
      ! never read for this fragment, so including them would overstate the
      ! perturbation.
      dmax = 0.0d0
      dfrob = 0.0d0
      call mm_embed_block_norm(itt, href, quick_qm_struct%o, dmax, dfrob)

      ! Store this fragment's one-electron DIFFERENCE from the global
      ! Hamiltonian, not the Hamiltonian itself:
      !
      !   H_k = T + V_k,  H_global = T + V_global  =>  dH_k = V_k - V_global
      !
      ! The kinetic term cancels, so it never has to be recomputed -- and,
      ! more importantly, nothing here needs the global Hcore. That matters
      ! because this routine runs before the SCF, and quick_qm_struct%oneElecO
      ! is not filled until get1e runs inside the first cycle: an earlier
      ! version stored H_k = oneElecO + dH_k here and captured an empty
      ! oneElecO, which the q=Z gate caught as a 3000 Hartree error while the
      ! dH_k check stayed green, since dH_k never involved it. Consumers add
      ! oneElecO themselves, by which time it exists.
      !
      ! OneDCSub is the natural home: declared and allocated
      ! (inidivcon.f90:907) as the per-fragment one-electron matrix, and dead
      ! since Onedivided's only call was commented out, so this costs no new
      ! memory.
      call mm_embed_store_hcore(itt, ifrag, href, quick_qm_struct%o)

      if (dmax .le. 0.0d0) nexact = nexact + 1
      if (dfrob .gt. dfrob_max) then
         dfrob_max = dfrob
         itt_worst = itt
      endif
      dmax_all = max(dmax_all, dmax)

   enddo

   quick_molspec%chg(1:natom) = chgsave
   quick_qm_struct%o = osave
   call cpu_time(t1)

#if defined(MPIV)
   ! Every tally below was accumulated over this rank's fragments only. They
   ! have to be combined before they are printed -- and dmax_all in particular
   ! before it is TESTED, because the q=Z gate further down sets ierr from it:
   ! leaving it rank-local would let one rank raise the error and the others
   ! carry on, which under MPI is a hang rather than an error message.
   if (bMPI) then
      call MPI_ALLREDUCE(MPI_IN_PLACE, dmax_all, 1, mpi_double_precision, MPI_MAX, &
                         quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, nexact, 1, mpi_integer, MPI_SUM, &
                         quick_comm, IERROR)
      ! The worst fragment and its norm travel together, or the number printed
      ! would be one rank's maximum next to another rank's fragment number.
      rbuf_in(1) = dfrob_max
      rbuf_in(2) = dble(itt_worst)
      call MPI_ALLREDUCE(rbuf_in, rbuf_out, 1, MPI_2DOUBLE_PRECISION, MPI_MAXLOC, &
                         quick_comm, IERROR)
      dfrob_max = rbuf_out(1)
      itt_worst = nint(rbuf_out(2))
!      if (quick_method%mmannih .gt. 0) then
         call MPI_ALLREDUCE(MPI_IN_PLACE, nkill_tot, 1, mpi_integer, MPI_SUM, &
                            quick_comm, IERROR)
         ! A rank with no fragments still holds the huge(1)/0 initialisers,
         ! which are the identities of MIN and MAX, so it contributes nothing.
         call MPI_ALLREDUCE(MPI_IN_PLACE, nkill_min, 1, mpi_integer, MPI_MIN, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, nkill_max, 1, mpi_integer, MPI_MAX, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, qmoved_absmax, 1, mpi_double_precision, &
                            MPI_MAX, quick_comm, IERROR)
!      endif
      ! The measured cost is now a per-rank elapsed time over a per-rank share
      ! of the passes. Report the slowest rank, since that is what the caller
      ! actually waited for. Reduce the ELAPSED time, not t1: cpu_time's origin
      ! is not comparable between ranks, so a max over t1 would be meaningless.
      rbuf_in(1) = t1 - t0
      call MPI_ALLREDUCE(rbuf_in(1), rbuf_out(1), 1, mpi_double_precision, MPI_MAX, &
                         quick_comm, IERROR)
      t1 = t0 + rbuf_out(1)
   endif
#endif

   ! Printing is master's alone: the tallies above are identical on every rank
   ! after the reduction, so letting all of them write would repeat the whole
   ! block once per rank into the same unit.
   if (.not.master) then
      ! The gate still has to be evaluated everywhere, because it sets ierr and
      ! the caller aborts on it collectively.
      if (qdiff_max .le. 0.0d0 .and. dmax_all .gt. 0.0d0) ierr = 52
      deallocate(osave, chgsave, href, inqm, qfrag)
      return
   endif

   write(io,'(a)')
   write(io,'(" ======= MM EMBEDDING: per-fragment Hcore (measured only) =======")')
   write(io,'("  fragments                        = ",i0)') np
   write(io,'("  max |q_i - Z_i| over atoms       = ",f16.8)') qdiff_max
   write(io,'("  max |dH_k| over all blocks       = ",es16.8)') dmax_all
   write(io,'("  largest block Frobenius |dH_k|   = ",es16.8," (fragment ",i0,")")') &
      dfrob_max, itt_worst
   write(io,'("  fragments with dH_k identically 0 = ",i0," of ",i0)') nexact, np
   ! Slowest rank's elapsed time; the pass count is the np fragment passes
   ! spread over the ranks plus the reference pass, which every rank repeats
   ! because it is the baseline all of its own fragments are measured against.
   write(io,'("  cost of this measurement          = ",f10.2," s (",i0, &
      &" full attraction passes, slowest rank)")') t1-t0, nfrag_loc+1
   write(io,'("  per-fragment dH_k stored in OneDCSub, local slot 1..",i0)') nfrag_loc
   if (quick_method%mmannih .gt. 0) then
      if (quick_method%mmredist) then
         write(io,'("  MMANNIH = ",i0," shell(s), REDISTRIBUTED (RC, total charge conserved)")') &
            quick_method%mmannih
      else
         write(io,'("  MMANNIH = ",i0," shell(s), DELETED (Z",i0,", total charge NOT conserved)")') &
            quick_method%mmannih, quick_method%mmannih
      endif
      write(io,'("  boundary charges zeroed per fragment = ",i0," to ",i0,", mean ",f8.2)') &
         nkill_min, nkill_max, dble(nkill_tot)/dble(max(np,1))
      write(io,'("  max |charge removed| in one fragment = ",f16.8)') qmoved_absmax
      if (nkill_max .le. 0) then
         write(io,'("  WARNING: MMANNIH removed nothing. Either no covalent bond crosses a")')
         write(io,'("  subsystem boundary, or the bond lists are empty. The diagnostic is")')
         write(io,'("  blind in that state -- check the bond count in the partition report.")')
      endif
   endif
   if (qdiff_max .le. 0.0d0) then
      if (dmax_all .le. 0.0d0) then
         write(io,'("  GATE PASSED: MM charges equal the nuclear charges and every dH_k is")')
         write(io,'("  identically zero, so the per-fragment Hcore machinery reproduces the")')
         write(io,'("  global one exactly.")')
      else
         write(io,'("  GATE FAILED: MM charges equal the nuclear charges, so every dH_k must")')
         write(io,'("  be zero. A non-zero value means the per-fragment build is wrong.")')
         ierr = 52
      endif
   else
      write(io,'("  dH_k is NOT applied to the operator, the density or the energy. Doing so")')
      write(io,'("  without the matching ERI truncation would double count the electrons of")')
      write(io,'("  every atom outside the fragment -- see section 6.5 of the design note.")')
   endif
   write(io,'(" ================================================================")')
   write(io,'(a)')

   deallocate(osave, chgsave, href, inqm, qfrag)

end subroutine mm_embed_hcore_delta


!---------------------------------------------------------------------!
! Largest and Frobenius norm of (b - a) over fragment itt's own block, !
! walking the subsystem atom list the way Odivided does so the element !
! set is exactly the one that fragment uses.                           !
!---------------------------------------------------------------------!
subroutine mm_embed_block_norm(itt, a, b, dmax, dfrob)
   use quick_basis_module, only: quick_basis, nbasis
   use quick_divcon_module, only: dcsub, dcsubn
   implicit none

   integer, intent(in) :: itt
   double precision, intent(in) :: a(nbasis,nbasis), b(nbasis,nbasis)
   double precision, intent(out) :: dmax, dfrob

   integer :: jxiao, j, itemp, jxiao2, j2, jtemp
   double precision :: d

   dmax = 0.0d0
   dfrob = 0.0d0

   do jxiao = 1, dcsubn(itt)
      j = dcsub(itt,jxiao)
      do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
         do jxiao2 = 1, dcsubn(itt)
            j2 = dcsub(itt,jxiao2)
            do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
               d = abs(b(itemp,jtemp) - a(itemp,jtemp))
               if (d .gt. dmax) dmax = d
               dfrob = dfrob + d*d
            enddo
         enddo
      enddo
   enddo

   dfrob = sqrt(dfrob)

end subroutine mm_embed_block_norm


!---------------------------------------------------------------------!
! Store fragment itt's one-electron difference dH_k into OneDCSub, in !
! that fragment's local numbering.                                    !
!                                                                     !
!   dH_k = vfrag - vref                                               !
!                                                                     !
! where vref is the attraction with true nuclear charges everywhere   !
! and vfrag the same with MM charges outside the fragment. The global  !
! Hcore is deliberately NOT folded in here -- it does not exist yet    !
! when this runs. Walks the                                            !
! subsystem atom list with the same Kstart convention as Odivided, so  !
! the local indices line up with ODCSub, PDCSub and the per-fragment   !
! diagonalization.                                                     !
!---------------------------------------------------------------------!
! itt is the GLOBAL subsystem number, which is what dcsub/dcsubn are indexed
! by; ifrag is this rank's LOCAL slot for it, which is what OneDCSub is indexed
! by now that it is allocated per rank. The two differ on every rank once the
! fragments are distributed, so they are passed separately rather than one
! being derived from the other.
subroutine mm_embed_store_hcore(itt, ifrag, vref, vfrag)
   use quick_basis_module, only: quick_basis, nbasis
   use quick_divcon_module, only: dcsub, dcsubn, OneDCSub
   implicit none

   integer, intent(in) :: itt, ifrag
   double precision, intent(in) :: vref(nbasis,nbasis), vfrag(nbasis,nbasis)

   integer :: jxiao, j, itemp, jxiao2, j2, jtemp, kstart1, kstart2

   kstart1 = 0
   do jxiao = 1, dcsubn(itt)
      j = dcsub(itt,jxiao)
      do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
         kstart2 = 0
         do jxiao2 = 1, dcsubn(itt)
            j2 = dcsub(itt,jxiao2)
            do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
               OneDCSub( kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                             kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag) &
                  = vfrag(itemp,jtemp) - vref(itemp,jtemp)
            enddo
            kstart2 = kstart2 + quick_basis%last_basis_function(j2) &
                              - quick_basis%first_basis_function(j2) + 1
         enddo
      enddo
      kstart1 = kstart1 + quick_basis%last_basis_function(j) &
                        - quick_basis%first_basis_function(j) + 1
   enddo

end subroutine mm_embed_store_hcore
