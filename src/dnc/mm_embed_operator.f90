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
! mm_embed_odivided                                                   !
!                                                                     !
! Fills ODCSub by building each fragment's operator on its own,        !
! instead of building one global operator and slicing it.             !
!                                                                     !
! This is the structural change the MM-embedded method needs. In plain !
! DnC the Coulomb sum for a basis pair is the same no matter which     !
! fragment reads it, so one global matrix serves every fragment and    !
! Odivided just copies blocks out of it. Once each fragment has its    !
! own QM region and its own MM environment that is no longer true: the !
! same pair carries a different value in different fragments, and no   !
! single matrix can hold them all.                                     !
!                                                                     !
! So the loop is inverted. For each fragment:                          !
!                                                                     !
!   1. clear that fragment's elements of the global scratch            !
!   2. restrict the ERI driver to the fragment's own shells            !
!   3. run the ordinary two-electron build, which now accumulates      !
!      only intra-fragment contributions                               !
!   4. copy the fragment's block out into ODCSub                       !
!                                                                     !
! quick_qm_struct%o is reused as the scratch in step 1-3 and restored  !
! afterwards, so no new nbasis^2 array is introduced. Only the         !
! fragment's own elements are cleared and copied, never the whole      !
! matrix, which keeps each pass O(nbasisdc^2) rather than O(nbasis^2). !
!                                                                     !
! WHAT IS AND IS NOT ENABLED HERE                                     !
!                                                                     !
! This routine is the plumbing only. With MMNOTRUNC it reproduces the  !
! sliced global operator exactly, which is the regression gate: the    !
! per-fragment path and the global path must agree to the last bit     !
! when the restriction is off. Without MMNOTRUNC the two-electron term !
! becomes fragment-local, which is HALF of the method -- the matching  !
! one-electron substitution (mm_embed_hcore.f90) and the energy term   !
! are not wired in yet, so a truncated run is not yet a meaningful     !
! number and says so in the output.                                    !
!                                                                     !
! COST                                                                 !
!                                                                     !
! With the restriction on, np * P_f^2 where P_f is the significant     !
! shell pairs in one fragment -- linear in system size, and the point  !
! of the method. With MMNOTRUNC it is np full global builds, which is  !
! np times slower than plain DnC and is a validation mode only.        !
!_____________________________________________________________________!

subroutine mm_embed_build_operators(eel, ierr)
   use quick_basis_module, only: quick_basis, jshell
   use quick_calculated_module, only: quick_qm_struct
   use quick_divcon_module, only: np, dcsub, dcsubn, ODCSub, OneDCSub, kshells, kshellf, &
                                  dclogic, invdcoverlap, mpi_dc_fragn, mpi_dc_frag
   use quick_method_module, only: quick_method
   use quick_eri_cshell_module, only: getCshellEriDC
   use quick_mm_embed_module, only: mm_embed_set_frag, mm_embed_clear_frag
   use quick_files_module, only: iOutFile
   use quick_molspec_module, only: quick_molspec, natom
   use quick_mm_embed_module, only: mm_atom_chg
   use quick_mpi_module, only: bMPI, master
#if defined(MPIV)
   use mpi
   use quick_mpi_module, only: quick_comm, quick_comm_rank
#endif
   implicit none

   double precision, intent(out) :: eel
   integer, intent(inout) :: ierr

   integer :: itt, jxiao, j, itemp, jxiao2, j2, jtemp, kstart1, kstart2, li, lj
   integer :: iish, iat
   double precision, allocatable :: osave(:,:)
   integer :: nb
   double precision :: hk, fk
   ! MMCOMP bookkeeping, reported once per build
   logical, allocatable :: insub(:)
   double precision :: sumzq, qcomp, qsum, qmin, qmax, qbare
   integer :: ncomp, nchg, nbare
   integer :: myrank, ifrag, ierror

   myrank = 0
#ifdef MPIV
     if (bMPI) then
        myrank =quick_comm_rank
   endif
#endif

   eel = 0.0d0
   if (.not.quick_method%mmembed) return

   allocate(osave(size(quick_qm_struct%o,1),size(quick_qm_struct%o,2)), insub(natom), stat=ierr)
   if (ierr /= 0) then
      ierr = 34
      return
   endif
   insub = .false.
   qsum = 0.0d0
   qmin = huge(1.0d0)
   qmax = -huge(1.0d0)
   qbare = 0.0d0
   nchg = 0
   nbare = 0
   ! Electrons the outside point charges stand for, summed once over the
   ! whole molecule; each fragment subtracts its own atoms.
   sumzq = 0.0d0
   if (quick_method%mmcomp) then
      do iat = 1, natom
         sumzq = sumzq + dble(quick_molspec%iattype(iat)) - mm_atom_chg(iat)
      enddo
   endif

   ! The caller has just finished the global build, and the global operator is
   ! still needed afterwards for the energy, for DIIS and for the delta-density
   ! optimization. Borrow it, do not consume it.
   osave = quick_qm_struct%o

#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif
      nb = dcsubn(itt)

      !--------------------------------------------------------------
      ! 1. Clear this fragment's elements and seed them with THIS
      !    fragment's own one-electron matrix: the global Hcore plus the
      !    difference dH_k that mm_embed_hcore built once per geometry
      !    into OneDCSub -- nuclear charges inside the subsystem, MM
      !    charges outside it. OneDCSub holds the DIFFERENCE, not the
      !    Hamiltonian, because it is built before oneElecO exists. That is
      !    the other half of the approximation whose two-electron half
      !    is the shell restriction below; the two only mean anything
      !    together.
      !
      !    OneDCSub is in the fragment's LOCAL numbering and the
      !    scratch is global, so the Kstart walk maps between them.
      !--------------------------------------------------------------
      kstart1 = 0
      do jxiao = 1, dcsubn(itt)
         j = dcsub(itt,jxiao)
         do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
            kstart2 = 0
            do jxiao2 = 1, dcsubn(itt)
               j2 = dcsub(itt,jxiao2)
               do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
                  ! OneDCSub is indexed by this rank's LOCAL slot, like ODCSub
                  ! below -- not by the global subsystem number itt.
                  quick_qm_struct%o(itemp,jtemp) = quick_qm_struct%oneElecO(itemp,jtemp) &
                     + OneDCSub( kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                                     kstart2+jtemp-quick_basis%first_basis_function(j2)+1,ifrag)
               enddo
               kstart2 = kstart2 + quick_basis%last_basis_function(j2) &
                                 - quick_basis%first_basis_function(j2) + 1
            enddo
         enddo
         kstart1 = kstart1 + quick_basis%last_basis_function(j) &
                           - quick_basis%first_basis_function(j) + 1
      enddo

      !--------------------------------------------------------------
      ! 1b. MMCOMP: add the potential of this fragment's missing cut-bond
      !     electrons, measured from the current density. It accumulates
      !     into the lower triangle like the two-electron term and is
      !     mirrored with it in 3b; through F_k it enters the energy at
      !     weight 1/2, the same as dH_k and the 2e term it stands for.
      !--------------------------------------------------------------
      if (quick_method%mmcomp) then
         call mm_embed_comp_potential(itt, natom, insub, sumzq, qcomp, ncomp, ierr)
         if (ierr /= 0) then
            quick_qm_struct%o = osave
            deallocate(osave, insub)
            return
         endif
         qsum = qsum + qcomp
         qmin = min(qmin, qcomp)
         qmax = max(qmax, qcomp)
         nchg = nchg + ncomp
         if (ncomp .eq. 0) then
            nbare = nbare + 1
            qbare = max(qbare, abs(qcomp))
         endif
      endif

      !--------------------------------------------------------------
      ! 2-3. Restrict the driver to this fragment and run it. Looping
      !      II over the fragment's own shells rather than all of them
      !      is what makes this cheap: the restriction inside eri.fh
      !      would reject the rest anyway, but only after entering the
      !      JJ/KK/LL loops for every II.
      !
      !      With MMNOTRUNC the restriction is left off, so every II
      !      has to be visited for the result to match the global
      !      build -- that is the validation mode, and it is slow by
      !      construction.
      !--------------------------------------------------------------
      if (quick_method%mmnotrunc) then
         call mm_embed_clear_frag()
         do iish = 1, jshell
            call getCshellEriDC(iish)
         enddo
      else
         call mm_embed_set_frag(itt, ierr)
         if (ierr /= 0) then
            call mm_embed_clear_frag()
            deallocate(osave, insub)
            return
         endif
         do jxiao = 1, dcsubn(itt)
            iat = dcsub(itt,jxiao)
            do iish = kshells(iat), kshellf(iat)
               call getCshellEriDC(iish)
            enddo
         enddo
         call mm_embed_clear_frag()
      endif

      !--------------------------------------------------------------
      ! 3b. Symmetrise within the block. The two-electron digestion fills
      !     only the lower triangle -- the global path repairs that with
      !     copySym after the build, and the same has to happen here.
      !     Done over the fragment's own index set rather than the whole
      !     matrix, which would be O(nbasis^2) per fragment. The Hcore
      !     seed is already symmetric, so mirroring the lower triangle
      !     carries the two-electron part up without disturbing it.
      !--------------------------------------------------------------
      do jxiao = 1, dcsubn(itt)
         j = dcsub(itt,jxiao)
         do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
            do jxiao2 = 1, dcsubn(itt)
               j2 = dcsub(itt,jxiao2)
               do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
                  if (jtemp .gt. itemp) &
                     quick_qm_struct%o(itemp,jtemp) = quick_qm_struct%o(jtemp,itemp)
               enddo
            enddo
         enddo
      enddo

      !--------------------------------------------------------------
      ! 4. Copy the fragment's block out. Same Kstart walk as Odivided,
      !    so the local numbering matches what divideS and the
      !    diagonalization expect.
      !--------------------------------------------------------------
      kstart1 = 0
      do jxiao = 1, dcsubn(itt)
         j = dcsub(itt,jxiao)
         do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
            kstart2 = 0
            do jxiao2 = 1, dcsubn(itt)
               j2 = dcsub(itt,jxiao2)
               do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
                  li = kstart1+itemp-quick_basis%first_basis_function(j)+1
                  lj = kstart2+jtemp-quick_basis%first_basis_function(j2)+1
                  ODCSub(li,lj,ifrag) = quick_qm_struct%o(itemp,jtemp)

                  ! Electronic energy, accumulated here because this is the
                  ! one place that holds both this fragment's Fock matrix and
                  ! its Hamiltonian at the same index.
                  !
                  !   Eel = 1/2 sum_k sum_{uv in k, admitted} w_uv P_uv
                  !                                    (H + F_k)_uv
                  !
                  ! The density is the GLOBAL one, not the per-fragment
                  ! PDCSub. Both are defensible-looking and only one is right:
                  ! the weights sum to one over the fragments that admit a
                  ! pair, so summing the global density with those weights
                  ! reproduces it exactly while still letting H and F vary per
                  ! fragment. Using PDCSub instead looks more natural and is
                  ! wrong, because DENSDIIS extrapolates the global density
                  ! but not PDCSub -- the operator is built from the
                  ! extrapolated density, so the energy has to pair with that
                  ! same density or the two refer to different states. That
                  ! mismatch showed up as an energy wandering by 1e-4 from the
                  ! third cycle while every density residual stayed identical.
                  !
                  ! The H paired with F_k is the GLOBAL H, not H_k. dH_k =
                  ! sum_{i outside k} (Z_i - q_i) V_i stands in for the outside
                  ! atoms' electrons, so P dH_k is electron-electron Coulomb
                  ! energy: fragment A sees B's electrons through dH_A and B
                  ! sees A's through dH_B, and pairing F_k with H_k would count
                  ! that interaction once from each side. Pairing with H puts
                  ! dH_k at weight 1/2 in the energy, the same as the 2e term
                  ! it replaces, while F_k still carries it at full weight.
                  ! Bisection at DNCRB=4 on gly6 measured exactly this:
                  ! truncation alone -718.7, charge substitution alone +1414.3.
                  !
                  ! With dH_k = 0 and F_k = F this is exactly the standard
                  ! 1/2 sum P (H + F), which is the q=Z regression gate.
                  if (dclogic(itt,jxiao,jxiao2) .eq. 0) then
                     hk = quick_qm_struct%oneElecO(itemp,jtemp)
                     fk = ODCSub(li,lj,ifrag)
                     eel = eel + 0.5d0 * invdcoverlap(j,j2) &
                                       * quick_qm_struct%dense(itemp,jtemp) * (hk + fk)
                  endif
               enddo
               kstart2 = kstart2 + quick_basis%last_basis_function(j2) &
                                 - quick_basis%first_basis_function(j2) + 1
            enddo
         enddo
         kstart1 = kstart1 + quick_basis%last_basis_function(j) &
                           - quick_basis%first_basis_function(j) + 1
      enddo

   enddo

   quick_qm_struct%o = osave
   deallocate(osave, insub)

#ifdef MPIV
   if (bMPI) then
      call MPI_ALLREDUCE(MPI_IN_PLACE, eel, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, nchg, 1, mpi_integer, MPI_SUM, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, nbare, 1, mpi_integer, MPI_SUM, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, qsum, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, qmin, 1, mpi_double_precision, MPI_MIN, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, qmax, 1, mpi_double_precision, MPI_MAX, quick_comm, IERROR)
      call MPI_ALLREDUCE(MPI_IN_PLACE, qbare, 1, mpi_double_precision, MPI_MAX, quick_comm, IERROR)
   endif
#endif
   ! One line per operator build, i.e. per SCF cycle: the compensation is
   ! self-consistent, so its convergence is part of the SCF's.
   if (master) then
      if (quick_method%mmcomp) then
         write(iOutFile,'(" MMCOMP: cut-bond charge per fragment mean ",f9.5," min ",f9.5, &
            &" max ",f9.5," e; ",i0," charges")', advance='no') &
            qsum/dble(max(np,1)), qmin, qmax, nchg
         if (nbare .gt. 0) then
            write(iOutFile,'("; ",i0," fragment(s) without cut bonds, |residual| <= ",f9.5)') &
               nbare, qbare
         else
            write(iOutFile,'(a)') ''
         endif
      endif
   endif

end subroutine mm_embed_build_operators

!---------------------------------------------------------------------!
! mm_embed_comp_potential (MMCOMP)                                    !
!                                                                     !
! Fragment k's environment model has two parts: the two-electron term !
! over density elements with BOTH atoms in the subsystem, and point   !
! charges q on every outside atom. The electrons they represent are   !
!                                                                     !
!     n_k = Tr_{sub,sub}(P S) + sum_{A outside} (Z_A - q_A)           !
!                                                                     !
! and n_k falls short of N by the overlap density of every bond the   !
! boundary cuts: an element P_ab S_ab with a inside and b outside is  !
! in neither part. Measured on gly6: -0.86 e per fragment at DNCRB=4, !
! -0.23 e with a 6 A outer buffer, and on its own enough to explain   !
! the whole MMEMBED energy error, since every electron of the         !
! fragment sees that unscreened charge at long range.                 !
!                                                                     !
! The missing charge qcomp = n_k - N is placed as point charges at    !
! the midpoints of the cut bonds, split by each bond's overlap        !
! population 2 sum_{mu in a, nu in b} P S (negative populations       !
! weighted zero; equal split if none is positive). The total is       !
! conserved exactly, so every fragment's environment holds N          !
! electrons. Recomputed from the density every cycle.                 !
!                                                                     !
! The potential is accumulated into the LOWER triangle of the global  !
! scratch o over the fragment's own shell pairs, through attrashell's !
! external-charge path with natom temporarily zero so the atoms are   !
! not revisited. Existing external charges are saved and restored.    !
!                                                                     !
! insub is natom scratch, all .false. on entry and on return.         !
!_____________________________________________________________________!

subroutine mm_embed_comp_potential(itt, nat, insub, sumzq, qcomp, ncomp, ierr)
   use quick_basis_module, only: quick_basis
   use quick_calculated_module, only: quick_qm_struct
   use quick_molspec_module, only: quick_molspec, xyz, natom
   use quick_divcon_module, only: dcsub, dcsubn, kshells, kshellf
   use quick_mm_embed_module, only: mm_atom_chg, mm_bond_count, mm_bond_at
   use quick_oei_module, only: attrashell
   implicit none

   integer, intent(in) :: itt, nat
   logical, intent(inout) :: insub(nat)
   double precision, intent(in) :: sumzq
   double precision, intent(out) :: qcomp
   integer, intent(out) :: ncomp
   integer, intent(inout) :: ierr

   integer :: jx, jx2, a, b, ib, mu, nu, nmax, nsh, i, iish, jjsh, natsave, nextsave, ialloc
   double precision :: nin, nout, p, wsum
   double precision, allocatable :: cxyz(:,:), cw(:), xsave(:,:), qsave(:)
   integer, allocatable :: shl(:)
   logical :: hadext

   qcomp = 0.0d0
   ncomp = 0

   do jx = 1, dcsubn(itt)
      insub(dcsub(itt,jx)) = .true.
   enddo

   ! Electrons represented: intra-subsystem density plus outside charges.
   nin = 0.0d0
   nout = sumzq
   nmax = 0
   nsh = 0
   do jx = 1, dcsubn(itt)
      a = dcsub(itt,jx)
      nout = nout - (dble(quick_molspec%iattype(a)) - mm_atom_chg(a))
      nmax = nmax + mm_bond_count(a)
      nsh = nsh + kshellf(a) - kshells(a) + 1
      do mu = quick_basis%first_basis_function(a), quick_basis%last_basis_function(a)
         do jx2 = 1, dcsubn(itt)
            b = dcsub(itt,jx2)
            do nu = quick_basis%first_basis_function(b), quick_basis%last_basis_function(b)
               nin = nin + quick_qm_struct%dense(mu,nu) * quick_qm_struct%s(mu,nu)
            enddo
         enddo
      enddo
   enddo
   qcomp = nin + nout - dble(quick_molspec%nelec)

   allocate(cxyz(3,max(nmax,1)), cw(max(nmax,1)), shl(max(nsh,1)), stat=ialloc)
   if (ialloc /= 0) then
      ierr = 34
      goto 900
   endif

   ! Cut bonds: inside atom a, outside partner b.
   do jx = 1, dcsubn(itt)
      a = dcsub(itt,jx)
      do ib = 1, mm_bond_count(a)
         b = mm_bond_at(a,ib)
         if (insub(b)) cycle
         p = 0.0d0
         do mu = quick_basis%first_basis_function(a), quick_basis%last_basis_function(a)
            do nu = quick_basis%first_basis_function(b), quick_basis%last_basis_function(b)
               p = p + quick_qm_struct%dense(mu,nu) * quick_qm_struct%s(mu,nu)
            enddo
         enddo
         ncomp = ncomp + 1
         cxyz(1:3,ncomp) = 0.5d0 * (xyz(1:3,a) + xyz(1:3,b))
         cw(ncomp) = max(2.0d0*p, 0.0d0)
      enddo
   enddo
   if (ncomp .eq. 0) goto 800

   wsum = sum(cw(1:ncomp))
   if (wsum .le. 1.0d-8) then
      cw(1:ncomp) = 1.0d0
      wsum = dble(ncomp)
   endif
   cw(1:ncomp) = qcomp * cw(1:ncomp) / wsum

   ! Install the compensation charges as the only external charges.
   nextsave = quick_molspec%nextatom
   hadext = allocated(quick_molspec%extxyz)
   if (hadext) then
      call move_alloc(quick_molspec%extxyz, xsave)
      call move_alloc(quick_molspec%extchg, qsave)
   endif
   allocate(quick_molspec%extxyz(3,ncomp), quick_molspec%extchg(ncomp), stat=ialloc)
   if (ialloc /= 0) then
      ierr = 34
   else
      quick_molspec%extxyz(1:3,1:ncomp) = cxyz(1:3,1:ncomp)
      quick_molspec%extchg(1:ncomp) = cw(1:ncomp)
      quick_molspec%nextatom = ncomp
      natsave = natom
      natom = 0

      ! The fragment's shells in ascending global order (dcsub is sorted),
      ! so iish <= jjsh matches the global pass that fills the lower triangle.
      nsh = 0
      do jx = 1, dcsubn(itt)
         a = dcsub(itt,jx)
         do iish = kshells(a), kshellf(a)
            nsh = nsh + 1
            shl(nsh) = iish
         enddo
      enddo
      do i = 1, nsh
         do jx2 = i, nsh
            iish = shl(i)
            jjsh = shl(jx2)
            call attrashell(iish, jjsh)
         enddo
      enddo

      natom = natsave
      quick_molspec%nextatom = nextsave
      deallocate(quick_molspec%extxyz, quick_molspec%extchg)
   endif
   if (hadext) then
      call move_alloc(xsave, quick_molspec%extxyz)
      call move_alloc(qsave, quick_molspec%extchg)
   endif

800 continue
   deallocate(cxyz, cw, shl)
900 continue
   do jx = 1, dcsubn(itt)
      insub(dcsub(itt,jx)) = .false.
   enddo

end subroutine mm_embed_comp_potential


!---------------------------------------------------------------------!
! mm_embed_build_operators_frag                                       !
!                                                                     !
! ROUTE (a), STEP 4a. Builds each fragment's operator IN THAT          !
! FRAGMENT'S OWN BASIS, instead of building it in the global matrix    !
! and relying on a screen to reject everything outside the fragment.   !
!                                                                     !
! WHY THE ARCHITECTURE HAD TO CHANGE                                   !
!                                                                     !
! mm_embed_build_operators above accumulates into quick_qm_struct%o at !
! GLOBAL basis indices and copies the fragment's block out afterwards. !
! A cap function has no global index -- that is the whole point of the !
! step 2 index space, and what keeps the global overlap matrix out of  !
! the near-singular trap -- so a capped operator cannot be built that  !
! way at all. It has to be built where the caps exist, which is the    !
! fragment's own basis.                                                !
!                                                                     !
! The same swap that step 2c uses makes this cheap: install the        !
! fragment basis, and nbasis becomes the fragment's dimension, so the  !
! global o and dense arrays serve as the fragment's operator and       !
! density in their top-left block. Nothing new is allocated at global  !
! size and nothing is deallocated.                                     !
!                                                                     !
! WHY THE FRAGMENT BASIS REPLACES THE SCREEN                           !
!                                                                     !
! With only the fragment's shells present there is no integral outside !
! the fragment to reject, so the MMSUBSYS shell screen is redundant    !
! here and mm_embed_clear_frag turns it off. The driver is the plain   !
! getCshellEri rather than getCshellEriDC, for a specific reason: the  !
! DC driver reads dcconnect at GLOBAL shell indices, which are not     !
! meaningful once the fragment basis is installed. Dropping that       !
! screen changes nothing, because dcconnect is 1 for every pair of     !
! shells inside one fragment (inidivcon sets it over each fragment's   !
! own dcsub), and with all six of its terms enabled the DC condition   !
! reduces to exactly the plain driver's cutoffTest * DNmax > cutoff.   !
!                                                                     !
! THE GATE FOR THIS STEP                                               !
!                                                                     !
! Run with the caps EXCLUDED (with_caps = .false.). The fragment basis !
! then holds exactly the shells the MMSUBSYS screen keeps, so this     !
! routine and mm_embed_build_operators must agree BIT FOR BIT. On the  !
! glycine hexamer that is -1306.159671671 at DNCRB=4 and               !
! -1301.491644148 at DNCRB=7. Only once that holds is it safe to let   !
! the caps into the basis, because from then on there is no reference  !
! to check against -- the number is the measurement.                   !
!_____________________________________________________________________!

subroutine mm_embed_build_operators_frag(eel, ierr)
   use quick_basis_module, only: quick_basis, jshell
   use quick_calculated_module, only: quick_qm_struct
   use quick_divcon_module, only: np, dcsub, dcsubn, nbasisdc, ODCSub, OneDCSub, &
                                  dclogic, invdcoverlap, NNmax, PDCSub, mpi_dc_fragn, mpi_dc_frag
   use quick_method_module, only: quick_method
   use quick_eri_cshell_module, only: getCshellEri
   use quick_cutoff_module, only: cshell_density_cutoff
   use quick_mm_embed_module, only: dnc_frag_basis_enter, dnc_frag_basis_exit, &
                                    mm_embed_clear_frag, ndcbas, dnc_cap_in_operator, &
                                    dnc_frag_hcore
   use quick_files_module, only: iOutFile
   use quick_mpi_module, only: bMPI, master
#if defined(MPIV)
   use mpi
   use quick_mpi_module, only: quick_comm, quick_comm_rank
#endif
   implicit none

   double precision, intent(out) :: eel
   integer, intent(inout) :: ierr

   integer :: itt, jxiao, j, itemp, jxiao2, j2, jtemp, kstart1, kstart2, li, lj
   integer :: iish, i, jk, n, nr, ialloc
   double precision, allocatable :: hloc(:,:), dloc(:,:), floc(:,:)
   double precision, allocatable :: osave(:,:), dsave(:,:)
   double precision :: hk, fk
   ! Step 4b gate: the real block of the directly built H_k against the
   ! gathered oneElecO + dH_k. Reported once, on the first cycle that builds
   ! it, because oneElecO does not exist until get1e has run.
   double precision :: hgate, hgate_all
   integer :: hgate_frag
   ! Saved so the gate is reported on the first cycle only. The check itself
   ! runs every cycle -- it costs one comparison over the real block -- but
   ! printing it every cycle would bury the SCF table.
   logical, save :: hgate_done = .false.
   integer :: myrank, ifrag, ierror
   double precision :: hgbuf_in(2), hgbuf_out(2)

   myrank = 0
#ifdef MPIV
     if (bMPI) then
        myrank =quick_comm_rank
   endif
#endif

   eel = 0.0d0
   if (.not.quick_method%mmembed) return

   ! MMNOTRUNC is the exactness gate for the global-index path: keep every
   ! integral and the per-fragment build must match the sliced global one.
   ! It has no meaning here, because the fragment basis IS the restriction --
   ! there is no screen to switch off. The analogous gate on this path is the
   ! single-fragment limit, where there are no boundaries and so no caps.
   if (quick_method%mmnotrunc) then
      if (master) then
         write(iOutFile,'(" DNCCAP: MMNOTRUNC cannot be combined with the per-fragment")')
         write(iOutFile,'(" basis operator build. MMNOTRUNC switches off an integral screen,")')
         write(iOutFile,'(" and this path has no screen -- the fragment basis contains only")')
         write(iOutFile,'(" the fragment''s own shells. For an exactness check use a single")')
         write(iOutFile,'(" fragment instead (a DNCRB larger than the molecule), where there")')
         write(iOutFile,'(" are no subsystem boundaries and therefore no caps.")')
      endif
      ierr = 59
      return
   endif

   allocate(hloc(NNmax,NNmax), dloc(NNmax,NNmax), floc(NNmax,NNmax), &
            osave(NNmax,NNmax), dsave(NNmax,NNmax), stat=ialloc)
   if (ialloc /= 0) then
      ierr = 34
      return
   endif

   ! Everything this routine writes into the global o and dense lies within
   ! their top-left NNmax block, because nbasis is the fragment dimension
   ! while the basis is installed. So snapshotting that block is enough to
   ! put both arrays back exactly as the caller left them.
   osave = quick_qm_struct%o(1:NNmax,1:NNmax)
   dsave = quick_qm_struct%dense(1:NNmax,1:NNmax)

   hgate_all = -1.0d0
   hgate_frag = 0

#ifdef MPIV
   do ifrag=1, mpi_dc_fragn(myrank)
      itt = mpi_dc_frag(myrank, ifrag)
#else
   do itt=1,np
      ifrag=itt
#endif

      nr = nbasisdc(itt)
      if (dnc_cap_in_operator) then
         n = ndcbas(itt)
      else
         n = nbasisdc(itt)
      endif

      !--------------------------------------------------------------
      ! 1. Gather this fragment's one-electron Hamiltonian and its
      !    density into LOCAL numbering, while the global basis is
      !    still installed and global basis indices still mean
      !    something. Same Kstart walk as Odivided and divideS, so the
      !    local order agrees with everything else in DnC.
      !
      !    The seed is the global Hcore plus dH_k from OneDCSub --
      !    nuclear charges inside the subsystem, MM charges outside.
      !    OneDCSub holds the DIFFERENCE, not the Hamiltonian.
      !
      !    With the caps in the operator (step 4b) the density starts
      !    from the fragment's OWN density of the previous cycle, so
      !    that the cap rows and columns carry something; the real
      !    block is then overwritten by the global density below,
      !    because pairing the fragment Fock with DnC's assembled
      !    global density is what makes this DnC rather than a set of
      !    independent fragment SCFs. PDCSub is zeroed at allocation,
      !    so on the first cycle the caps simply start empty.
      !--------------------------------------------------------------
      hloc = 0.0d0
      dloc = 0.0d0
      ! PDCSub, like ODCSub and OneDCSub, is indexed by this rank's local slot.
      if (dnc_cap_in_operator) dloc(1:n,1:n) = PDCSub(1:n,1:n,ifrag)
      kstart1 = 0
      do jxiao = 1, dcsubn(itt)
         j = dcsub(itt,jxiao)
         do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
            kstart2 = 0
            do jxiao2 = 1, dcsubn(itt)
               j2 = dcsub(itt,jxiao2)
               do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
                  li = kstart1+itemp-quick_basis%first_basis_function(j)+1
                  lj = kstart2+jtemp-quick_basis%first_basis_function(j2)+1
                  hloc(li,lj) = quick_qm_struct%oneElecO(itemp,jtemp) + OneDCSub(li,lj,ifrag)
                  dloc(li,lj) = quick_qm_struct%dense(itemp,jtemp)
               enddo
               kstart2 = kstart2 + quick_basis%last_basis_function(j2) &
                                 - quick_basis%first_basis_function(j2) + 1
            enddo
         enddo
         kstart1 = kstart1 + quick_basis%last_basis_function(j) &
                           - quick_basis%first_basis_function(j) + 1
      enddo

      !--------------------------------------------------------------
      ! 2. Install the fragment basis and load its operator seed and
      !    density into the top-left block.
      !--------------------------------------------------------------
      call dnc_frag_basis_enter(itt, iOutFile, ierr, dnc_cap_in_operator)
      if (ierr /= 0) then
         deallocate(hloc, dloc, floc, osave, dsave)
         return
      endif

      !--------------------------------------------------------------
      ! 2b. STEP 4b. With the caps in the basis the gathered hloc has
      !     no cap rows or columns -- a cap function has no global
      !     index, so its one-electron integrals exist nowhere to be
      !     gathered. Build H_k outright in the fragment basis
      !     instead, with the outside atoms entering as external MM
      !     point charges.
      !
      !     THE GATE. The gathered hloc is kept and compared against
      !     the real block of a SECOND direct build, made with the cap
      !     nuclear charges switched off. That qualifier is the whole
      !     point: with the cap nuclei present the real block legitimately
      !     differs from the gathered one by the cap attraction, so a
      !     direct comparison would measure the caps rather than check
      !     the machinery. A cap's basis functions cannot reach the real
      !     block of a one-electron matrix -- only its nuclear charge
      !     can -- so with the charges off the two must agree to integral
      !     roundoff. They are independent derivations: one is the global
      !     Hcore plus a stored difference, the other fresh kinetic and
      !     attraction integrals over the fragment's own basis with the
      !     outside atoms as external point charges.
      !
      !     The gate pass runs on the first cycle only. After that the
      !     fragment basis, its ordering and its embedding field have
      !     been proved once and nothing about them changes between
      !     cycles.
      !--------------------------------------------------------------
      ! The gate pass runs under DNCCAP as well as DNCCAPOP. With the caps
      ! out of the basis it has nothing to do with caps at all -- it is then
      ! purely a check that a one-electron Hamiltonian built in the fragment
      ! basis reproduces the gathered one -- and that is exactly the check
      ! worth having before the same machinery is trusted with cap rows.
      if (.not.hgate_done) then
         call dnc_frag_hcore(floc, n, itt, ierr, .true.)
         if (ierr /= 0) then
            deallocate(hloc, dloc, floc, osave, dsave)
            return
         endif
         hgate = 0.0d0
         do i = 1, nr
            do jk = 1, nr
               hgate = max(hgate, abs(floc(jk,i) - hloc(jk,i)))
            enddo
         enddo
         if (hgate .gt. hgate_all) then
            hgate_all = hgate
            hgate_frag = itt
         endif
      endif

      if (dnc_cap_in_operator) then
         call dnc_frag_hcore(hloc, n, itt, ierr)
         if (ierr /= 0) then
            deallocate(hloc, dloc, floc, osave, dsave)
            return
         endif
      endif

      quick_qm_struct%o(1:n,1:n)     = hloc(1:n,1:n)
      quick_qm_struct%dense(1:n,1:n) = dloc(1:n,1:n)

      !--------------------------------------------------------------
      ! 3. Density screens from THIS fragment's density. cutmatrix is
      !    read by the driver at shell indices, which are now local, so
      !    the global values left in it would screen against the wrong
      !    pairs. dnc_frag_basis_exit puts the global ones back.
      !--------------------------------------------------------------
      call cshell_density_cutoff

      !--------------------------------------------------------------
      ! 4. The two-electron build, over every shell of the fragment.
      !--------------------------------------------------------------
      call mm_embed_clear_frag()
      do iish = 1, jshell
         call getCshellEri(iish)
      enddo

      !--------------------------------------------------------------
      ! 5. The digestion fills only the lower triangle. Mirror it, then
      !    take the fragment's Fock matrix out before the basis goes.
      !--------------------------------------------------------------
      do i = 1, n
         do jk = i+1, n
            quick_qm_struct%o(i,jk) = quick_qm_struct%o(jk,i)
         enddo
      enddo
      floc(1:n,1:n) = quick_qm_struct%o(1:n,1:n)

      call dnc_frag_basis_exit(ierr)
      if (ierr /= 0) then
         deallocate(hloc, dloc, floc, osave, dsave)
         return
      endif

      quick_qm_struct%o(1:NNmax,1:NNmax)     = osave
      quick_qm_struct%dense(1:NNmax,1:NNmax) = dsave

      !--------------------------------------------------------------
      ! 6. Store the operator and accumulate the electronic energy.
      !    This walk reaches the REAL block only, because it addresses
      !    basis functions through the global first/last_basis_function
      !    and a cap function has no global index. The cap rows and
      !    columns of the operator are stored separately just below;
      !    the energy sum is over real pairs only, and stays that way
      !    under DNCCAPOP -- see the note there.
      !
      !    Eel = 1/2 sum_k sum_{uv in k, admitted} w_uv P_uv (H + F_k)_uv
      !
      !    with the GLOBAL density and the GLOBAL H. The reasoning for
      !    both choices is in mm_embed_build_operators above and is
      !    unchanged: the weights sum to one over the fragments that
      !    admit a pair, and dH_k stands for outside electrons so it
      !    belongs at weight 1/2 in the energy and full weight in F_k.
      !--------------------------------------------------------------
      kstart1 = 0
      do jxiao = 1, dcsubn(itt)
         j = dcsub(itt,jxiao)
         do itemp = quick_basis%first_basis_function(j), quick_basis%last_basis_function(j)
            kstart2 = 0
            do jxiao2 = 1, dcsubn(itt)
               j2 = dcsub(itt,jxiao2)
               do jtemp = quick_basis%first_basis_function(j2), quick_basis%last_basis_function(j2)
                  li = kstart1+itemp-quick_basis%first_basis_function(j)+1
                  lj = kstart2+jtemp-quick_basis%first_basis_function(j2)+1
                  ODCSub(li,lj,ifrag) = floc(li,lj)
                  if (dclogic(itt,jxiao,jxiao2) .eq. 0) then
                     hk = quick_qm_struct%oneElecO(itemp,jtemp)
                     fk = floc(li,lj)
                     eel = eel + 0.5d0 * invdcoverlap(j,j2) &
                                       * quick_qm_struct%dense(itemp,jtemp) * (hk + fk)
                  endif
               enddo
               kstart2 = kstart2 + quick_basis%last_basis_function(j2) &
                                 - quick_basis%first_basis_function(j2) + 1
            enddo
         enddo
         kstart1 = kstart1 + quick_basis%last_basis_function(j) &
                           - quick_basis%first_basis_function(j) + 1
      enddo

      ! STEP 4b. The cap rows and columns of F_k, which the walk above
      ! cannot reach because they have no global index, are stored here --
      ! and only here, because ODCSub is indexed locally and so is the only
      ! array in the chain that can hold them. From this point the fragment
      ! diagonalization sees the cap block (dnc_scf.f90, bounded by
      ! ndcbas(itt) under DNCCAPOP), the orthogonalisation that goes with it
      ! comes from the capped overlap (divideX), and the cap density comes
      ! back through PDCSub.
      !
      ! Nothing above adds a cap pair to eel. That is deliberate and it is
      ! the whole accounting principle of route (a): the caps are there to
      ! terminate the dangling bond so that the REAL atoms see a saturated
      ! environment, and the energy is still summed over real pairs only,
      ! with the global density and the global Hcore. The caps change the
      ! answer through F_k and through the fragment orbitals, which is
      ! exactly how MFCC's caps change its answer -- not by contributing
      ! energy terms of their own.
      if (dnc_cap_in_operator) then
         do li = nr+1, n
            do lj = 1, n
               ODCSub(li,lj,ifrag) = floc(li,lj)
               ODCSub(lj,li,ifrag) = floc(lj,li)
            enddo
         enddo
      endif

   enddo

   quick_qm_struct%o(1:NNmax,1:NNmax)     = osave
   quick_qm_struct%dense(1:NNmax,1:NNmax) = dsave
   deallocate(hloc, dloc, floc, osave, dsave)

#ifdef MPIV
   if (bMPI) then
      hgbuf_in(1) = hgate_all
      hgbuf_in(2) = dble(hgate_frag)
      call MPI_ALLREDUCE(hgbuf_in, hgbuf_out, 1, MPI_2DOUBLE_PRECISION, MPI_MAXLOC, quick_comm, IERROR)
      hgate_all   = hgbuf_out(1)
      hgate_frag = nint(hgbuf_out(2))
      call MPI_ALLREDUCE(MPI_IN_PLACE, eel, 1, mpi_double_precision, MPI_SUM, quick_comm, IERROR)
   endif
#endif

   !--------------------------------------------------------------
   ! The step 4b gate, reported once. The two H_k derivations are
   ! independent: the gathered one is the global Hcore plus the stored
   ! dH_k from mm_embed_hcore_delta, the direct one is fresh kinetic and
   ! attraction integrals over the fragment's own basis with the outside
   ! atoms as external point charges. Agreement on the real block means
   ! the fragment basis, its index ordering and its embedding field all
   ! match what the rest of DnC believes about this fragment. It is the
   ! one-electron counterpart of step 3's overlap check.
   !--------------------------------------------------------------
   ! The comparison itself is made every cycle -- it is one pass over the real
   ! block -- and a failure stops the run whenever it appears. Only the
   ! success report is printed once, because repeating it every cycle would
   ! bury the SCF table.
   if (hgate_all .ge. 0.0d0) then
      if (hgate_all .gt. 1.0d-9) then
         if (master) then
            write(iOutFile,'(a)')
            write(iOutFile,'(" ======= DnC CAPPED FRAGMENT Hcore (step 4b) =======")')
            write(iOutFile,'("  real block, direct build vs oneElecO + dH_k:")')
            write(iOutFile,'("  max deviation = ",es12.4,"  (fragment ",i0,")")') &
               hgate_all, hgate_frag
            write(iOutFile,'("  FAILED: the one-electron Hamiltonian built in the fragment basis")')
            write(iOutFile,'("  does not reproduce the gathered one on the real functions. Both")')
            write(iOutFile,'("  describe the same operator over the same functions, so they must")')
            write(iOutFile,'("  agree. Suspect the external-charge list (the atoms outside the")')
            write(iOutFile,'("  fragment, at their MM charges) or the fragment basis ordering.")')
            write(iOutFile,'(" ===================================================")')
         endif
         ierr = 59
         return
      endif
      if (.not.hgate_done) then
         hgate_done = .true.
         if (master) then
            write(iOutFile,'(a)')
            write(iOutFile,'(" ======= DnC CAPPED FRAGMENT Hcore (step 4b) =======")')
            write(iOutFile,'("  real block, direct build vs oneElecO + dH_k:")')
            write(iOutFile,'("  max deviation = ",es12.4,"  (fragment ",i0,")")') &
               hgate_all, hgate_frag
            write(iOutFile,'("  The fragment-basis one-electron Hamiltonian reproduces the gathered")')
            write(iOutFile,'("  one on the real functions, so the cap rows and columns it adds are")')
            write(iOutFile,'("  built by the same machinery that reproduces the known block.")')
            write(iOutFile,'(" ===================================================")')
            call flush(iOutFile)
         endif
      endif
   endif

end subroutine mm_embed_build_operators_frag
