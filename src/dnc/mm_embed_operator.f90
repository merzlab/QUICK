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
                                  dclogic, invdcoverlap
   use quick_method_module, only: quick_method
   use quick_eri_cshell_module, only: getCshellEriDC
   use quick_mm_embed_module, only: mm_embed_set_frag, mm_embed_clear_frag
   use quick_files_module, only: iOutFile
   implicit none

   double precision, intent(out) :: eel
   integer, intent(inout) :: ierr

   integer :: itt, jxiao, j, itemp, jxiao2, j2, jtemp, kstart1, kstart2, li, lj
   integer :: iish, iat
   double precision, allocatable :: osave(:,:)
   integer :: nb
   double precision :: hk, fk

   eel = 0.0d0
   if (.not.quick_method%mmembed) return

   allocate(osave(size(quick_qm_struct%o,1),size(quick_qm_struct%o,2)), stat=ierr)
   if (ierr /= 0) then
      ierr = 34
      return
   endif

   ! The caller has just finished the global build, and the global operator is
   ! still needed afterwards for the energy, for DIIS and for the delta-density
   ! optimization. Borrow it, do not consume it.
   osave = quick_qm_struct%o

   do itt = 1, np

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
                  quick_qm_struct%o(itemp,jtemp) = quick_qm_struct%oneElecO(itemp,jtemp) &
                     + OneDCSub(itt, kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                                     kstart2+jtemp-quick_basis%first_basis_function(j2)+1)
               enddo
               kstart2 = kstart2 + quick_basis%last_basis_function(j2) &
                                 - quick_basis%first_basis_function(j2) + 1
            enddo
         enddo
         kstart1 = kstart1 + quick_basis%last_basis_function(j) &
                           - quick_basis%first_basis_function(j) + 1
      enddo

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
            deallocate(osave)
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
                  ODCSub(itt,li,lj) = quick_qm_struct%o(itemp,jtemp)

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
                     fk = ODCSub(itt,li,lj)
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
   deallocate(osave)

end subroutine mm_embed_build_operators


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
                                  dclogic, invdcoverlap, NNmax
   use quick_method_module, only: quick_method
   use quick_eri_cshell_module, only: getCshellEri
   use quick_cutoff_module, only: cshell_density_cutoff
   use quick_mm_embed_module, only: dnc_frag_basis_enter, dnc_frag_basis_exit, &
                                    mm_embed_clear_frag, ndcbas, dnc_cap_in_operator
   use quick_files_module, only: iOutFile
   implicit none

   double precision, intent(out) :: eel
   integer, intent(inout) :: ierr

   integer :: itt, jxiao, j, itemp, jxiao2, j2, jtemp, kstart1, kstart2, li, lj
   integer :: iish, i, jk, n, ialloc
   double precision, allocatable :: hloc(:,:), dloc(:,:), floc(:,:)
   double precision, allocatable :: osave(:,:), dsave(:,:)
   double precision :: hk, fk

   eel = 0.0d0
   if (.not.quick_method%mmembed) return

   ! MMNOTRUNC is the exactness gate for the global-index path: keep every
   ! integral and the per-fragment build must match the sliced global one.
   ! It has no meaning here, because the fragment basis IS the restriction --
   ! there is no screen to switch off. The analogous gate on this path is the
   ! single-fragment limit, where there are no boundaries and so no caps.
   if (quick_method%mmnotrunc) then
      write(iOutFile,'(" DNCCAP: MMNOTRUNC cannot be combined with the per-fragment")')
      write(iOutFile,'(" basis operator build. MMNOTRUNC switches off an integral screen,")')
      write(iOutFile,'(" and this path has no screen -- the fragment basis contains only")')
      write(iOutFile,'(" the fragment''s own shells. For an exactness check use a single")')
      write(iOutFile,'(" fragment instead (a DNCRB larger than the molecule), where there")')
      write(iOutFile,'(" are no subsystem boundaries and therefore no caps.")')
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

   do itt = 1, np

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
      !--------------------------------------------------------------
      hloc = 0.0d0
      dloc = 0.0d0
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
                  hloc(li,lj) = quick_qm_struct%oneElecO(itemp,jtemp) + OneDCSub(itt,li,lj)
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
      !    Only the REAL block is stored and only real pairs enter the
      !    energy here: the cap block's own contribution is step 4b's
      !    business, and the global density this energy pairs with has
      !    no cap entries by construction.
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
                  ODCSub(itt,li,lj) = floc(li,lj)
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

      ! With the caps in the basis, their rows and columns of F_k are built
      ! and then dropped here. That is correct for step 4a, where the caps
      ! are not in the basis at all, and it is what step 4b has to change:
      ! the cap block must reach the fragment's own diagonalization, which
      ! means ODCSub, SMatrixDCSub and XDCSub all have to carry it.

   enddo

   quick_qm_struct%o(1:NNmax,1:NNmax)     = osave
   quick_qm_struct%dense(1:NNmax,1:NNmax) = dsave
   deallocate(hloc, dloc, floc, osave, dsave)

end subroutine mm_embed_build_operators_frag
