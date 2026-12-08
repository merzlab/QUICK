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
                     + OneDCSub( kstart1+itemp-quick_basis%first_basis_function(j)+1, &
                                     kstart2+jtemp-quick_basis%first_basis_function(j2)+1,itt)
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
                  ODCSub(li,lj,itt) = quick_qm_struct%o(itemp,jtemp)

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
                     fk = ODCSub(li,lj,itt)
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

