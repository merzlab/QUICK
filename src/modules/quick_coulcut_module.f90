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
! COULCUT -- a hard distance cutoff on the Coulomb interaction.         !
!                                                                       !
! WHY THIS EXISTS                                                       !
!                                                                       !
! The Schwarz screen QUICK already applies is a MAGNITUDE bound:        !
!   Ycutoff(I,J) = sqrt((IJ|IJ))  (quick_cutoff_module.f90)             !
! and the quartet test is Ycutoff(II,JJ)*Ycutoff(KK,LL) > cutoff. That  !
! product does not depend on the separation between the bra pair and    !
! the ket pair at all, so it never decays with distance. It removes     !
! diffuse low-overlap pairs and nothing else. This is exactly why the   !
! two-electron term stays O(N^2) however tight `cutoff=` is set, and    !
! why loosening `cutoff=` buys no asymptotic improvement.               !
!                                                                       !
! COULCUT adds the screen that is actually missing: drop the            !
! interaction between two charge distributions whose centres are more   !
! than R apart. With a fixed R, each distribution has a bounded number  !
! of partners, so the Coulomb work becomes O(N) by construction.        !
!                                                                       !
! THE CONSISTENCY REQUIREMENT -- THE WHOLE POINT                        !
!                                                                       !
! Truncating only the electron-electron term is catastrophic, not       !
! merely approximate. For a distant NEUTRAL group the true interaction  !
! is small because four large terms nearly cancel:                      !
!                                                                       !
!     (n1 n2) + (e1 e2) - (n1 e2) - (n2 e1)  ~  0                       !
!                                                                       !
! Dropping (e1 e2) alone leaves the unbalanced nuclear attraction,      !
! which is enormous. This project has already paid for that lesson once !
! -- see the +399 Ha measurement recorded in mm_quartet_within_R in     !
! quick_mm_embed_module.f90, where the retained electron set did not    !
! match the retained nuclear set.                                       !
!                                                                       !
! So COULCUT truncates ALL THREE Coulomb components at the same R:      !
!                                                                       !
!   e-e  (IJ|KL)        dropped when |C_IJ - C_KL| > R                  !
!   n-e  (IJ|Z_C)       dropped when |C_IJ - R_C|  > R                  !
!   n-n  Z_A Z_B / R_AB dropped when |R_A - R_B|   > R                  !
!                                                                       !
! where C_IJ is the midpoint of the atoms carrying shells I and J.      !
!                                                                       !
! Cancellation check: for a bra pair centred at X and a distant atom C  !
! carrying its own electrons, the ket pairs on C have C_KL = R_C, so    !
! the e-e and n-e tests reduce to the SAME condition |X - R_C| <= R.    !
! The two terms are therefore kept or dropped together, and the         !
! cancellation survives.                                               !
!                                                                       !
! KNOWN RESIDUAL. A ket pair spanning two atoms C and D has its centre  !
! at the midpoint, so its test differs from the tests on R_C and R_D by !
! up to half a bond length. The mismatch is confined to pairs that      !
! straddle the cutoff sphere, so the error is bounded by the net charge !
! of the straddling shell. This is also why a hard cutoff is            !
! DISCONTINUOUS in the nuclear coordinates: the energy jumps as an atom !
! crosses R. Fine for single-point energies; NOT safe for gradients,    !
! geometry optimisation or MD without a switching function. COULCUT is  !
! refused for gradient and optimisation runs for this reason.           !
!                                                                       !
! No nshell^2 array is introduced here -- deliberately. Centres are     !
! formed on the fly from katom and xyz (three adds), because the        !
! dense nshell^2 screening arrays are already the memory wall this      !
! project has to remove.                                                !
!_______________________________________________________________________!

module quick_coulcut_module

   implicit none
   private

   public :: coulcut_active, coulcut_r2, coulcut_init, coulcut_report
   public :: coulcut_quartet_far, coulcut_pair_atom_far, coulcut_atoms_far

   ! Switched on by COULCUT= in the job card. Checked in the innermost
   ! quartet loop, so it is a module-level logical rather than a lookup.
   logical :: coulcut_active = .false.
   ! R^2 in BOHR^2 (internal coordinates are bohr; the keyword is Angstrom).
   double precision :: coulcut_r2 = 0.0d0

contains

   !-----------------------------------------------------------------!
   ! Convert the keyword to internal units. Called once, after the   !
   ! job card is parsed and before the first operator build.         !
   !-----------------------------------------------------------------!
   subroutine coulcut_init()
      use quick_method_module, only: quick_method
      use quick_constants_module, only: A_TO_BOHRS
      implicit none
      double precision :: r

      if (quick_method%coulcut .le. 0.0d0) then
         coulcut_active = .false.
         coulcut_r2 = 0.0d0
         return
      endif

      r = quick_method%coulcut * A_TO_BOHRS
      coulcut_r2 = r * r
      coulcut_active = .true.

   end subroutine coulcut_init


   subroutine coulcut_report(io)
      use quick_method_module, only: quick_method
      implicit none
      integer, intent(in) :: io

      if (.not.coulcut_active) return
      write(io,'("      COULOMB DISTANCE CUTOFF = ",F8.3," A (COULCUT)")') quick_method%coulcut
      write(io,'("      e-e, n-e and n-n Coulomb are all truncated at this R.")')
      write(io,'("      Energies only: discontinuous in the nuclear coordinates.")')

   end subroutine coulcut_report


   !-----------------------------------------------------------------!
   ! Centre of the charge distribution of shell pair (ish,jsh): the  !
   ! midpoint of the two atoms carrying those shells.                !
   !-----------------------------------------------------------------!
   pure subroutine pair_centre(ish, jsh, c)
      use quick_basis_module, only: quick_basis
      use quick_molspec_module, only: xyz
      implicit none
      integer, intent(in) :: ish, jsh
      double precision, intent(out) :: c(3)
      integer :: ia, ja

      ia = quick_basis%katom(ish)
      ja = quick_basis%katom(jsh)
      c(1) = 0.5d0 * (xyz(1,ia) + xyz(1,ja))
      c(2) = 0.5d0 * (xyz(2,ia) + xyz(2,ja))
      c(3) = 0.5d0 * (xyz(3,ia) + xyz(3,ja))

   end subroutine pair_centre


   !-----------------------------------------------------------------!
   ! e-e: is the quartet (II JJ | KK LL) beyond the cutoff?          !
   !-----------------------------------------------------------------!
   logical function coulcut_quartet_far(II, JJ, KK, LL) result(far)
      implicit none
      integer, intent(in) :: II, JJ, KK, LL
      double precision :: cb(3), ck(3), d2

      far = .false.
      if (.not.coulcut_active) return

      call pair_centre(II, JJ, cb)
      call pair_centre(KK, LL, ck)
      d2 = (cb(1)-ck(1))**2 + (cb(2)-ck(2))**2 + (cb(3)-ck(3))**2
      far = (d2 .gt. coulcut_r2)

   end function coulcut_quartet_far


   !-----------------------------------------------------------------!
   ! n-e: is nucleus/point charge at (cx,cy,cz) beyond the cutoff    !
   ! from the shell pair (II,JJ)?                                    !
   !-----------------------------------------------------------------!
   logical function coulcut_pair_atom_far(II, JJ, cx, cy, cz) result(far)
      implicit none
      integer, intent(in) :: II, JJ
      double precision, intent(in) :: cx, cy, cz
      double precision :: cb(3), d2

      far = .false.
      if (.not.coulcut_active) return

      call pair_centre(II, JJ, cb)
      d2 = (cb(1)-cx)**2 + (cb(2)-cy)**2 + (cb(3)-cz)**2
      far = (d2 .gt. coulcut_r2)

   end function coulcut_pair_atom_far


   !-----------------------------------------------------------------!
   ! n-n: are two point charges beyond the cutoff? Takes an already  !
   ! computed distance, because the caller has it.                   !
   !-----------------------------------------------------------------!
   logical function coulcut_atoms_far(distance) result(far)
      implicit none
      double precision, intent(in) :: distance

      far = .false.
      if (.not.coulcut_active) return
      far = (distance*distance .gt. coulcut_r2)

   end function coulcut_atoms_far

end module quick_coulcut_module
