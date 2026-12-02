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
! quick_mm_embed_module                                               !
!                                                                     !
! Per-fragment MM embedding charges for divide-and-conquer.           !
!                                                                     !
! The method this supports computes two-electron integrals only       !
! within each DnC fragment's own subsystem (core + buffer) and        !
! represents everything outside that subsystem as fixed point charges !
! taken from a molecular-mechanics force field. See                   !
! DnC_MM_Coulomb/DESIGN_DnC_MM_Embedded_ERI.md.                       !
!                                                                     !
! This module is STAGE 1 of that plan: it reads the charges, builds   !
! and validates the per-fragment QM/MM partition, and reports on it.  !
! It does not yet feed anything into the SCF, so switching MMEMBED on !
! cannot change any energy.                                          !
!                                                                     !
! Two design points worth knowing before extending this:             !
!                                                                     !
! 1. Every MM charge sits on an atom of the system itself -- the ones !
!    outside the fragment's subsystem. So positions come from         !
!    quick_molspec%xyz and the input file carries charges only, one   !
!    per atom. Both xyz and extxyz are held in BOHR internally        !
!    (quick_molspec_module converts on read), so no conversion is     !
!    needed when these lists are later handed to the external-charge  !
!    path.                                                           !
!                                                                     !
! 2. The per-fragment lists are built ON DEMAND into scratch arrays   !
!    sized natom, never stored as an (np x natom) table. At the       !
!    system sizes this method is aimed at that table would be the     !
!    largest array in the program: 30x trypsin is ~5970 fragments x   !
!    ~97650 charges x 4 doubles = 18.6 GB. mm_embed_build_list        !
!    refills one fragment's list in O(natom) instead.                 !
!_____________________________________________________________________!

module quick_mm_embed_module

   implicit none
   private

   public :: mm_atom_chg, mm_embed_ready
   public :: mm_list_xyz, mm_list_chg, mm_list_n
   public :: mm_embed_read, mm_embed_alloc_scratch, mm_embed_build_list
   public :: mm_embed_report, mm_embed_free
   public :: mm_embed_check_order
   public :: mm_active_frag, mm_shell_in_frag, mm_embed_set_frag, mm_embed_clear_frag
   public :: mm_e1_corr
   public :: mm_embed_build_bonds, mm_embed_qm_mask, mm_qm_mask
   public :: mm_embed_annihilate
   public :: dnc_build_caps, dnc_cap_n, dnc_cap_anchor, dnc_cap_removed, &
             dnc_cap_xyz, dnc_ncap_tot
   public :: mm_bond_count, mm_bond_at
   public :: mm_embed_build_pairmap, mm_pair_set_charges, mm_pair_restore_charges
   public :: mm_pair_common_frag, mm_quartet_shares_frag, mm_pair_active
   public :: mm_embed_build_distmap, mm_quartet_within_R, mm_dist_active, mm_rcut2
   public :: mm_pair_begin

   !--------------------------------------------------------------------!
   ! Fragment-restricted two-electron build.                            !
   !                                                                    !
   ! While mm_active_frag is non-zero the ERI driver (eri.fh) keeps a    !
   ! quartet only when all four of its shells belong to that fragment's  !
   ! subsystem, so the operator it accumulates is that fragment's own    !
   ! rather than the whole system's. Zero means off, and every non-DnC   !
   ! and non-MMEMBED run leaves it zero, so the extra test costs one     !
   ! integer compare on a path that already evaluates six.               !
   !                                                                    !
   ! The mask is by SHELL, not atom, because that is what the ERI loops  !
   ! index; mm_embed_set_frag translates the fragment's atom list once   !
   ! per fragment instead of per quartet.                                !
   !--------------------------------------------------------------------!
   integer :: mm_active_frag = 0

   ! One-electron energy correction for the fragment-dependent Hamiltonian,
   ! computed by mm_embed_e1_correction from the fragment densities that
   ! produced the P which get1eEnergy used, and added to E1e on the next
   ! pass. Zero until the first set of fragment densities exists, and zero
   ! for ever when the MM charges equal the nuclear charges.
   double precision :: mm_e1_corr = 0.0d0
   logical, allocatable :: mm_shell_in_frag(:)

   ! Global per-atom MM charge, indexed by QUICK's internal atom index -- the
   ! same ordering as quick_molspec%xyz. With MFCC the internal ordering is the
   ! reordered one (heavy atom followed by its hydrogens), NOT pdb order, so a
   ! charge list produced from a pdb has to be permuted before it gets here.
   ! mfcc_perm in quick_mfcc_module holds that permutation.
   double precision, allocatable :: mm_atom_chg(:)

   ! True once a charge file has been read and validated.
   logical :: mm_embed_ready = .false.

   ! One fragment's MM list. Allocated once at natom, refilled per fragment by
   ! mm_embed_build_list; mm_list_n says how much of it is in use.
   double precision, allocatable :: mm_list_xyz(:,:)
   double precision, allocatable :: mm_list_chg(:)
   integer :: mm_list_n = 0

   ! Subsystem membership mask, natom, reused by mm_embed_build_list.
   logical, allocatable, private :: mm_in_qm(:)

   !--------------------------------------------------------------------!
   ! Bond completion of the QM region.                                  !
   !                                                                    !
   ! The integral truncation drops every quartet with a shell outside   !
   ! the subsystem, which includes the quartets carrying the Coulomb and !
   ! exchange of the overlap density across any covalent bond the       !
   ! subsystem boundary cuts. dH_k restores only atom-centred monopoles, !
   ! and a monopole cannot stand in for a bond's shared density, so the  !
   ! energy comes out overbound. Measured on glycine hexamer: 20-40     !
   ! kcal/mol per cut bond, the scale of a broken bond, and the residual !
   ! tracks the cut-bond count including its non-monotonic peak at       !
   ! DNCRB = 4 A. See AI_Checkpoint/04_OPEN_BUG.md.                      !
   !                                                                    !
   ! The fix is to extend the QM region by one covalent shell, so no     !
   ! bond is ever split. DnC's own partition (dcsub, dclogic,            !
   ! invdcoverlap) is untouched -- it still defines the density and the  !
   ! operator blocks. Only the integral screen, the MM charge list and   !
   ! the one-electron substitution use the extended set, and they all go !
   ! through mm_embed_qm_mask so they cannot drift apart.                !
   !--------------------------------------------------------------------!
   logical, allocatable :: mm_qm_mask(:)        ! natom, filled per fragment

   ! ROUTE (a) cap geometry. Sized from the partition in dnc_build_caps.
   integer :: dnc_ncap_tot = 0                        ! caps over all fragments
   integer, allocatable :: dnc_cap_n(:)               ! np, caps on fragment k
   integer, allocatable :: dnc_cap_anchor(:,:)        ! np x maxcap, retained atom
   integer, allocatable :: dnc_cap_removed(:,:)       ! np x maxcap, atom cut away
   double precision, allocatable :: dnc_cap_xyz(:,:,:) ! 3 x maxcap x np, Bohr

   !----------------------------------------------------------------------!
   ! DEACTIVATED 2026-12-01: the pair and distance boundaries were        !
   ! implemented, measured, and confirmed NOT VIABLE. The code below is   !
   ! retained as a record of what was tried; every call site is commented !
   ! out and the keywords are refused in quick_method_module.             !
   !                                                                      !
   ! Why it cannot work, which is a design fault and not a bug: a         !
   ! pair-dependent one-electron Hamiltonian is not the Hamiltonian of    !
   ! any physical system. Under MMPAIR and the distance boundary every    !
   ! matrix element H(mu,nu) sees its own nuclear configuration F(A,B),   !
   ! so the attraction it carries has no reason to balance the repulsion  !
   ! the integral screen retains -- and it does not. MMSUBSYS avoids this !
   ! because within one fragment every element sees the same nuclei,      !
   ! which is why it is the only variant that reaches a near-cancellation.!
   !                                                                      !
   ! Measured on glycine hexamer, DNCRB=4, vs plain DnC:                  !
   !                                                                      !
   !   boundary              q=0 (trunc)   q=Z (nuclei)   real q          !
   !   MMSUBSYS                   -7.887       -720.730   -6.659          !
   !   MMPAIR (membership)             -              -  +399.190         !
   !   distance R=10             +212.779       -222.514  +212.669        !
   !   distance R=18              +19.796        -20.321   +19.828        !
   !                                                                      !
   ! Under the distance boundary the MM charges move the energy by only   !
   ! -0.11 Ha, against +1.23 Ha for MMSUBSYS: they are nearly inert.      !
   ! Changing the screen shape (minimum cross distance vs all six mutual  !
   ! distances, union vs intersection for the QM region) changed the      !
   ! answer by less than 0.02 Ha, so the boundary SHAPE was never the     !
   ! issue either.                                                        !
   !                                                                      !
   ! The remaining limitation of MMSUBSYS is the monopole embedding, not  !
   ! the boundary: the truncation costs -7.89 Ha and point charges        !
   ! recover only +1.23 of it, about 16%. The write-up lives in the       !
   ! AI_Checkpoint and Method_Summary folders of DnC_MM_Coulomb.          !
   !----------------------------------------------------------------------!

   !--------------------------------------------------------------------!
   ! MMPAIR: the pair boundary.                                         !
   !                                                                    !
   ! For a basis pair (mu,nu) on atoms A and B, the quantum region is    !
   !                                                                    !
   !   F(A,B) = union of subsystem k over every fragment k holding both  !
   !                                                                    !
   ! which is wider than any single subsystem (measured ~1.5x on gly6),  !
   ! so what becomes a point charge is genuinely distant -- the regime a !
   ! monopole describes honestly. A quartet is kept only when all four   !
   ! atoms share one fragment.                                          !
   !                                                                    !
   ! Why this shape: F depends on the pair alone, so Hcore stays a       !
   ! single global matrix and the operator stays global. Odivided slices !
   ! it per fragment exactly as in plain DnC, the energy expression is   !
   ! untouched, and none of the per-fragment operator or weighted-energy !
   ! machinery that MMSUBSYS needed applies. Two of the three bugs found !
   ! in MMSUBSYS were in that machinery.                                !
   !--------------------------------------------------------------------!
   integer, allocatable :: mm_atom_frag_n(:)    ! fragments containing each atom
   integer, allocatable :: mm_atom_frag(:,:)    ! their indices
   integer :: mm_atom_frag_max = 0
   logical, allocatable, private :: mm_frag_has(:,:)   ! (np, natom) membership
   ! chg is held with MM charges everywhere and flipped to nuclear charges on
   ! F(A,B) around each attrashell call. Only the flipped entries are touched,
   ! so each shell pair costs O(|F|) rather than O(natom).
   integer, allocatable, private :: mm_flip(:)
   integer, private :: mm_nflip = 0
   ! Total flips over one Hcore pass, plus whether the MM charges differ from
   ! the nuclear ones at all. If charges differ but nothing was ever flipped,
   ! the resting state was wrong and the run silently used bare nuclei -- the
   ! bug that produced errors of hundreds of Hartree. Cheap to check, and the
   ! R-beyond-the-molecule null test cannot see it, because at that radius
   ! there are no MM atoms to apply.
   integer(kind=8), private :: mm_flip_total = 0
   double precision, allocatable, private :: mm_chg_nuc(:)
   logical :: mm_pair_active = .false.

   !--------------------------------------------------------------------!
   ! Distance boundary (mmcutoff=).                                     !
   !                                                                    !
   ! Every boundary tried so far has been a MEMBERSHIP criterion, and    !
   ! they all truncate the same set: MMSUBSYS keeps a quartet when all   !
   ! four shells lie in the active fragment, MMPAIR when all four atoms  !
   ! share a fragment, and those are the same condition. Both gave       !
   ! -6.66 Ha on gly6 because the retained integrals are identical.      !
   !                                                                    !
   ! A distance criterion is different in kind: R is set independently   !
   ! of the partition, so it can be made LARGER than any subsystem. That !
   ! is the only way to keep the near field quantum without enlarging    !
   ! the fragments, and it gives a convergence knob -- sweep R at fixed  !
   ! DNCRB and the error must fall, since at R beyond the molecular      !
   ! diameter nothing is truncated at all.                               !
   !                                                                    !
   ! Integrals and charges share one boundary, by construction:          !
   !   atom i is QM for pair (A,B)  <=>  |i-A| <= R or |i-B| <= R        !
   !   quartet kept                 <=>  min cross distance <= R         !
   ! so if i is quantum for (mu,nu) then (mu nu|i i) is retained. The    !
   ! two halves cannot disagree about where the boundary is, which is    !
   ! the failure mode that cost the most time on MMSUBSYS.               !
   !--------------------------------------------------------------------!
   logical :: mm_dist_active = .false.
   double precision :: mm_rcut2 = 0.0d0          ! R^2 in BOHR
   integer, allocatable, private :: mm_dist_n(:)
   integer, allocatable, private :: mm_dist_at(:,:)
   integer, allocatable :: mm_bond_count(:)      ! bonded neighbours per atom
   integer, allocatable :: mm_bond_at(:,:)       ! their indices
   integer, parameter, private :: MM_MAXBOND = 12
   ! Cordero et al., Dalton Trans. 2008, 2832. Angstrom, index = atomic
   ! number. Z = 0 and anything past the table fall back to 1.50, which
   ! over-bonds rather than under-bonds: a spurious neighbour costs a few
   ! integrals, a missed one costs tens of kcal/mol.
   double precision, parameter, private :: MM_RCOV(0:36) = (/ &
      1.50d0, &
      0.31d0,0.28d0,1.28d0,0.96d0,0.84d0,0.76d0,0.71d0,0.66d0,0.57d0,0.58d0, &
      1.66d0,1.41d0,1.21d0,1.11d0,1.07d0,1.05d0,1.02d0,1.06d0,2.03d0,1.76d0, &
      1.70d0,1.60d0,1.53d0,1.39d0,1.39d0,1.32d0,1.26d0,1.24d0,1.32d0,1.22d0, &
      1.22d0,1.20d0,1.19d0,1.20d0,1.20d0,1.16d0 /)
   ! A pair is bonded when d < MM_BOND_SCALE * (rcov_i + rcov_j). 1.25 gives
   ! exactly the 44 bonds of the 45-atom glycine hexamer (n-1, no rings).
   double precision, parameter, private :: MM_BOND_SCALE = 1.25d0

contains


   !--------------------------------------------------------------------!
   ! Read per-atom MM charges from <stem>.mmchg.                        !
   !                                                                    !
   ! Format: one charge per line, in QUICK's internal atom order.       !
   !                                                                    !
   !     # optional comment                                             !
   !     -0.4157                                                        !
   !      0.2719                                                        !
   !      ...                                                           !
   !                                                                    !
   ! An optional leading atom index is accepted and checked, so either  !
   ! of these works:                                                    !
   !                                                                    !
   !     -0.4157          (bare charge, line number is the atom index)  !
   !     1  -0.4157       (explicit index, must equal the line number)  !
   !                                                                    !
   ! Blank lines and lines beginning # or ! are skipped. The file must  !
   ! hold exactly natom data lines; a mismatch is the single most       !
   ! likely symptom of a charge list generated in pdb order rather than !
   ! QUICK's, so it is a hard error rather than a warning.              !
   !--------------------------------------------------------------------!
   subroutine mm_embed_read(funit, fname, natom, io, ierr)
      implicit none
      integer, intent(in) :: funit
      character(len=*), intent(in) :: fname
      integer, intent(in) :: natom
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      character(len=200) :: line
      integer :: ios, nline, ialloc, idx
      double precision :: q
      logical :: exists

      call mm_embed_free()

      if (natom .le. 0) then
         write(io,'(" MMEMBED: natom is not set yet, cannot read ",a)') trim(fname)
         ierr = 50
         return
      endif

      inquire(file=fname, exist=exists)
      if (.not.exists) then
         write(io,'(" MMEMBED was requested but the charge file was not found: ",a)') trim(fname)
         write(io,'(" Expected one MM charge per atom, in QUICK internal atom order.")')
         ierr = 50
         return
      endif

      allocate(mm_atom_chg(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      mm_atom_chg = 0.0d0

      open(funit, file=fname, status='OLD', form='FORMATTED', action='READ', iostat=ios)
      if (ios /= 0) then
         write(io,'(" Could not open the MM charge file: ",a)') trim(fname)
         ierr = 50
         return
      endif

      nline = 0
      do
         read(funit,'(a200)',iostat=ios) line
         if (ios /= 0) exit
         line = adjustl(line)
         if (len_trim(line) .eq. 0) cycle
         if (line(1:1) .eq. '#' .or. line(1:1) .eq. '!') cycle

         nline = nline + 1
         if (nline .gt. natom) then
            write(io,'(" MMEMBED: ",a," holds more than natom = ",i0," charges.")') &
               trim(fname), natom
            call mm_embed_order_hint(io)
            close(funit)
            ierr = 50
            return
         endif

         ! Try "index charge" first, fall back to a bare charge.
         read(line,*,iostat=ios) idx, q
         if (ios .eq. 0) then
            if (idx /= nline) then
               write(io,'(" MMEMBED: line ",i0," of ",a," carries atom index ",i0,".")') &
                  nline, trim(fname), idx
               write(io,'(" Indices must be consecutive from 1, or omitted entirely.")')
               close(funit)
               ierr = 50
               return
            endif
         else
            read(line,*,iostat=ios) q
            if (ios /= 0) then
               write(io,'(" Could not parse line ",i0," of ",a,":")') nline, trim(fname)
               write(io,'("   ",a)') trim(line)
               write(io,'(" Expected a charge, optionally preceded by the atom index.")')
               close(funit)
               ierr = 50
               return
            endif
         endif

         mm_atom_chg(nline) = q
      enddo
      close(funit)

      if (nline /= natom) then
         write(io,'(" MMEMBED: ",a," holds ",i0," charges but the system has ",i0," atoms.")') &
            trim(fname), nline, natom
         call mm_embed_order_hint(io)
         ierr = 50
         return
      endif

      mm_embed_ready = .true.

   end subroutine mm_embed_read


   !--------------------------------------------------------------------!
   ! The same hint on both count mismatches, since a wrong count almost !
   ! always means the list was generated against a different atom       !
   ! ordering, and that is the failure this method is most exposed to.  !
   !--------------------------------------------------------------------!
   subroutine mm_embed_order_hint(io)
      implicit none
      integer, intent(in) :: io

      write(io,'(" The charge list must be in QUICK internal atom order. With MFCC that is")')
      write(io,'(" the reordered ordering (each heavy atom followed by its hydrogens), which is")')
      write(io,'(" NOT pdb order -- permute with mfcc_perm before writing the file.")')

   end subroutine mm_embed_order_hint


   !--------------------------------------------------------------------!
   ! Allocate the per-fragment scratch. Call once, after natom is known !
   ! and before the first mm_embed_build_list.                          !
   !--------------------------------------------------------------------!
   subroutine mm_embed_alloc_scratch(natom, ierr)
      implicit none
      integer, intent(in) :: natom
      integer, intent(inout) :: ierr
      integer :: ialloc

      if (allocated(mm_list_xyz)) deallocate(mm_list_xyz)
      if (allocated(mm_list_chg)) deallocate(mm_list_chg)
      if (allocated(mm_in_qm))    deallocate(mm_in_qm)

      ! mm_qm_mask lives here, not in mm_embed_build_bonds: the QM region is
      ! the plain subsystem, so it is needed on every MMEMBED run whether or
      ! not BONDCOMPLETE asked for the covalent neighbour lists.
      if (allocated(mm_qm_mask)) deallocate(mm_qm_mask)
      allocate(mm_list_xyz(3,natom), mm_list_chg(natom), mm_in_qm(natom), &
               mm_qm_mask(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif

      mm_list_xyz = 0.0d0
      mm_list_chg = 0.0d0
      mm_in_qm = .false.
      mm_qm_mask = .false.
      mm_list_n = 0

   end subroutine mm_embed_alloc_scratch


   !--------------------------------------------------------------------!
   ! Fill mm_list_xyz/mm_list_chg/mm_list_n with the MM charges seen by !
   ! fragment itt: every atom NOT in that fragment's subsystem.         !
   !                                                                    !
   ! dcsub(itt,1:dcsubn(itt)) is the subsystem atom list after fragment !
   ! elimination, the same list divideS/Odivided slice against, so the  !
   ! QM region here is exactly the region whose integrals the fragment  !
   ! computes.                                                          !
   !--------------------------------------------------------------------!
   subroutine mm_embed_build_list(itt, io, ierr)
      use quick_molspec_module, only: quick_molspec
      use quick_divcon_module, only: np, dcsub, dcsubn
      implicit none
      integer, intent(in) :: itt
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: j, iat, natom

      natom = quick_molspec%natom
      mm_list_n = 0

      if (.not.mm_embed_ready) then
         write(io,'(" MMEMBED: mm_embed_build_list called before the charge file was read.")')
         ierr = 50
         return
      endif
      if (.not.allocated(mm_list_chg)) then
         write(io,'(" MMEMBED: mm_embed_build_list called before mm_embed_alloc_scratch.")')
         ierr = 50
         return
      endif
      if (itt .lt. 1 .or. itt .gt. np) then
         write(io,'(" MMEMBED: fragment index ",i0," is outside 1..",i0)') itt, np
         ierr = 50
         return
      endif

      ! Mark this fragment's QM region, then take the complement. Clearing only
      ! the entries that were set keeps this O(dcsubn) rather than O(natom) on
      ! the way out, which matters when it is called once per fragment.
      ! The QM region is the bond-completed subsystem, so the MM charges are
      ! the atoms outside THAT, not outside dcsub. Using dcsub here while the
      ! integral screen used the extended set would count the extension's
      ! electrons twice.
      call mm_embed_qm_mask(itt, ierr)
      if (ierr /= 0) return

      do iat = 1, natom
         if (.not.mm_qm_mask(iat)) then
            mm_list_n = mm_list_n + 1
            mm_list_xyz(1,mm_list_n) = quick_molspec%xyz(1,iat)
            mm_list_xyz(2,mm_list_n) = quick_molspec%xyz(2,iat)
            mm_list_xyz(3,mm_list_n) = quick_molspec%xyz(3,iat)
            mm_list_chg(mm_list_n) = mm_atom_chg(iat)
         endif
      enddo

   end subroutine mm_embed_build_list


   !--------------------------------------------------------------------!
   ! Validate the partition across all fragments and report.            !
   !                                                                    !
   ! Checks that actually catch things:                                 !
   !                                                                    !
   !  * n_QM + n_MM == natom for every fragment. Fails if dcsub holds a !
   !    duplicate or an out-of-range atom, which would silently drop or !
   !    double-count charges later.                                     !
   !  * sum of MM charges + sum of charges on QM atoms == system total,  !
   !    per fragment. Fails if the complement is built wrongly.          !
   !  * closest approach of an MM charge to a QM atom. This is the       !
   !    boundary-overpolarisation risk from the design note made         !
   !    measurable: a full point charge ~1.5 A from a QM atom across a   !
   !    cut bond distorts the density. Reported against both the whole   !
   !    subsystem and the core, because only core density is retained,   !
   !    so the core distance is the one that matters for the answer.     !
   !--------------------------------------------------------------------!
   subroutine mm_embed_report(io, ierr)
      use quick_molspec_module, only: quick_molspec
      use quick_divcon_module, only: np, dcsub, dcsubn, dccore, dccoren
      use quick_constants_module, only: BOHRS_TO_A
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, j, k, natom, nbad, nqm
      integer :: nmm_min, nmm_max, itt_min, itt_max
      integer :: nsample, nsampled
      double precision :: qtot, qsum, qqm, dsq, d2sub, d2core
      double precision :: dmin_sub, dmin_core
      integer :: itt_dsub, itt_dcore
      double precision :: nmm_mean

      natom = quick_molspec%natom
      nbad = 0

      qtot = 0.0d0
      do j = 1, natom
         qtot = qtot + mm_atom_chg(j)
      enddo

      nmm_min = natom + 1
      nmm_max = -1
      itt_min = 0
      itt_max = 0
      nmm_mean = 0.0d0

      ! The closest-approach scan is O(np * n_MM * n_sub), which is ~1e8 for
      ! trypsin but ~1e11 at the sizes this method targets. Twenty fragments
      ! characterise the geometry perfectly well, so sample rather than sweep.
      nsample = min(np, 20)
      nsampled = 0
      dmin_sub = 1.0d30
      dmin_core = 1.0d30
      itt_dsub = 0
      itt_dcore = 0

      do itt = 1, np
         call mm_embed_build_list(itt, io, ierr)
         if (ierr /= 0) return

         ! The QM region is the bond-completed subsystem, so the count to
         ! check against is the mask's, not dcsubn's. mm_embed_build_list has
         ! just filled mm_qm_mask for this fragment.
         nqm = 0
         do j = 1, natom
            if (mm_qm_mask(j)) nqm = nqm + 1
         enddo
         if (mm_list_n + nqm /= natom) then
            write(io,'(" MMEMBED: fragment ",i0," partitions ",i0," QM + ",i0, &
               &" MM atoms, which is not natom = ",i0)') &
               itt, nqm, mm_list_n, natom
            nbad = nbad + 1
         endif

         qsum = 0.0d0
         do j = 1, mm_list_n
            qsum = qsum + mm_list_chg(j)
         enddo
         qqm = 0.0d0
         do j = 1, natom
            if (mm_qm_mask(j)) qqm = qqm + mm_atom_chg(j)
         enddo
         if (abs(qsum + qqm - qtot) .gt. 1.0d-8) then
            write(io,'(" MMEMBED: fragment ",i0," charge partition does not close: ", &
               &"MM ",f14.8," + QM ",f14.8," /= total ",f14.8)') itt, qsum, qqm, qtot
            nbad = nbad + 1
         endif

         if (mm_list_n .lt. nmm_min) then
            nmm_min = mm_list_n
            itt_min = itt
         endif
         if (mm_list_n .gt. nmm_max) then
            nmm_max = mm_list_n
            itt_max = itt
         endif
         nmm_mean = nmm_mean + dble(mm_list_n)

         if (itt .le. nsample) then
            nsampled = nsampled + 1
            d2sub = 1.0d30
            d2core = 1.0d30
            do j = 1, mm_list_n
               do k = 1, dcsubn(itt)
                  dsq = (mm_list_xyz(1,j) - quick_molspec%xyz(1,dcsub(itt,k)))**2 &
                      + (mm_list_xyz(2,j) - quick_molspec%xyz(2,dcsub(itt,k)))**2 &
                      + (mm_list_xyz(3,j) - quick_molspec%xyz(3,dcsub(itt,k)))**2
                  if (dsq .lt. d2sub) d2sub = dsq
               enddo
               do k = 1, dccoren(itt)
                  dsq = (mm_list_xyz(1,j) - quick_molspec%xyz(1,dccore(itt,k)))**2 &
                      + (mm_list_xyz(2,j) - quick_molspec%xyz(2,dccore(itt,k)))**2 &
                      + (mm_list_xyz(3,j) - quick_molspec%xyz(3,dccore(itt,k)))**2
                  if (dsq .lt. d2core) d2core = dsq
               enddo
            enddo
            if (d2sub .lt. dmin_sub) then
               dmin_sub = d2sub
               itt_dsub = itt
            endif
            if (d2core .lt. dmin_core) then
               dmin_core = d2core
               itt_dcore = itt
            endif
         endif
      enddo

      if (np .gt. 0) nmm_mean = nmm_mean / dble(np)

      write(io,'(a)')
      write(io,'(" ============== MM EMBEDDING (MMEMBED, stage 1) ==============")')
      write(io,'("  atoms                        = ",i0)') natom
      write(io,'("  fragments                    = ",i0)') np
      write(io,'("  sum of MM charges            = ",f16.8)') qtot
      write(io,'("  molecular charge from input  = ",i0)') quick_molspec%molchg
      write(io,'("  MM charges per fragment      = ",i0," .. ",i0," (mean ",f10.2,")")') &
         nmm_min, nmm_max, nmm_mean
      write(io,'("  QM region is the bond-completed subsystem, so no covalent bond is")')
      write(io,'("  cut by the integral boundary.")')
      write(io,'("    fewest  in fragment ",i0,", most in fragment ",i0)') itt_min, itt_max
      if (nsampled .gt. 0) then
         write(io,'("  closest MM charge to a QM atom, over the first ",i0," fragments:")') nsampled
         write(io,'("    to any subsystem atom      = ",f10.4," A  (fragment ",i0,")")') &
            sqrt(dmin_sub)*BOHRS_TO_A, itt_dsub
         write(io,'("    to a core atom             = ",f10.4," A  (fragment ",i0,")")') &
            sqrt(dmin_core)*BOHRS_TO_A, itt_dcore
         write(io,'("  The subsystem figure is the overpolarisation exposure; the core figure")')
         write(io,'("  is what reaches the retained density, since only core blocks are kept.")')
      endif
      if (nbad .eq. 0) then
         write(io,'("  partition checks             = all passed")')
      else
         write(io,'("  partition checks             = ",i0," FAILED")') nbad
      endif
      write(io,'("  No SCF quantity is affected at this stage.")')
      write(io,'(" =============================================================")')
      write(io,'(a)')

      if (nbad .gt. 0) ierr = 50

   end subroutine mm_embed_report


   !--------------------------------------------------------------------!
   ! Refuse to run MMEMBED on an atom ordering QUICK does not use as    !
   ! given.                                                             !
   !                                                                    !
   ! Two distinct hazards, both fatal and both silent without this:     !
   !                                                                    !
   ! 1. MFCC reordering. mfcc_check_atom_order permutes the atoms when  !
   !    a hydrogen is not adjacent to its heavy atom -- the ordering    !
   !    Open Babel and many other tools produce. The run then proceeds  !
   !    in the permuted order, which is correct for plain DnC (the      !
   !    existing warning rightly says the energy is unaffected) but     !
   !    wrong for MMEMBED, because <stem>.mmchg is POSITIONAL: line N   !
   !    is the charge of atom N. Every charge would land on a different !
   !    atom and the embedding field would be wrong while still looking !
   !    entirely plausible.                                             !
   !                                                                    !
   !    Only a real permutation is refused. With MFCC off nothing is    !
   !    reordered, so the input order is the order used and the charges !
   !    map correctly; that case is allowed through.                    !
   !                                                                    !
   ! 2. Input geometry against pdb. With RESIDUEBASIS, inidivcon takes  !
   !    its coordinates from the pdb while the QM uses the geometry in  !
   !    the input file, and today only the RECORD COUNT is checked. Two !
   !    files that agree in length but differ in order fragment one     !
   !    structure and compute another, with nothing said.               !
   !--------------------------------------------------------------------!
   subroutine mm_embed_check_order(io, ierr)
      use quick_molspec_module, only: quick_molspec
      use quick_method_module, only: quick_method
      use quick_mfcc_module, only: mfcc_reordered
      use quick_files_module, only: PDBFileName, iPDBFile, baseinFileName
      use quick_constants_module, only: BOHRS_TO_A
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      ! Generous: pdb coordinates carry three decimals, so a faithful pair can
      ! still differ by 5e-4 A per component from rounding alone.
      double precision, parameter :: XYZ_TOL = 2.0d-2

      character(len=80) :: pdbline
      integer :: i, j, ios, nrec, nbad
      double precision :: pc(3), qc(3), dmax, d

      if (.not.quick_method%mmembed) return

      !-----------------------------------------------------------------
      ! 1. A reorder happened, so the charge list no longer matches.
      !-----------------------------------------------------------------
      if (mfcc_reordered) then
         call PrtErr(io,'MMEMBED requires an atom ordering QUICK can use as given.')
         write(io,'(a)')
         write(io,'(" The input geometry and pdb are not in the ordering divide and conquer")')
         write(io,'(" works in -- each heavy atom immediately followed by its own hydrogens --")')
         write(io,'(" so QUICK reordered the atoms internally.")')
         write(io,'(a)')
         write(io,'(" That reordering is harmless on its own: it leaves the total energy")')
         write(io,'(" unchanged. It is not harmless with MMEMBED, because ",a," is")') &
            trim(adjustl(baseinFileName))//'.mmchg'
         write(io,'(" positional -- line N carries the charge of atom N. After a permutation")')
         write(io,'(" every charge sits on a different atom, and the embedding field is wrong")')
         write(io,'(" in a way that still produces a converged, plausible-looking energy.")')
         write(io,'(a)')
         write(io,'(" QUICK refuses to reorder rather than silently invalidate your charges.")')
         write(io,'(a)')
         write(io,'(" To proceed:")')
         write(io,'("   1. Re-run this job with DNCFRAG (add MFCCFRAG for the MFCC files too).")')
         write(io,'("      It stops before the SCF and writes ",a)') &
            trim(adjustl(baseinFileName))//'_reordered.pdb'
         write(io,'("      together with the matching _reordered.xyz.")')
         write(io,'("   2. Build the geometry of your next input, and the MM charges, from")')
         write(io,'("      those reordered files -- both must come from the same ordering.")')
         write(io,'("   3. Run MMEMBED on that reordered geometry.")')
         write(io,'(a)')
         ierr = 51
         return
      endif

      !-----------------------------------------------------------------
      ! 2. RESIDUEBASIS reads coordinates from the pdb; check they are the
      !    same atoms, in the same order, as the input geometry.
      !-----------------------------------------------------------------
      if (quick_method%ifragbasis .ne. 2) return

      open(iPDBFile, file=PDBFileName, status='OLD', iostat=ios)
      if (ios /= 0) then
         call PrtErr(io,'MMEMBED could not open the pdb file to check atom ordering.')
         ierr = 51
         return
      endif

      nrec = 0
      nbad = 0
      dmax = 0.0d0
      do
         read(iPDBFile,'(a80)',iostat=ios) pdbline
         if (ios /= 0) exit
         if (pdbline(1:4).ne.'ATOM' .and. pdbline(1:6).ne.'HETATM') cycle
         nrec = nrec + 1
         if (nrec .gt. quick_molspec%natom) exit
         read(pdbline,'(30x,3f8.3)',iostat=ios) (pc(j), j=1,3)
         if (ios /= 0) then
            call PrtErr(io,'MMEMBED could not parse the coordinates of a pdb ATOM record.')
            write(io,'("   record ",i0,": ",a)') nrec, trim(pdbline)
            close(iPDBFile)
            ierr = 51
            return
         endif
         do j = 1, 3
            qc(j) = quick_molspec%xyz(j,nrec) * BOHRS_TO_A
         enddo
         d = max(abs(pc(1)-qc(1)), abs(pc(2)-qc(2)), abs(pc(3)-qc(3)))
         if (d .gt. dmax) dmax = d
         if (d .gt. XYZ_TOL) then
            nbad = nbad + 1
            if (nbad .le. 5) then
               write(io,'(" MMEMBED: atom ",i0," differs between the input geometry and the pdb:")') nrec
               write(io,'("   input ",3f12.4)') (qc(j), j=1,3)
               write(io,'("   pdb   ",3f12.4)') (pc(j), j=1,3)
            endif
         endif
      enddo
      close(iPDBFile)

      if (nbad .gt. 0) then
         call PrtErr(io,'MMEMBED requires the input geometry and the pdb to be the same atoms in the same order.')
         write(io,'(a)')
         write(io,'(" ",i0," of ",i0," atoms disagree by more than ",f6.3," A; worst ",f10.4," A.")') &
            nbad, quick_molspec%natom, XYZ_TOL, dmax
         write(io,'(" With RESIDUEBASIS the subsystems are built from the pdb coordinates while")')
         write(io,'(" the QM uses the geometry in the input file, so a mismatch here fragments")')
         write(io,'(" one structure and computes another. Only the record count is checked")')
         write(io,'(" otherwise, which is why this goes unnoticed without MMEMBED.")')
         write(io,'(a)')
         write(io,'(" Write both files from one source, in one ordering, and regenerate the MM")')
         write(io,'(" charges from that same ordering.")')
         write(io,'(a)')
         ierr = 51
         return
      endif

      write(io,'(" MMEMBED: atom ordering accepted -- no internal reordering was needed")')
      if (quick_method%ifragbasis .eq. 2) &
         write(io,'("          and the input geometry matches the pdb to ",f8.5," A.")') dmax

   end subroutine mm_embed_check_order


   !--------------------------------------------------------------------!
   ! Turn on the fragment restriction for fragment itt.                 !
   !--------------------------------------------------------------------!
   !--------------------------------------------------------------------!
   ! Build the covalent neighbour lists. Once per geometry.              !
   !                                                                    !
   ! O(natom^2) distance scan. Fine to tens of thousands of atoms and    !
   ! too slow beyond that -- it needs a cell list before this method is  !
   ! run at the 100k-atom target.                                        !
   !--------------------------------------------------------------------!
   subroutine mm_embed_build_bonds(io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_constants_module, only: BOHRS_TO_A
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: i, j, zi, zj, ialloc, nmax, ntot
      double precision :: d, dcut, ri, rj

      if (allocated(mm_bond_count))    deallocate(mm_bond_count)
      if (allocated(mm_bond_at)) deallocate(mm_bond_at)
      if (allocated(mm_qm_mask))   deallocate(mm_qm_mask)
      allocate(mm_bond_count(natom), mm_bond_at(natom,MM_MAXBOND), &
               mm_qm_mask(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      mm_bond_count = 0
      mm_bond_at = 0
      mm_qm_mask = .false.

      do i = 1, natom
         zi = quick_molspec%iattype(i)
         if (zi .lt. 0 .or. zi .gt. 36) zi = 0
         ri = MM_RCOV(zi)
         do j = i+1, natom
            zj = quick_molspec%iattype(j)
            if (zj .lt. 0 .or. zj .gt. 36) zj = 0
            rj = MM_RCOV(zj)
            dcut = MM_BOND_SCALE * (ri + rj)
            d = sqrt((quick_molspec%xyz(1,i)-quick_molspec%xyz(1,j))**2 &
                   + (quick_molspec%xyz(2,i)-quick_molspec%xyz(2,j))**2 &
                   + (quick_molspec%xyz(3,i)-quick_molspec%xyz(3,j))**2) * BOHRS_TO_A
            if (d .lt. dcut) then
               if (mm_bond_count(i) .lt. MM_MAXBOND) then
                  mm_bond_count(i) = mm_bond_count(i) + 1
                  mm_bond_at(i,mm_bond_count(i)) = j
               endif
               if (mm_bond_count(j) .lt. MM_MAXBOND) then
                  mm_bond_count(j) = mm_bond_count(j) + 1
                  mm_bond_at(j,mm_bond_count(j)) = i
               endif
            endif
         enddo
      enddo

      nmax = 0
      ntot = 0
      do i = 1, natom
         nmax = max(nmax, mm_bond_count(i))
         ntot = ntot + mm_bond_count(i)
      enddo
      write(io,'(" MMEMBED: covalent bonds for QM-region completion = ",i0, &
         &"  (max ",i0," per atom)")') ntot/2, nmax
      if (nmax .ge. MM_MAXBOND) &
         write(io,'(" MMEMBED: WARNING - an atom hit the ",i0, &
            &"-neighbour cap; bonds may be missing")') MM_MAXBOND

   end subroutine mm_embed_build_bonds


   !--------------------------------------------------------------------!
   ! Fill mm_qm_mask with fragment itt's QM region: its own subsystem,   !
   ! plus every atom covalently bonded to a subsystem atom, so that no   !
   ! covalent bond is cut by the integral boundary.                      !
   !                                                                    !
   ! The single definition of the QM region. Every consumer -- the ERI   !
   ! screen, the MM charge list and the one-electron substitution --     !
   ! calls this, because using three different sets is exactly how the   !
   ! double counting this method is prone to comes back.                 !
   !--------------------------------------------------------------------!
   subroutine mm_embed_qm_mask(itt, ierr)
      use quick_molspec_module, only: natom
      use quick_divcon_module, only: np, dcsub, dcsubn
      implicit none
      integer, intent(in) :: itt
      integer, intent(inout) :: ierr

      integer :: j, k, iat

      if (.not.allocated(mm_qm_mask)) then
         ierr = 54
         return
      endif
      if (itt .lt. 1 .or. itt .gt. np) then
         ierr = 54
         return
      endif

      ! Plain subsystem. The bond completion is applied to dcsub itself, in
      ! inidivcon, so by the time this runs the subsystem IS bond-complete and
      ! extending again here would widen it a second time.
      !
      ! Attempt 1 extended the region here instead and made the error 10-14x
      ! worse: an atom that is quantum for the integrals but absent from the
      ! energy sum contributes its full nuclear attraction and only half its
      ! electron repulsion. The QM region and the block the energy is summed
      ! over have to be the same set of atoms.
      mm_qm_mask = .false.
      do j = 1, dcsubn(itt)
         mm_qm_mask(dcsub(itt,j)) = .true.
      enddo

   end subroutine mm_embed_qm_mask

   !--------------------------------------------------------------------!
   ! Charge annihilation at the cut -- the MMANNIH diagnostic.          !
   !                                                                    !
   ! An MM monopole sitting ~1.5 A from the fragment's edge orbital is  !
   ! inside the charge-penetration region, where a point charge is not  !
   ! a fair description of anything and where it over-polarises the     !
   ! orbital it is nearest to. Standard QM/MM boundary practice deletes !
   ! that charge, optionally redistributing it outward so the total is  !
   ! conserved. mmannih= sets how many covalent shells out from the QM  !
   ! region are deleted (the Z1/Z2/Z3 family); MMREDIST turns the pure  !
   ! deletion into the RC (redistributed charge) scheme.                !
   !                                                                    !
   ! This is a DIAGNOSTIC, not a proposed method. It decides where the  !
   ! remaining MMSUBSYS error comes from:                               !
   !                                                                    !
   !   error moves appreciably -> the near-field monopole is a real     !
   !       part of the defect, and better electrostatics is worth doing !
   !   error barely moves      -> the defect is missing DENSITY across  !
   !       the cut, and only real basis functions there can touch it,   !
   !       i.e. MFCC-style capping                                      !
   !                                                                    !
   ! It is cheap precisely because it changes nothing structural: the   !
   ! MM field reaches the Hamiltonian in one place, the per-fragment    !
   ! charge swap in mm_embed_hcore.f90, so no basis function, index     !
   ! space or density-assembly rule is touched. See                     !
   ! DnC_MM_Coulomb/AI_Checkpoint/06_CAPPING_OPTION.md.                 !
   !                                                                    !
   ! Expects mm_qm_mask to hold fragment itt's QM region already, as    !
   ! mm_embed_qm_mask leaves it. qmm comes in holding this fragment's   !
   ! MM charges and goes out modified in place.                         !
   !--------------------------------------------------------------------!
   subroutine mm_embed_annihilate(itt, qmm, nkill, qmoved, ierr)
      use quick_molspec_module, only: natom
      use quick_method_module, only: quick_method
      use quick_divcon_module, only: np
      implicit none
      integer, intent(in) :: itt
      double precision, intent(inout) :: qmm(:)
      integer, intent(out) :: nkill
      double precision, intent(out) :: qmoved
      integer, intent(inout) :: ierr

      integer, allocatable :: shell(:)
      integer :: i, j, k, ish, nnb, nsurv, ialloc
      double precision :: qdead, qshare, leftover

      nkill = 0
      qmoved = 0.0d0
      if (quick_method%mmannih .le. 0) return

      if (itt .lt. 1 .or. itt .gt. np) then
         ierr = 58
         return
      endif
      if (.not.allocated(mm_bond_count) .or. .not.allocated(mm_bond_at) .or. &
          .not.allocated(mm_qm_mask)) then
         ierr = 58
         return
      endif

      allocate(shell(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif

      !-----------------------------------------------------------------
      ! shell(i): how many covalent bonds separate atom i from this
      ! fragment's QM region, counted outward from the cut. 0 is QM
      ! itself, -1 is further out than mmannih shells and so untouched.
      ! One shell per pass: the test reads shell == ish-1, and this pass
      ! only ever writes ish, so an atom marked here cannot seed another
      ! atom until the next pass.
      !-----------------------------------------------------------------
      shell = -1
      do i = 1, natom
         if (mm_qm_mask(i)) shell(i) = 0
      enddo

      do ish = 1, quick_method%mmannih
         do i = 1, natom
            if (shell(i) .ne. -1) cycle
            do k = 1, mm_bond_count(i)
               j = mm_bond_at(i,k)
               if (shell(j) .eq. ish-1) then
                  shell(i) = ish
                  exit
               endif
            enddo
         enddo
      enddo

      !-----------------------------------------------------------------
      ! Delete, and optionally push the deleted charge onto surviving MM
      ! neighbours. Only shell == -1 atoms ever receive charge, and they
      ! are never deleted, so no atom is read after being written.
      !-----------------------------------------------------------------
      qdead = 0.0d0
      leftover = 0.0d0
      do i = 1, natom
         if (shell(i) .lt. 1) cycle
         qdead = qdead + qmm(i)
         nkill = nkill + 1
         if (quick_method%mmredist) then
            nnb = 0
            do k = 1, mm_bond_count(i)
               if (shell(mm_bond_at(i,k)) .eq. -1) nnb = nnb + 1
            enddo
            if (nnb .gt. 0) then
               qshare = qmm(i) / dble(nnb)
               do k = 1, mm_bond_count(i)
                  j = mm_bond_at(i,k)
                  if (shell(j) .eq. -1) qmm(j) = qmm(j) + qshare
               enddo
            else
               ! Buried deletion with no surviving neighbour: hand it to
               ! the global sweep rather than silently dropping it.
               leftover = leftover + qmm(i)
            endif
         endif
         qmm(i) = 0.0d0
      enddo
      qmoved = qdead

      ! Whatever could not be placed locally is spread over every
      ! surviving MM atom, so MMREDIST conserves the total exactly.
      if (quick_method%mmredist .and. abs(leftover) .gt. 0.0d0) then
         nsurv = 0
         do i = 1, natom
            if (shell(i) .eq. -1) nsurv = nsurv + 1
         enddo
         if (nsurv .gt. 0) then
            qshare = leftover / dble(nsurv)
            do i = 1, natom
               if (shell(i) .eq. -1) qmm(i) = qmm(i) + qshare
            enddo
         endif
      endif

      deallocate(shell)

   end subroutine mm_embed_annihilate

   !--------------------------------------------------------------------!
   ! ROUTE (a), STEP 1: cap geometry for the DnC subsystem boundaries.  !
   !                                                                    !
   ! For each fragment, every covalent bond that crosses its boundary   !
   ! gets a hydrogen placed on the retained side, along the direction   !
   ! of the atom that was cut away, at the standard bond length for the !
   ! retained atom's element. This is the same construction MFCC uses   !
   ! (xyzchange / Nxyzchange / Sxyzchange in mfcc_start.f90), reused    !
   ! here against DnC subsystems instead of residues.                   !
   !                                                                    !
   ! GEOMETRY ONLY at this step. Nothing here reaches the basis, the    !
   ! integrals, the density or the energy; the caps are built, counted  !
   ! and reported so the placement can be inspected before any of the   !
   ! index-space work that uses them. See                               !
   ! DnC_MM_Coulomb/AI_Checkpoint/06_CAPPING_OPTION.md sections 4-5 for !
   ! why the index space, and not the geometry, is the hard part.       !
   !                                                                    !
   ! Why caps rather than a wider boundary: BONDCOMPLETE moves the cut  !
   ! outward, which grows the subsystem surface and so creates MORE     !
   ! crossings than it removes -- measured 1.3x worse. Capping leaves   !
   ! the crossing count alone and satisfies each one. The per-crossing  !
   ! error is ~-82 kcal/mol uncapped against ~+5 kcal/mol for a capped  !
   ! fragmentation, a factor of 16 (06_CAPPING_OPTION.md section 10).   !
   !--------------------------------------------------------------------!
   subroutine dnc_build_caps(io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_divcon_module, only: np, dcsub, dcsubn
      use quick_constants_module, only: BOHRS_TO_A
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, j, k, iat, jat, ncap, maxcap, ialloc
      integer :: ntot, nmin, nmax
      double precision :: rbond, d, scal

      if (.not.allocated(mm_bond_count) .or. .not.allocated(mm_bond_at) .or. &
          .not.allocated(mm_qm_mask)) then
         ierr = 59
         return
      endif

      !-----------------------------------------------------------------
      ! Pass 1: count the crossings, so the arrays are sized from the
      ! partition rather than from a guessed cap. A crossing is a bond
      ! from an atom inside the subsystem to an atom outside it; the
      ! same outside atom reached from two inside atoms is two
      ! crossings and gets two caps, because two bonds were cut.
      !-----------------------------------------------------------------
      if (allocated(dnc_cap_n)) deallocate(dnc_cap_n)
      allocate(dnc_cap_n(np), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      dnc_cap_n = 0

      maxcap = 0
      do itt = 1, np
         call mm_embed_qm_mask(itt, ierr)
         if (ierr /= 0) return
         ncap = 0
         do j = 1, dcsubn(itt)
            iat = dcsub(itt,j)
            do k = 1, mm_bond_count(iat)
               if (.not.mm_qm_mask(mm_bond_at(iat,k))) ncap = ncap + 1
            enddo
         enddo
         dnc_cap_n(itt) = ncap
         maxcap = max(maxcap, ncap)
      enddo

      if (allocated(dnc_cap_anchor))  deallocate(dnc_cap_anchor)
      if (allocated(dnc_cap_removed)) deallocate(dnc_cap_removed)
      if (allocated(dnc_cap_xyz))     deallocate(dnc_cap_xyz)
      allocate(dnc_cap_anchor(np,max(maxcap,1)), &
               dnc_cap_removed(np,max(maxcap,1)), &
               dnc_cap_xyz(3,max(maxcap,1),np), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      dnc_cap_anchor = 0
      dnc_cap_removed = 0
      dnc_cap_xyz = 0.0d0

      !-----------------------------------------------------------------
      ! Pass 2: place them. xyz is in Bohr, the bond lengths below are
      ! the Angstrom values MFCC uses, so the length is converted and
      ! not the coordinates.
      !-----------------------------------------------------------------
      do itt = 1, np
         call mm_embed_qm_mask(itt, ierr)
         if (ierr /= 0) return
         ncap = 0
         do j = 1, dcsubn(itt)
            iat = dcsub(itt,j)
            do k = 1, mm_bond_count(iat)
               jat = mm_bond_at(iat,k)
               if (mm_qm_mask(jat)) cycle
               ncap = ncap + 1

               ! Standard bond length for the RETAINED atom's element.
               select case (quick_molspec%iattype(iat))
               case (6)
                  rbond = 1.09d0      ! C-H, as MFCC's xyzchange
               case (7)
                  rbond = 1.01d0      ! N-H, as Nxyzchange
               case (8)
                  rbond = 0.96d0      ! O-H
               case (16)
                  rbond = 1.34d0      ! S-H, as Sxyzchange
               case default
                  rbond = 1.09d0
               end select

               d = sqrt((quick_molspec%xyz(1,jat)-quick_molspec%xyz(1,iat))**2 &
                      + (quick_molspec%xyz(2,jat)-quick_molspec%xyz(2,iat))**2 &
                      + (quick_molspec%xyz(3,jat)-quick_molspec%xyz(3,iat))**2)
               if (d .le. 0.0d0) then
                  ierr = 59
                  return
               endif
               ! rbond/BOHRS_TO_A is the target separation in Bohr.
               scal = (rbond/BOHRS_TO_A) / d

               dnc_cap_anchor(itt,ncap)  = iat
               dnc_cap_removed(itt,ncap) = jat
               dnc_cap_xyz(1:3,ncap,itt) = quick_molspec%xyz(1:3,iat) &
                  + scal * (quick_molspec%xyz(1:3,jat)-quick_molspec%xyz(1:3,iat))
            enddo
         enddo
      enddo

      ntot = 0
      nmin = huge(1)
      nmax = 0
      do itt = 1, np
         ntot = ntot + dnc_cap_n(itt)
         nmin = min(nmin, dnc_cap_n(itt))
         nmax = max(nmax, dnc_cap_n(itt))
      enddo
      dnc_ncap_tot = ntot

      write(io,'(a)')
      write(io,'(" ======= DnC SUBSYSTEM CAPS (geometry only) =======")')
      write(io,'("  fragments                   = ",i0)') np
      write(io,'("  bonds crossing a boundary   = ",i0)') ntot
      write(io,'("  per fragment                = ",i0," to ",i0,", mean ",f8.2)') &
         nmin, nmax, dble(ntot)/dble(max(np,1))
      write(io,'("  cap hydrogens placed        = ",i0)') ntot
      if (ntot .eq. 0) then
         write(io,'("  No covalent bond crosses any subsystem boundary, so there is")')
         write(io,'("  nothing to cap. Either the partition is one fragment, or the")')
         write(io,'("  bond lists are empty -- check the bond count above.")')
      else
         write(io,'("  Not yet used: the caps carry no basis functions at this step,")')
         write(io,'("  so the energy is unchanged. Placement follows MFCC''s own")')
         write(io,'("  construction (C-H 1.09, N-H 1.01, O-H 0.96, S-H 1.34 A).")')
      endif
      write(io,'(" ==================================================")')
      write(io,'(a)')

   end subroutine dnc_build_caps


   subroutine mm_embed_set_frag(itt, ierr)
      use quick_divcon_module, only: np, dcsub, dcsubn, kshells, kshellf
      use quick_basis_module, only: jshell
      use quick_molspec_module, only: natom
      implicit none
      integer, intent(in) :: itt
      integer, intent(inout) :: ierr
      integer :: j, k, iat, ialloc

      if (.not.allocated(mm_shell_in_frag)) then
         allocate(mm_shell_in_frag(jshell), stat=ialloc)
         if (ialloc /= 0) then
            ierr = 34
            return
         endif
      endif

      if (itt .lt. 1 .or. itt .gt. np) then
         ierr = 54
         return
      endif

      call mm_embed_qm_mask(itt, ierr)
      if (ierr /= 0) return

      mm_shell_in_frag = .false.
      do iat = 1, natom
         if (mm_qm_mask(iat)) then
            do k = kshells(iat), kshellf(iat)
               mm_shell_in_frag(k) = .true.
            enddo
         endif
      enddo

      mm_active_frag = itt

   end subroutine mm_embed_set_frag


   subroutine mm_embed_clear_frag()
      implicit none
      mm_active_frag = 0
   end subroutine mm_embed_clear_frag


   !--------------------------------------------------------------------!
   ! Build the atom -> fragment map and the membership bitmap. Once per  !
   ! geometry, after dcsub is final.                                     !
   !--------------------------------------------------------------------!
   subroutine mm_embed_build_pairmap(io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_divcon_module, only: np, dcsub, dcsubn
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, j, iat, ialloc, nmax

      if (allocated(mm_atom_frag_n)) deallocate(mm_atom_frag_n)
      if (allocated(mm_atom_frag))   deallocate(mm_atom_frag)
      if (allocated(mm_frag_has))    deallocate(mm_frag_has)
      if (allocated(mm_flip))        deallocate(mm_flip)
      if (allocated(mm_chg_nuc))     deallocate(mm_chg_nuc)

      allocate(mm_atom_frag_n(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      mm_atom_frag_n = 0
      do itt = 1, np
         do j = 1, dcsubn(itt)
            iat = dcsub(itt,j)
            mm_atom_frag_n(iat) = mm_atom_frag_n(iat) + 1
         enddo
      enddo
      mm_atom_frag_max = maxval(mm_atom_frag_n)

      allocate(mm_atom_frag(natom,mm_atom_frag_max), mm_frag_has(np,natom), &
               mm_flip(natom), mm_chg_nuc(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      mm_atom_frag = 0
      mm_frag_has = .false.
      mm_atom_frag_n = 0
      do itt = 1, np
         do j = 1, dcsubn(itt)
            iat = dcsub(itt,j)
            mm_atom_frag_n(iat) = mm_atom_frag_n(iat) + 1
            mm_atom_frag(iat,mm_atom_frag_n(iat)) = itt
            mm_frag_has(itt,iat) = .true.
         enddo
      enddo
      mm_chg_nuc(1:natom) = quick_molspec%chg(1:natom)
      mm_nflip = 0

      nmax = mm_atom_frag_max
      write(io,'(" MMEMBED/MMPAIR: atom-fragment map built, max ",i0, &
         &" fragments per atom, membership bitmap ",f8.3," GB")') &
         nmax, dble(np)*dble(natom)/(1024.0d0**3)
      call flush(io)

   end subroutine mm_embed_build_pairmap


   !--------------------------------------------------------------------!
   ! Do atoms A and B share a fragment, and if so which? Returns the    !
   ! count; flist must hold at least mm_atom_frag_max entries.          !
   !--------------------------------------------------------------------!
   subroutine mm_pair_common_frag(ia, ib, flist, nf)
      implicit none
      integer, intent(in) :: ia, ib
      integer, intent(out) :: flist(:)
      integer, intent(out) :: nf
      integer :: k, itt

      nf = 0
      if (.not.allocated(mm_atom_frag_n)) return
      do k = 1, mm_atom_frag_n(ia)
         itt = mm_atom_frag(ia,k)
         if (mm_frag_has(itt,ib)) then
            nf = nf + 1
            flist(nf) = itt
         endif
      enddo

   end subroutine mm_pair_common_frag


   !--------------------------------------------------------------------!
   ! Do all four atoms of a quartet share one fragment?                 !
   !                                                                    !
   ! Walks the fragments of the first atom, which is bounded by          !
   ! mm_atom_frag_max (13-28 in practice), and tests the other three     !
   ! against the bitmap. This is the MMPAIR integral screen.             !
   !--------------------------------------------------------------------!
   logical function mm_quartet_shares_frag(ia, ib, ic, id) result(ok)
      implicit none
      integer, intent(in) :: ia, ib, ic, id
      integer :: k, itt

      ok = .false.
      if (.not.allocated(mm_atom_frag_n)) return
      do k = 1, mm_atom_frag_n(ia)
         itt = mm_atom_frag(ia,k)
         if (mm_frag_has(itt,ib) .and. mm_frag_has(itt,ic) &
             .and. mm_frag_has(itt,id)) then
            ok = .true.
            return
         endif
      enddo

   end function mm_quartet_shares_frag


   !--------------------------------------------------------------------!
   ! Set quick_molspec%chg for the pair (ia,ib): nuclear charges on      !
   ! F(ia,ib), MM charges everywhere else. Only the atoms of F are       !
   ! written, and mm_flip records them so the next call can undo it.     !
   !--------------------------------------------------------------------!
   !--------------------------------------------------------------------!
   ! Put chg into the baseline the per-pair flip assumes: MM charges      !
   ! everywhere. Must be called once before the shell-pair loop.          !
   !                                                                    !
   ! mm_pair_set_charges only writes an atom when its current charge      !
   ! differs from the nuclear one, and undoes a flip by writing the MM    !
   ! charge back. Both rely on MM being the resting state. Without this   !
   ! call chg stays nuclear, every flip is a no-op, and the run silently  !
   ! becomes "truncated integrals with bare nuclei" -- which is the       !
   ! naked-nuclei case, wrong by hundreds of Hartree.                     !
   !--------------------------------------------------------------------!
   subroutine mm_pair_begin()
      use quick_molspec_module, only: quick_molspec, natom
      implicit none
      if (.not.allocated(mm_atom_chg)) return
      quick_molspec%chg(1:natom) = mm_atom_chg(1:natom)
      mm_nflip = 0
      mm_flip_total = 0
   end subroutine mm_pair_begin


   subroutine mm_pair_set_charges(ia, ib)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_divcon_module, only: dcsub, dcsubn
      implicit none
      integer, intent(in) :: ia, ib
      integer :: k, j, itt, iat, nf
      integer :: flist(mm_atom_frag_max)

      ! undo the previous pair
      do k = 1, mm_nflip
         quick_molspec%chg(mm_flip(k)) = mm_atom_chg(mm_flip(k))
      enddo
      mm_nflip = 0

      if (mm_dist_active) then
         ! QM(A,B) = atoms within R of BOTH, i.e. the intersection -- exactly
         ! the set for which (mu nu | i i) survives the mutual-distance screen.
         ! If A and B are themselves further apart than R the region is empty
         ! and the pair is fully embedded, which is consistent: no quartet on
         ! that pair survives either.
         if (d2pair(ia,ib) .le. mm_rcut2) then
            call flip(ia)
            call flip(ib)
            do k = 1, mm_dist_n(ia)
               iat = mm_dist_at(ia,k)
               if (d2pair(iat,ib) .le. mm_rcut2) call flip(iat)
            enddo
         endif
      else
         call mm_pair_common_frag(ia, ib, flist, nf)
         do k = 1, nf
            itt = flist(k)
            do j = 1, dcsubn(itt)
               call flip(dcsub(itt,j))
            enddo
         enddo
      endif

   contains

      double precision function d2pair(m,n)
         integer, intent(in) :: m, n
         d2pair = (quick_molspec%xyz(1,m)-quick_molspec%xyz(1,n))**2 &
                + (quick_molspec%xyz(2,m)-quick_molspec%xyz(2,n))**2 &
                + (quick_molspec%xyz(3,m)-quick_molspec%xyz(3,n))**2
      end function d2pair

      subroutine flip(iat)
         integer, intent(in) :: iat
         if (quick_molspec%chg(iat) /= mm_chg_nuc(iat)) then
            quick_molspec%chg(iat) = mm_chg_nuc(iat)
            mm_nflip = mm_nflip + 1
            mm_flip(mm_nflip) = iat
            mm_flip_total = mm_flip_total + 1
         endif
      end subroutine flip

   end subroutine mm_pair_set_charges


   subroutine mm_pair_restore_charges(io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr
      integer :: i
      logical :: differ

      if (.not.allocated(mm_chg_nuc)) return

      differ = .false.
      do i = 1, natom
         if (mm_atom_chg(i) /= mm_chg_nuc(i)) then
            differ = .true.
            exit
         endif
      enddo
      if (differ .and. mm_flip_total .eq. 0) then
         write(io,'(" MMEMBED: the MM charges differ from the nuclear charges, but no atom was")')
         write(io,'("          ever switched to a nuclear charge during the one-electron pass.")')
         write(io,'("          The charge baseline is wrong and this run used bare nuclei.")')
         ierr = 57
         return
      endif

      quick_molspec%chg(1:natom) = mm_chg_nuc(1:natom)
      mm_nflip = 0
   end subroutine mm_pair_restore_charges


   !--------------------------------------------------------------------!
   ! Neighbour lists within R, so the per-pair QM set is a lookup rather !
   ! than a natom distance scan. Built once per geometry with a uniform  !
   ! cell list; the two-pass count avoids guessing the list width.       !
   !--------------------------------------------------------------------!
   subroutine mm_embed_build_distmap(rcut_ang, io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_constants_module, only: A_TO_BOHRS
      implicit none
      double precision, intent(in) :: rcut_ang
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: i, j, ialloc, nmax, pass
      double precision :: r2, d2

      if (rcut_ang .le. 0.0d0) then
         ierr = 56
         return
      endif
      r2 = (rcut_ang * A_TO_BOHRS)**2
      mm_rcut2 = r2

      if (allocated(mm_dist_n))  deallocate(mm_dist_n)
      if (allocated(mm_dist_at)) deallocate(mm_dist_at)
      allocate(mm_dist_n(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif

      ! O(natom^2). Acceptable to tens of thousands of atoms; needs a cell
      ! list beyond that, like the covalent scan in mm_embed_build_bonds.
      do pass = 1, 2
         mm_dist_n = 0
         do i = 1, natom
            do j = 1, natom
               if (i .eq. j) cycle
               d2 = (quick_molspec%xyz(1,i)-quick_molspec%xyz(1,j))**2 &
                  + (quick_molspec%xyz(2,i)-quick_molspec%xyz(2,j))**2 &
                  + (quick_molspec%xyz(3,i)-quick_molspec%xyz(3,j))**2
               if (d2 .le. r2) then
                  mm_dist_n(i) = mm_dist_n(i) + 1
                  if (pass .eq. 2) mm_dist_at(i,mm_dist_n(i)) = j
               endif
            enddo
         enddo
         if (pass .eq. 1) then
            nmax = max(maxval(mm_dist_n),1)
            allocate(mm_dist_at(natom,nmax), stat=ialloc)
            if (ialloc /= 0) then
               ierr = 34
               return
            endif
            mm_dist_at = 0
         endif
      enddo

      write(io,'(" MMEMBED/distance: R =",f7.2," A, neighbours per atom ",i0, &
         &" .. ",i0," (mean ",f8.1,"), list ",f8.3," GB")') &
         rcut_ang, minval(mm_dist_n), maxval(mm_dist_n), &
         dble(sum(mm_dist_n))/dble(max(natom,1)), &
         dble(natom)*dble(size(mm_dist_at,2))*4.0d0/(1024.0d0**3)
      call flush(io)

   end subroutine mm_embed_build_distmap


   !--------------------------------------------------------------------!
   ! Quartet screen: do the bra and ket distributions come within R?     !
   ! Minimum over the four cross distances, so a quartet survives when   !
   ! any atom of the bra is within R of any atom of the ket.             !
   !--------------------------------------------------------------------!
   logical function mm_quartet_within_R(ia, ib, ic, id) result(ok)
      use quick_molspec_module, only: quick_molspec
      implicit none
      integer, intent(in) :: ia, ib, ic, id
      ! ALL SIX pairwise distances, not the minimum cross distance.
      !
      ! The criterion is not free: it has to make the set of atoms whose
      ! electrons are retained identical to the set whose nuclei Hcore keeps.
      ! Writing QM(A,B) for the quantum region of pair (A,B),
      !
      !   i in QM(A,B)  must mean exactly  (mu nu | i i) is retained
      !
      ! With a mutual-distance screen that reads "A, B and i all within R of
      ! each other", so QM(A,B) is the INTERSECTION of the two neighbour
      ! lists. A minimum-cross-distance screen instead retains integrals in
      ! which one ket atom lies inside R and its partner far outside, so those
      ! outside electrons contribute repulsion while their nuclei have already
      ! been replaced by small MM charges -- the outside electrons get counted
      ! twice. That is what the +399 Ha measurement was.
      ok = (d2at(ia,ib) .le. mm_rcut2) .and. (d2at(ia,ic) .le. mm_rcut2) .and. &
           (d2at(ia,id) .le. mm_rcut2) .and. (d2at(ib,ic) .le. mm_rcut2) .and. &
           (d2at(ib,id) .le. mm_rcut2) .and. (d2at(ic,id) .le. mm_rcut2)
   contains
      double precision function d2at(m,n)
         integer, intent(in) :: m, n
         d2at = (quick_molspec%xyz(1,m)-quick_molspec%xyz(1,n))**2 &
              + (quick_molspec%xyz(2,m)-quick_molspec%xyz(2,n))**2 &
              + (quick_molspec%xyz(3,m)-quick_molspec%xyz(3,n))**2
      end function d2at
   end function mm_quartet_within_R


   subroutine mm_embed_free()
      implicit none

      if (allocated(mm_atom_chg)) deallocate(mm_atom_chg)
      if (allocated(mm_list_xyz)) deallocate(mm_list_xyz)
      if (allocated(mm_list_chg)) deallocate(mm_list_chg)
      if (allocated(mm_in_qm))    deallocate(mm_in_qm)
      if (allocated(mm_shell_in_frag)) deallocate(mm_shell_in_frag)
      ! NOT the bond lists or mm_qm_mask. They are geometry-level state built
      ! by mm_embed_build_bonds during the partition, and mm_embed_read calls
      ! this routine on entry -- freeing them here meant reading the charge
      ! file destroyed the bond completion that had already been applied.
      ! mm_embed_build_bonds reallocates them itself, so nothing leaks.
      mm_active_frag = 0
      mm_list_n = 0
      mm_embed_ready = .false.

   end subroutine mm_embed_free


end module quick_mm_embed_module
