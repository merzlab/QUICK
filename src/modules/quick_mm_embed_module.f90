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
   public :: dnc_build_cap_basis_map, ndcbas, dcbas_glo, dcbas_cap, nbf_cap
   public :: dnc_build_submols, dnc_sub_nat, dnc_sub_z, dnc_sub_glo, dnc_sub_xyz
   public :: dnc_cap_ref_at
   public :: dnc_frag_basis_enter, dnc_frag_basis_exit, dnc_check_frag_basis
   public :: dnc_frag_overlap, dnc_check_frag_overlap
   public :: dnc_frag_hcore, dnc_fill_capped_overlap, dnc_report_cap_electrons
   public :: dnc_cap_in_operator, dnc_cap_z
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

   ! ROUTE (a) step 2: extended per-fragment basis index space.
   integer :: nbf_cap = 0                       ! basis functions per cap H
   integer, allocatable :: ndcbas(:)            ! np, nbasisdc(k) + cap functions
   integer, allocatable :: dcbas_glo(:,:)       ! np x ndcbas_max, global index or 0
   integer, allocatable :: dcbas_cap(:,:)       ! np x ndcbas_max, cap index or 0

   ! ROUTE (a) step 2b: the capped sub-molecule of each fragment.
   integer, allocatable :: dnc_sub_nat(:)       ! np, atoms incl. caps
   integer, allocatable :: dnc_sub_z(:,:)       ! np x natmax, atomic number
   integer, allocatable :: dnc_sub_glo(:,:)     ! np x natmax, global atom or 0
   double precision, allocatable :: dnc_sub_xyz(:,:,:) ! 3 x natmax x np, Bohr
   integer :: dnc_cap_ref_at = 0                ! global H whose basis a cap copies

   ! Step 4: are the caps allowed into the fragment OPERATOR, or only into
   ! the geometry and the basis? .false. is step 4a, whose whole purpose is
   ! to be checkable: with the caps out of the basis, the fragment basis
   ! holds exactly the shells the MMSUBSYS screen keeps, so the
   ! fragment-basis operator build must reproduce the global-index one bit
   ! for bit. Turning this on is step 4b, after which there is no reference
   ! to compare against, because the number IS the measurement.
   logical :: dnc_cap_in_operator = .false.

   ! Nuclear charge carried by a cap hydrogen (DNCCAPZ). 1.0 is a real
   ! hydrogen; 0.0 makes the caps ghost atoms, basis functions with no
   ! nucleus. Mirrored from quick_method in inidivcon.
   double precision :: dnc_cap_z = 1.0d0

   ! Step 4b scratch for dnc_frag_hcore: the outside-atom MM charge list it
   ! hands to attrashell as external point charges. Allocated once at g_natom
   ! and reused, because it is rebuilt for every fragment of every SCF cycle.
   logical, allocatable, private :: h_inside(:)
   double precision, allocatable, private :: h_extxyz(:,:), h_extchg(:)

   !--------------------------------------------------------------------!
   ! ROUTE (a) step 2c: the saved GLOBAL basis.                         !
   !                                                                    !
   ! A fragment basis is installed by letting readbasis overwrite the    !
   ! global quick_basis arrays in place and then putting the global      !
   ! contents back. That is only safe because every fragment is smaller  !
   ! than the whole molecule, so the arrays never need to grow -- the    !
   ! allocate_quick_basis guards are all ".not. allocated", meaning a    !
   ! fragment larger than the global basis would be written into         !
   ! undersized arrays rather than reallocated ones. The size guard in   !
   ! dnc_frag_basis_enter is therefore not a nicety; it is what makes    !
   ! the whole mechanism memory-safe, and it is checked BEFORE readbasis !
   ! runs, from sizes this module predicts itself.                       !
   !--------------------------------------------------------------------!
   ! Saved on EVERY enter, not once. The global state is not a constant:
   ! Ycutoff and cutmatrix are allocated by readbasis but only FILLED by
   ! schwarzoff, which main calls after inidivcon. A snapshot taken at
   ! inidivcon time therefore holds unfilled screens, and restoring it at a
   ! later call site writes zeros over the real ones -- after which the
   ! Schwarz test rejects every shell quartet and each fragment converges its
   ! bare one-electron Hamiltonian. That cost a wrong energy
   ! (-3997.41 against -1299.50 on gly6) and was caught only by the
   ! bit-identical-energy check, not by the step 2c gate, which passed
   ! because at inidivcon time it saved zeros and restored zeros. Save at
   ! enter, restore at exit, and the question of what is live when cannot
   ! arise.
   logical, private :: dnc_glob_saved = .false.
   logical, private :: dnc_in_frag = .false.
   integer, private :: g_nbasis = 0, g_nshell = 0, g_nprim = 0
   integer, private :: g_jshell = 0, g_jbasis = 0, g_maxcontract = 0
   integer, private :: g_natom = 0, g_nelec = 0, g_nelecb = 0
   integer, private :: g_molchg = 0, g_imult = 1
   integer, allocatable, private :: g_kstart(:), g_katom(:), g_ktype(:), g_kprim(:)
   integer, allocatable, private :: g_qnumber(:), g_qstart(:), g_qfinal(:), g_ksumtype(:)
   double precision, allocatable, private :: g_gcexpomin(:)
   integer, allocatable, private :: g_qsbasis(:,:), g_qfbasis(:,:)
   integer, allocatable, private :: g_ncenter(:), g_klmn(:,:)
   double precision, allocatable, private :: g_cons(:)
   double precision, allocatable, private :: g_gcexpo(:,:), g_gccoeff(:,:), g_unnorm(:,:)
   integer, allocatable, private :: g_fbf(:), g_lbf(:), g_fsbf(:), g_lsbf(:)
   integer, allocatable, private :: g_ncontract(:), g_itype(:,:)
   double precision, allocatable, private :: g_aexp(:,:), g_dcoeff(:,:)
   double precision, allocatable, private :: g_ycutoff(:,:), g_cutmatrix(:,:)
   integer, allocatable, private :: g_iattype(:)
   double precision, allocatable, private :: g_xyz(:,:), g_chg(:)
   ! Shells and primitives carried by each global atom. All atoms of one
   ! element carry the same shells, so these also give a cap hydrogen's
   ! counts, through dnc_cap_ref_at.
   integer, allocatable, private :: g_nsh_at(:), g_npr_at(:)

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

   !--------------------------------------------------------------------!
   ! ROUTE (a), STEP 2: the extended per-fragment basis index space.    !
   !                                                                    !
   ! Caps are kept OUT of the global basis entirely. Each fragment gets !
   ! a local index space that runs over its real basis functions first, !
   ! in exactly the order the existing DnC code defines, and then its   !
   ! own cap functions appended after them:                             !
   !                                                                    !
   !   local 1 .. nbasisdc(k)          real, map to a global index      !
   !   local nbasisdc(k)+1 .. ndcbas(k) cap, map to NOTHING global      !
   !                                                                    !
   ! Appending rather than interleaving is the whole point of the        !
   ! design. The existing local numbering is the Kstart walk -- atoms   !
   ! in dcsub order, and within each atom its global basis functions in !
   ! order (dnc_scf.f90:1180, inidivcon.f90:1358). Appending leaves     !
   ! every one of those indices unchanged, so every existing loop that  !
   ! runs 1..nbasisdc(k) still addresses exactly the real functions and !
   ! the gather back to the global density simply never reads the cap   !
   ! block. Nothing downstream has to learn about caps in order to stay !
   ! correct.                                                           !
   !                                                                    !
   ! What this does NOT solve is the electron count: a fragment's       !
   ! occupied orbitals will spread onto its cap functions once those    !
   ! functions carry basis, so the trace over the real block comes out  !
   ! short. That is step 3, and it has a mandatory gate -- see          !
   ! 06_CAPPING_OPTION.md section 11.                                   !
   !                                                                    !
   ! INDEX SPACE ONLY at this step. The cap functions have no basis     !
   ! data yet, nothing computes an integral over them, and every energy !
   ! is unchanged. The one visible effect is NNmax, which grows to      !
   ! cover the extended size so the per-fragment arrays are big enough  !
   ! for what step 3 will put in them.                                 !
   !--------------------------------------------------------------------!
   subroutine dnc_build_cap_basis_map(io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_basis_module, only: quick_basis, nbasis
      use quick_divcon_module, only: np, dcsub, dcsubn, nbasisdc, NNmax
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, jtt, j, k, iat, ih, kstart, loc, ialloc
      integer :: nbfcap_frag, ndcbas_max, nnmax_real
      double precision :: grow

      if (.not.allocated(dnc_cap_n)) then
         ierr = 59
         return
      endif

      !-----------------------------------------------------------------
      ! How many basis functions does a cap hydrogen carry? Read it off
      ! a hydrogen the molecule already has, rather than re-reading the
      ! basis file: that makes the cap's basis identical to every other
      ! hydrogen's by construction, which is what we want, and it needs
      ! no new state. Every peptide has hydrogens; if this one does not,
      ! refuse rather than guess a size.
      !-----------------------------------------------------------------
      ih = 0
      do iat = 1, natom
         if (quick_molspec%iattype(iat) .eq. 1) then
            ih = iat
            exit
         endif
      enddo
      if (ih .eq. 0) then
         write(io,'(" DNCCAP: the system contains no hydrogen, so the basis for a cap")')
         write(io,'(" hydrogen cannot be taken from an existing atom. Capping needs a")')
         write(io,'(" hydrogen basis to copy.")')
         ierr = 59
         return
      endif
      nbf_cap = quick_basis%last_basis_function(ih) &
              - quick_basis%first_basis_function(ih) + 1
      if (nbf_cap .le. 0) then
         ierr = 59
         return
      endif
      ! Step 2c needs the same reference atom to count a cap's shells and
      ! primitives, and to check a cap's basis data against a real
      ! hydrogen's. Kept rather than re-derived, so the two steps cannot
      ! disagree about which hydrogen a cap is a copy of.
      dnc_cap_ref_at = ih

      !-----------------------------------------------------------------
      ! Sizes, then the map.
      !-----------------------------------------------------------------
      if (allocated(ndcbas)) deallocate(ndcbas)
      allocate(ndcbas(np), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif

      ndcbas_max = 0
      nnmax_real = 0
      do itt = 1, np
         ndcbas(itt) = nbasisdc(itt) + dnc_cap_n(itt)*nbf_cap
         ndcbas_max = max(ndcbas_max, ndcbas(itt))
         nnmax_real = max(nnmax_real, nbasisdc(itt))
      enddo

      if (allocated(dcbas_glo)) deallocate(dcbas_glo)
      if (allocated(dcbas_cap)) deallocate(dcbas_cap)
      allocate(dcbas_glo(np,max(ndcbas_max,1)), &
               dcbas_cap(np,max(ndcbas_max,1)), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      dcbas_glo = 0
      dcbas_cap = 0

      do itt = 1, np
         ! Real functions, in the Kstart order the rest of DnC assumes.
         kstart = 0
         do jtt = 1, dcsubn(itt)
            iat = dcsub(itt,jtt)
            do j = quick_basis%first_basis_function(iat), &
                   quick_basis%last_basis_function(iat)
               loc = kstart + j - quick_basis%first_basis_function(iat) + 1
               dcbas_glo(itt,loc) = j
            enddo
            kstart = kstart + quick_basis%last_basis_function(iat) &
                            - quick_basis%first_basis_function(iat) + 1
         enddo
         if (kstart .ne. nbasisdc(itt)) then
            ! The walk must land exactly on nbasisdc, or this map and the
            ! rest of DnC disagree about what a local index means.
            write(io,'(" DNCCAP: fragment ",i0," local index walk ended at ",i0, &
               &" but nbasisdc is ",i0,".")') itt, kstart, nbasisdc(itt)
            ierr = 59
            return
         endif

         ! Cap functions, appended. dcbas_glo stays 0 for these: there is
         ! no global index, which is the point.
         do k = 1, dnc_cap_n(itt)
            do j = 1, nbf_cap
               loc = nbasisdc(itt) + (k-1)*nbf_cap + j
               dcbas_cap(itt,loc) = k
            enddo
         enddo
      enddo

      ! Grow NNmax so the per-fragment arrays cover the extended space.
      NNmax = max(NNmax, ndcbas_max)

      grow = 1.0d0
      if (nnmax_real .gt. 0) grow = (dble(ndcbas_max)/dble(nnmax_real))**2

      write(io,'(a)')
      write(io,'(" ======= DnC CAP BASIS INDEX SPACE (map only) =======")')
      write(io,'("  basis functions per cap hydrogen = ",i0," (copied from atom ",i0,")")') &
         nbf_cap, ih
      write(io,'("  cap functions over all fragments = ",i0)') dnc_ncap_tot*nbf_cap
      write(io,'("  largest fragment, real functions = ",i0)') nnmax_real
      write(io,'("  largest fragment, with caps      = ",i0)') ndcbas_max
      write(io,'("  NNmax raised to                  = ",i0)') NNmax
      write(io,'("  per-fragment array growth factor = ",f8.3," (NNmax squared)")') grow
      write(io,'("  Caps are appended after each fragment''s real functions and are")')
      write(io,'("  absent from the global basis, so existing loops over 1..nbasisdc")')
      write(io,'("  still address exactly the real functions. No basis data on the caps")')
      write(io,'("  yet: every energy is unchanged at this step.")')
      write(io,'(" ====================================================")')
      write(io,'(a)')

   end subroutine dnc_build_cap_basis_map

   !--------------------------------------------------------------------!
   ! ROUTE (a), STEP 2b: the capped sub-molecule of each fragment.      !
   !                                                                    !
   ! Option 1 was chosen for the basis: each fragment gets its OWN      !
   ! basis, built over its own atoms, rather than cap shells being      !
   ! spliced into the global shell arrays. A per-fragment basis needs a !
   ! per-fragment ATOM list, because a shell's centre is addressed      !
   ! through katom and then xyz -- there is no way to give a shell a    !
   ! centre that is not an atom. That is what this routine builds.      !
   !                                                                    !
   ! Atom order matters and is fixed here: the fragment's real atoms in !
   ! dcsub order first, then its caps. Real atoms first and in dcsub    !
   ! order is what makes the basis-function order agree with            !
   ! dnc_build_cap_basis_map, and so with the Kstart walk the rest of   !
   ! DnC uses.                                                          !
   !                                                                    !
   ! ATOM LISTS ONLY at this step. No basis is built, no integral is    !
   ! computed, no energy changes.                                       !
   !--------------------------------------------------------------------!
   subroutine dnc_build_submols(io, ierr)
      use quick_molspec_module, only: quick_molspec, natom
      use quick_divcon_module, only: np, dcsub, dcsubn, nbasisdc
      use quick_constants_module, only: BOHRS_TO_A
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, jtt, k, a, iat, ialloc
      integer :: natmax, nattot, nodd, nelec_capped, nelmin, nelmax
      double precision :: d, dmin, dmax

      if (.not.allocated(dnc_cap_n) .or. .not.allocated(dnc_cap_xyz)) then
         ierr = 59
         return
      endif

      if (allocated(dnc_sub_nat)) deallocate(dnc_sub_nat)
      allocate(dnc_sub_nat(np), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif

      natmax = 0
      nattot = 0
      do itt = 1, np
         dnc_sub_nat(itt) = dcsubn(itt) + dnc_cap_n(itt)
         natmax = max(natmax, dnc_sub_nat(itt))
         nattot = nattot + dnc_sub_nat(itt)
      enddo

      if (allocated(dnc_sub_z))   deallocate(dnc_sub_z)
      if (allocated(dnc_sub_glo)) deallocate(dnc_sub_glo)
      if (allocated(dnc_sub_xyz)) deallocate(dnc_sub_xyz)
      allocate(dnc_sub_z(np,max(natmax,1)), &
               dnc_sub_glo(np,max(natmax,1)), &
               dnc_sub_xyz(3,max(natmax,1),np), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      dnc_sub_z = 0
      dnc_sub_glo = 0
      dnc_sub_xyz = 0.0d0

      nodd = 0
      nelmin = huge(1)
      nelmax = 0
      dmin = huge(1.0d0)
      dmax = 0.0d0

      do itt = 1, np
         a = 0
         ! Real atoms, in dcsub order.
         do jtt = 1, dcsubn(itt)
            iat = dcsub(itt,jtt)
            a = a + 1
            dnc_sub_z(itt,a)     = quick_molspec%iattype(iat)
            dnc_sub_glo(itt,a)   = iat
            dnc_sub_xyz(1:3,a,itt) = quick_molspec%xyz(1:3,iat)
         enddo
         ! Caps, appended. glo stays 0: a cap is not a global atom.
         do k = 1, dnc_cap_n(itt)
            a = a + 1
            dnc_sub_z(itt,a)     = 1
            dnc_sub_glo(itt,a)   = 0
            dnc_sub_xyz(1:3,a,itt) = dnc_cap_xyz(1:3,k,itt)
         enddo
         if (a .ne. dnc_sub_nat(itt)) then
            ierr = 59
            return
         endif

         ! Electron count of the capped sub-molecule. Each cap hydrogen
         ! brings one electron, so a fragment that was closed shell can
         ! become open shell purely by being capped an odd number of
         ! times. Counted and reported here because it is cheap to see
         ! now and expensive to discover in step 3.
         nelec_capped = 0
         do jtt = 1, dcsubn(itt)
            nelec_capped = nelec_capped + quick_molspec%iattype(dcsub(itt,jtt))
         enddo
         nelec_capped = nelec_capped + dnc_cap_n(itt)
         if (mod(nelec_capped,2) .ne. 0) nodd = nodd + 1
         nelmin = min(nelmin, nelec_capped)
         nelmax = max(nelmax, nelec_capped)

         ! Closest approach between a cap and any real atom of the SAME
         ! fragment: a cap sitting on top of one of its own fragment's
         ! atoms would make that fragment's own overlap singular, which
         ! is a different and worse problem than the known near-coincidence
         ! with the NEXT fragment's atoms.
         do k = 1, dnc_cap_n(itt)
            do jtt = 1, dcsubn(itt)
               iat = dcsub(itt,jtt)
               d = sqrt(sum((dnc_cap_xyz(1:3,k,itt)-quick_molspec%xyz(1:3,iat))**2)) &
                   * BOHRS_TO_A
               dmin = min(dmin, d)
               dmax = max(dmax, d)
            enddo
         enddo
      enddo

      write(io,'(a)')
      write(io,'(" ======= DnC CAPPED SUB-MOLECULES (atom lists only) =======")')
      write(io,'("  fragments                        = ",i0)') np
      write(io,'("  largest sub-molecule             = ",i0," atoms")') natmax
      write(io,'("  atoms over all sub-molecules     = ",i0," (global natom = ",i0,")")') &
         nattot, natom
      write(io,'("  capped electron count            = ",i0," to ",i0)') nelmin, nelmax
      if (dmax .gt. 0.0d0) then
         write(io,'("  cap to own-fragment atom, closest= ",f8.3," A")') dmin
      endif
      if (nodd .gt. 0) then
         write(io,'("  WARNING: ",i0," of ",i0," capped sub-molecules have an ODD electron")') &
            nodd, np
         write(io,'("  count. Each cap hydrogen adds one electron, so an odd number of")')
         write(io,'("  caps flips a fragment''s parity. A closed-shell solve is not")')
         write(io,'("  possible for those fragments as they stand -- step 3 has to")')
         write(io,'("  decide this deliberately, not discover it. The DnC Fermi level")')
         write(io,'("  assigns fractional occupations, so this may be tolerable here in")')
         write(io,'("  a way it is not for MFCC, but it must be reasoned about.")')
      else
         write(io,'("  Every capped sub-molecule has an even electron count.")')
      endif
      write(io,'(" ==========================================================")')
      write(io,'(a)')

   end subroutine dnc_build_submols


   !--------------------------------------------------------------------!
   ! ROUTE (a), STEP 2c: the per-fragment basis itself.                 !
   !                                                                    !
   ! Step 2 gave every fragment an index space with room for its caps.  !
   ! Those cap indices had no basis DATA behind them: no exponents, no  !
   ! coefficients, and no centre the integral engine could evaluate     !
   ! over. This step supplies them, by option 1 of the two recorded in  !
   ! 06_CAPPING_OPTION.md: each fragment gets its OWN basis, built over !
   ! its own capped sub-molecule, rather than cap shells being spliced  !
   ! into the global shell arrays.                                     !
   !                                                                    !
   ! HOW. readbasis is allowed to overwrite the global quick_basis in   !
   ! place for the sub-molecule, and the global contents are put back   !
   ! afterwards. Three things make that work:                          !
   !                                                                    !
   !  1. Every array is already allocated at global size and every      !
   !     allocate_quick_basis guard is ".not. allocated", so a fragment !
   !     smaller than the whole molecule reuses the global allocations  !
   !     untouched. Nothing is freed, so nothing the DnC loop owns --   !
   !     quick_qm_struct above all -- is disturbed. This is the one     !
   !     substantive difference from mfcc_run_submol, which DOES free   !
   !     quick_qm_struct because each MFCC fragment is an independent    !
   !     SCF; here the global density must survive the swap.            !
   !  2. A fragment LARGER than the global basis would be written into  !
   !     undersized arrays instead of reallocated ones, which is silent !
   !     memory corruption. So the sizes are predicted by this module   !
   !     and checked BEFORE readbasis runs, not after.                  !
   !  3. Only scalars and array contents change, never shapes, so the   !
   !     restore is a set of array copies.                             !
   !                                                                    !
   ! SCOPE. CPU closed-shell DnC energy only, the path route (a) is     !
   ! measured on. On any other path Apri/Kpri/Ppri/Xcoeff are dense     !
   ! per-primitive-pair tables that would have to be rebuilt per        !
   ! fragment by getEriPrecomputables, and that lives in eri.fh, which  !
   ! uses THIS module -- calling it from here would be a circular       !
   ! module dependency. Refused with a message rather than worked       !
   ! around, because the alternative is a fragment running against      !
   ! another fragment's primitive-pair table.                           !
   !                                                                    !
   ! This step builds and CHECKS the fragment bases. It does not yet    !
   ! build a fragment operator, so no energy changes.                   !
   !--------------------------------------------------------------------!

   !--------------------------------------------------------------------!
   ! Shells and primitives carried by each global atom, from the global !
   ! shell list. Every atom of one element carries the same shells, so  !
   ! this table also gives a cap hydrogen's counts via dnc_cap_ref_at.  !
   !--------------------------------------------------------------------!
   subroutine dnc_basis_atom_shells(ierr)
      use quick_basis_module, only: quick_basis, nshell
      use quick_molspec_module, only: natom
      implicit none
      integer, intent(inout) :: ierr
      integer :: i, iat, ialloc

      if (allocated(g_nsh_at)) deallocate(g_nsh_at)
      if (allocated(g_npr_at)) deallocate(g_npr_at)
      allocate(g_nsh_at(natom), g_npr_at(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif
      g_nsh_at = 0
      g_npr_at = 0

      do i = 1, nshell
         iat = quick_basis%katom(i)
         if (iat .lt. 1 .or. iat .gt. natom) then
            ierr = 59
            return
         endif
         g_nsh_at(iat) = g_nsh_at(iat) + 1
         g_npr_at(iat) = g_npr_at(iat) + quick_basis%kprim(i)
      enddo

   end subroutine dnc_basis_atom_shells


   !--------------------------------------------------------------------!
   ! Sizes of fragment itt's basis, predicted from the global per-atom  !
   ! shell structure. Independent of readbasis on purpose: these are    !
   ! the numbers the size guard is checked against, so deriving them    !
   ! from readbasis's own output would check nothing.                   !
   !--------------------------------------------------------------------!
   subroutine dnc_frag_basis_sizes(itt, nat_use, nsh_k, nbf_k, npr_k, ierr)
      implicit none
      integer, intent(in) :: itt, nat_use
      integer, intent(out) :: nsh_k, nbf_k, npr_k
      integer, intent(inout) :: ierr
      integer :: a, iat

      nsh_k = 0
      nbf_k = 0
      npr_k = 0

      if (.not.allocated(g_nsh_at) .or. .not.allocated(dnc_sub_nat) &
          .or. .not.allocated(g_fbf)) then
         ierr = 59
         return
      endif
      if (dnc_cap_ref_at .lt. 1) then
         ierr = 59
         return
      endif

      if (nat_use .lt. 1 .or. nat_use .gt. dnc_sub_nat(itt)) then
         ierr = 59
         return
      endif

      do a = 1, nat_use
         iat = dnc_sub_glo(itt,a)
         if (iat .eq. 0) iat = dnc_cap_ref_at
         nsh_k = nsh_k + g_nsh_at(iat)
         npr_k = npr_k + g_npr_at(iat)
         nbf_k = nbf_k + (g_lbf(iat) - g_fbf(iat) + 1)
      enddo

   end subroutine dnc_frag_basis_sizes


   !--------------------------------------------------------------------!
   ! Save the global basis and molecular specification. Called once,    !
   ! before the first fragment basis is installed.                      !
   !--------------------------------------------------------------------!
   subroutine dnc_basis_save_global(ierr)
      use quick_basis_module, only: quick_basis, nbasis, nshell, nprim, jshell, jbasis, &
                                    maxcontract, ncontract, itype, aexp, dcoeff, &
                                    Ycutoff, cutmatrix
      use quick_molspec_module, only: quick_molspec, natom, xyz
      implicit none
      integer, intent(inout) :: ierr

      g_nbasis      = nbasis
      g_nshell      = nshell
      g_nprim       = nprim
      g_jshell      = jshell
      g_jbasis      = jbasis
      g_maxcontract = maxcontract
      g_natom       = natom
      g_nelec       = quick_molspec%nelec
      g_nelecb      = quick_molspec%nelecb
      g_molchg      = quick_molspec%molchg
      g_imult       = quick_molspec%imult

      ! Allocatable assignment: each target takes the shape of its source,
      ! so the restore is shape-exact without any size bookkeeping here.
      g_kstart    = quick_basis%kstart
      g_katom     = quick_basis%katom
      g_ktype     = quick_basis%ktype
      g_kprim     = quick_basis%kprim
      g_qnumber   = quick_basis%Qnumber
      g_qstart    = quick_basis%Qstart
      g_qfinal    = quick_basis%Qfinal
      g_ksumtype  = quick_basis%Ksumtype
      g_gcexpomin = quick_basis%gcexpomin
      g_qsbasis   = quick_basis%Qsbasis
      g_qfbasis   = quick_basis%Qfbasis
      g_ncenter   = quick_basis%ncenter
      g_klmn      = quick_basis%KLMN
      g_cons      = quick_basis%cons
      g_gcexpo    = quick_basis%gcexpo
      g_gccoeff   = quick_basis%gccoeff
      g_unnorm    = quick_basis%unnorm_gccoeff
      g_fbf       = quick_basis%first_basis_function
      g_lbf       = quick_basis%last_basis_function
      g_fsbf      = quick_basis%first_shell_basis_function
      g_lsbf      = quick_basis%last_shell_basis_function
      g_ncontract = ncontract
      g_itype     = itype
      g_aexp      = aexp
      g_dcoeff    = dcoeff
      g_ycutoff   = Ycutoff
      g_cutmatrix = cutmatrix
      g_iattype   = quick_molspec%iattype
      g_xyz       = xyz
      g_chg       = quick_molspec%chg

      call dnc_basis_atom_shells(ierr)
      if (ierr /= 0) return

      dnc_glob_saved = .true.

   end subroutine dnc_basis_save_global


   !--------------------------------------------------------------------!
   ! Put the global basis and molecular specification back.             !
   !--------------------------------------------------------------------!
   subroutine dnc_frag_basis_exit(ierr)
      use quick_basis_module, only: quick_basis, nbasis, nshell, nprim, jshell, jbasis, &
                                    maxcontract, ncontract, itype, aexp, dcoeff, &
                                    Ycutoff, cutmatrix
      use quick_molspec_module, only: quick_molspec, natom, xyz
      implicit none
      integer, intent(inout) :: ierr

      if (.not. dnc_glob_saved .or. .not. dnc_in_frag) then
         ierr = 59
         return
      endif

      nbasis      = g_nbasis
      nshell      = g_nshell
      nprim       = g_nprim
      jshell      = g_jshell
      jbasis      = g_jbasis
      maxcontract = g_maxcontract
      natom       = g_natom
      quick_molspec%nelec  = g_nelec
      quick_molspec%nelecb = g_nelecb
      quick_molspec%molchg = g_molchg
      quick_molspec%imult  = g_imult

      quick_basis%kstart    = g_kstart
      quick_basis%katom     = g_katom
      quick_basis%ktype     = g_ktype
      quick_basis%kprim     = g_kprim
      quick_basis%Qnumber   = g_qnumber
      quick_basis%Qstart    = g_qstart
      quick_basis%Qfinal    = g_qfinal
      quick_basis%Ksumtype  = g_ksumtype
      quick_basis%gcexpomin = g_gcexpomin
      quick_basis%Qsbasis   = g_qsbasis
      quick_basis%Qfbasis   = g_qfbasis
      quick_basis%ncenter   = g_ncenter
      quick_basis%KLMN      = g_klmn
      quick_basis%cons      = g_cons
      quick_basis%gcexpo    = g_gcexpo
      quick_basis%gccoeff   = g_gccoeff
      quick_basis%unnorm_gccoeff = g_unnorm
      quick_basis%first_basis_function       = g_fbf
      quick_basis%last_basis_function        = g_lbf
      quick_basis%first_shell_basis_function = g_fsbf
      quick_basis%last_shell_basis_function  = g_lsbf
      ncontract = g_ncontract
      itype     = g_itype
      aexp      = g_aexp
      dcoeff    = g_dcoeff
      Ycutoff   = g_ycutoff
      cutmatrix = g_cutmatrix
      quick_molspec%iattype = g_iattype
      xyz                   = g_xyz
      quick_molspec%chg     = g_chg

      dnc_in_frag = .false.

   end subroutine dnc_frag_basis_exit


   !--------------------------------------------------------------------!
   ! Install fragment itt's capped sub-molecule as the current molecule !
   ! and build its basis.                                               !
   !--------------------------------------------------------------------!
   !--------------------------------------------------------------------!
   ! with_caps (default .true.) chooses between the fragment's capped    !
   ! sub-molecule and its real atoms alone. The real-atoms-only form     !
   ! exists so the operator build can be proved equivalent to the        !
   ! existing global-index path before the caps are allowed to change    !
   ! any number: with caps omitted, the fragment basis holds exactly the !
   ! shells the MMSUBSYS screen keeps, so the two must agree bit for     !
   ! bit. Because the real atoms come FIRST in dnc_sub_*, omitting the   !
   ! caps is just a shorter atom count -- no separate list is needed.    !
   !--------------------------------------------------------------------!
   subroutine dnc_frag_basis_enter(itt, io, ierr, with_caps)
      use quick_basis_module, only: quick_basis, nbasis, nshell, nprim, jshell, jbasis, &
                                    maxcontract, normalize_basis, dc_eri_onthefly
      use quick_cutoff_module, only: schwarzoff
      use quick_molspec_module, only: quick_molspec, natom, xyz
      use quick_divcon_module, only: np, dcsubn, nbasisdc
      implicit none
      integer, intent(in) :: itt, io
      integer, intent(inout) :: ierr
      logical, intent(in), optional :: with_caps

      integer :: a, nsh_k, nbf_k, npr_k, ibs, ibf, nel, nat_use
      logical :: usecaps

      if (itt .lt. 1 .or. itt .gt. np) then
         ierr = 59
         return
      endif
      if (.not.allocated(dnc_sub_nat)) then
         ierr = 59
         return
      endif

      ! The dense per-primitive-pair tables would have to be rebuilt per
      ! fragment, and the routine that does that cannot be reached from
      ! here without a circular module dependency. See the SCOPE note above.
      if (.not. dc_eri_onthefly()) then
         write(io,'(" DNCCAP: the per-fragment basis is implemented for the CPU")')
         write(io,'(" divide-and-conquer ENERGY path only. On this path the dense")')
         write(io,'(" Apri/Kpri/Ppri/Xcoeff primitive-pair tables are not used, so a")')
         write(io,'(" fragment basis needs no rebuild of them. On GPU, gradient or MP2")')
         write(io,'(" runs they are used, and rebuilding them per fragment has to be")')
         write(io,'(" wired in before capping can run there.")')
         ierr = 59
         return
      endif

      ! Nested entry would make the second save capture a FRAGMENT as the
      ! global state, and the restore would then install that fragment
      ! permanently. Refuse rather than corrupt.
      if (dnc_in_frag) then
         write(io,'(" DNCCAP: dnc_frag_basis_enter called while a fragment basis was")')
         write(io,'(" already installed. Every enter must be matched by an exit.")')
         ierr = 59
         return
      endif

      usecaps = .true.
      if (present(with_caps)) usecaps = with_caps
      if (usecaps) then
         nat_use = dnc_sub_nat(itt)
      else
         nat_use = dcsubn(itt)
      endif

      ! Unconditionally, every time. See the comment on dnc_glob_saved.
      call dnc_basis_save_global(ierr)
      if (ierr /= 0) return

      !--------------------------------------------------------------
      ! Size guard, BEFORE readbasis. See point 2 of the banner: the
      ! arrays are not going to be reallocated, so a fragment bigger
      ! than the global basis would be written past the end of them.
      !--------------------------------------------------------------
      call dnc_frag_basis_sizes(itt, nat_use, nsh_k, nbf_k, npr_k, ierr)
      if (ierr /= 0) return

      if (nat_use .gt. g_natom .or. nsh_k .gt. g_nshell &
          .or. nbf_k .gt. g_nbasis .or. npr_k .gt. g_jbasis) then
         write(io,'(" DNCCAP: fragment ",i0," is larger than the whole molecule:")') itt
         write(io,'("   atoms  ",i0," of ",i0,"   shells ",i0," of ",i0)') &
            nat_use, g_natom, nsh_k, g_nshell
         write(io,'("   basis  ",i0," of ",i0,"   prims  ",i0," of ",i0)') &
            nbf_k, g_nbasis, npr_k, g_jbasis
         write(io,'(" The fragment basis is built by overwriting the global basis arrays")')
         write(io,'(" in place, which only works while every fragment fits inside them.")')
         write(io,'(" A partition this coarse has nothing to gain from capping anyway:")')
         write(io,'(" use a smaller DNCRB, or run without DNCCAP.")')
         ierr = 59
         return
      endif

      ! Predicted basis size must agree with step 2's index space. These are
      ! two independent derivations -- this one from the global per-atom
      ! basis ranges, step 2's from nbasisdc plus nbf_cap per cap -- so a
      ! disagreement means one of them is wrong about the fragment.
      if (allocated(ndcbas) .and. usecaps) then
         if (nbf_k .ne. ndcbas(itt)) then
            write(io,'(" DNCCAP: fragment ",i0," basis size is ",i0," by atom ranges but ",i0)') &
               itt, nbf_k, ndcbas(itt)
            write(io,'(" by the step 2 index space. The two must agree.")')
            ierr = 59
            return
         endif
      else if (.not. usecaps) then
         ! Without the caps the fragment basis must come out at exactly
         ! DnC's own nbasisdc -- that equality is what makes the capless
         ! operator build comparable to the existing global-index path.
         if (nbf_k .ne. nbasisdc(itt)) then
            write(io,'(" DNCCAP: fragment ",i0," capless basis size is ",i0," but nbasisdc is ",i0,".")') &
               itt, nbf_k, nbasisdc(itt)
            ierr = 59
            return
         endif
      endif

      !--------------------------------------------------------------
      ! Install the sub-molecule. Coordinates are already in Bohr.
      ! The electron count is set from the nuclei WITHOUT refusing an
      ! odd total: a fragment capped an odd number of times has odd
      ! parity, and 5 of 14 do at DNCRB=4 on the glycine hexamer. DnC
      ! shares one Fermi level across fragments and allows fractional
      ! occupations, so odd parity is not by itself fatal the way it is
      ! for MFCC. What to DO with the cap electrons is step 3's
      ! decision; this routine only records the count.
      !--------------------------------------------------------------
      natom = nat_use
      nel = 0
      do a = 1, natom
         quick_molspec%iattype(a) = dnc_sub_z(itt,a)
         quick_molspec%chg(a)     = dble(dnc_sub_z(itt,a))
         ! DNCCAPZ: the cap nuclear charge, default 1.0. iattype keeps its
         ! hydrogen value because that is what selects the basis; only the
         ! charge seen by the attraction integrals changes. DNCCAPZ=0 makes
         ! the caps GHOST atoms -- basis functions at the bond direction with
         ! no nucleus -- which is the discriminating experiment for where a
         ! capped energy shift comes from. The caps are the atoms after the
         ! real ones, hence the index test.
         if (a .gt. dcsubn(itt)) quick_molspec%chg(a) = dnc_cap_z
         xyz(1:3,a)               = dnc_sub_xyz(1:3,a,itt)
         nel = nel + dnc_sub_z(itt,a)
      enddo
      quick_molspec%nelec  = nel
      quick_molspec%nelecb = nel/2
      quick_molspec%molchg = 0
      quick_molspec%imult  = 1

      call readbasis(natom, 1, natom, ibs, ibf, ierr)
      if (ierr /= 0) return

      if (nbasis .ne. nbf_k .or. nshell .ne. nsh_k) then
         write(io,'(" DNCCAP: readbasis gave fragment ",i0," nbasis ",i0," nshell ",i0)') &
            itt, nbasis, nshell
         write(io,'(" where the predicted sizes were ",i0," and ",i0,".")') nbf_k, nsh_k
         ierr = 59
         return
      endif

      call normalize_basis()
      call schwarzoff

      dnc_in_frag = .true.

   end subroutine dnc_frag_basis_enter


   !--------------------------------------------------------------------!
   ! THE GATE for step 2c.                                              !
   !                                                                    !
   ! A fragment basis is correct exactly when it is the global basis    !
   ! restricted to the fragment's real atoms, plus a hydrogen basis on  !
   ! each cap. So compare, function by function:                        !
   !                                                                    !
   !   real function j of fragment itt   <->   global function          !
   !                                           dcbas_glo(itt,j)         !
   !   cap  function                     <->   the corresponding        !
   !                                           function of the          !
   !                                           reference hydrogen       !
   !                                                                    !
   ! on exponents, contraction coefficients, the basis-set factor and   !
   ! the Cartesian powers. Both sides come from the same basis file     !
   ! through the same normalization, and normalization depends on       !
   ! nothing positional, so agreement must be EXACT, not approximate.   !
   ! Any deviation at all is a real disagreement.                       !
   !                                                                    !
   ! This checks the step 2 index map at the same time, and it needs no !
   ! integrals and touches no global matrix, so it cannot perturb the   !
   ! run it is checking.                                                !
   !--------------------------------------------------------------------!
   subroutine dnc_check_frag_basis(io, ierr)
      use quick_basis_module, only: quick_basis, nbasis, nshell
      use quick_size_module, only: MAXPRIM
      use quick_divcon_module, only: np, nbasisdc
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, j, g, k, p
      integer :: nsh_min, nsh_max, nbf_min, nbf_max
      integer :: ncmp_real, ncmp_cap, nbad
      integer :: refs, nbf_ref
      double precision :: dev, devmax

      if (.not.allocated(dnc_sub_nat) .or. .not.allocated(dcbas_glo)) then
         ierr = 59
         return
      endif

      nsh_min = huge(1)
      nsh_max = 0
      nbf_min = huge(1)
      nbf_max = 0
      ncmp_real = 0
      ncmp_cap = 0
      nbad = 0
      devmax = 0.0d0

      do itt = 1, np

         call dnc_frag_basis_enter(itt, io, ierr)
         if (ierr /= 0) return

         nsh_min = min(nsh_min, nshell)
         nsh_max = max(nsh_max, nshell)
         nbf_min = min(nbf_min, nbasis)
         nbf_max = max(nbf_max, nbasis)

         ! Real functions against the global basis.
         do j = 1, nbasisdc(itt)
            g = dcbas_glo(itt,j)
            if (g .lt. 1 .or. g .gt. g_nbasis) then
               nbad = nbad + 1
               cycle
            endif
            ncmp_real = ncmp_real + 1
            dev = abs(quick_basis%cons(j) - g_cons(g))
            do p = 1, 3
               dev = max(dev, dble(abs(quick_basis%KLMN(p,j) - g_klmn(p,g))))
            enddo
            do p = 1, MAXPRIM
               dev = max(dev, abs(quick_basis%gcexpo(p,j)  - g_gcexpo(p,g)))
               dev = max(dev, abs(quick_basis%gccoeff(p,j) - g_gccoeff(p,g)))
            enddo
            if (dev .gt. 0.0d0) nbad = nbad + 1
            devmax = max(devmax, dev)
         enddo

         ! Cap functions against the reference hydrogen's functions.
         refs = g_fbf(dnc_cap_ref_at)
         nbf_ref = g_lbf(dnc_cap_ref_at) - g_fbf(dnc_cap_ref_at) + 1
         do j = nbasisdc(itt) + 1, nbasis
            k = mod(j - nbasisdc(itt) - 1, nbf_ref)
            g = refs + k
            if (g .lt. 1 .or. g .gt. g_nbasis) then
               nbad = nbad + 1
               cycle
            endif
            ncmp_cap = ncmp_cap + 1
            dev = abs(quick_basis%cons(j) - g_cons(g))
            do p = 1, 3
               dev = max(dev, dble(abs(quick_basis%KLMN(p,j) - g_klmn(p,g))))
            enddo
            do p = 1, MAXPRIM
               dev = max(dev, abs(quick_basis%gcexpo(p,j)  - g_gcexpo(p,g)))
               dev = max(dev, abs(quick_basis%gccoeff(p,j) - g_gccoeff(p,g)))
            enddo
            if (dev .gt. 0.0d0) nbad = nbad + 1
            devmax = max(devmax, dev)
         enddo

         call dnc_frag_basis_exit(ierr)
         if (ierr /= 0) return
      enddo

      write(io,'(a)')
      write(io,'(" ======= DnC PER-FRAGMENT BASIS (step 2c) =======")')
      write(io,'("  fragments built                  = ",i0)') np
      write(io,'("  fragment shells                  = ",i0," to ",i0, &
         &"  (global ",i0,")")') nsh_min, nsh_max, g_nshell
      write(io,'("  fragment basis functions         = ",i0," to ",i0, &
         &"  (global ",i0,")")') nbf_min, nbf_max, g_nbasis
      write(io,'("  real functions checked vs global = ",i0)') ncmp_real
      write(io,'("  cap functions checked vs H       = ",i0)') ncmp_cap
      write(io,'("  largest deviation                = ",es12.4)') devmax
      if (nbad .gt. 0) then
         write(io,'("  FAILED: ",i0," basis functions disagree. A fragment basis must be")') nbad
         write(io,'("  the global basis restricted to its atoms, exactly.")')
         write(io,'(" ================================================")')
         ierr = 59
         return
      endif
      write(io,'("  Every fragment basis function matches its global counterpart")')
      write(io,'("  exactly, and the global basis was restored unchanged.")')
      write(io,'(" ================================================")')
      write(io,'(a)')

   end subroutine dnc_check_frag_basis


   !--------------------------------------------------------------------!
   ! ROUTE (a), STEP 3: electron bookkeeping and the capped overlap.    !
   !                                                                    !
   ! THE BOOKKEEPING DECISION, AND WHY IT NEEDS NO CODE.                !
   !                                                                    !
   ! The plan posed this as a choice: either the cap electrons enter    !
   ! the Fermi-level target and are removed by a projection when the    !
   ! global density is assembled, or the target is corrected for them.  !
   ! Reading the existing search settles it -- the first option is      !
   ! already what the code does, for two independent reasons:           !
   !                                                                    !
   !  1. The electron count is NOT a sum of fragment occupations. It is !
   !     Tr(P S) over the GLOBAL basis (dnc_scf.f90, fermiSCF):         !
   !         temp = sum_ij dense(j,i) * s(j,i);  diff = |temp - nelec|  !
   !     so only what reaches quick_qm_struct%dense is ever counted.    !
   !  2. The gather that fills dense walks dcsub's REAL atoms through   !
   !     first_basis_function/last_basis_function -- global indices     !
   !     (dnc_scf.f90, after the Pdcsub assembly). A cap has no global  !
   !     index by construction: dcbas_glo is 0 for every cap function.  !
   !     So cap density is never scattered into dense at all.           !
   !                                                                    !
   ! The projection is therefore automatic, the Fermi target stays at   !
   ! quick_molspec%nelec, and the Fermi level comes out of the          !
   ! condition that the REAL-atom density holds the real molecule's     !
   ! electrons. That is the physically right condition and it is also   !
   ! MFCC's rule ("return the uncapped part") expressed in DnC's own    !
   ! machinery. The 48 cap electrons live entirely in the part of each  !
   ! fragment density that is discarded on gather.                      !
   !                                                                    !
   ! The one thing to protect is that gather bound. It must stay        !
   ! nbasisdc(itt) and must NOT be widened to ndcbas(itt) when the rest !
   ! of the capped path is wired up -- widening it is exactly the       !
   ! -70.5 Hartree failure, because cap density would then be added to  !
   ! the global density with no compensating term. A note to that       !
   ! effect sits at the gather itself.                                  !
   !                                                                    !
   ! WHAT DOES NEED MEASURING, AND NOW.                                 !
   !                                                                    !
   ! divideX builds each fragment's canonical orthogonalisation as      !
   !     Sminhalf(I) = EVAL1temp(I)**(-0.5d0)                           !
   ! with NO screening of small or negative eigenvalues. The global     !
   ! path refuses a near-singular basis (ierr = 46); this per-fragment  !
   ! path has no such guard, so a capped fragment whose overlap matrix  !
   ! is near-singular would produce a huge or NaN X_k and a plausible,  !
   ! wrong answer. A cap hydrogen is placed at bonding distance from    !
   ! its anchor, which is normal, but it is also placed where the NEXT  !
   ! fragment's atom sits -- and whether that endangers a fragment's    !
   ! OWN overlap is a question about basis-function overlap, not about  !
   ! interatomic distance, so it has to be measured rather than argued. !
   ! That measurement is the gate below, and it is a go/no-go for the   !
   ! whole capped route.                                                !
   !--------------------------------------------------------------------!

   !--------------------------------------------------------------------!
   ! Overlap matrix of fragment itt over its FULL capped index space.   !
   ! Mirrors fullx exactly; the fragment basis must already be          !
   ! installed, so quick_basis, itype, aexp, dcoeff, ncontract and xyz  !
   ! all describe the sub-molecule and nbasis is ndcbas(itt).           !
   !--------------------------------------------------------------------!
   subroutine dnc_frag_overlap(sfrag, n, ierr)
      use quick_basis_module, only: quick_basis, nbasis, itype, aexp, dcoeff, ncontract
      use quick_molspec_module, only: xyz
      use quick_overlap_module, only: overlap, gpt
      implicit none
      integer, intent(in) :: n
      double precision, intent(out) :: sfrag(n,n)
      integer, intent(inout) :: ierr

      integer :: ibas, jbas, icon, jcon, i, j, k, ii, jj, kk, g_count
      double precision :: sji, a, b
      double precision :: ax, ay, az, bx, by, bz, px, py, pz
      double precision :: g_table(200)

      if (n .ne. nbasis) then
         ierr = 59
         return
      endif

      sfrag = 0.0d0

      do ibas = 1, nbasis
         ii = itype(1,ibas)
         jj = itype(2,ibas)
         kk = itype(3,ibas)
         bx = xyz(1,quick_basis%ncenter(ibas))
         by = xyz(2,quick_basis%ncenter(ibas))
         bz = xyz(3,quick_basis%ncenter(ibas))

         do jbas = ibas, nbasis
            i = itype(1,jbas)
            j = itype(2,jbas)
            k = itype(3,jbas)
            g_count = i+ii+j+jj+k+kk
            ax = xyz(1,quick_basis%ncenter(jbas))
            ay = xyz(2,quick_basis%ncenter(jbas))
            az = xyz(3,quick_basis%ncenter(jbas))

            sji = 0.0d0
            do icon = 1, ncontract(ibas)
               b = aexp(icon,ibas)
               do jcon = 1, ncontract(jbas)
                  a = aexp(jcon,jbas)
                  call gpt(a,b,ax,ay,az,bx,by,bz,px,py,pz,g_count,g_table)
                  sji = sji + dcoeff(jcon,jbas)*dcoeff(icon,ibas) &
                            * overlap(a,b, i,j,k,ii,jj,kk, &
                                      ax,ay,az,bx,by,bz,px,py,pz,g_table)
               enddo
            enddo
            sfrag(jbas,ibas) = sji
            sfrag(ibas,jbas) = sji
         enddo
      enddo

   end subroutine dnc_frag_overlap


   !--------------------------------------------------------------------!
   ! One-electron Hamiltonian of fragment itt over its FULL capped      !
   ! index space, under MM embedding. ROUTE (a), STEP 4b.                !
   !                                                                    !
   !   H_k = T + sum_{i in k, caps included} (-Z_i) V_i                  !
   !           + sum_{i not in k} (-q_i) V_i                            !
   !                                                                    !
   ! WHY THIS CANNOT BE A GATHER                                         !
   !                                                                    !
   ! Step 4a took H_k as the global Hcore plus dH_k from OneDCSub, both  !
   ! of which live at global basis indices. A cap function has no global !
   ! index, so its rows and columns of H_k do not exist anywhere to be   !
   ! gathered. They have to be computed, and the only place they can be  !
   ! computed is the fragment's own basis -- which is exactly where this !
   ! routine runs.                                                       !
   !                                                                    !
   ! HOW THE EMBEDDING FIELD GETS IN                                     !
   !                                                                    !
   ! Once the fragment basis is installed, natom is the fragment's own   !
   ! atom count, so attrashell's loop over nuclei covers the fragment's  !
   ! real atoms AND its caps, at their true nuclear charges. The atoms   !
   ! outside the fragment are not in that list at all, and they go in as !
   ! QUICK's ordinary external point charges: attrashell already loops   !
   ! to natom + quick_molspec%nextatom and reads extxyz/extchg past      !
   ! natom. No new integral code, and the MM sites enter through the     !
   ! same path an AMBER QM/MM run would use -- which is where this has   !
   ! to end up anyway.                                                   !
   !                                                                    !
   ! nextatom is set and restored inside this routine, because the       !
   ! nuclear repulsion in getEnergy reads it to decide what to sum over. !
   !                                                                    !
   ! bare_caps (default .false.) zeroes the CAP nuclear charges for the  !
   ! pass, leaving their basis functions in place. It exists for the     !
   ! gate: a cap's basis functions cannot touch the real block of a      !
   ! one-electron matrix -- only its nuclear charge can -- so with the   !
   ! cap charges off, the real block of this build is exactly the        !
   ! gathered oneElecO + dH_k, and the two can be compared element by    !
   ! element. Without it the comparison would be between a capped and an !
   ! uncapped Hamiltonian and would simply measure the cap attraction.   !
   !                                                                    !
   ! Preconditions: the fragment basis is installed (dnc_frag_basis_enter!
   ! has run and nbasis is the fragment's dimension), n equals nbasis,   !
   ! and quick_qm_struct%o may be used as scratch -- the caller restores !
   ! it. kineticO ASSIGNS the lower triangle and attrashell ACCUMULATES  !
   ! into it, so the order below is the same as get1e's and the zeroing  !
   ! in between is not optional.                                         !
   !--------------------------------------------------------------------!
   subroutine dnc_frag_hcore(hfrag, n, itt, ierr, bare_caps)
      use quick_basis_module, only: nbasis, jshell
      use quick_calculated_module, only: quick_qm_struct
      use quick_molspec_module, only: quick_molspec, natom
      use quick_oei_module, only: kineticO, attrashell
      use quick_divcon_module, only: np, dcsub, dcsubn
      implicit none
      integer, intent(in) :: n, itt
      logical, intent(in), optional :: bare_caps
      ! Assumed shape, and intent(inout) rather than out: the caller passes an
      ! NNmax by NNmax scratch array and only its top-left n by n block is
      ! written, so an explicit-shape (n,n) dummy would reinterpret the
      ! storage and intent(out) would make the rest formally undefined.
      double precision, intent(inout) :: hfrag(:,:)
      integer, intent(inout) :: ierr

      integer :: iat, jtt, nout, ibas, iish, jjsh, i, j, nextsave, ialloc
      logical :: bare

      bare = .false.
      if (present(bare_caps)) bare = bare_caps

      if (.not.dnc_in_frag) then
         ierr = 59
         return
      endif
      if (n .ne. nbasis) then
         ierr = 59
         return
      endif
      if (size(hfrag,1) .lt. n .or. size(hfrag,2) .lt. n) then
         ierr = 59
         return
      endif
      if (itt .lt. 1 .or. itt .gt. np) then
         ierr = 59
         return
      endif
      if (.not.allocated(mm_atom_chg)) then
         ierr = 52
         return
      endif

      !--------------------------------------------------------------
      ! Which global atoms are outside this fragment. mm_qm_mask is
      ! deliberately not reused: it is filled per fragment by whoever
      ! called it last, and this routine must not depend on that
      ! ordering. dcsub is the definition of the QM region (see
      ! mm_embed_qm_mask) and it is untouched by the basis swap.
      !--------------------------------------------------------------
      if (.not.allocated(h_inside)) then
         allocate(h_inside(g_natom), h_extxyz(3,g_natom), h_extchg(g_natom), &
                  stat=ialloc)
         if (ialloc /= 0) then
            ierr = 34
            return
         endif
      endif

      h_inside = .false.
      do jtt = 1, dcsubn(itt)
         h_inside(dcsub(itt,jtt)) = .true.
      enddo

      nout = 0
      do iat = 1, g_natom
         if (.not.h_inside(iat)) then
            nout = nout + 1
            h_extxyz(1:3,nout) = g_xyz(1:3,iat)
            h_extchg(nout)     = mm_atom_chg(iat)
         endif
      enddo

      !--------------------------------------------------------------
      ! Hand the outside atoms to attrashell as external charges.
      !--------------------------------------------------------------
      if (.not.allocated(quick_molspec%extxyz)) allocate(quick_molspec%extxyz(3,g_natom))
      if (.not.allocated(quick_molspec%extchg)) allocate(quick_molspec%extchg(g_natom))
      if (size(quick_molspec%extchg) .lt. nout .or. &
          size(quick_molspec%extxyz,2) .lt. nout) then
         ierr = 59
         return
      endif
      nextsave = quick_molspec%nextatom
      quick_molspec%extxyz(1:3,1:nout) = h_extxyz(1:3,1:nout)
      quick_molspec%extchg(1:nout)     = h_extchg(1:nout)
      quick_molspec%nextatom           = nout

      ! Gate mode: switch the cap nuclei off. The caps are the atoms after
      ! the real ones in dnc_sub_*, and their charges are restored from the
      ! same table afterwards, so no save array is needed.
      if (bare) then
         do iat = dcsubn(itt)+1, natom
            quick_molspec%chg(iat) = 0.0d0
         enddo
      endif

      !--------------------------------------------------------------
      ! Kinetic, then attraction, into the lower triangle of o.
      !--------------------------------------------------------------
      do i = 1, n
         do j = 1, n
            quick_qm_struct%o(j,i) = 0.0d0
         enddo
      enddo

      do ibas = 1, n
         call kineticO(ibas)
      enddo

      do iish = 1, jshell
         do jjsh = iish, jshell
            call attrashell(iish, jjsh)
         enddo
      enddo

      quick_molspec%nextatom = nextsave
      if (bare) then
         do iat = dcsubn(itt)+1, natom
            quick_molspec%chg(iat) = dnc_cap_z
         enddo
      endif

      !--------------------------------------------------------------
      ! Mirror out. copySym cannot be used: it needs a contiguous n by
      ! n array and o is the global array's top-left block.
      !--------------------------------------------------------------
      do i = 1, n
         do j = i, n
            hfrag(j,i) = quick_qm_struct%o(j,i)
            hfrag(i,j) = quick_qm_struct%o(j,i)
         enddo
      enddo

   end subroutine dnc_frag_hcore


   !--------------------------------------------------------------------!
   ! Overwrite SMatrixDCSub with the CAPPED per-fragment overlap.        !
   ! ROUTE (a), STEP 4b.                                                 !
   !                                                                    !
   ! divideS fills each fragment's block by slicing the global overlap   !
   ! matrix, which can only ever reach the real functions. The capped    !
   ! block is what divideX then has to orthogonalise, so it has to be    !
   ! put there before divideX runs.                                      !
   !                                                                    !
   ! The real sub-block is overwritten too, not merged. That is safe     !
   ! because step 3 measures the two against each other every run and    !
   ! refuses to continue unless they agree to 1e-12 -- see               !
   ! dnc_check_frag_overlap. Overwriting the whole block rather than     !
   ! only the cap rows keeps one definition of the fragment overlap      !
   ! instead of a seam between two.                                      !
   !--------------------------------------------------------------------!
   subroutine dnc_fill_capped_overlap(io, ierr)
      use quick_divcon_module, only: np, SMatrixDCSub, mpi_dc_fragn, mpi_dc_frag
      use quick_mpi_module, only: master
#if defined(MPIV)
      use quick_mpi_module, only: bMPI, quick_comm_rank
#endif
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, n, ialloc
      double precision, allocatable :: sfrag(:,:)
      ! SMatrixDCSub is allocated per rank as (NNmax,NNmax,mpi_dc_fragn(rank)),
      ! so this walks THIS rank's fragments and writes the local slot. Every
      ! rank has to run it: its own XDCSub comes from its own SMatrixDCSub in
      ! DivideX right after, and no other rank can fill it for it.
      integer :: myrank, ifrag

      if (.not.allocated(ndcbas)) then
         ierr = 59
         return
      endif

      myrank = 0
#if defined(MPIV)
      if (bMPI) myrank = quick_comm_rank
#endif

#if defined(MPIV)
      do ifrag = 1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt = 1, np
         ifrag = itt
#endif
         n = ndcbas(itt)
         allocate(sfrag(n,n), stat=ialloc)
         if (ialloc /= 0) then
            ierr = 34
            return
         endif

         call dnc_frag_basis_enter(itt, io, ierr)
         if (ierr /= 0) return
         call dnc_frag_overlap(sfrag, n, ierr)
         if (ierr /= 0) return
         call dnc_frag_basis_exit(ierr)
         if (ierr /= 0) return

         SMatrixDCSub(1:n,1:n,ifrag) = sfrag(1:n,1:n)
         deallocate(sfrag)
      enddo

      if (master) then
         write(io,'(a)')
         write(io,'(" DNCCAPOP: SMatrixDCSub now holds the capped per-fragment overlap,")')
         write(io,'(" so divideX orthogonalises the full capped index space.")')
      endif

   end subroutine dnc_fill_capped_overlap


   !--------------------------------------------------------------------!
   ! How many electrons the caps are holding. ROUTE (a), STEP 4b.        !
   !                                                                    !
   ! Nothing in this method constrains that number. The Fermi level is   !
   ! fixed by the condition that the REAL-atom density holds the real    !
   ! molecule's electrons (the gather into the global density reaches    !
   ! real functions only, so Tr(P S) over the global basis never sees a  !
   ! cap), and the cap orbitals are then occupied by whatever that same  !
   ! Fermi level implies. A cap hydrogen brings one nucleus, so it ought !
   ! to be holding about one electron; if it is holding a fifth of one,  !
   ! or two, the dangling bond is not terminated and the capped answer    !
   ! will be worse than the uncapped one for a reason that has nothing   !
   ! to do with capping as an idea.                                       !
   !                                                                    !
   ! Measured as the cap part of Tr(P_k S_k) for each fragment, counting !
   ! the cap-real cross terms once (they belong half to each side, and   !
   ! summing the full cap row and column double counts them):            !
   !                                                                    !
   !   N_cap(k) = sum_{u in cap} sum_v P_k(u,v) S_k(u,v)                 !
   !                                                                    !
   ! which is the Mulliken population of the cap functions in the        !
   ! fragment's own density. SMatrixDCSub holds the CAPPED overlap under !
   ! DNCCAPOP, so this is well defined.                                  !
   !--------------------------------------------------------------------!
   subroutine dnc_report_cap_electrons(io)
      use quick_divcon_module, only: np, nbasisdc, PDCSub, SMatrixDCSub, &
                                     mpi_dc_fragn, mpi_dc_frag
      use quick_mpi_module, only: master
#if defined(MPIV)
      use mpi
      use quick_mpi_module, only: bMPI, quick_comm, quick_comm_rank
#endif
      implicit none
      integer, intent(in) :: io

      integer :: itt, i, j, n, nr, ncap, ncapfn_tot
      double precision :: pcap, ptot, pmin, pmax, perat_min, perat_max
      ! PDCSub and SMatrixDCSub are allocated per rank, so each rank can only
      ! see its own fragments' caps. The sum and the ranges are combined below;
      ! the caller reaches this routine on every rank for that reason.
      integer :: myrank, ifrag
#if defined(MPIV)
      integer :: ierror
#endif

      if (.not.allocated(ndcbas) .or. .not.allocated(dnc_cap_n)) return

      myrank = 0
#if defined(MPIV)
      if (bMPI) myrank = quick_comm_rank
#endif

      ptot = 0.0d0
      pmin = huge(1.0d0)
      pmax = -huge(1.0d0)
      perat_min = huge(1.0d0)
      perat_max = -huge(1.0d0)
      ncapfn_tot = 0

#if defined(MPIV)
      do ifrag = 1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt = 1, np
         ifrag = itt
#endif
         n  = ndcbas(itt)
         nr = nbasisdc(itt)
         ncap = dnc_cap_n(itt)
         if (ncap .le. 0) cycle

         pcap = 0.0d0
         do i = nr+1, n
            do j = 1, n
               pcap = pcap + PDCSub(i,j,ifrag)*SMatrixDCSub(i,j,ifrag)
            enddo
         enddo

         ptot = ptot + pcap
         pmin = min(pmin, pcap)
         pmax = max(pmax, pcap)
         perat_min = min(perat_min, pcap/dble(ncap))
         perat_max = max(perat_max, pcap/dble(ncap))
         ncapfn_tot = ncapfn_tot + ncap
      enddo

#if defined(MPIV)
      ! A rank that owns no capped fragment still holds the huge/-huge
      ! initialisers, which are the identities of MIN and MAX, so it drops out
      ! of the ranges on its own. Unconditional, not under "if (ncapfn_tot >
      ! 0)": that test is rank-local, and skipping the collectives on the ranks
      ! that fail it would hang the ones that pass.
      if (bMPI) then
         call MPI_ALLREDUCE(MPI_IN_PLACE, ptot, 1, mpi_double_precision, MPI_SUM, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, ncapfn_tot, 1, mpi_integer, MPI_SUM, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, pmin, 1, mpi_double_precision, MPI_MIN, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, pmax, 1, mpi_double_precision, MPI_MAX, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, perat_min, 1, mpi_double_precision, MPI_MIN, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, perat_max, 1, mpi_double_precision, MPI_MAX, &
                            quick_comm, IERROR)
      endif
#endif

      if (.not.master) return
      if (ncapfn_tot .le. 0) return

      write(io,'(a)')
      write(io,'(" ======= DnC CAP ELECTRON POPULATION (step 4b) =======")')
      write(io,'("  cap hydrogens over all fragments  = ",i0)') ncapfn_tot
      write(io,'("  total cap population              = ",f16.8)') ptot
      write(io,'("  per cap hydrogen, mean            = ",f16.8)') ptot/dble(ncapfn_tot)
      write(io,'("  per cap hydrogen, range           = ",f12.6," to ",f12.6)') &
         perat_min, perat_max
      write(io,'("  per fragment, range               = ",f12.6," to ",f12.6)') &
         pmin, pmax
      write(io,'("  Nothing constrains this number: the Fermi level is set by the REAL-atom")')
      write(io,'("  electron count and the caps take whatever it gives them. One electron")')
      write(io,'("  per cap is what a terminated bond wants.")')
      write(io,'(" =====================================================")')

   end subroutine dnc_report_cap_electrons


   !--------------------------------------------------------------------!
   ! THE GATE for step 3. Must run after DivideS, so that SMatrixDCSub  !
   ! holds the uncapped per-fragment overlap taken from the global S.   !
   !                                                                    !
   ! Three things are measured per fragment:                            !
   !                                                                    !
   !  1. Does the real block of the capped overlap reproduce the        !
   !     uncapped one? SMatrixDCSub came from the GLOBAL overlap matrix !
   !     through divideS's Kstart walk; the capped block is computed    !
   !     from the fragment's own basis. Agreement is the INTEGRAL-level !
   !     exactness statement, strictly stronger than step 2c's          !
   !     parameter-level one, and it also proves the fragment basis     !
   !     ordering matches DnC's local index convention.                 !
   !  2. The smallest eigenvalue of the capped overlap, against the     !
   !     smallest of the uncapped one. This is the go/no-go: divideX    !
   !     raises eigenvalues to the power -1/2 with no screening.        !
   !  3. The largest overlap between a cap function and a real one,     !
   !     which says how far a cap intrudes on the space it is meant to  !
   !     terminate.                                                     !
   !--------------------------------------------------------------------!
   subroutine dnc_check_frag_overlap(io, ierr)
      use quick_divcon_module, only: np, nbasisdc, SMatrixDCSub, &
                                     mpi_dc_fragn, mpi_dc_frag
      use quick_mpi_module, only: master
#if defined(MPIV)
      use mpi
      use quick_mpi_module, only: bMPI, quick_comm, quick_comm_rank
#endif
      implicit none
      integer, intent(in) :: io
      integer, intent(inout) :: ierr

      integer :: itt, i, j, n, nr, ialloc, nworst, nworst_un
      double precision, allocatable :: sfrag(:,:), work(:,:), evec(:,:), eval(:)
      double precision :: dev, devmax, capmax
      double precision :: emin, emin_un, emin_all, emin_un_all
      ! Walks this rank's own fragments, because SMatrixDCSub -- the array the
      ! check compares against -- is allocated per rank. The tallies are
      ! combined below before anything is printed or tested.
      integer :: myrank, ifrag
#if defined(MPIV)
      integer :: ierror
      double precision :: ebuf_in(2), ebuf_out(2)
#endif

      if (.not.allocated(ndcbas) .or. .not.allocated(dnc_sub_nat)) then
         ierr = 59
         return
      endif

      myrank = 0
#if defined(MPIV)
      if (bMPI) myrank = quick_comm_rank
#endif

      devmax = 0.0d0
      capmax = 0.0d0
      emin_all = huge(1.0d0)
      emin_un_all = huge(1.0d0)
      nworst = 0
      nworst_un = 0

#if defined(MPIV)
      do ifrag = 1, mpi_dc_fragn(myrank)
         itt = mpi_dc_frag(myrank, ifrag)
#else
      do itt = 1, np
         ifrag = itt
#endif

         n = ndcbas(itt)
         nr = nbasisdc(itt)

         allocate(sfrag(n,n), work(n,n), evec(n,n), eval(n), stat=ialloc)
         if (ialloc /= 0) then
            ierr = 34
            return
         endif

         call dnc_frag_basis_enter(itt, io, ierr)
         if (ierr /= 0) return
         call dnc_frag_overlap(sfrag, n, ierr)
         if (ierr /= 0) return
         call dnc_frag_basis_exit(ierr)
         if (ierr /= 0) return

         ! 1. real block against the uncapped per-fragment overlap
         do i = 1, nr
            do j = 1, nr
               dev = abs(sfrag(i,j) - SMatrixDCSub(i,j,ifrag))
               devmax = max(devmax, dev)
            enddo
         enddo

         ! 3. how far the caps reach into the real block
         do i = nr+1, n
            do j = 1, nr
               capmax = max(capmax, abs(sfrag(i,j)))
            enddo
         enddo

         ! 2. smallest eigenvalue, capped and uncapped
         work(1:n,1:n) = sfrag(1:n,1:n)
         call MAT_DIAG(work, n, n, eval, evec)
         emin = minval(eval(1:n))
         if (emin .lt. emin_all) then
            emin_all = emin
            nworst = itt
         endif

         work(1:nr,1:nr) = sfrag(1:nr,1:nr)
         call MAT_DIAG(work(1:nr,1:nr), nr, nr, eval(1:nr), evec(1:nr,1:nr))
         emin_un = minval(eval(1:nr))
         if (emin_un .lt. emin_un_all) then
            emin_un_all = emin_un
            nworst_un = itt
         endif

         deallocate(sfrag, work, evec, eval)
      enddo

#if defined(MPIV)
      ! devmax and emin_all decide ierr below, so they have to be combined
      ! BEFORE the test and on every rank: a gate evaluated against one rank's
      ! share would let that rank return an error while the others walked on
      ! into DivideX, which under MPI is a hang rather than a diagnostic.
      if (bMPI) then
         call MPI_ALLREDUCE(MPI_IN_PLACE, devmax, 1, mpi_double_precision, MPI_MAX, &
                            quick_comm, IERROR)
         call MPI_ALLREDUCE(MPI_IN_PLACE, capmax, 1, mpi_double_precision, MPI_MAX, &
                            quick_comm, IERROR)
         ! Eigenvalue and the fragment it came from travel together, or the
         ! fragment number printed belongs to a different rank's minimum.
         ebuf_in(1) = emin_all
         ebuf_in(2) = dble(nworst)
         call MPI_ALLREDUCE(ebuf_in, ebuf_out, 1, MPI_2DOUBLE_PRECISION, MPI_MINLOC, &
                            quick_comm, IERROR)
         emin_all = ebuf_out(1)
         nworst   = nint(ebuf_out(2))

         ebuf_in(1) = emin_un_all
         ebuf_in(2) = dble(nworst_un)
         call MPI_ALLREDUCE(ebuf_in, ebuf_out, 1, MPI_2DOUBLE_PRECISION, MPI_MINLOC, &
                            quick_comm, IERROR)
         emin_un_all = ebuf_out(1)
         nworst_un   = nint(ebuf_out(2))
      endif
#endif

      ! Non-master ranks still have to reach the same verdict, because the
      ! caller returns on ierr collectively. They just do not print it.
      if (.not.master) then
         if (devmax .gt. 1.0d-12 .or. emin_all .le. 0.0d0) ierr = 59
         return
      endif

      write(io,'(a)')
      write(io,'(" ======= DnC CAPPED FRAGMENT OVERLAP (step 3) =======")')
      write(io,'("  real block vs uncapped S, max deviation = ",es12.4)') devmax
      write(io,'("  largest cap-to-real overlap element     = ",f12.6)') capmax
      write(io,'("  smallest eigenvalue, uncapped           = ",es12.4, &
         &"  (fragment ",i0,")")') emin_un_all, nworst_un
      write(io,'("  smallest eigenvalue, capped             = ",es12.4, &
         &"  (fragment ",i0,")")') emin_all, nworst

      if (devmax .gt. 1.0d-12) then
         write(io,'("  FAILED: the capped overlap does not reproduce the uncapped one on")')
         write(io,'("  the real atoms. Both describe the same functions at the same")')
         write(io,'("  centres, so they must agree to roundoff. Either the fragment basis")')
         write(io,'("  or its index ordering disagrees with DnC''s local convention.")')
         write(io,'(" ====================================================")')
         ierr = 59
         return
      endif

      if (emin_all .le. 0.0d0) then
         write(io,'("  FAILED: the capped overlap matrix is not positive definite.")')
         write(io,'("  divideX forms Sminhalf as eigenvalue**(-0.5) with no screening, so")')
         write(io,'("  this would give NaN and a plausible, wrong answer rather than an")')
         write(io,'("  error. Capping cannot proceed on this partition.")')
         write(io,'(" ====================================================")')
         ierr = 59
         return
      endif

      if (emin_all .lt. 1.0d-4) then
         write(io,'("  WARNING: the smallest capped eigenvalue is below 1e-4, the")')
         write(io,'("  threshold at which the GLOBAL path refuses a basis as near")')
         write(io,'("  linearly dependent (ierr = 46). The per-fragment path has no such")')
         write(io,'("  guard, so X_k will be formed anyway and will be large. Treat any")')
         write(io,'("  energy from this partition as suspect.")')
      else
         write(io,'("  Every capped fragment overlap is well conditioned, and the real")')
         write(io,'("  block reproduces the uncapped overlap to roundoff.")')
      endif
      write(io,'(" ====================================================")')
      write(io,'(a)')

   end subroutine dnc_check_frag_overlap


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
