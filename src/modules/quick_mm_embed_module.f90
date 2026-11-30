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

      allocate(mm_list_xyz(3,natom), mm_list_chg(natom), mm_in_qm(natom), stat=ialloc)
      if (ialloc /= 0) then
         ierr = 34
         return
      endif

      mm_list_xyz = 0.0d0
      mm_list_chg = 0.0d0
      mm_in_qm = .false.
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
      if (.not.allocated(mm_in_qm)) then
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
      do j = 1, dcsubn(itt)
         mm_in_qm(dcsub(itt,j)) = .true.
      enddo

      do iat = 1, natom
         if (.not.mm_in_qm(iat)) then
            mm_list_n = mm_list_n + 1
            mm_list_xyz(1,mm_list_n) = quick_molspec%xyz(1,iat)
            mm_list_xyz(2,mm_list_n) = quick_molspec%xyz(2,iat)
            mm_list_xyz(3,mm_list_n) = quick_molspec%xyz(3,iat)
            mm_list_chg(mm_list_n) = mm_atom_chg(iat)
         endif
      enddo

      do j = 1, dcsubn(itt)
         mm_in_qm(dcsub(itt,j)) = .false.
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

      integer :: itt, j, k, natom, nbad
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

         if (mm_list_n + dcsubn(itt) /= natom) then
            write(io,'(" MMEMBED: fragment ",i0," partitions ",i0," QM + ",i0, &
               &" MM atoms, which is not natom = ",i0)') &
               itt, dcsubn(itt), mm_list_n, natom
            nbad = nbad + 1
         endif

         qsum = 0.0d0
         do j = 1, mm_list_n
            qsum = qsum + mm_list_chg(j)
         enddo
         qqm = 0.0d0
         do j = 1, dcsubn(itt)
            qqm = qqm + mm_atom_chg(dcsub(itt,j))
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
   subroutine mm_embed_set_frag(itt, ierr)
      use quick_divcon_module, only: np, dcsub, dcsubn, kshells, kshellf
      use quick_basis_module, only: jshell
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

      mm_shell_in_frag = .false.
      do j = 1, dcsubn(itt)
         iat = dcsub(itt,j)
         do k = kshells(iat), kshellf(iat)
            mm_shell_in_frag(k) = .true.
         enddo
      enddo

      mm_active_frag = itt

   end subroutine mm_embed_set_frag


   subroutine mm_embed_clear_frag()
      implicit none
      mm_active_frag = 0
   end subroutine mm_embed_clear_frag


   subroutine mm_embed_free()
      implicit none

      if (allocated(mm_atom_chg)) deallocate(mm_atom_chg)
      if (allocated(mm_list_xyz)) deallocate(mm_list_xyz)
      if (allocated(mm_list_chg)) deallocate(mm_list_chg)
      if (allocated(mm_in_qm))    deallocate(mm_in_qm)
      if (allocated(mm_shell_in_frag)) deallocate(mm_shell_in_frag)
      mm_active_frag = 0
      mm_list_n = 0
      mm_embed_ready = .false.

   end subroutine mm_embed_free


end module quick_mm_embed_module
