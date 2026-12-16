#include "util.fh"
!
!       quick_mfcc_species_module.f90
!
! Residue classification for the MFCC fragmentation.
!
! MFCC cuts a peptide chain between residues and caps the cuts, which only has
! meaning for amino acids. Everything else in a prepared structure - solvent,
! ions, ligands - has to be told apart from the chain and handled whole.
!
! Classification is by residue NAME, not by looking for backbone atom names,
! and that is deliberate. Testing "does this residue have N, CA and C" would be
! circular, because the backbone scan it feeds is the thing being protected:
! benzamidine in the Trypsin structure carries an atom whose name field is
! exactly ' C  ', the backbone carbonyl name, and an unfiltered scan counts it
! as a backbone carbon and shifts every fragment boundary after it.
!

module quick_mfcc_species_module
   implicit none
   private
   public :: mfcc_is_amino_acid, mfcc_species_charge, mfcc_species_kind, mfcc_upcase
   public :: mfcc_chg_read, mfcc_chg_lookup, mfcc_chg_free
   public :: mfcc_chg_n, mfcc_chg_name, mfcc_chg_seq, mfcc_chg_val, mfcc_chg_used

   !--------------------------------------------------------------------!
   ! User-supplied charge overrides, read from <stem>.charges when the   !
   ! MFCCCHG keyword is given.                                           !
   !                                                                     !
   ! The charge of a standard residue can be worked out from its name    !
   ! and the hydrogens bonded to its charged groups, which is what       !
   ! mfcc_species_charge and the detection pass in mfcc_start do. A       !
   ! ligand cannot: BEN is benzamidine, whose amidinium group carries a   !
   ! +1 that nothing in the residue name reveals, and getting it wrong    !
   ! is not a small error -- neutral C7H9N2 has 65 electrons, so the      !
   ! fragment is not even closed shell. Hence this table, which lets the  !
   ! user state the charge of any residue by name and number.            !
   !--------------------------------------------------------------------!
   integer :: mfcc_chg_n = 0
   character(len=4), allocatable :: mfcc_chg_name(:)
   integer, allocatable :: mfcc_chg_seq(:)
   integer, allocatable :: mfcc_chg_val(:)
   ! Set when an entry has been matched to a residue, so mfcc_start can
   ! complain about one that matched nothing rather than ignore it.
   logical, allocatable :: mfcc_chg_used(:)

   ! The twenty standard residues plus the protonation and linkage variants
   ! AMBER writes, which are what actually turn up in prepared files: LYN
   ! neutral lysine, HID/HIE/HIP the histidine states, CYX disulfide-bonded
   ! cysteine, CYM deprotonated, ASH/GLH protonated acids, HYP hydroxyproline,
   ! ACE/NME/NHE the terminal caps.
   !
   ! CHARMM writes the histidine states under different names: HSD and HSE are
   ! the two neutral tautomers (proton on ND1 and on NE2, so HSD = HID and
   ! HSE = HIE) and HSP is the protonated, +1 form (= HIP). They are ordinary
   ! chain residues; omitting them put every histidine of a CHARMM-prepared
   ! structure into the standalone-fragment list and broke the backbone scan
   ! at each one.
   !
   ! Residue names are held in four characters, not three. The pdb standard
   ! puts the name in columns 18:20, but CHARMM and the force fields derived
   ! from it write four-character names into 18:21 -- POPC, POPS, CHL1, TIP3,
   ! PAPC, SDPC, PSPC. Reading only three characters mapped POPC and POPS both
   ! onto POP, and those two differ in exactly the thing that matters: POPS
   ! carries -1 and POPC is neutral, so a membrane of 57 POPC and 20 POPS lost
   ! 20 units of charge with nothing left in the name to recover it from.
   ! Three-character names simply occupy the first three and compare the same,
   ! because every name here is left-justified by adjustl before use.
   integer, parameter :: NAA = 40
   character(len=4), parameter :: AA_NAMES(NAA) = [ character(len=4) :: &
      'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE', &
      'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL', &
      'LYN','HID','HIE','HIP','CYX','CYM','ASH','GLH','HYP','ARN', &
      'ACE','NME','NHE','TYM','SEC','PYL','MSE', &
      'HSD','HSE','HSP' ]

   ! Water, by every name the common force fields give it. TIP3 and TIP4 used
   ! to be matched only by accident: the name was read three characters wide,
   ! so TIP3 arrived as TIP and hit the entry below it. Once the name is read
   ! in full that coincidence disappears, and the four-character spellings have
   ! to be listed explicitly or every water in a CHARMM file stops being
   ! recognised as solvent.
   integer, parameter :: NSOLV = 10
   character(len=4), parameter :: SOLV_NAMES(NSOLV) = [ character(len=4) :: &
      'WAT','HOH','SOL','T3P','TIP','TIP3','TIP4','TIP5','SPC','SPCE' ]

   ! Membrane lipids and sterols. These are polyatomic, so they cannot be
   ! carried by the monatomic ion table, and until they are named here every
   ! one of them is an unrecognised residue that the caller warns about and
   ! treats as neutral. For the phosphocholines, the phosphoethanolamines and
   ! sphingomyelin that guess is right -- the phosphate -1 and the quaternary
   ! amine +1 cancel -- but for phosphatidylserine it is not, and a membrane
   ! built from POPC and POPS is exactly where the error shows up.
   !
   ! The charges here are formal charges at neutral pH. They are stated from
   ! the chemistry of the head group, not measured from the structure, so a
   ! file that protonates a head group differently needs MFCCCHG to say so.
   integer, parameter :: NLIP0 = 12
   character(len=4), parameter :: LIPID_NEUTRAL(NLIP0) = [ character(len=4) :: &
      'POPC','PAPC','SDPC','PSPC','DOPC','DPPC','DMPC', &   ! phosphocholines
      'POPE','DOPE', &                                      ! phosphoethanolamines
      'SSM','PSM', &                                        ! sphingomyelins
      'CHL1' ]                                              ! cholesterol (CHARMM)

   ! Anionic head groups: the phosphate -1 is not cancelled. Phosphatidylserine
   ! carries a carboxylate -1 and an ammonium +1 as well, which cancel, leaving
   ! the phosphate; phosphatidylglycerol and phosphatidylinositol have neutral
   ! head groups over the phosphate.
   integer, parameter :: NLIPM = 6
   character(len=4), parameter :: LIPID_ANIONIC(NLIPM) = [ character(len=4) :: &
      'POPS','DOPS', &                                      ! phosphatidylserines
      'POPG','DOPG', &                                      ! phosphatidylglycerols
      'POPI','SAPI' ]                                       ! phosphatidylinositols

contains

   !--------------------------------------------------------------------!
   ! Is this residue part of a peptide chain?                           !
   !--------------------------------------------------------------------!
   logical function mfcc_is_amino_acid(resnm) result(isaa)
      implicit none
      character(len=*), intent(in) :: resnm
      character(len=4) :: r
      integer :: i

      r = adjustl(resnm)
      call mfcc_upcase(r)
      isaa = .false.
      do i = 1, NAA
         if (r .eq. AA_NAMES(i)) then
            isaa = .true.
            return
         endif
      enddo
   end function mfcc_is_amino_acid


   !--------------------------------------------------------------------!
   ! Kind of non-peptide residue, for reporting only.                   !
   !   1 solvent   2 monatomic   3 polyatomic (ligand)   4 lipid/sterol   !
   !--------------------------------------------------------------------!
   integer function mfcc_species_kind(resnm, nat) result(kind)
      implicit none
      character(len=*), intent(in) :: resnm
      integer, intent(in) :: nat
      character(len=4) :: r
      integer :: i

      r = adjustl(resnm)
      call mfcc_upcase(r)

      kind = 3
      do i = 1, NSOLV
         if (r .eq. SOLV_NAMES(i)) then
            kind = 1
            return
         endif
      enddo
      do i = 1, NLIP0
         if (r .eq. LIPID_NEUTRAL(i)) then
            kind = 4
            return
         endif
      enddo
      do i = 1, NLIPM
         if (r .eq. LIPID_ANIONIC(i)) then
            kind = 4
            return
         endif
      enddo
      if (nat .eq. 1) kind = 2
   end function mfcc_species_kind


   !--------------------------------------------------------------------!
   ! Formal charge of a non-peptide residue.                            !
   !                                                                    !
   ! Solvent is neutral and the common monatomic ions are tabulated. An  !
   ! unrecognised residue returns zero with unknown set, because the     !
   ! charge of an arbitrary ligand cannot be had from its name. The      !
   ! caller warns, and the closed-shell parity test in mfcc_set_submol   !
   ! catches it when neutral turns out to be the wrong guess.            !
   !--------------------------------------------------------------------!
   integer function mfcc_species_charge(resnm, nat, unknown) result(chg)
      implicit none
      character(len=*), intent(in) :: resnm
      integer, intent(in) :: nat
      logical, intent(out) :: unknown
      character(len=4) :: r
      integer :: i

      r = adjustl(resnm)
      call mfcc_upcase(r)
      unknown = .false.
      chg = 0

      ! Solvent, hydroxide and the lipids are named independently of their
      ! atom count, so they are settled before the monatomic guard below.
      do i = 1, NSOLV
         if (r .eq. SOLV_NAMES(i)) then
            chg = 0
            return
         endif
      enddo
      do i = 1, NLIP0
         if (r .eq. LIPID_NEUTRAL(i)) then
            chg = 0
            return
         endif
      enddo
      do i = 1, NLIPM
         if (r .eq. LIPID_ANIONIC(i)) then
            chg = -1
            return
         endif
      enddo
      if (r .eq. 'OH') then
         chg = -1
         return
      endif

      ! Everything below is a monatomic ion, so a residue carrying more than
      ! one atom cannot be one however it is named. The guard matters because
      ! these short names are not unique across conventions: CLA is
      ! chloride in CHARMM but chlorophyll a in the PDB chemical component
      ! dictionary, and CA is calcium in the PDB but reads as an alpha carbon
      ! elsewhere. Requiring nat == 1 makes the wrong reading impossible
      ! rather than merely unlikely, and a multi-atom residue with one of
      ! these names falls through to unknown, which the caller warns about.
      if (nat .ne. 1) then
         unknown = .true.
         chg = 0
         return
      endif

      select case (r)
      ! SOD and CLA are the CHARMM names for sodium and chloride.
      case ('NA','LI','K','RB','CS','AG','SOD')
         chg = 1
      case ('MG','CA','ZN','MN','NI','CO','SR','BA','CU')
         chg = 2
      case ('AL','CR')
         chg = 3
      case ('CL','BR','F','I','CLA')
         chg = -1
      case default
         unknown = .true.
         chg = 0
      end select
   end function mfcc_species_charge


   !--------------------------------------------------------------------!
   ! mfcc_chg_read                                                      !
   !                                                                    !
   ! Read the charge override table. One residue per line:              !
   !                                                                    !
   !     # residue  resSeq  charge                                      !
   !     BEN 225 +1                                                     !
   !     CA  224 +2                                                     !
   !                                                                    !
   ! Blank lines and lines beginning # or ! are ignored, the three       !
   ! fields are read list-directed so any amount of whitespace between   !
   ! them is fine, and the charge may be written +1, 1 or -1.           !
   !                                                                    !
   ! Nothing is validated against the structure here, because this runs  !
   ! before the pdb is known; mfcc_start matches each entry to a residue !
   ! and is what rejects a name or number that does not exist.          !
   !--------------------------------------------------------------------!
   subroutine mfcc_chg_read(funit, fname, io, ierr)
      implicit none
      integer, intent(in) :: funit        ! unit to use
      character(len=*), intent(in) :: fname
      integer, intent(in) :: io           ! output unit for messages
      integer, intent(inout) :: ierr

      character(len=200) :: line
      character(len=4) :: nm
      integer :: ios, nline, k, iseq, ival, ia, j
      logical :: exists

      call mfcc_chg_free()

      inquire(file=fname, exist=exists)
      if (.not.exists) then
         write(io,'(" MFCCCHG was requested but the charge file was not found: ",a)') trim(fname)
         ierr = 49
         return
      endif

      ! Two passes: count the data lines, then read them. Simpler than growing
      ! the arrays, and the file is a handful of lines.
      do k = 1, 2
         if (k .eq. 2) then
            allocate(mfcc_chg_name(max(nline,1)), mfcc_chg_seq(max(nline,1)), &
                     mfcc_chg_val(max(nline,1)), mfcc_chg_used(max(nline,1)), stat=ia)
            if (ia /= 0) then
               ierr = 34
               return
            endif
            mfcc_chg_name = '    '
            mfcc_chg_seq = 0
            mfcc_chg_val = 0
            mfcc_chg_used = .false.
         endif

         open(funit, file=fname, status='OLD', form='FORMATTED', action='READ', iostat=ios)
         if (ios /= 0) then
            write(io,'(" Could not open the MFCC charge file: ",a)') trim(fname)
            ierr = 49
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
            if (k .eq. 1) cycle

            read(line,*,iostat=ios) nm, iseq, ival
            if (ios /= 0) then
               write(io,'(" Could not parse line ",i0," of ",a,":")') nline, trim(fname)
               write(io,'("   ",a)') trim(line)
               write(io,'(" Expected: residue name, residue number, charge (e.g. BEN 225 +1)")')
               close(funit)
               ierr = 49
               return
            endif
            call mfcc_upcase(nm)
            mfcc_chg_name(nline) = nm
            mfcc_chg_seq(nline) = iseq
            mfcc_chg_val(nline) = ival
         enddo
         close(funit)
      enddo

      mfcc_chg_n = nline

      ! Two entries for the same residue would make the result depend on the
      ! order they happen to be scanned in. The same number under two different
      ! names is not a duplicate, though: a pdb that restarts its numbering per
      ! segment can hold a ligand and an ion that share a number, and naming
      ! both is the only way to charge both.
      do k = 1, mfcc_chg_n
         do j = k+1, mfcc_chg_n
            if (mfcc_chg_seq(j) .eq. mfcc_chg_seq(k) .and. &
                mfcc_chg_name(j) .eq. mfcc_chg_name(k)) then
               write(io,'(" Residue ",a,1x,i0," is listed twice in ",a)') &
                     trim(mfcc_chg_name(k)), mfcc_chg_seq(k), trim(fname)
               ierr = 49
               return
            endif
         enddo
      enddo

      if (mfcc_chg_n .eq. 0) then
         write(io,'(" MFCCCHG was requested but ",a," holds no entries.")') trim(fname)
         ierr = 49
         return
      endif

   end subroutine mfcc_chg_read


   !--------------------------------------------------------------------!
   ! mfcc_chg_lookup                                                    !
   !                                                                    !
   ! Is there an override for this residue? Matching is on the residue    !
   ! name and number together, because the number alone is not an         !
   ! identity: a pdb that restarts numbering per segment can carry a       !
   ! ligand and a chloride both numbered 501.                             !
   !                                                                     !
   ! There is deliberately no check that a number carrying a different    !
   ! name is a user error. It cannot be told apart from a number          !
   ! legitimately shared by two residues, and treating it as an error     !
   ! aborted a run whose override was perfectly well formed -- the        !
   ! chloride sharing 501 with the ligand tripped it. A name that matches !
   ! nothing is caught instead by the unused-entry check in mfcc_start,   !
   ! which is unambiguous: every entry must have applied to some residue. !
   !--------------------------------------------------------------------!
   subroutine mfcc_chg_lookup(iseq, resnm, chg, found)
      implicit none
      integer, intent(in) :: iseq
      character(len=*), intent(in) :: resnm
      integer, intent(out) :: chg
      logical, intent(out) :: found
      integer :: k
      character(len=4) :: r

      chg = 0
      found = .false.
      if (mfcc_chg_n .le. 0) return

      r = adjustl(resnm)
      call mfcc_upcase(r)

      do k = 1, mfcc_chg_n
         if (mfcc_chg_seq(k) .ne. iseq) cycle
         if (mfcc_chg_name(k) .ne. r) cycle
         found = .true.
         chg = mfcc_chg_val(k)
         mfcc_chg_used(k) = .true.
         return
      enddo

   end subroutine mfcc_chg_lookup


   subroutine mfcc_chg_free()
      implicit none
      if (allocated(mfcc_chg_name)) deallocate(mfcc_chg_name)
      if (allocated(mfcc_chg_seq))  deallocate(mfcc_chg_seq)
      if (allocated(mfcc_chg_val))  deallocate(mfcc_chg_val)
      if (allocated(mfcc_chg_used)) deallocate(mfcc_chg_used)
      mfcc_chg_n = 0
   end subroutine mfcc_chg_free


   ! Length-agnostic: it was fixed at three characters, which silently left the
   ! fourth character of a CHARMM residue name in whatever case the file used.
   subroutine mfcc_upcase(r)
      implicit none
      character(len=*), intent(inout) :: r
      integer :: i, ic
      do i = 1, len(r)
         ic = ichar(r(i:i))
         if (ic .ge. 97 .and. ic .le. 122) r(i:i) = char(ic-32)
      enddo
   end subroutine mfcc_upcase

end module quick_mfcc_species_module
