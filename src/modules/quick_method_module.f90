!
!	quick_method_module.f90
!	new_quick
!
!	Created by Yipu Miao on 2/18/11.
!	Copyright 2011 University of Florida. All rights reserved.
!
#include "util.fh"


#define FUNCTIONAL_ID_SIZE (10)


module quick_method_module
    use quick_constants_module, only: LEASTCUTOFF
    use quick_input_parser_module, only: read

    implicit none

    type quick_method_type

        ! the first section includes some elements of namelist is for the QM method that is going to use
        logical :: HF =  .false.       ! HF
        logical :: DFT =  .false.      ! DFT
        logical :: MP2 =  .false.      ! MP2

        !Madu Manathunga 05/30/2019 We should get rid of these functional
        !variables in future. Instead, we call funcationals from libxc
        logical :: B3LYP = .false.     ! B3LYP
        logical :: BLYP = .false.      ! BLYP
        logical :: BPW91 = .false.     ! BPW91
        logical :: MPW91LYP = .false.  ! MPW91LYP
        logical :: MPW91PW91 = .false. ! MPW91PW91
        logical :: SEDFT = .false.     ! Semi-Empirical DFT
        logical :: edisp= .false.      ! Emperical Dispersion
        logical :: DFTD2= .false.      ! DFT-D2 dispersion correction
        logical :: DFTD3= .false.      ! D3 correction with zero damping
        logical :: DFTD3BJ= .false.    ! D3 correction with BJ damping
        logical :: DFTD3M= .false.     ! Modified D3 correction with zero damping
        logical :: DFTD3MBJ= .false.   ! Modified D3 correction with BJ damping

        logical :: PBSOL = .false.     ! PB Solvent
        logical :: UNRST =  .false.    ! Unrestricted

        ! the second section includes some advanced option
        logical :: debug =  .false.    ! debug mode
        logical :: nodirect = .false.  ! conventional scf
        logical :: readden = .false.  ! flag to read density matrix
        integer :: readxyz = -1       ! flag to read coordinates
        logical :: writechk = .false. ! flag to checkpoint data
        logical :: writeqmdata = .false. ! flag to export basis/MO/SCF data for external packages
        logical :: readSAD = .true.    ! flag to read SAD guess
        logical :: writeSAD = .false.  ! flag to write SAD guess
        logical :: diisSCF =  .false.  ! DIIS SCF
        logical :: prtGap =  .false.   ! flag to print HOMO-LUMO gap
        logical :: opt =  .false.      ! optimization
        logical :: grad = .false.      ! if calculate gradient
        logical :: analGrad =  .false. ! Analytical Gradient
        logical :: analHess =  .false. ! Analytical Hessian Matrix
        logical :: esp_charge =  .false.    ! ESP charge on atoms
        double precision :: espgrid_spacing =  0.25    ! grid density (in Angstroms) to obtain ESP charge
        character(len=5) :: vdw_radii       ! Van der waals radius type
        logical :: esp_grid =  .false.      ! Electrostatic potential on a grid (ESP)
        logical :: efield_grid =  .false.   ! Electrostatic field (EFIELD)
        logical :: efg_grid =  .false.      ! Electrostatic field gradient (EFG)
        logical :: diisOpt =  .false.  ! DIIS Optimization
        logical :: core =  .false.     ! Add core
        logical :: annil =  .false.    ! Annil Spin Contamination
        logical :: freq =  .false.     ! Frenquency calculation
        logical :: zmat = .false.      ! Z-matrix
        logical :: dipole = .false.    ! Dipole Momenta
        logical :: printEnergy = &
             & .true.! Print Energy each cycle, since it's cheap but useful, set it's true for default.
        logical :: hasF= .false.       ! If f functions present
        logical :: calcDens = .false.  ! calculate density
        logical :: calcDensLap = .false. !calculate density lap
        logical :: sadmo = .false.     ! Force SAD to become idempotent and generate MO coefficients

        double precision :: gridSpacing = 0.1d0
                                       ! Density file gridspacing
        double precision :: lapGridSpacing = 0.1d0
                                       ! Density lapcacian file gridspacing

        logical :: PDB = .false.       ! PDB input
        logical :: extCharges = .false.! external charge (x,y,z,q)
        logical :: ext_grid = .false.  ! external grid points (x,y,z)
        logical :: extgrid_angstrom = &
             & .false.  ! will print external X, Y, Z points in Angstrom as opposed to Bohr in properties file


        ! those methods are mostly for research use
        logical :: FMM = .false.       ! Fast Multipole
        logical :: DIVCON = .false.    ! Div&Con
        logical :: DCMP2only = .false. ! Canonical HF and Div&Con for MP2 only
        logical :: gpuOnTheFly = .false. ! GPU on-the-fly AB/P/Xcoeff recompute for DnC (see quick_basis_module's gpu_eri_onthefly); opt-in, DnC-only
        integer :: ifragbasis = 1      ! =2.residue basis,=1.atom basis(DEFUALT),=3 non-h atom basis

        ! this part is Div&Con options
        logical :: BEoff = .false.
        logical :: QCint = .false.
        logical :: OWNfrag = .false.

        ! this is DFT grid
        integer :: iSG = 1             ! =0. SG0, =1. SG1(DEFAULT)

        ! Level shift
        integer :: LShift_cycle = 3              ! After what cycle allow Level shifting
        double precision :: LShift_err = 0.1d0   ! Minimum error for allowing Level shifting
        double precision :: LShift_gap = 0.2d0   ! Maximum HOMO-LUMO gap to allow Level shifting

        ! Initial guess part
        logical :: SAD = .true.        ! SAD initial guess(default)
        logical :: MFCC = .false.      ! MFCC
        logical :: fragxyz = .false.   ! dump fragment geometries as xyz
        logical :: mfccpure = .false.  ! purify the MFCC guess density (MFCCPURE)
        logical :: mfccfrag = .false.  ! fragment only, no SCF and no guess (MFCCFRAG)
        logical :: mfccrpt = .false.   ! reuse one SCF per repeated species (MFCC RPT)
        logical :: mfccchg = .false.   ! read per-residue charge overrides (MFCCCHG)
        logical :: mmembed = .false.   ! MM-embedded Coulomb DnC variant (MMEMBED)
        ! Which atoms count as QM under MMEMBED. The two choices are different
        ! methods, not different implementations, so the active one is always
        ! printed in the job card.
        !   1 = MMSUBSYS: QM region of fragment k is subsystem k (core+buffer)
        !   2 = MMPAIR:   QM region of a basis pair is the atoms sharing a
        !                 fragment with both of that pair's atoms
        integer :: mmscope = 1
        ! Distance cutoff on the MM charges seen by one fragment, Angstrom.
        ! 0 means no cutoff, which leaves the embedding term quadratic in the
        ! system size; a finite value is what makes it linear.
        double precision :: mmcutoff = 0.0d0
        ! Build the operator per fragment but leave the two-electron term
        ! unrestricted. The per-fragment path must then reproduce the sliced
        ! global one bit for bit, which is the regression gate for the
        ! restructuring. Validation mode only -- it costs np global builds.
        logical :: mmnotrunc = .false.
        ! Extend every DnC subsystem by one covalent shell, so no subsystem
        ! boundary cuts a covalent bond. A property of the PARTITION, not of
        ! MMEMBED -- exposed on its own so plain DnC can use the same
        ! partition, which is what makes a like-for-like reference possible.
        ! MMEMBED switches it on because the method needs it; see
        ! AI_Checkpoint/04_OPEN_BUG.md.
        logical :: bondcomplete = .false.
        ! MMANNIH diagnostic: delete the MM charge on atoms within this many
        ! covalent shells of a fragment's QM region (the Z1/Z2/Z3 family).
        ! 0 is off. A near-field monopole inside the charge-penetration region
        ! over-polarises the orbital it sits next to; deleting it measures how
        ! much of the residual MMSUBSYS error is electrostatic in origin, and
        ! so whether MFCC-style capping is the repair worth funding.
        ! See AI_Checkpoint/06_CAPPING_OPTION.md.
        integer :: mmannih = 0
        ! Redistribute the annihilated charge onto surviving MM neighbours
        ! instead of simply deleting it, conserving the total MM charge: the
        ! RC scheme rather than Z1/Z2/Z3. Measuring both separates "the
        ! monopole was too close" from "the total field was wrong".
        logical :: mmredist = .false.
        ! MMCOMP: per-fragment electron-count compensation at the cut bonds.
        ! Each fragment's environment model (intra-subsystem two-electron
        ! term + outside point charges) misses the overlap density of every
        ! bond its boundary cuts. Each SCF cycle the missing charge is
        ! measured from the current density and placed as point charges at
        ! the cut-bond midpoints, split by each bond's overlap population.
        logical :: mmcomp = .false.
        ! MMCOMPSITE: where the compensating charge is PUT. The charge itself is
        ! identical in every case; only the site changes.
        !   0 = BOND MIDPOINT (original; the only behaviour before this option)
        !   1 = OUTSIDE ATOM of the cut bond. No basis function of this fragment
        !       sits there, so the monopole cannot penetrate this fragment's
        !       density; in effect it adjusts that frontier atom's MM charge.
        !   2 = INSIDE ATOM of the cut bond, where a Mulliken partition assigns
        !       the missing share -- but directly on a QM nucleus.
        !   3 = SPREAD evenly over the fragment's NON-FRONTIER atoms, after
        !       Giese/York mDC (JCTC 2014, 10, 1086): they fix the frontier
        !       charges and renormalise the excess onto the remaining atoms.
        !
        ! THIS OPTION IS A RECORDED NEGATIVE RESULT. It was added to test whether
        ! placement could rescue MMCOMP; it cannot, and it is kept only so the
        ! measurement is reproducible. Error vs full QM, kcal/mol:
        !
        !              site 1 out    site 0 mid    site 2 in    site 3 spread
        !   gly6+w rb4     -377.4         -4.5        +278.8       diverges
        !   Trp-cage rb4  -4315.0      +2229.4       +7622.9       (not run)
        !
        ! Monotonic out->mid->in on both systems, and `qcomp` is constant to
        ! three decimals across sites -- so the whole ~12000 kcal/mol span on
        ! Trp-cage is placement alone, four orders of magnitude above the ~1
        ! kcal/mol target. The bracket also contains the exact answer on both
        ! systems but at a DIFFERENT crossing point (gly6 at the midpoint,
        ! Trp-cage between outside and midpoint), so placement is a per-system
        ! fitted parameter, not a physical choice. Site 1 additionally fails to
        ! converge (49+ cycles, 49 kcal/mol oscillation) and site 3 diverges.
        ! Root cause: the missing quantity is the cross-boundary overlap density
        ! P_ab*S_ab, a distributed signed off-diagonal object. mDC can use
        ! monopoles because its multipoles are OUTWARD-facing, seen by other
        ! fragments at multipole-valid range; this one is INWARD-facing, ~1 bohr
        ! inside the density it acts on, deep in the penetration regime where no
        ! multipole expansion converges. No choice of site fixes that, and
        ! MMCOMP never beat plain DnC at equal radius on either system
        ! (gly6 +0.53 vs -4.47; Trp-cage +19.21 vs +2229).
        integer :: mmcompsite = 0
        ! DNCCAP: place a hydrogen on every covalent bond that crosses a DnC
        ! subsystem boundary. Route (a) of the MMEMBED accuracy plan. At this
        ! step the caps are geometry only -- built, counted and reported, with
        ! no basis functions and so no effect on any energy. Works with or
        ! without MMEMBED, so the placement can be inspected against plain DnC.
        logical :: dnccap = .false.
        ! DNCCAPOP: let the cap functions into the fragment operator, overlap,
        ! orthogonalisation and diagonalization -- route (a) step 4b. DNCCAP
        ! alone stops at step 4a, where the caps exist as geometry and basis
        ! and each fragment operator is built in the fragment's own basis, but
        ! the cap block is dropped before the operator is stored. Keeping the
        ! two keywords apart is what keeps step 4a's equivalence gate runnable:
        ! with DNCCAP alone the per-fragment build must reproduce the
        ! global-index MMSUBSYS build bit for bit, and that check is the only
        ! proof the fragment-basis machinery is right. Requires DNCCAP.
        logical :: dnccapop = .false.
        ! DNCCAPZ: nuclear charge of a cap hydrogen. 1.0 is a real hydrogen.
        ! 0.0 makes the caps ghost atoms -- their basis functions are present
        ! but they carry no nucleus -- which separates "the cap basis extended
        ! the fragment" from "the cap nucleus leaked into the energy". The cap
        ! still contributes its basis functions and whatever electrons the
        ! shared Fermi level puts in them either way.
        double precision :: dnccapz = 1.0d0
        logical :: dncfrag = .false.   ! DnC fragment only, no SCF (DNCFRAG)
        logical :: densdiis = .false.  ! DnC: Pulay mixing on the density instead
                                       ! of Fock DIIS on FDS-SDF (DENSDIIS)

        ! this part is about ECP
        logical :: ecp                 ! ECP
        logical :: custECP             ! Custom ECP

        ! max cycles for scf or opt
        integer :: iscf = 200          ! max scf cycles
        integer :: iscf_sad = 200      ! max scf cycles for sad guess
        integer :: iopt = 0            ! max opt cycles

        ! Maximum number of DIIS error vectors for scf convergence.
        integer :: maxdiisscf = 10

        ! start cycle for delta density cycle
        integer :: ncyc = 3

        ! following are some cutoff criteria
        double precision :: coreIntegralCutoff = 1.0d-12 ! cutoff for 1e integral prescreening
        double precision :: integralCutoff = 1.0d-10   ! integral cutoff
        double precision :: leastIntegralCutoff = LEASTCUTOFF  ! the smallest cutoff
        double precision :: maxIntegralCutoff = 1.0d-12
        double precision :: primLimit      = 1.0d-11   ! prime cutoff
        double precision :: gradCutoff     = 1.0d-7   ! gradient cutoff
        double precision :: DMCutoff       = 1.0d-10  ! density matrix cutoff
        double precision :: XCCutoff       = 1.0d-8   ! exchange correlation cutoff
        logical :: isDefaultCutoff         = .true.
        double precision :: DNCRB          = 7.0d0    ! buffer region size in DIVCON
        double precision :: DNCRB2         = 0.0d0    ! buffer region 2 size in DIVCON
        ! COULCUT: hard distance cutoff (Angstrom) on the Coulomb interaction
        ! between charge distributions. 0 = off (the default), which leaves
        ! every Coulomb term exactly as before.
        !
        ! This is NOT the same thing as `cutoff=`. That one screens on the
        ! Schwarz magnitude bound sqrt((IJ|IJ))*sqrt((KL|KL)), which is
        ! independent of the bra-ket separation and so never decays with
        ! distance -- which is precisely why the two-electron term stays
        ! O(N^2) however tight `cutoff=` is made. COULCUT supplies the
        ! distance screen that is missing, making the Coulomb work O(N).
        !
        ! All three Coulomb components (e-e, n-e, n-n) are truncated at the
        ! same R; truncating only e-e leaves the unbalanced nuclear
        ! attraction and is catastrophic, not approximate. Full derivation,
        ! the cancellation argument and the known residual are in
        ! quick_coulcut_module.f90.
        double precision :: coulcut        = 0.0d0
        ! Contact cutoff (Angstrom) for MFCC connection terms: residues at least
        ! three apart in sequence that approach within this distance get an extra
        ! correction block. Hydrogen bond range by default.
        double precision :: MFCCCUT        = 3.0d0
        logical :: isDefaultXCCutoff       = .true.
        logical :: isDefaultDNCRB          = .true.
        logical :: isDefaultDNCRB2          = .true.

        !tol
        double precision :: pmaxrms        = 1.0d-6   ! density matrix convergence criteria
        double precision :: basisCutoff    = 1.0d-6  ! basis set cutoff
        double precision :: overlapCutoff  = 1.0d-5  ! cutoff for near-linear dependency
        !signif

        ! following are some gradient cutoff criteria
        double precision :: stepMax        = .1d0/0.529177249d0 ! max change of one step
        double precision :: geoMaxCrt      = .0018d0  ! max geometry change
        double precision :: gRMSCrt        = .0012d0  ! geometry rms change
        double precision :: gradMaxCrt     = .00045d0 ! max gradient change
        double precision :: gNormCrt       = .00030d0 ! gradient normalization
        double precision :: EChange        = 1.0d-6   ! Energy change

        !Madu Manathunga 05/30/2019
        !Following variables facilitates the use of libxc functionals
        logical :: uselibxc = .false.
        integer :: xc_polarization = 0
        !Following holds functional ids. Currently only holds two functionals.
        integer, dimension(FUNCTIONAL_ID_SIZE) :: functional_id
        double precision :: x_hybrid_coeff  = 1.0d0 !Amount of exchange contribution. 1.0 for HF.
        integer :: nof_functionals = 0

        logical :: uscf_conv     = .false.
        logical :: scf_conv      = .false.
        logical :: allow_bad_scf        = .false.
        logical :: diffuse_basis_funcs = .false.    ! if basis set contains diffuse functions
        logical :: coarse_cutoff = .false.          ! use coarse cutoffs in SCF and gradient 
        logical :: tight_cutoff  = .false.          ! use coarse cutoffs in SCF and gradient

        logical :: usedlfind                     = .true.   ! DL-Find used as default optimizer  
        integer :: dlfind_iopt                   = 3        ! type of optimisation algorithm
        integer :: dlfind_icoord                 = 3        ! type of internal coordinates

#if defined(GPU) || defined(MPIV_GPU)
        logical :: bGPU                 ! if GPU is used here
#endif

    end type quick_method_type

    type (quick_method_type),save :: quick_method

    interface print
        module procedure print_quick_method
    end interface print

    interface read
        module procedure read_quick_method
    end interface read

#ifdef MPIV
    interface broadcast
        module procedure broadcast_quick_method
    end interface Broadcast
#endif

    interface init
        module procedure init_quick_method
    end interface init

    interface check
        module procedure check_quick_method
    end interface check

#if defined(GPU) || defined(MPIV_GPU)
    interface upload
        module procedure upload_method
    end interface upload

    interface delete
        module procedure delete_method
    end interface delete

#endif

    contains

#ifdef MPIV
        !------------------------
        ! Broadcast quick_method
        !------------------------
        subroutine broadcast_quick_method(self, ierr)
            use quick_mpi_module, only: quick_comm, quick_mpi_error
            use mpi

            implicit none

            type(quick_method_type) self
            integer, intent(inout) :: ierr

            call MPI_BCAST(self%HF,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%DFT,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%MP2,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%B3LYP,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%BLYP,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%BPW91,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%MPW91LYP,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%MPW91PW91,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%PBSOL,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%UNRST,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%debug,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%nodirect,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%diisSCF,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%prtGap,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%opt,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%grad,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%analGrad,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%analHess,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%esp_charge,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%espgrid_spacing,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%vdw_radii,5,mpi_character,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%esp_grid,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%efield_grid,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%efg_grid,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%diisOpt,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%core,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%annil,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%freq,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%SEDFT,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%Zmat,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%dipole,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%ecp,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%custECP,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%printEnergy,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%hasF,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%calcDens,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%calcDensLap,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%gridspacing,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%lapGridSpacing,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%readden,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%readxyz,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%writechk,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%writeqmdata,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%extCharges,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%ext_grid,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%extgrid_angstrom,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%PDB,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%SAD,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%FMM,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%DIVCON,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%gpuOnTheFly,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%MFCC,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%fragxyz,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mfccpure,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mfccfrag,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mfccrpt,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mfccchg,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmembed,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmscope,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmcutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmannih,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmredist,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmcomp,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmcompsite,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%dnccap,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%dnccapop,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%dnccapz,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%mmnotrunc,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%bondcomplete,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%dncfrag,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%densdiis,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%ifragbasis,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%iSG,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%iscf,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%iscf_sad,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%iopt,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%maxdiisscf,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%ncyc,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%integralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%leastIntegralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%maxIntegralCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%primLimit,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%gradCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%DMCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%XCCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%pmaxrms,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%basisCutoff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%stepMax,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%geoMaxCrt,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%gRMSCrt,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%gradMaxCrt,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%gNormCrt,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%DCMP2only,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%BEoff,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%QCint,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%OWNfrag,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%DNCRB,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%DNCRB2,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%coulcut,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%MFCCCUT,1,mpi_double_precision,0,quick_comm,quick_mpi_error)

            !mpi variables for libxc implementation
            call MPI_BCAST(self%uselibxc,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%nof_functionals,1,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%functional_id,FUNCTIONAL_ID_SIZE,mpi_integer,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%x_hybrid_coeff,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%xc_polarization,1,mpi_double_precision,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%usedlfind,1,mpi_logical,0,quick_comm,quick_mpi_error)
            call MPI_BCAST(self%allow_bad_scf,1,mpi_logical,0,quick_comm,quick_mpi_error)

        end subroutine broadcast_quick_method
#endif


        !------------------------
        ! print quick_method
        !------------------------
        subroutine print_quick_method(self,io,ierr)
            use xc_f90_types_m, only: xc_f90_pointer_t
            use xc_f90_lib_m, only: XC_CORRELATION, XC_EXCHANGE, XC_EXCHANGE_CORRELATION, XC_FAMILY_GGA, &
                XC_FAMILY_HYB_GGA, XC_FAMILY_LDA, XC_FAMILY_MGGA, XC_FAMILY_HYB_MGGA, XC_KINETIC, &
                XC_POLARIZED, XC_UNPOLARIZED, xc_f90_func_init, xc_f90_info_family, xc_f90_info_kind, &
                xc_f90_info_name, xc_f90_version
#if (defined(HIP) || defined(HIP_MPIV)) && defined(WITH_MAGMA)
            use quick_magma_module, only: magmaPrintInfo
#endif
            implicit none
            integer io
            type(quick_method_type) self
            integer, intent(inout) :: ierr

            !libxc variables
            type(xc_f90_pointer_t) :: xc_func
            type(xc_f90_pointer_t) :: xc_info
            character(len=120) :: f_name, f_kind, f_family
            integer :: vmajor, vminor, vmicro, f_id

            if (io.ne.0) then
            write(io,'(" ============== JOB CARD =============")')
            if (self%HF) then
                write(io,'(" METHOD = HARTREE FOCK")')
            else if (self%MP2) then
                write(io,'(" METHOD = SECOND ORDER PERTURBATION THEORY")')
            else if (self%DFT) then
                write(io,'(" METHOD = DENSITY FUNCTIONAL THEORY")')

                if(self%uselibxc) then
                     call xc_f90_version(vmajor, vminor, vmicro)
                     write(io,'(" USING LIBXC VERSION: ",I1,".",I1,".",I1)') vmajor, &
                     vminor, vmicro
                     write(io,'(" FUNCTIONAL INFORMATION:")')
                !Get functional information from libxc and print

                  do f_id=1, self%nof_functionals
                     !Initiate libx function; but we only care unpolarized at
                     !this point
                     if(self%xc_polarization >0 ) then
                        call xc_f90_func_init(xc_func, xc_info, self%functional_id(f_id),XC_POLARIZED)
                     else
                        call xc_f90_func_init(xc_func, xc_info,self%functional_id(f_id),XC_UNPOLARIZED)
                     endif
                     call xc_f90_info_name(xc_info, f_name)

                     select case(xc_f90_info_kind(xc_info))
                        case (XC_EXCHANGE)
                          write(f_kind, '(a)') 'EXCHANGE'
                        case (XC_CORRELATION)
                          write(f_kind, '(a)') 'CORRELATION'
                        case (XC_EXCHANGE_CORRELATION)
                          write(f_kind, '(a)') 'EXCHANGE CORRELATION'
                        case (XC_KINETIC)
                          write(f_kind, '(a)') 'KINETIC'
                        case default
                          write (f_kind, '(a)') 'UNKNOWN'
                     end select

                    select case (xc_f90_info_family(xc_info))
                        case (XC_FAMILY_LDA);
                          write(f_family,'(a)') "LDA"
                        case (XC_FAMILY_GGA);
                          write(f_family,'(a)') "GGA"
                        case (XC_FAMILY_HYB_GGA);
                          write(f_family,'(a)') "HYBRID GGA"
                        case (XC_FAMILY_MGGA);
                          write(f_family,'(a)') "MGGA"
                        case (XC_FAMILY_HYB_MGGA);
                          write(f_family,'(a)') "HYBRID MGGA"
                        case default;
                          write(f_family,'(a)') "UNKNOWN"
                        end select

                     write(io,'(" NAME = ",a, " FAMILY = ",a, " KIND = ",a)') &
                     trim(f_name), trim(f_family), trim(f_kind)
                     call xc_f90_func_end(xc_func)
                  enddo

                elseif (self%B3LYP) then
                    write(io,'(" DENSITY FUNCTIONAL = B3LYP")')
                elseif(self%BLYP) then
                    write(io,'(" DENSITY FUNCTIONAL = BLYP")')
                elseif(self%BPW91) then
                    write(io,'(" DENSITY FUNCTIONAL = BPW91")')
                elseif(self%MPW91LYP) then
                    write(io,'(" DENSITY FUNCTIONAL = MPW91LYP")')
                elseif(self%MPW91PW91) then
                    write(io,'(" DENSITY FUNCTIONAL = MPW91PW91")')
                endif
                
            else if (self%SEDFT) then
                write(io,'(" METHOD = SEMI-EMPIRICAL DENSTITY FUNCTIONAL THEORY")')
            endif

            if(self%edisp) then
              if(self%DFTD2 .or. self%DFTD3 .or. self%DFTD3BJ .or. self%DFTD3M .or. self%DFTD3MBJ) then
                write(io,'(" USING GRIMME DISPERSION CORRECTION: REPACKAGED DFT-D3 LIBRARY v0.9")')
              endif
              if(self%DFTD2) write(io,'("   DISPERSION METHOD = D2")')
              if(self%DFTD3) write(io,'("   DISPERSION METHOD = D3, ZERO DAMPING")')
              if(self%DFTD3BJ) write(io,'("   DISPERSION METHOD = D3, BJ DAMPING")')
              if(self%DFTD3M) write(io,'("   DISPERSION METHOD = MODIFIED D3, ZERO DAMPING")')
              if(self%DFTD3MBJ) write(io,'("   DISPERSION METHOD = MODIFIED D3, BJ DAMPING")')
            endif

            if (self%nodirect) then
              write(io,'(" SAVE 2E INT TO DISK ")')
            else
              write(io,'(" DIRECT SCF ")')
            endif

#if (defined(HIP) || defined(HIP_MPIV)) && defined(WITH_MAGMA)
            call magmaPrintInfo(io, ierr)
#endif

            if (self%PDB) write(io,'(" PDB INPUT ")')
            if (self%MFCC) write(io,'(" MFCC INITIAL GUESS ")')
            if (self%SAD)  write(io,'(" SAD INITAL GUESS ")')
            if (self%fragxyz) write(io,'(" WRITE FRAGMENT GEOMETRIES TO XYZ ")')
            if (self%MFCC) write(io,'(" MFCC CONNECTION CUTOFF =",f7.2," A")') self%MFCCCUT
            if (self%mfccpure) write(io,'(" PURIFY THE MFCC GUESS DENSITY ")')
            if (self%mfccfrag) write(io,'(" MFCC FRAGMENTATION ONLY: NO SCF, NO INITIAL GUESS ")')
            if (self%mfccrpt) write(io,'(" REUSE ONE MFCC FRAGMENT SCF PER REPEATED SPECIES (RPT) ")')
            if (self%mfccchg) write(io,'(" PER-RESIDUE CHARGE OVERRIDES FROM <stem>.charges (MFCCCHG) ")')
            if (self%mmembed) then
                write(io,'(" MM-EMBEDDED COULOMB DIVIDE AND CONQUER (MMEMBED), CHARGES FROM <stem>.mmchg ")')
                ! Always stated, never implied: the two scopes give different
                ! numbers, so an output file has to say which one produced it.
                if (self%mmscope .eq. 2) then
                    write(io,'("      QM/MM BOUNDARY = BASIS PAIR NEIGHBOURHOOD (MMPAIR) ")')
                else
                    write(io,'("      QM/MM BOUNDARY = DnC SUBSYSTEM, CORE+BUFFER (MMSUBSYS) ")')
                endif
                if (self%mmcutoff .gt. 0.0d0) then
                    write(io,'("      QM/MM BOUNDARY = DISTANCE, R =",f8.2," A (overrides the scope above) ")') self%mmcutoff
                else
                    write(io,'("      MM CHARGE CUTOFF = NONE (all atoms outside the QM region) ")')
                endif
                ! The annihilation diagnostic changes the embedding field, so
                ! it is stated whenever it is active -- an output file must say
                ! which field produced its number.
                if (self%mmannih .gt. 0) then
                    if (self%mmredist) then
                        write(io,'("      BOUNDARY CHARGES = ANNIHILATED TO",i2," COVALENT SHELL(S), REDISTRIBUTED (RC) ")') self%mmannih
                    else
                        write(io,'("      BOUNDARY CHARGES = ANNIHILATED TO",i2," COVALENT SHELL(S), DELETED (Z",i1,") ")') &
                              self%mmannih, self%mmannih
                    endif
                    write(io,'("      THIS IS A DIAGNOSTIC: see AI_Checkpoint/06_CAPPING_OPTION.md ")')
                endif
                if (self%mmcomp) then
                    select case (self%mmcompsite)
                    case (1)
                        write(io,'("      CUT-BOND COMPENSATION = ON (MMCOMP): missing electrons on the OUTSIDE ATOM of each cut bond, per cycle ")')
                    case (2)
                        write(io,'("      CUT-BOND COMPENSATION = ON (MMCOMP): missing electrons on the INSIDE ATOM of each cut bond, per cycle ")')
                    case (3)
                        write(io,'("      CUT-BOND COMPENSATION = ON (MMCOMP): missing electrons SPREAD over non-frontier atoms, per cycle ")')
                    case default
                        write(io,'("      CUT-BOND COMPENSATION = ON (MMCOMP): missing electrons placed at cut-bond midpoints, per cycle ")')
                    end select
                endif
                write(io,'("      DELTA DENSITY ACCELERATION = DISABLED (required by MMEMBED) ")')
                if (self%mmnotrunc) then
                    write(io,'("      2e TERM = UNRESTRICTED (MMNOTRUNC): per-fragment build, &
                          &global integrals -- VALIDATION MODE ")')
                else
                    write(io,'("      2e TERM = FRAGMENT-LOCAL (intra-subsystem quartets only) ")')
                endif
            endif
            if (self%dncfrag) write(io,'(" DIVIDE AND CONQUER FRAGMENTATION ONLY: NO SCF ")')
            if (self%densdiis) write(io,'(" DIIS ON THE DENSITY RESIDUAL (DIVIDE AND CONQUER) ")')

            if (self%FMM)  write(io,'(" FAST MULTIPOLE METHOD = TRUE ")')

            if (self%UNRST)     write(io,'(" UNRESTRICTED SYSTEM")')
            if (self%annil)     write(io,'(" ANNIHILATE SPIN CONTAMINAT")')

            if (self%PBSOL)     write(io,'(" SOLVATION MODEL = PB")')
            if (self%diisSCF)   write(io,'(" USE DIIS SCF")')
            if (self%prtGap)    write(io,'(" PRINT HOMO-LUMO GAP")')
            if (self%printEnergy) write(io,'(" PRINT ENERGY EVERY CYCLE")')

            if (self%readxyz .ge. 0) write(io,'(" READ COORDINATES FROM DATA FILE")')
            if (self%readden) write(io,'(" READ DENSITY MATRIX FROM DATA FILE")')
            if (self%writechk) write(io,'(" CHECKPOINTING TO DATA FILE")')
            if (self%writeqmdata) write(io,'(" EXPORTING BASIS/MO/SCF DATA TO QMDATA FILE")')
            if (self%readSAD)   write(io,'(" READ SAD GUESS FROM FILE")')
            if (self%writeSAD)   write(io,'(" WRITE SAD GUESS TO FILE")')
    
            if (self%zmat)      write(io,'(" Z-MATRIX CONSTRUCTION")')
            if (self%dipole)    write(io,'(" DIPOLE")')
            if (self%ecp)       write(io,'(" ECP BASIS SET")')
            if (self%custECP)   write(io,'(" CUSTOM ECP BASIS SET")')

            if (self%extCharges)write(io,'(" EXTERNAL CHARGES")')
            if (self%ext_grid)write(io,'(" EXTERNAL GRID POINTS")')
            if (self%core)      write(io,'(" SUM INNER ELECTRONS INTO CORE")')
            if (self%debug)     write(io,'(" DEBUG MODE")')

            if (self%DFT) then
                if (self%iSG .eq. 0) write(io,'(" STANDARD GRID = SG0")')
                if (self%iSG .eq. 1) write(io,'(" STANDARD GRID = SG1")')
            endif

           write(io,'(" Level shifting allowed after cycle ", I4)') self%LShift_cycle
           write(io,'(" DIIS error must exceed ", F5.3," for level shifting")') self%LShift_err
           write(io,'(" Max HOMO-LUMO gap to allow level shifting = ", F5.3)') self%LShift_gap

            if (self%opt) then
                write(io,'(" GEOMETRY OPTIMIZATION")',advance="no")
                if (self%diisOpt)   write(io,'(" USE DIIS FOR GEOMETRY OPTIMIZATION")')
                if (self%analGrad)  then
                    write(io,'(" ANALYTICAL GRADIENT")')
                else
                    write(io,'(" NUMERICAL GRADIENT")')
                endif

                if (self%freq) then
                    write(io,'(" FREQENCY CALCULATION")',advance="no")
                    if (self%analHess)  then
                        write(io,'(" ANALYTICAL HESSIAN MATRIX")')
                    else
                        write(io,'(" NUMERICAL HESSIAN MATRIX")')
                    endif
                endif
                write (io,'(" REQUEST CRITERIA FOR GEOMETRY CONVERGENCE: ")')
                write (io,'("      MAX ALLOWED GEO CHANGE  = ",E10.3)') self%stepMax
                write (io,'("      MAX GEOMETRY CHANGE     = ",E10.3)') self%geoMaxCrt
                write (io,'("      GEOMETRY CHANGE RMS     = ",E10.3)') self%gRMSCrt
                write (io,'("      MAX GRADIENT CHANGE     = ",E10.3)') self%gradMaxCrt
                write (io,'("      GRADIENT NORMALIZATION  = ",E10.3)') self%gNormCrt
                write (io,'("      MAX OPTIMIZATION CYCLE  = ",I5)') self%iopt
            endif

            if (self%grad)      write(io,'(" GRADIENT CALCULATION")')

            ! computing esp, efield and efg
            if (self%esp_charge)then
              write(io,'(" ESP CHARGE CALCULATION")')
              write(io,'(" ESP grids are created at ", F5.3, " A spacing ")') self%espgrid_spacing
              if (self%vdw_radii == "BONDI")then
                write(io,'(" Van der waals radii for ESP charges are obtained from ", A)') &
                  "J. Phys. Chem. 1964, 68, 3, 441–451"
              else if (self%vdw_radii == "TC")then
                write(io,'(" Van der waals radii for ESP charges are obtained from ", A)') &
                  "J. Chem. Theory Comput. 2024, 20, 17, 7469–7478"
              else
                call PrtErr(OUTFILEHANDLE, 'The keyword vdw_radii has unknown value. Please use either BONDI or TC.')
                call quick_exit(OUTFILEHANDLE,1)
                
              end if
            end if

            if (self%esp_grid)      write(io,'(" ELECTROSTATIC POTENTIAL CALCULATION")')
            if (self%efield_grid)      write(io,'(" ELECTROSTATIC FIELD CALCULATION")')
            if (self%efg_grid)      write(io,'(" ELECTRIC FIELD GRADIENT CALCULATION")')

            if (self%bondcomplete .and. .not.self%DivCon) then
                call PrtWrn(io,"BONDCOMPLETE ONLY APPLIES TO DIVIDE AND CONQUER AND IS IGNORED WITHOUT THE DIVCON KEYWORD")
                self%bondcomplete = .false.
            endif

            if (self%DIVCON) then
                write(io,'(" DIV & CON METHOD")',advance="no")
                if (self%ifragbasis .eq. 1) then
                    write(io,'(" = DIV AND CON ON ATOM BASIS")')
                elseif (self%ifragbasis .eq. 2) then
                    write(iO,'(" = DIV AND CON ON RESIDUE BASIS")')
                elseif (self%ifragbasis .eq. 3) then
                    write(io,'(" = DIV AND CON ON NON HYDROGEN ATOM BASIS")')
                elseif (self%ifragbasis .eq. 4) then
                    write(io,'(" = DIV AND CON USING CORE.DNC AND BUFFER.DNC")')
                else
                    write(io,'(" = DIV AND CON ON ATOM BASIS (BY DEFAULT)")')
                endif
                if (self%gpuOnTheFly) write(io,'(" GPU ON-THE-FLY AB/P/XCOEFF RECOMPUTE ENABLED")')
            endif

            if (self%DCMP2only) then
                write(io,'(" DCMP2only METHOD")',advance="no")
                if (self%ifragbasis .eq. 1) then
                    write(io,'(" = DCMP2only ON ATOM BASIS")')
                elseif (self%ifragbasis .eq. 2) then
                    write(iO,'(" = DCMP2only ON RESIDUE BASIS")')
                elseif (self%ifragbasis .eq. 3) then
                    write(io,'(" = DCMP2only ON NON HYDROGEN ATOM BASIS")')
                elseif (self%ifragbasis .eq. 4) then
                    write(io,'(" = DCMP2only USING CORE.DNC AND BUFFER.DNC")')
                else
                    write(io,'(" = DCMP2only ON ATOM BASIS (BY DEFAULT)")')
                endif
            endif

            ! additional DIVCON options
            if (self%BEoff)  write(io,'(" NO ELIMINATION OF EMBEDDED SUBSYSTEM IN DIVCON ")')
            if (self%QCint)   write(io,'(" PRINT DIVCON FRAGMENT INTEGRALS IN QISKIT FORMAT ")') 

            ! computing cycles
            write(io,'(" MAX SCF CYCLES = ",i6)') self%iscf
            if (self%diisSCF) write (io,'(" MAX DIIS CYCLES = ",I4)') self%maxdiisscf
            write (io,'(" DELTA DENSITY START CYCLE = ",I4)') self%ncyc

            ! cutoff size
            write (io,'(" COMPUTATIONAL CUTOFF: ")')
            write (io,'("      TWO-e INTEGRAL         = ",E10.3)') self%integralcutoff
            write (io,'("      BASIS SET PRIME        = ",E10.3)') self%primLimit
            write (io,'("      MATRIX ELEMENTS        = ",E10.3)') self%DMCutoff
            write (io,'("      BASIS FUNCTION         = ",E10.3)') self%basisCutoff
            write (io,'("      NEAR-LINEAR DEPENDENCY = ",E10.3)') self%overlapCutoff
            if (self%coulcut .gt. 0.0d0) then
                write (io,'("      COULOMB DISTANCE (A)   = ",F10.3," (COULCUT)")') self%coulcut
                write (io,'("        e-e, n-e and n-n Coulomb are ALL truncated at this R.")')
                write (io,'("        This is a distance screen; `cutoff=` is a magnitude screen.")')
            endif
            if (self%grad) then
                write (io,'("      GRADIENT CUTOFF  = ",E10.3)') self%gradCutoff
            endif
            write (io,'(" DENSITY MATRIX MAXIMUM RMS FOR CONVERGENCE  = ",E10.3)') self%pmaxrms

            if (self%calcDens) write (io,'(" GENERATE ELECTRON DENSITY FILE WITH GRIDSPACING ",E12.6, "A")') &
                                self%gridspacing
            if (self%calcDensLap) write (io,'(" GENERATE ELECTRON DENSITY LAPLACIAN FILE WITH GRIDSPACING ", &
                                E12.6, "A")') self%lapgridspacing
            endif !io.ne.0

        end subroutine print_quick_method


        !------------------------
        ! read quick_method
        !------------------------
        subroutine read_quick_method(self,keywd,ierr)
            use quick_exception_module, only: RaiseException
            use quick_mpi_module, only: master
            use quick_files_module, only : write_molden
            use quick_input_parser_module, only: found_keyword, index_keyword

            implicit none

            character(len=300) :: keyWD
            character(len=300) :: tempstring
            integer :: i,j
            type (quick_method_type) self
            integer, intent(inout) :: ierr

            call upcase(keyWD,300)
            if (found_keyword(keyWD,'PDB'))        self%PDB=.true.
            if (found_keyword(keyWD,'MFCC')) then
                self%MFCC=.true.
                ! MFCC supplies its own initial guess. SAD defaults to true and
                ! nothing else ever clears it, so it must be cleared here: getMol
                ! calls getSadDense whenever SAD is set, which reads SAD arrays
                ! that are only allocated by getmolsad.
                self%SAD=.false.
            endif
            if (found_keyword(keyWD,'FRAGXYZ'))    self%fragxyz=.true.
            if (found_keyword(keyWD,'MFCCPURE'))   self%mfccpure=.true.
            ! Fragment and stop. Implies MFCC, because the fragmentation lives
            ! behind that flag, and FRAGXYZ, because seeing the geometries is
            ! the entire point of asking for this. SAD is cleared for the same
            ! reason the MFCC branch clears it: getMol would otherwise reach for
            ! SAD arrays that were never built.
            if (found_keyword(keyWD,'MFCCFRAG')) then
                self%mfccfrag=.true.
                self%MFCC=.true.
                self%fragxyz=.true.
                self%SAD=.false.
            endif
            ! RPT (repeat) modifies MFCC rather than standing on its own: solve one
            ! sub-molecule per distinct repeated species and reuse its density for
            ! the other copies. Only the standalone fragments (solvent, ions,
            ! ligands) ever repeat, so plain MFCC is unaffected by this flag and
            ! stays the default. Asking for it without MFCC is a no-op, which is
            ! reported in check() rather than silently ignored.
            if (found_keyword(keyWD,'RPT'))        self%mfccrpt=.true.
            ! MFCCCHG reads per-residue formal charges from <stem>.charges. It
            ! exists for ligands: a standard residue's charge follows from its
            ! name and its hydrogens, but nothing in the name 'BEN' says that
            ! benzamidine's amidinium carries a +1, and at charge 0 that
            ! fragment has an odd electron count and cannot be solved at all.
            if (found_keyword(keyWD,'MFCCCHG'))    self%mfccchg=.true.
            ! MMEMBED selects the MM-embedded Coulomb variant of divide and
            ! conquer: two-electron integrals only within each fragment's own
            ! core+buffer, with everything outside it represented by fixed MM
            ! point charges read from <stem>.mmchg. Without the keyword QUICK
            ! runs standard DnC and none of this code is reached.
            !
            ! Stage 1 (current) reads the charges and validates the
            ! per-fragment QM/MM partition only; no SCF quantity is affected
            ! yet. See DnC_MM_Coulomb/DESIGN_DnC_MM_Embedded_ERI.md.
            if (found_keyword(keyWD,'MMEMBED')) then
                self%mmembed=.true.
                ! MMPAIR / MMSUBSYS pick the boundary, the way ATOMBASIS /
                ! RESIDUEBASIS / NHAB pick DIVCON's fragmentation basis.
                ! Deliberately not named *FRAG: MFCCFRAG and DNCFRAG already
                ! mean "fragment and stop" in this input language.
                if (found_keyword(keyWD,'MMPAIR')) then
                    self%mmscope=2
                else if (found_keyword(keyWD,'MMSUBSYS')) then
                    self%mmscope=1
                else
                    self%mmscope=1
                endif
            endif

            ! Distance cutoff on the MM charges, Angstrom.
            if (index(keywd,'MMCUTOFF') /= 0) then
                call read(keywd,'MMCUTOFF', self%mmcutoff)
            endif

            ! MMANNIH diagnostic: mmannih=N deletes N covalent shells of MM
            ! charge outward from the QM region, MMREDIST redistributes the
            ! deleted charge instead of dropping it.
            !
            ! Guarded on index(), not found_keyword, for the same reason
            ! MMCUTOFF is: found_keyword matches a bare token and never fires
            ! on 'MMANNIH=1', while read_integer_keyword defaults to
            ! required=.true. and aborts the run if asked for a keyword that
            ! is not there. The guard and the read have to agree.
            if (index(keywd,'MMANNIH') /= 0) then
                call read(keywd,'MMANNIH', self%mmannih)
            endif
            if (found_keyword(keyWD,'MMREDIST')) self%mmredist=.true.
            if (found_keyword(keyWD,'MMCOMP'))   self%mmcomp=.true.
            ! MMCOMPSITE implies MMCOMP: a placement site is meaningless without
            ! the compensation. Guarded on index() rather than found_keyword
            ! because the latter is a bounded token match and never fires on
            ! 'MMCOMPSITE=0' (same reason DNCCAPZ is handled this way).
            if (index(keywd,'MMCOMPSITE') /= 0) then
                call read(keywd,'MMCOMPSITE', self%mmcompsite)
                self%mmcomp = .true.
            endif
            if (found_keyword(keyWD,'DNCCAP'))   self%dnccap=.true.
            ! DNCCAPOP implies DNCCAP: caps in the operator are meaningless
            ! without caps, and found_keyword is a bounded token match, so
            ! 'DNCCAPOP' does not fire the 'DNCCAP' test above.
            ! Guarded on index(), not found_keyword: found_keyword matches a
            ! bare token and never fires on 'DNCCAPZ=0.0', while the integer
            ! and real readers abort if asked for a keyword that is absent.
            if (index(keywd,'DNCCAPZ') /= 0) then
                call read(keywd,'DNCCAPZ', self%dnccapz)
            endif
            if (found_keyword(keyWD,'DNCCAPOP')) then
                self%dnccapop = .true.
                self%dnccap   = .true.
            endif

            if (found_keyword(keyWD,'MMNOTRUNC')) self%mmnotrunc=.true.
            if (found_keyword(keyWD,'BONDCOMPLETE')) self%bondcomplete=.true.
            ! Fragment and stop, the divide-and-conquer counterpart of
            ! MFCCFRAG. Builds the DnC core/buffer subsystems, writes their
            ! geometries and stops before the SCF, so the partitioning can be
            ! inspected for seconds on a system that would otherwise take
            ! hours. FRAGXYZ comes along because seeing the subsystems is the
            ! whole point.
            !
            ! DIVCON is NOT implied: the fragmentation basis (ATOMBASIS /
            ! RESIDUEBASIS / NHAB) is chosen inside the DIVCON block, so
            ! turning DivCon on from here would silently pick the default
            ! basis instead of the one asked for. check() reports the keyword
            ! as ignored if DIVCON is missing.
            if (found_keyword(keyWD,'DNCFRAG')) then
                self%dncfrag=.true.
                self%fragxyz=.true.
            endif
            if (found_keyword(keyWD,'DENSDIIS'))   self%densdiis=.true.
            if (found_keyword(keyWD,'FMM'))        self%FMM=.true.
            if (found_keyword(keyWD,'MP2'))        self%MP2=.true.
            if (found_keyword(keyWD,'HF'))         self%HF=.true.
            if (found_keyword(keyWD,'DFT'))        self%DFT=.true.
            if (found_keyword(keyWD,'UHF')) then
                self%HF=.true.
                self%UNRST=.true.
            endif
            if (found_keyword(keyWD,'UDFT')) then
                self%DFT=.true.
                self%UNRST=.true.
            endif
            if (found_keyword(keyWD,'SEDFT'))      self%SEDFT=.true.
            if (found_keyword(keyWD,'PBSOL'))      self%PBSOL=.true.
            if (found_keyword(keyWD,'ANNIHILATE')) self%annil=.true.
            if (found_keyword(keyWD,'BPW91'))      self%BPW91=.true.
            if (found_keyword(keyWD,'MPW91LYP'))   self%MPW91LYP=.true.
            if (found_keyword(keyWD,'MPW91PW91'))  self%MPW91PW91=.true.

            if (found_keyword(keyWD,'CORE'))       self%CORE=.true.
            if (found_keyword(keyWD,'OPT') .or. found_keyword(keyWD,'OPTIMIZE')) then
                self%opt=.true.
                self%grad=.true.
            endif
            if (found_keyword(keyWD,'GRADIENT')) self%grad=.true.

            !Read dft functional keywords and set variable values
            if (found_keyword(keyWD,'LIBXC')) then
                self%uselibxc=.true.
                call set_libxc_func_info(keyWD, self, ierr)
            elseif(found_keyword(keyWD,'B3LYP')) then
                ! Native b3lyp is only implemented for closed shell
                if (self%UNRST) then
                  self%uselibxc=.true.
                  tempstring='LIBXC=HYB_GGA_XC_B3LYP'
                  call set_libxc_func_info(tempstring, self, ierr)
                else
                  self%B3LYP=.true.
                  self%x_hybrid_coeff =0.2d0
                endif
            elseif(found_keyword(keyWD,'BLYP')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_X_B88,GGA_C_LYP'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'BP86')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_X_B88,GGA_C_P86'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'B97-GGA1')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_XC_B97_GGA1'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'PW91')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_X_PW91,GGA_C_PW91'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'OLYP')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_X_OPTX,GGA_C_LYP'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'B97')) then
                self%uselibxc=.true.
                tempstring='LIBXC=HYB_GGA_XC_B97'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'O3LYP')) then
                self%uselibxc=.true.
                tempstring='LIBXC=HYB_GGA_XC_O3LYP'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'PBE0')) then
                self%uselibxc=.true.
                tempstring='LIBXC=HYB_GGA_XC_PBEH'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'REVPBE')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_X_PBE_R,GGA_C_PBE'
                call set_libxc_func_info(tempstring, self, ierr)
            elseif(found_keyword(keyWD,'PBE')) then
                self%uselibxc=.true.
                tempstring='LIBXC=GGA_X_PBE,GGA_C_PBE'
                call set_libxc_func_info(tempstring, self, ierr)
            endif
            CHECK_ERROR(ierr)

            if(self%B3LYP .or. self%BLYP .or. self%BPW91 .or. self%MPW91PW91 .or. &
                self%MPW91LYP .or. self%uselibxc) self%DFT=.true.

            if(self%DFT .and. self%UNRST .and. self%uselibxc) self%xc_polarization=1 

            ! set dispersion correction options
            if (found_keyword(keyWD,'D2')) then
              self%DFTD2=.true.
            elseif (found_keyword(keyWD,'D3BJ')) then
              self%DFTD3BJ=.true.
            elseif (found_keyword(keyWD,'D3MBJ')) then
              self%DFTD3MBJ=.true.
            elseif (found_keyword(keyWD,'D3M')) then
              self%DFTD3M=.true.
            elseif (found_keyword(keyWD,'D3')) then
              self%DFTD3=.true.
            endif

            if(self%DFTD2 .or. self%DFTD3 .or. self%DFTD3BJ .or. self%DFTD3M &
              .or. self%DFTD3MBJ) self%edisp=.true.

            if (found_keyword(keyWD,'DIIS-OPTIMIZE')) self%diisOpt=.true.
            if (found_keyword(keyWD,'GAP'))           self%prtGap=.true.
            if (found_keyword(keyWD,'GRAD'))          self%analGrad=.true.
            if (found_keyword(keyWD,'HESSIAN'))       self%analHess=.true.
            if (found_keyword(keyWD,'FREQ'))          self%freq=.true.
            if (found_keyword(keywd,'DEBUG'))         self%debug=.true.
            if (found_keyword(keyWD,'RDSAD'))         self%readSAD=.true.  ! READSAD would clash with READ
            if (found_keyword(keyWD,'WRSAD')) then
               self%writeSAD = .true.
               self%readSAD = .false. ! switch off reading of SAD guess which was set to true by default
            end if
            if (found_keyword(keyWD,'ZMAKE'))      self%zmat=.true.
            if (found_keyword(keyWD,'DIPOLE'))     self%dipole=.true.
            if (found_keyword(keyWD,'BEOFF'))      self%BEoff=.true.
            if (found_keyword(keyWD,'QCINT'))      self%QCint=.true.

            ! The BEoff keyword is redundant when OWNFRAG is used.
            ! OWNFRAG sets radii of both buffer1 and buffer2 to zero,
            ! which results in requested fragments even after bEliminate portion
            ! of code is executed. Combination of BEoff and OWNFRAG leads
            ! to bugs when DCMP2only method is used. Hence, code below
            ! overwrites BEoff even if the keyword is requested by user.

            if (found_keyword(keyWD,'OWNFRAG')) then
                   self%OWNfrag=.true.
                   self%BEoff=.false.
            end if

            if (found_keyword(keyWD,'CHK_WRITE')) then
                self%writechk = .true.
            end if
            if (found_keyword(keyWD,'QMDATA_WRITE')) then
                self%writeqmdata = .true.
            end if

            if (found_keyword(keyWD,'EXTCHARGES')) self%EXTCHARGES=.true.
            if (found_keyword(keyWD,'EXTGRID')) self%ext_grid=.true.
            if (found_keyword(keyWD,'FORCE'))      self%grad=.true.

            if (found_keyword(keyWD,'NODIRECT'))      self%NODIRECT=.true.

            if (found_keyword(keyWD,'GPUONTHEFLY')) self%gpuOnTheFly=.true.

            if (found_keyword(keywd,'DIVCON')) then
                self%divcon = .true.
                self%dcmp2only = .false.
                if (found_keyword(keywd,'ATOMBASIS')) then
                    self%ifragbasis=1
                else if (found_keyword(keywd,'RESIDUEBASIS')) then
                    self%ifragbasis=2
                else if (found_keyword(keywd,'NHAB')) then
                    self%ifragbasis=3
                else if (index(keywd,'OWNFRAG') /= 0) then
                    self%ifragbasis=4
                else
                    self%ifragbasis=1
                endif
            endif

            if (index(keywd,'DCMP2ONLY') .ne. 0) then
                self%divcon = .false.
                self%dcmp2only = .true.
                if (index(keywd,'ATOMBASIS') /= 0) then
                    self%ifragbasis=1
                else if (index(keywd,'RESIDUEBASIS') /= 0) then
                    self%ifragbasis=2
                else if (index(keywd,'NHAB') /= 0) then
                    self%ifragbasis=3
                else if (index(keywd,'OWNFRAG') /= 0) then
                    self%ifragbasis=4
                else
                    self%ifragbasis=1
                endif
            endif

            !Read density matrix
            if (found_keyword(keyWD,'CHK_READ_DEN'))then
               self%readden=.true.
            endif

            !Read coordinates
            if (found_keyword(keyWD,'CHK_READ_XYZ'))then
                self%readxyz=0
                call read(keywd, 'CHK_READ_XYZ', self%readxyz, .false.)
            endif

            if (self%DFT) then
                if (found_keyword(keyWD,'SG0')) then
                    self%iSG=0
                else
                    self%iSG=1
                endif
            endif

            self%printEnergy=.true.
            self%sad=.true.
            self%diisSCF=.true.

            if (found_keyword(keyWD,'ECP'))  then
                self%ECP=.true.
                call read(keywd, 'ECP', tempstring)
                if (tempstring .eq. 'CUSTOM') self%custECP=.true.
            endif

            if (found_keyword(keyWD,'USEDFT')) then
                self%SEDFT=.true.
                self%UNRST=.true.
            endif

            ! Density map
            ! JOHN FAVER 12/2008
            if (found_keyword(keywd,'DENSITYMAP')) then
                call read(keywd, 'DENSITYMAP', self%gridspacing)
                self%calcdens = .true.
            endif
            
            ! Density lapmap
            if (found_keyword(keywd,'DENSITYLAPMAP')) then
                call read(keywd, 'DENSITYLAPMAP', self%lapgridspacing)
                self%calcdenslap = .true.
            endif

            ! opt cycls
            if (found_keyword(keywd,'OPTIMIZE')) then
                call read(keywd, 'OPTIMIZE', self%iopt, .false.)
            endif

            ! scf cycles
            if (found_keyword(keywd,'SCF')) then
                call read(keywd, 'SCF', self%iscf)
            endif

            ! DM Max RMS
            if (found_keyword(keywd,'DENSERMS')) then
                call read(keywd, 'DENSERMS', self%pmaxrms)
            endif

            ! 2e-cutoff
            if (found_keyword(keywd,'CUTOFF')) then
                call read(keywd, 'CUTOFF', self%integralCutoff)
                self%primLimit=self%integralCutoff*1.0d-1
                self%isDefaultCutoff = .false.
            endif

            ! Overlap-cutoff
            if (found_keyword(keywd,'OVCUT')) then
                call read(keywd, 'OVCUT', self%overlapCutoff)
            endif

            ! Grad cutoff
            if (found_keyword(keywd,'GRADCUTOFF')) then
                call read(keywd, 'GRADCUTOFF', self%gradCutoff)
            endif
        
            ! Max DIIS cycles
            if (found_keyword(keywd,'MAXDIIS')) then
                call read(keywd, 'MAXDIIS', self%maxdiisscf)
            endif

            ! Delta DM Cycle Start
            if (found_keyword(keywd,'NCYC')) then
                call read(keywd, 'NCYC', self%ncyc)
            endif

            ! DM cutoff
            if (found_keyword(keywd,'MATRIXZERO')) then
                call read(keywd,'MATRIXZERO', self%DMCutoff)
            endif

            if (found_keyword(keywd,'XCCUTOFF')) then           
                call read(keywd,'XCCUTOFF', self%XCCutoff)
                self%isDefaultXCCutoff = .false.
            endif

            ! Custom buffer cutoff for DIVCON
            ! Token-aware guard: a plain index() also fires inside DNCRB2.
            if (index_keyword(keywd,'DNCRB') /= 0) then
                call read(keywd,'DNCRB', self%DNCRB)
                self%isDefaultDNCRB = .false.
            endif

            ! Outer (secondary) buffer radius for DIVCON. Atoms between DNCRB
            ! and DNCRB2 join each subsystem's SCF but not the density
            ! assembly, the Fermi level or the energy.
            if (index_keyword(keywd,'DNCRB2') /= 0) then
                call read(keywd,'DNCRB2', self%DNCRB2)
                self%isDefaultDNCRB2 = .false.
            endif

            ! Hard distance cutoff on the Coulomb interaction. Plain index()
            ! rather than found_keyword: the latter is a bounded token match
            ! and never fires on 'COULCUT=10.0' (same trap as DNCCAPZ).
            if (index(keywd,'COULCUT') /= 0) then
                call read(keywd,'COULCUT', self%coulcut)
            endif

            ! Contact cutoff for the MFCC connection terms
            if (index(keywd,'MFCCCUT') /= 0) then
                call read(keywd,'MFCCCUT', self%MFCCCUT)
            endif

            ! Basis cutoff
            if (found_keyword(keywd,'BASISCUTOFF')) then
                call read(keywd,'BASISCUTOFF', self%basisCutoff)
            endif

           if (found_keyword(keyWD,'ALLOW_BAD_SCF'))         self%allow_bad_scf=.true.

            ! Legacy Optimizer
            if (found_keyword(keyWD,'LOPT'))         self%usedlfind=.false.

            if (found_keyword(keywd,'GTOL')) then
                call read(keywd,'GTOL', self%gradMaxCrt)
                self%gNormCrt  = self%gradMaxCrt / 1.5D0
                self%geoMaxCrt = self%gradMaxCrt * 4.D0
                self%gRMSCrt   = self%gradMaxCrt * 8.D0/3.D0
            endif

            if (found_keyword(keywd,'ETOL')) then
                call read(keywd,'ETOL', self%EChange)
            endif

            if (found_keyword(keywd,'DLFIND')) then
                self%usedlfind = .true.
                call read(keywd,'DLFIND', self%dlfind_iopt)
            endif

            if (found_keyword(keywd,'ICOORD')) then
                call read(keywd,'ICOORD', self%dlfind_icoord)
            endif

            if (found_keyword(keyWD,'BASIS'))  then
                tempstring=' '
                call read(keywd, 'BASIS', tempstring)
                if(index(tempstring,'+') /= 0 .or. index(tempstring,'AUG-') /= 0 .or. &
                   (index(tempstring,'DEF2-') /= 0 .and. &
                    tempstring(len_trim(tempstring):len_trim(tempstring)) == 'D') ) self%diffuse_basis_funcs=.true.
            endif

            if (found_keyword(keyWD,'COARSEINT')) self%coarse_cutoff=.true.
            if (found_keyword(keyWD,'TIGHTINT')) self%tight_cutoff=.true.

            ! read and enable exporting
            if (found_keyword(KeyWD,'EXPORT')) then
                tempstring=' '
                call read(keyWD, 'EXPORT', tempstring)
                if(found_keyword(tempstring,'MOLDEN')) then
                    write_molden=.true.
                else
                    ierr=35
                endif
            endif
            CHECK_ERROR(ierr)

           ! Electrostatic Potential(ESP), Field (EF), Field Gradient (EFG) on a grid
           if (found_keyword(keyWD,'EFG_GRID')) then
               self%efg_grid=.true.
               self%ext_grid=.true.
           endif
           if (found_keyword(keyWD,'EFIELD_GRID')) then
               self%efield_grid=.true.
               self%ext_grid=.true.
           endif
           if (found_keyword(keyWD,'ESP_GRID')) then
               self%esp_grid=.true.
               self%ext_grid=.true.
           endif
           if (found_keyword(keyWD,'ESP_CHARGE')) then
               self%esp_charge=.true.
               if (found_keyword(keyWD,'ESPGRID_SPACING')) then
                 call read(keywd,'ESPGRID_SPACING', self%espgrid_spacing)
               endif
               if (found_keyword(keyWD,'VDW_RADII')) then
                 call read(keywd,'VDW_RADII', tempstring)
                 self%vdw_radii = trim(tempstring)
               endif
           endif
           if (found_keyword(keyWD,'EXTGRID_ANGSTROM')) then
               self%extgrid_angstrom=.true.
               self%ext_grid=.true.
           endif
           if (found_keyword(keyWD,'LSHIFT_CYCLE')) then
               call read(keywd,'LSHIFT_CYCLE', self%LShift_cycle)
           endif
           if (found_keyword(keyWD,'LSHIFT_ERR')) then
               call read(keywd,'LSHIFT_ERR', self%LShift_err)
           endif
           if (found_keyword(keyWD,'LSHIFT_GAP')) then
               call read(keywd,'LSHIFT_GAP', self%LShift_gap)
           endif

           if (index(keyWD, 'SADMO').ne.0) then
               self%sadmo = .true.
           endif
        end subroutine read_quick_method


        !------------------------
        ! initial quick_method
        !------------------------
        subroutine init_quick_method(self,ierr)

            implicit none
            type(quick_method_type) self
            integer, intent(inout) :: ierr

            self%HF =  .false.       ! HF
            self%DFT =  .false.      ! DFT
            self%MP2 =  .false.      ! MP2
            self%B3LYP = .false.     ! B3LYP
            self%BLYP = .false.      ! BLYP
            self%BPW91 = .false.     ! BPW91
            self%MPW91LYP = .false.  ! MPW91LYP
            self%MPW91PW91 = .false. ! MPW91PW91
            self%SEDFT = .false.     ! Semi-Empirical DFT
            self%edisp= .false.      ! Emperical Dispersion   
            self%DFTD2= .false.      ! DFT-D2 dispersion correction
            self%DFTD3= .false.      ! D3 correction with zero damping
            self%DFTD3BJ= .false.    ! D3 correction with BJ damping
            self%DFTD3M= .false.     ! Modified D3 correction with zero damping
            self%DFTD3MBJ= .false.   ! Modified D3 correction with BJ damping

            self%PBSOL = .false.     ! PB Solvent
            self%UNRST =  .false.    ! Unrestricted

            self%debug =  .false.     ! debug mode
            self%nodirect = .false.   ! conventional SCF
            self%readSAD =  .true.    ! flag to read sad guess
            self%writeSAD = .false.   ! flag to write sad guess
            self%diisSCF =  .false.   ! DIIS SCF
            self%prtGap =  .false.    ! flag to print HOMO-LUMO gap
            self%opt =  .false.       ! optimization
            self%grad =  .false.      ! gradient
            self%analGrad =  .true.   ! Analytical Gradient
            self%analHess =  .false.  ! Analytical Hessian Matrix
            self%esp_charge = .false.        ! ESP charge on atoms
            self%espgrid_spacing =  0.25    ! grid density (in Angstroms) to obtain ESP charge
            self%vdw_radii = "BONDI"     ! Van der waals radius type
            self%esp_grid = .false.        ! Electrostatic potential (ESP) on grid
            self%efield_grid = .false.     ! Electric field (EFIELD) evaluated on grid
            self%efg_grid = .false.        ! Electric field gradient (EFG)

            self%LShift_cycle = 3     ! After what cycle allow Level shifting
            self%LShift_err = 0.1d0   ! Minimum error for allowing Level shifting
            self%LShift_gap = 0.2d0   ! HOMO-LUMO gap after Level shifting

            self%diisOpt =  .false.  ! DIIS Optimization
            self%core =  .false.     !
            self%annil =  .false.    !
            self%freq =  .false.     ! Frenquency calculation
            self%zmat = .false.      ! Z-matrix
            self%dipole = .false.    ! Dipole
            self%ecp = .false.       ! ECP
            self%custECP = .false.   ! Custom ECP
            self%printEnergy = .true.! Print Energy each cycle
            self%hasF = .false.            ! If f orbitial is contained
            self%calcDens = .false.    ! calculate density
            self%calcDensLap = .false. ! calculate density lap
            self%readden = .false.    ! Input density matrix
            self%readxyz = -1         ! Input coordinates
            self%writechk = .false.   ! Checkpoint information to data file
            self%writeqmdata = .false. ! Export basis/MO/SCF data to qmdata file
            self%extCharges = .false.  ! external charge
            self%ext_grid = .false.    ! external grid points
            self%extgrid_angstrom = .false.   ! external grid points (same as above) output in angstrom
            self%PDB = .false.         ! PDB input
            self%SAD = .true.          ! SAD initial guess
            self%FMM = .false.         ! Fast Multipole
            self%DIVCON = .false.      ! Div&Con
            self%DCMP2only = .false.   ! Canonical HF and Div&Con for MP2 only
            self%BEoff = .false.       ! Turns off bEliminate in Div&Con
            self%QCint = .false.        ! Prints 1e and 2e integrals in Qiskit format
            self%OWNfrag = .false.     ! User defined fragmentation based on CORE.DNC and BUFFER.DNC files

            self%ifragbasis = 1        ! =2.residue basis,=1.atom basis(DEFUALT),=3 non-h atom basis
            self%iSG = 1               ! =0. SG0, =1. SG1(DEFAULT)
            self%MFCC = .false.        ! MFCC
            self%fragxyz = .false.     ! dump fragment geometries as xyz
            self%mfccpure = .false.    ! purify the MFCC guess density (MFCCPURE)
            self%mfccfrag = .false.    ! fragment only, no SCF (MFCCFRAG)
            self%mfccrpt = .false.     ! reuse one SCF per repeated species (MFCC RPT)
            self%mfccchg = .false.     ! per-residue charge overrides (MFCCCHG)
            self%mmembed = .false.     ! MM-embedded Coulomb DnC variant (MMEMBED)
            self%mmscope = 1           ! MMSUBSYS (option A) unless MMPAIR is given
            self%mmcutoff = 0.0d0      ! no distance cutoff on the MM charges
            self%mmannih = 0           ! no charge annihilation at the cut
            self%mmredist = .false.    ! delete rather than redistribute
            self%mmcomp = .false.      ! no cut-bond electron-count compensation
            self%mmcompsite = 0        ! compensate at the cut-bond midpoint
            self%dnccap = .false.      ! no subsystem cap hydrogens
            self%dnccapop = .false.    ! caps stay out of the operator (step 4a)
            self%dnccapz = 1.0d0       ! a cap hydrogen is a real hydrogen
            self%mmnotrunc = .false.   ! restrict the 2e term to each fragment
            self%bondcomplete = .false.! extend subsystems by one covalent shell
            self%dncfrag = .false.     ! DnC fragment only, no SCF (DNCFRAG)
            self%densdiis = .false.    ! Pulay mixing on the density for DnC (DENSDIIS)
            self%MFCCCUT = 3.0d0       ! contact cutoff for MFCC connection terms
            self%coulcut = 0.0d0       ! no hard Coulomb distance cutoff

            self%iscf = 200
            self%iscf_sad = 200
            self%maxdiisscf = 10
            self%iopt = 0
            self%ncyc = 3

            self%integralCutoff = 1.0d-10   ! integral cutoff
            self%leastIntegralCutoff = LEASTCUTOFF
                                           ! smallest integral cutoff, used in conventional SCF
            self%maxIntegralCutoff = 1.0d-12
                                           ! smallest integral cutoff, used in conventional SCF
            self%primLimit      = 1.0d-11   ! prime cutoff
            self%gradCutoff     = 1.0d-7   ! gradient cutoff
            self%DMCutoff       = 1.0d-10  ! density matrix cutoff
            self%XCCutoff       = 1.0d-8   ! exchange correlation cutoff
            self%isDefaultCutoff = .true.   ! is Cutoff default or user specified
            self%isDefaultXCCutoff = .true. ! is XCCutoff default or user specified
            self%isDefaultDNCRB    = .true. ! is DNCRB default or user specified
            self%isDefaultDNCRB2   = .true. ! is DNCRB2 default or user specified

            self%pmaxrms        = 1.0d-6   ! density matrix convergence criteria
            self%basisCutoff    = 1.0d-6  ! basis set cutoff
            self%overlapCutoff  = 1.0d-5  ! Near-linear dependency check cutoff

            self%stepMax        = .1d0/0.529177249d0
                                           ! max change of one step
            self%geoMaxCrt      = .0018d0  ! max geometry change
            self%gRMSCrt        = .0012d0  ! geometry rms change
            self%gradMaxCrt     = .00100d0 ! max gradient change
            self%gNormCrt       = .00030d0 ! gradient normalization
            self%EChange        = 1.0d-6
            self%gridSpacing    = 0.1
            self%lapgridspacing = 0.1

            !Initialize libxc variables
            self%x_hybrid_coeff = 1.0d0 !Set the default exchange value
            self%uselibxc = .false.
            self%xc_polarization = 0
            self%nof_functionals = 0

            self%diffuse_basis_funcs=.false. ! if basis set contains diffuse functions
            self%coarse_cutoff=.false.
            self%tight_cutoff=.false.

#if defined(GPU) || defined(MPIV_GPU)
            self%bGPU   = .true.
#endif
        end subroutine init_quick_method


        !------------------------
        ! check quick_method
        !------------------------
        subroutine check_quick_method(self,io,ierr)
            implicit none
            type(quick_method_type) self
            integer io
            integer, intent(inout) :: ierr

            ! If MP2, then set HF as default
            if (self%MP2) then
                self%HF = .true.
                self%DFT = .false.
            endif

            if (self%opt) then
                self%grad = .true.
            endif

            if(self%coarse_cutoff) then
                self%pmaxrms=1.0d-5
                self%integralCutoff=1.0d-8
                self%primLimit=self%integralCutoff*1.0d-1
                self%gradCutoff=1.0d-6
                self%XCCutoff=1.0d-7
                self%basisCutoff=1.0d-5
            endif

            if(self%tight_cutoff) then
                self%pmaxrms=1.0d-7
                self%integralCutoff=1.0d-12
                self%primLimit=self%integralCutoff*1.0d-1
                self%gradCutoff=1.0d-8
                self%XCCutoff=1.0d-10
                self%basisCutoff=1.0d-7
            endif

            ! RPT only has meaning as a modifier of the MFCC guess, so say so
            ! rather than leaving the user to wonder why it changed nothing.
            if (self%mfccrpt .and. .not.self%MFCC) then
                call PrtWrn(io,"RPT ONLY APPLIES TO THE MFCC GUESS AND IS IGNORED WITHOUT THE MFCC KEYWORD")
                self%mfccrpt = .false.
            endif

            if (self%mfccchg .and. .not.self%MFCC) then
                call PrtWrn(io,"MFCCCHG ONLY APPLIES TO THE MFCC GUESS AND IS IGNORED WITHOUT THE MFCC KEYWORD")
                self%mfccchg = .false.
            endif

            ! The MM embedding partition is defined by the DnC fragment
            ! core/buffer lists, so without DIVCON there is nothing to
            ! partition against and the keyword cannot mean anything.
            if (self%mmembed .and. .not.self%DivCon) then
                call PrtWrn(io,"MMEMBED ONLY APPLIES TO DIVIDE AND CONQUER AND IS IGNORED WITHOUT THE DIVCON KEYWORD")
                self%mmembed = .false.
            endif

            if (self%dncfrag .and. .not.self%DivCon) then
                call PrtWrn(io,"DNCFRAG ONLY APPLIES TO DIVIDE AND CONQUER AND IS IGNORED WITHOUT THE DIVCON KEYWORD")
                self%dncfrag = .false.
            endif

            ! The per-fragment operator build that MMEMBED needs is incompatible
            ! with two things in the standard DnC SCF, both established by
            ! regression against the sliced global path on glycine hexamer:
            !
            !  1. Operator DIIS extrapolates the GLOBAL operator just before
            !     Odivided slices it (dnc_scf.f90). With per-fragment operators
            !     there is no global operator to extrapolate, and rebuilding
            !     per fragment silently discards the extrapolation -- the
            !     density then diverges from cycle 2. DENSDIIS skips that block
            !     entirely (dnc_scf.f90:354) and extrapolates the density
            !     instead, which is exactly what per-fragment operators need.
            !     Demanded rather than switched on here: it changes the
            !     convergence algorithm, which is the user's choice to make.
            !
            !  2. The delta-density acceleration seeds the operator from oSave
            !     and integrates only the density increment. A per-fragment
            !     rebuild cannot reproduce that, because the density and the
            !     screening thresholds it would need have already been replaced
            !     by their delta counterparts. Disabled here rather than
            !     demanded, because it is an internal optimization and not an
            !     algorithm the user selected -- but it is announced in the job
            !     card, since it costs speed.
            if (self%mmembed .and. self%mmscope .eq. 1 .and. .not.self%densdiis) then
                call PrtErr(io,'MMEMBED requires DENSDIIS.')
                write(io,'(" MMEMBED builds each fragment''s operator separately, so there is no")')
                write(io,'(" single global operator for the ordinary DIIS to extrapolate. Without")')
                write(io,'(" DENSDIIS the extrapolation is silently discarded and the density")')
                write(io,'(" drifts away from the standard result from the second cycle onward.")')
                write(io,'(" Add DENSDIIS to the keyword line.")')
                ierr = 55
                return
            endif

            if (self%mmembed .and. self%mmscope .eq. 1) then
                ! Beyond iscf, so the deltaO branch can never be taken.
                self%ncyc = self%iscf + 1
                ! MMEMBED deliberately does NOT imply BONDCOMPLETE. Completing
                ! the subsystems closes the bonds the integral boundary cuts,
                ! which looked like the fix, and measured 1.3-2.4x WORSE than
                ! leaving them cut (AI_Checkpoint/04_OPEN_BUG.md). BONDCOMPLETE
                ! remains a sound partition option on its own -- plain DnC with
                ! it stays within ~1e-5 of full QM -- so it is kept and left to
                ! the user, not forced on this method.
            endif

            ! MMANNIH is a diagnostic on the MMSUBSYS embedding field. It needs
            ! MMEMBED to mean anything, the covalent bond lists to work at all,
            ! and it deliberately breaks the q=Z exactness gate, because zeroing
            ! a boundary charge is exactly a departure from q=Z.
            if (self%dnccap .and. .not.self%DivCon) then
                call PrtWrn(io,"DNCCAP ONLY APPLIES TO DIVIDE AND CONQUER AND IS IGNORED WITHOUT THE DIVCON KEYWORD")
                self%dnccap = .false.
            endif

            ! DNCCAPOP puts the cap functions into the fragment operator and
            ! diagonalization. Without DNCCAP there are no caps to put there.
            if (self%dnccapop .and. .not.self%dnccap) then
                call PrtWrn(io,"DNCCAPOP NEEDS DNCCAP TO HAVE ANY CAPS TO WORK WITH AND IS IGNORED WITHOUT IT")
                self%dnccapop = .false.
            endif

            if (self%mmannih .gt. 0 .and. .not.self%mmembed) then
                call PrtWrn(io,"MMANNIH ONLY APPLIES UNDER MMEMBED AND IS IGNORED WITHOUT IT")
                self%mmannih = 0
                self%mmredist = .false.
            endif
            if (self%mmannih .gt. 3) then
                call PrtWrn(io,"MMANNIH ABOVE 3 COVALENT SHELLS IS NOT A RECOGNISED SCHEME, CLAMPED TO 3")
                self%mmannih = 3
            endif
            if (self%mmannih .gt. 0 .and. self%mmnotrunc) then
                call PrtWrn(io,"MMANNIH CHANGES THE CHARGES, SO THE MMNOTRUNC q=Z EXACTNESS GATE WILL NOT HOLD")
            endif
            if (self%mmredist .and. self%mmannih .le. 0) then
                call PrtWrn(io,"MMREDIST HAS NOTHING TO REDISTRIBUTE WITHOUT MMANNIH AND IS IGNORED")
                self%mmredist = .false.
            endif

            ! MMCOMP compensates the cut-bond density the fragment-local
            ! two-electron term drops. Without MMEMBED nothing is dropped; under
            ! MMNOTRUNC the two-electron term is not truncated, so compensating
            ! would count that density twice; and the DNCCAP fragment-basis
            ! operator build does not carry the compensation potential.
            if (self%mmcomp .and. .not.self%mmembed) then
                call PrtWrn(io,"MMCOMP ONLY APPLIES UNDER MMEMBED AND IS IGNORED WITHOUT IT")
                self%mmcomp = .false.
            endif
            if (self%mmcompsite .lt. 0 .or. self%mmcompsite .gt. 3) then
                call PrtWrn(io,"MMCOMPSITE MUST BE 0 (MIDPOINT), 1 (OUTSIDE ATOM), 2 (INSIDE ATOM) OR 3 (SPREAD); RESET TO 0")
                self%mmcompsite = 0
            endif

            ! COULCUT is discontinuous in the nuclear coordinates: the energy
            ! jumps as an atom crosses R. That is harmless for a single-point
            ! energy and wrong for anything that differentiates the energy,
            ! so refuse it rather than silently return bad forces.
            if (self%coulcut .gt. 0.0d0) then
                if (self%grad .or. self%opt) then
                    call PrtWrn(io,"COULCUT IS DISCONTINUOUS IN THE NUCLEAR COORDINATES AND IS IGNORED FOR GRADIENT AND OPTIMIZATION RUNS")
                    self%coulcut = 0.0d0
                else if (self%coulcut .lt. 1.0d0) then
                    call PrtWrn(io,"COULCUT BELOW 1 ANGSTROM WOULD CUT BONDED PAIRS; IGNORED")
                    self%coulcut = 0.0d0
                endif
            endif
            if (self%mmcomp .and. self%mmnotrunc) then
                call PrtWrn(io,"MMCOMP WOULD DOUBLE COUNT THE CUT-BOND DENSITY UNDER MMNOTRUNC AND IS IGNORED")
                self%mmcomp = .false.
            endif
            if (self%mmcomp .and. self%dnccap) then
                call PrtWrn(io,"MMCOMP IS NOT IMPLEMENTED ON THE DNCCAP FRAGMENT-BASIS PATH AND IS IGNORED")
                self%mmcomp = .false.
            endif

            ! MMPAIR and MMCUTOFF: both pair-boundary variants were implemented,
            ! measured, and confirmed not viable. The code is retained but
            ! deactivated throughout (see the note in quick_mm_embed_module.f90),
            ! so the keywords are refused here rather than running a path whose
            ! call sites are commented out.
            if (self%mmembed .and. (self%mmscope .eq. 2 .or. self%mmcutoff .gt. 0.0d0)) then
                call PrtErr(io,'MMPAIR and MMCUTOFF are deactivated: the pair boundary is not viable.')
                write(io,'(" Both were implemented and measured, and neither can work. A")')
                write(io,'(" pair-dependent one-electron Hamiltonian is not the Hamiltonian of any")')
                write(io,'(" physical system: every matrix element sees its own set of nuclei, so")')
                write(io,'(" the attraction it carries has no reason to balance the repulsion the")')
                write(io,'(" integral screen retains -- and it does not.")')
                write(io,'(" ")')
                write(io,'(" Glycine hexamer, DNCRB=4, error against plain DnC in Hartree:")')
                write(io,'("     MMSUBSYS                  -6.66")')
                write(io,'("     MMPAIR (membership)     +399.19")')
                write(io,'("     MMCUTOFF R = 10 A       +212.67")')
                write(io,'("     MMCUTOFF R = 18 A        +19.83")')
                write(io,'(" ")')
                write(io,'(" Use MMSUBSYS, the default boundary, which keeps one nuclear")')
                write(io,'(" configuration per fragment and is the only variant that cancels.")')
                ierr = 53
                return
            endif

            ! OPT not available for MP2
            if (self%MP2 .and. self%OPT) then
                call PrtWrn(io,"GEOMETRY OPTIMIZAION IS NOT AVAILABLE WITH MP2, WILL DO MP2 SINGLE POINT ONLY")
                self%OPT = .false.
            endif

            ! OPT not available for BLYP and B3LYP DFT methods
            if(self%DFT.and. self%OPT .and. (.not. (self%BLYP .or. self%B3LYP) .and. .not.(self%uselibxc)))then
                call PrtWrn(io,"GEOMETRY OPTIMIZATION is only available with HF, DFT/BLYP, DFT/B3LYP" )
                self%OPT = .false.
            endif

            ! tighten XCCutoff if diffuse functions exist
            if(self%diffuse_basis_funcs) then
                if(self%isDefaultCutoff)then
                    self%integralCutoff=self%integralCutoff*1.0d-1
                    self%primLimit=self%integralCutoff*1.0d-1
                endif
                if(self%DFT .and. self%isDefaultXCCutoff) self%XCCutoff=self%XCCutoff*1.0d-1
            endif
        end subroutine check_quick_method


        subroutine obtain_leastIntCutoff(self,ierr)
            use quick_constants_module, only: LEASTCUTOFF, TEN_TO_MINUS10, TEN_TO_MINUS3, TEN_TO_MINUS4, &
                TEN_TO_MINUS5, TEN_TO_MINUS8, TEN_TO_MINUS9
            implicit none
            type(quick_method_type) self
            integer, intent(inout) :: ierr

            self%leastIntegralCutoff = LEASTCUTOFF

            if (self%pmaxrms .gt. 1.0d0/10.0d0**9.5) self%leastIntegralCutoff = TEN_TO_MINUS5
            if (self%pmaxrms .gt. 1.0d0/10.0d0**8.5) self%leastIntegralCutoff = TEN_TO_MINUS4
            if (self%pmaxrms .gt. 1.0d0/10.0d0**7.5) self%leastIntegralCutoff = TEN_TO_MINUS3

            self%maxIntegralCutoff  = 1.0d-12


            if (self%pmaxrms .gt. 1.0d0/10.0d0**9.5) self%maxIntegralCutoff = TEN_TO_MINUS10
            if (self%pmaxrms .gt. 1.0d0/10.0d0**8.5) self%maxIntegralCutoff = TEN_TO_MINUS9
            if (self%pmaxrms .gt. 1.0d0/10.0d0**7.5) self%maxIntegralCutoff = TEN_TO_MINUS8
            if (self%integralCutoff .le. self%maxIntegralCutoff) self%maxIntegralCutoff=self%integralCutoff
        end subroutine obtain_leastIntCutoff


        subroutine adjust_Cutoff(PRMS,PCHANGE,self,ierr)
            use quick_constants_module, only: TEN_TO_MINUS10, TEN_TO_MINUS11, TEN_TO_MINUS5, TEN_TO_MINUS6, &
                TEN_TO_MINUS7, TEN_TO_MINUS9
            implicit none
            double precision prms,pchange
            type(quick_method_type) self
            integer, intent(inout) :: ierr

             if(PRMS.le.TEN_TO_MINUS5 .and. self%integralCutoff.gt.1.0d0/(10.0d0**8.5d0))then
                self%integralCutoff=TEN_TO_MINUS9
                self%primLimit=self%integralCutoff*1.0D-1
             endif

            if(PRMS.le.TEN_TO_MINUS6 .and. self%integralCutoff.gt.1.0d0/(10.0d0**9.5d0))then
                self%integralCutoff=TEN_TO_MINUS10
                self%primLimit=self%integralCutoff*1.0D-1
            endif

            if(PRMS.le.TEN_TO_MINUS7 .and.quick_method%integralCutoff.gt.1.0d0/(10.0d0**10.5d0))then
            quick_method%integralCutoff=TEN_TO_MINUS11
            quick_method%primLimit=self%integralCutoff*1.0D-1
            endif
        end subroutine adjust_Cutoff


        !Madu Manathunga 05/31/2019
        !This subroutine set the functional id and  x_hybrid_coeff
        subroutine set_libxc_func_info(f_keywd, self,ierr)

           use xc_f90_types_m, only: xc_f90_pointer_t
           use xc_f90_lib_m, only: XC_CORRELATION, XC_EXCHANGE, XC_EXCHANGE_CORRELATION, XC_FAMILY_GGA, &
                XC_FAMILY_HYB_GGA, XC_FAMILY_HYB_MGGA, XC_FAMILY_LDA, XC_FAMILY_MGGA, XC_KINETIC, XC_POLARIZED, &
                XC_UNPOLARIZED, xc_f90_func_end, xc_f90_func_init, xc_f90_functional_get_name, &
                xc_f90_functional_get_number, xc_f90_hyb_exx_coef, xc_f90_info_family, xc_f90_info_kind, &
                xc_f90_info_name, xc_f90_pointer_t, xc_f90_version

           implicit none
           character(len=300), intent(in) :: f_keywd
           type(quick_method_type), intent(inout) :: self
           integer, intent(inout) :: ierr
           character(len=300) :: func1, func2 
           character(len=256) :: functional_name
           integer :: f_id, nof_f, istart, iend, imid
           double precision :: x_hyb_coeff
           type(xc_f90_pointer_t) :: xc_func
           type(xc_f90_pointer_t) :: xc_info
 
           functional_name = ''
           func1 = ''
           func2 = ''

        !We now set the functional ids corresponding to each functional.
        !Note that these ids are coming from libxc. One should obtain them
        !by looking at the functional name (eg: PBE0) in libxc manual and
        !using xc_f90_functional_get_number() function in libxc library.

        imid=0
        if (index(f_keywd,'LIBXC=') /= 0) then
           istart = index(f_keywd,'LIBXC=')
           call rdword(f_keywd,istart,iend)
           imid=index(f_keywd(istart+6:iend),',')

           if(imid>0) then
              imid=istart+6+imid
              func1=f_keywd(istart+6:imid-2)
              func2=f_keywd(imid:iend)
           else
              func1=f_keywd(istart+6:iend)
           endif
           !write(*,*) "func1: ",trim(func1), " func2: ",trim(func2), istart, iend, imid
        else
           ierr=31
           return
        endif

        nof_f=0
        do f_id=0,1000
           call xc_f90_functional_get_name(f_id,functional_name)
           if((index(functional_name,'unknown').eq.0) &
            .and. (index(functional_name,'mgga').eq.0))  then
                functional_name=trim(functional_name)

                call upcase(functional_name, 256)

                if((trim(functional_name) == trim(func1)) .or. (trim(functional_name) == trim(func2))) then 
                        nof_f=nof_f+1
                        if(self%xc_polarization > 0) then
                                call xc_f90_func_init(xc_func, xc_info, f_id, XC_POLARIZED)
                        else
                                call xc_f90_func_init(xc_func, xc_info, f_id, XC_UNPOLARIZED)
                        endif

                        self%functional_id(nof_f)=xc_f90_functional_get_number(functional_name)
                        call xc_f90_hyb_exx_coef(xc_func, self%x_hybrid_coeff)
                        call xc_f90_func_end(xc_func)
                endif
           endif
        enddo

        if(nof_f > 0) then
          self%nof_functionals=nof_f
        else
          ierr=32
          return
        endif
        end subroutine set_libxc_func_info


#if defined(GPU) || defined(MPIV_GPU)
        ! subroutine to upload method and libxc info in to gpu
        subroutine upload_method(self, ierr)
          
          implicit none
          
          type(quick_method_type), intent(in) :: self
          integer, intent(inout) :: ierr

          

          if (self%bGPU ) then
            if(self%HF)then
              call gpu_upload_method(0, self%UNRST, 1.0d0)
            elseif(self%uselibxc)then
              call gpu_upload_method(3, self%UNRST, self%x_hybrid_coeff)
              call gpu_upload_libxc(self%nof_functionals, self%functional_id, self%xc_polarization, ierr)
            elseif(self%BLYP)then
              call gpu_upload_method(2, self%UNRST, 0.0d0)
            elseif(self%B3LYP)then
              call gpu_upload_method(1, self%UNRST, 0.2d0)
            endif            

          endif
        end subroutine upload_method


        subroutine delete_method(self,ierr)

          implicit none
          type(quick_method_type), intent(in) :: self
          integer, intent(inout) :: ierr

          if(self%uselibxc) then
            call gpu_delete_libxc(ierr)
          endif

        end subroutine delete_method

#endif

end module quick_method_module
