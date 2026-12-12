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
! quick_cfmm_module                                                   !
!                                                                     !
! Far-field Coulomb for the divide and conquer HF Fock build          !
! (QUICK_CFMM=1). Coulomb quartets between distant atom groups are     !
! skipped in the integral loop and their contribution to J is added   !
! from multipoles of the current density.                             !
!                                                                     !
! Naming: as in the continuous fast multipole method (CFMM; White,    !
! Johnson, Gill and Head-Gordon), the sources are continuous Gaussian  !
! charge distributions -- exact multipoles of the shell-pair densities !
! -- and near/far is decided from their extents. The far-field sum is  !
! currently a Barnes-Hut tree (multipoles and box multipoles,          !
! O(N log N)); the local expansions of a full FMM (O(N)) are a planned !
! extension for when the far field becomes a significant cost (its     !
! time is printed every SCF cycle).                                    !
!                                                                     !
! Grouping: every shell pair p = (I,J) of the significant pair list    !
! (I <= J) belongs to the atom of its first shell, its home atom, and  !
! its AO-pair moments are taken about that atom:                       !
!                                                                     !
!   M_a(mu nu) = int phi_mu phi_nu (r - R_home)^a dr,  |a| <= L        !
!                                                                     !
! (Cartesian, L = QUICK_CFMM_L, default 10). Each atom A gets an       !
! extent ext(A) covering its pairs' charge clouds down to eps.         !
!                                                                     !
! Near and far: atoms A and B are near when |R_A - R_B| <=             !
! ws (ext A + ext B), or when, with the exchange safety on (default),  !
! any atom pair between their groups lies in the DnC density pattern   !
! (quick_dnc_pattern_module). The DnC density is exactly zero outside  !
! that pattern, so a skipped quartet has exactly zero exchange and     !
! only its Coulomb part is replaced. Near lists are stored per atom    !
! (CSR, linear in size); the ERI driver visits only the pairs homed on !
! the bra pair's near atoms.                                           !
!                                                                     !
! Far field, per SCF cycle (cfmm_jfar):                                !
!                                                                     !
!   Q_b(B)    = sum_{q home B} f_q sum P_ls M_b(ls)   (f_q = 2, 1 if I=J)!
!   V_a(A)    = sum_{B far from A} sum_b Q_b(B) (-1)^|b|/b! T_(a+b)    !
!   J_mn(far) = sum_a M_a(mn) V_a(A) / a!                              !
!                                                                     !
! with T the derivative tensor of 1/R (McMurchie-Davidson recursion in !
! its point-charge limit). V is summed over an octree of the atoms:    !
! a box is taken as a whole (box multipoles by translation) only when  !
! clearly far, distance > wsbox (ext A + box radius), wsbox = 3;       !
! otherwise its atoms are taken one by one. QUICK_CFMM_TREE=0 uses the !
! direct atom sum. J(far) is added straight into the Fock matrix, on   !
! every rank, for its own atoms' pairs. The AO-pair moments are stored  !
! when they fit in CFMM_MEM (MB, default 2000), else recomputed when   !
! needed, so that                                                     !
! only per-atom multipoles are held (QUICK_CFMM_STORE=1/0 forces it).  !
! Stored moments are kept in spherical form, (L+1)^2 components instead !
! of (L+1)(L+2)(L+3)/6 (121 vs 286 at L = 10), with the same far field  !
! to rounding; CFMM_SPH=0 (or QUICK_CFMM_SPH=0) keeps them Cartesian.  !
! For the GPU the near lists are uploaded as an atom-pair bit mask     !
! (natom^2/8 bytes).                                                   !
!                                                                     !
! On with the input keyword CFMM (order CFMM_L=n, default 10) or the   !
! environment variable QUICK_CFMM=1. QUICK_CFMM_CHECK=1 compares the   !
! far field with the exact integrals every cycle (no effect on results).!
!---------------------------------------------------------------------!
module quick_cfmm_module

   use iso_fortran_env, only: int64
   use quick_dnc_pattern_module, only: dnc_patterns_setup, dnc_pattern_find, patP

   implicit none
   private

   public :: cfmm_filter, cfmm_home, cfmm_nquart
   public :: cfmm_mark, cfmm_mark_atom, cfmm_mark_clear, cfmm_tree, cfmm_nint_node, cfmm_nint_atom
   public :: near_ptr, near_list, cfmm_hp_ptr, cfmm_hp_list
   public :: cfmm_ready, cfmm_lmax, cfmm_ws, cfmm_eps, cfmm_sph
   public :: cfmm_setup, cfmm_jfar, cfmm_report_setup, cfmm_pout, cfmm_ksafe, cfmm_near_mask
   public :: cfmm_hred
   public :: cfmm_ladapt, cfmm_nterm, cfmm_cost_full, cfmm_cost_used
   public :: cfmm_stats, cfmm_st_n, cfmm_st_kb, cfmm_st_kmax, cfmm_geo_near, cfmm_stats_reset, cfmm_stats_print
   public :: cfmm_groups, cfmm_grp, cfmm_gloc, cfmm_goff, cfmm_gmask, cfmm_nkonly, cfmm_kmask_on, cfmm_kmask_off

   ! While cfmm_filter is set the pair-list ERI driver skips far quartets.
   logical, save :: cfmm_filter = .false.
   ! Quartets passed to cshell by the pair-list driver (counted always).
   integer(int64), save :: cfmm_nquart = 0

   logical, save :: cfmm_ready = .false.
   integer, save :: cfmm_lmax = 10
   double precision, save :: cfmm_ws = 1.0d0
   double precision, save :: cfmm_eps = 1.0d-12
   ! Exchange safety (stage 3): atoms A, B are far only if, in addition,
   ! no atom pair between A's group and B's group (the atoms of the shell
   ! pairs homed on each) is in the DnC density pattern. P is exactly zero
   ! outside that pattern, so every exchange term of a far quartet is
   ! zero and skipping the quartet loses only its Coulomb part, which the
   ! multipoles supply. QUICK_CFMM_KSAFE=0 turns this off (geometry only,
   ! as in the stage-2 check).
   logical, save :: cfmm_ksafe = .true.

   integer, allocatable, save :: cfmm_home(:)              ! (npair) home atom

   ! AO-pair moments: stored (each rank its own atoms' pairs) when they fit in the memory
   ! budget CFMM_MEM (MB, default 2000), else recomputed pair by pair in
   ! cfmm_jfar, so that only per-atom multipoles are held. Recomputing
   ! costs a few % of a Fock build (per shell pair, shell_pair_moments). QUICK_CFMM_STORE=1 / 0
   ! forces storing / recomputing.
   logical, save :: cfmm_store = .false.
   double precision, save :: mom_mb = 0.0d0, mom_budget_mb = 0.0d0
   character(len=24), save :: store_why = ''

   ! Near lists (stage 4): near(A) = near_list(near_ptr(A):near_ptr(A+1)-1),
   ! A itself included. B is near A when the two are not geometrically far
   ! or (exchange safety) their groups share a density-pattern block;
   ! every other atom is far. cfmm_mark holds the near atoms of one atom
   ! at a time (cfmm_mark_atom), which is how the ERI driver tests a quartet.
   integer, allocatable, save :: near_ptr(:), near_list(:)
   ! Pairs by home atom: cfmm_hp_list(cfmm_hp_ptr(A):cfmm_hp_ptr(A+1)-1),
   ! in pair-list order, i.e. by descending Schwarz bound.
   integer, allocatable, save :: cfmm_hp_ptr(:), cfmm_hp_list(:)
   logical, allocatable, save :: cfmm_mark(:)
   integer, save :: cfmm_marked = 0

   ! Barnes-Hut octree over the atoms (stage 4). Node n holds atoms
   ! tperm(nfirst(n):nlast(n)); nreff(n) = max over its atoms of
   ! |R_B - C_n| + ext(B). QUICK_CFMM_TREE=0 uses the direct atom sum.
   logical, save :: cfmm_tree = .true.
   ! Full FMM (CFMM_FMM / QUICK_CFMM_FMM=1): box multipoles are converted
   ! into local (Taylor) expansions of target boxes (M2L) for box pairs
   ! found once by a dual walk of the octree, passed down the tree (L2L)
   ! and read at each atom (L2P). A box pair (T,S) is converted when
   ! |C_T - C_S| > wsbox (nreff(T) + nreff(S)) and no atom of T has a
   ! near-list partner in S (so the near field and the exchange safety are
   ! exactly as in the tree code); otherwise the larger box is opened, and
   ! two leaves are taken atom by atom (every pair not near is a direct
   ! term). The far-field cost grows as N instead of N log N.
   logical, save :: cfmm_fmm = .false.

   ! Near/far per group of shell pairs (CFMM_GROUPS / QUICK_CFMM_GROUPS),
   ! inside the atom near lists; 0 (default) decides per atom only.
   ! The pairs of each home atom are grouped, and for a near atom pair
   ! (A,B) every group pair is near or far on its own:
   !   2: groups by extent and by distance to the partner atom (~10 per
   !      atom); far = geometrically far, |R_A - R_B| > ws (gext + gext),
   !      and no density-pattern block between the atoms of the two
   !      groups. A far quartet is skipped (its exchange is zero).
   !   1: one group per atom: the atom extents and multipoles of the
   !      default, with exchange decided per quartet as in option 3: a
   !      quartet kept exact only by the exchange safety is computed for
   !      exchange only when its exchange passes the screening, else skipped.
   !   3: groups by extent (~4 per atom); far = geometrically far. A far
   !      quartet whose exchange part passes the screening is still
   !      computed, with the two Coulomb density blocks P(I,J), P(K,L)
   !      zeroed during its digestion (cfmm_kmask_on/off), so it adds
   !      exchange only; quartets sharing a shell are always near.
   ! Either way the far field adds, for every far group pair of a near
   ! atom pair, the group multipoles T(R_AB) Q(group) into the potential
   ! of the target group. Not used on the GPU (atom mask only).
   ! Order per far-field term (QUICK_CFMM_LADAPT=1, default off): with x =
   ! (sum of the two radii) / distance, a term's truncation error scales as
   ! x^(l+1). Each term gets the lowest order l with x^(l+1) <= xref^(L+1),
   ! xref = 1/wsbox: the error bound of a box taken whole at the edge of
   ! the box test, which is validated at L. Terms with x >= xref keep L.
   ! Radii: extl (atoms) and nrefl (boxes), see cfmm_epsorder; except a
   ! target box (box-to-box, atom-to-box): its local expansion about the
   ! box centre is evaluated over the whole charge of its pairs, tails
   ! included, so its radius is nreff (812 atoms, FMM: element error
   ! 1.8e-8 with nrefl, 3.4e-9 with nreff, as without the order rule).
   ! Radii for the order rule: extents down to QUICK_CFMM_EPSORDER (default
   ! epsbox), so the rule can follow the spread of the charge rather than
   ! its 1e-12 tail. extl per atom, nrefl per box.
   ! Harmonic-reduced interactions (QUICK_CFMM_HRED=1, default off): 1/R
   ! is harmonic, so its derivative tensor obeys T(c) = -T(c-2x+2y) -
   ! T(c-2x+2z) whenever c has two or more x. Hence (i) a source multipole
   ! can be replaced by a representative with x-power <= 1 (reduce_src),
   ! giving the same contraction with every such tensor; (ii) a potential's
   ! Taylor coefficients with x-power >= 2 follow from those with <= 1
   ! (complete_tgt). Per order only 2l+1 components are then independent,
   ! as for spherical harmonics; a term contracts (L+1)^2 x (L+1)^2
   ! components with |a|+|b| <= L (2926 pairs at L = 10 instead of 8008),
   ! and needs T only up to x-power 2 (dtensor_x2). Exact: the far field
   ! equals the full Cartesian one up to rounding. Every term (direct,
   ! box-to-atom, box-to-box, atom-to-box, group) goes through it.
   logical, save :: cfmm_hred = .false.
   integer, save :: nred = 0
   integer, allocatable, save :: rcomp(:)       ! components with x-power <= 1, by order
   logical, save :: cfmm_ladapt = .false.
   double precision, save :: cfmm_epsorder = -1.0d0
   double precision, allocatable, save :: extl(:), nrefl(:)
   integer, save :: cfmm_lmin = 2
   ! which term kinds may get a lower order (bits: 1 direct, 2 box-to-atom,
   ! 3 box-to-box, 4 atom-to-box); QUICK_CFMM_LKINDS, default all
   integer, save :: cfmm_lkinds = 15
   ! tolerance factor of the order rule (QUICK_CFMM_LTOL, default 1e-2): a
   ! term gets the lowest l with x^(l+1) <= ltol * (1/wsbox)^(L+1). Below 1
   ! the per-term bound is stricter than the box-test edge, so that the
   ! errors of the many distant terms of a large system do not add up past
   ! it. First-cycle far-field energy error vs exact, radii at 1e-2:
   !   ltol 1:    812 atoms 5.6e-8 (FMM) / 2.4e-7 (tree); 3248: 1.4e-6 / 6.0e-6
   !   ltol 1e-2: 812 atoms 1.8e-11 / 3.0e-10;           3248: 2.5e-8 / 1.2e-7
   ! (default far field, no order rule: 3248 atoms 1.4e-7), at about 5x
   ! the speed of the default far field together with CFMM_HRED.
   double precision, save :: cfmm_ltol = 1.0d-2
   integer(int64), save :: cfmm_nterm = 0, cfmm_cost_full = 0, cfmm_cost_used = 0
   ! Quartet statistics (QUICK_CFMM_STATS=1), per SCF cycle, for choosing
   ! the near/far criteria per system. Quartets visited inside the atom
   ! near lists that pass the Schwarz test, by category:
   !   1 near by geometry (atoms within ws (ext + ext)), computed
   !   2 near only through the exchange safety, exchange needed (screening)
   !   3 near only through the exchange safety, exchange not needed: the
   !     pattern rule keeps them exact although only Coulomb is needed
   !   4 far by group (CFMM_GROUPS=3), computed for exchange only
   !   5 far by group, skipped (exchange negligible, or option 2)
   !   6 near by group but screened out (neither part needed)
   ! cfmm_st_kb / cfmm_st_kmax: sum / max of the exchange bound
   ! (Schwarz x density) over categories 2 and 4.
   logical, save :: cfmm_stats = .false.
   integer(int64), save :: cfmm_st_n(6) = 0
   double precision, save :: cfmm_st_kb(2) = 0.0d0, cfmm_st_kmax(2) = 0.0d0
   integer, save :: cfmm_groups = 0
   ! distance factor for group pairs (QUICK_CFMM_GWS): far when |R_A - R_B|
   ! > gws (gext + gext). Default ws for option 2 (the group exchange
   ! safety keeps close group pairs near) and 1.5 for option 3, where
   ! nothing else does: gly6, option 3, far-field element error 2.5e-5 at
   ! 1.0, 1.3e-8 at 1.5, 4e-9 at 2.0.
   double precision, save :: cfmm_gws = -1.0d0
   integer, save :: ngrp = 0
   integer, allocatable, save :: cfmm_grp(:), cfmm_gloc(:)    ! (npair) group id, index within its atom (0..31)
   integer, allocatable, save :: agrp_ptr(:)                  ! groups of atom a: agrp_ptr(a) .. agrp_ptr(a+1)-1
   double precision, allocatable, save :: gext(:)             ! (ngrp)
   integer, allocatable, save :: ghome(:)                     ! (ngrp) home atom
   ! gmask(cfmm_goff(g) + k): bit j set when group j of the k-th near atom
   ! of g's home atom is near group g (k = 1 .. its near-list length)
   integer(int64), allocatable, save :: cfmm_goff(:)
   integer, allocatable, save :: cfmm_gmask(:)
   integer(int64), save :: cfmm_nkonly = 0, ngterm = 0
   double precision, allocatable, save :: kbuf(:)
   integer, save :: nm2l = 0
   integer, allocatable, save :: m2l_t(:), m2l_s(:)
   ! box-to-atom (M2P, in int_ent as node entries) and atom-to-box (P2L:
   ! atom p2l_s into the local expansion of box p2l_t) terms of the FMM walk
   integer, save :: nm2p = 0, np2l = 0
   integer, allocatable, save :: p2l_t(:), p2l_s(:)
   ! A box is used as a whole only when it is clearly far: distance >
   ! wsbox (ext(A) + nreff(n)). With wsbox = ws the box expansion only
   ! just converges and is much less accurate than the atom terms.
   ! (Ala)40 strand, L = 10, energy vs plain DnC: wsbox 2: -4.1e-5 Ha,
   ! wsbox 3: -2.4e-7 Ha, direct atom sum: -7e-8 Ha.
   double precision, save :: cfmm_wsbox = 3.0d0
   ! Extent threshold for the box test only (QUICK_CFMM_EPSBOX, default:
   ! the same as eps). The box radii nreff and the target-atom radius in
   ! the box test use extents down to epsbox; the near lists (which
   ! quartets are exact, and the exchange safety) always use eps. A looser
   ! epsbox lets boxes be taken whole from shorter distances: how fast a
   ! multipole expansion converges depends on the spread of the charge,
   ! not on where its Gaussian tail drops below 1e-12.
   double precision, save :: cfmm_epsbox = -1.0d0
   double precision, allocatable, save :: extb(:)           ! (natom) extents down to epsbox
   integer, save :: nnode = 0
   integer, allocatable, save :: tperm(:), nfirst(:), nlast(:), nparent(:), nchild(:,:), atom_leaf(:)
   double precision, allocatable, save :: ncent(:,:), nreff(:)
   integer(int64), save :: cfmm_nint_node = 0, cfmm_nint_atom = 0
   double precision, allocatable, save :: binom(:,:)

   ! multipole component tables, |a| <= cfmm_lmax
   integer, save :: ncomp = 0
   integer, allocatable, save :: cx(:), cy(:), cz(:), cord(:)
   integer, allocatable, save :: cidx(:,:,:)
   double precision, allocatable, save :: cfac(:)          ! 1/(ax! ay! az!)

   ! AO-pair moments, (ncomp, naop); block of pair p starts at aoff(p)+1
   integer(int64), allocatable, save :: aoff(:)
   ! Far-field interaction lists, built once (the geometry is fixed): for
   ! atom A, int_ent(int_ptr(A):int_ptr(A+1)-1) in tree-walk order; an
   ! entry n > 0 is octree node n (box multipoles), -B is atom B.
   ! has_far(A): A has at least one far partner (else its pairs do not
   ! enter the far field at all).
   integer, allocatable, save :: int_ptr(:), int_ent(:)
   logical, allocatable, save :: has_far(:)
   ! MPI: atom A belongs to rank mod(A-1, cf_nrank); each rank computes the
   ! far field of its own atoms' pairs. loff(p): offset of pair p's moments
   ! in this rank's mom (-1: not this rank's, or no far partner).
   integer, save :: cf_nrank = 1, cf_rank = 0
   integer(int64), allocatable, save :: loff(:)
   ! potentials are held for this rank's own atoms only: aloc(A) is A's
   ! column in the potential arrays (0 if not this rank's), nown of them
   integer, allocatable, save :: aloc(:)
   integer, save :: nown = 0
   integer, save :: nfar_atoms = 0
   integer, allocatable, save :: afirst(:), bfirst(:), na(:), nb(:)
   double precision, allocatable, save :: mom(:,:)
   ! Spherical form of the stored moments (CFMM_SPH): per order l only the
   ! 2l+1 harmonic components, (L+1)^2 in all instead of (L+1)(L+2)(L+3)/6
   ! (121 instead of 286 at L = 10). The kernel 1/r is harmonic, so every
   ! quantity the moments are contracted with -- the Taylor coefficients
   ! of the far-field potential at an atom, and the derivatives of 1/R
   ! seen from a source -- is a harmonic polynomial in each order; the
   ! parts of a Cartesian moment outside the harmonic subspace contribute
   ! exactly zero. With the rows of sh (order l block: rows l^2+1 ..
   ! (l+1)^2, columns of that order) an orthonormal basis of the harmonic
   ! polynomials of degree l in the monomial coefficients:
   !   moments    m_sph = sh m          (stored, 2l+1 per order)
   !   sources    Q     = sh^T Q_sph    (same contraction with any 1/R term)
   !   targets    J     = m_sph . (sh (V/a!))
   ! so the far field equals the Cartesian one up to rounding. The basis
   ! spans the same space as the real solid harmonics (a change of basis
   ! within each order). The recomputed path stays Cartesian.
   logical, save :: cfmm_sph = .true.
   integer, save :: nsph = 0
   double precision, allocatable, save :: sh(:,:)          ! (nsph, ncomp), block diagonal by order
   double precision, allocatable, save :: ext(:)            ! (natom)
   double precision, allocatable, save :: pext(:)           ! (npair) extent of each pair about its home atom

   ! setup diagnostics
   double precision, save :: s_check = 0.0d0, s_max = 0.0d0
   integer(int64), save :: nfar_pairs = 0, ngeo_pairs = 0

contains

   !------------------------------------------------------------------
   ! Read parameters from the environment, build the component tables,
   ! home atoms, moments, extents and the atom-pair far table.
   !------------------------------------------------------------------
   subroutine cfmm_setup(ierr)
      use quick_basis_module, only: quick_basis
      use quick_shellpair_module, only: quick_spl
      use quick_molspec_module, only: natom, xyz
      use quick_calculated_module, only: quick_qm_struct
      use quick_mpi_module, only: master
      use quick_method_module, only: quick_method
#ifdef MPIV
      use quick_mpi_module, only: bMPI, quick_comm_rank, quick_comm_size
#endif
      integer, intent(inout) :: ierr

      integer :: p, ii, jj, mu, nu, iao, a, b, c, k, ax, ay
      integer(int64) :: naop, o
      double precision :: r, rb, rl
      double precision, allocatable :: mtmp(:)
      integer :: ksafe_i, tree_i, store_i, sph_i, nc_p, fmm_i

      if (cfmm_ready) return
      call env_int('QUICK_CFMM_L', cfmm_lmax)
      ! the input keyword CFMM_L=n takes precedence over the environment
      if (quick_method%cfmm_l >= 0) cfmm_lmax = quick_method%cfmm_l
      call env_real('QUICK_CFMM_WS', cfmm_ws)
      call env_real('QUICK_CFMM_EPS', cfmm_eps)
      call env_real('QUICK_CFMM_WSBOX', cfmm_wsbox)
      call env_real('QUICK_CFMM_EPSBOX', cfmm_epsbox)
      if (cfmm_epsbox <= 0.0d0) cfmm_epsbox = cfmm_eps
      ksafe_i = 1
      call env_int('QUICK_CFMM_KSAFE', ksafe_i)
      cfmm_ksafe = (ksafe_i /= 0)
      tree_i = 1
      call env_int('QUICK_CFMM_TREE', tree_i)
      cfmm_tree = (tree_i /= 0)
      fmm_i = 0
      call env_int('QUICK_CFMM_FMM', fmm_i)
      if (quick_method%cfmm_fmm >= 0) fmm_i = quick_method%cfmm_fmm
      cfmm_fmm = (fmm_i /= 0) .and. cfmm_tree
      block
         integer :: la
         la = 0
         call env_int('QUICK_CFMM_LADAPT', la)
         cfmm_ladapt = (la /= 0)
         call env_int('QUICK_CFMM_LMIN', cfmm_lmin)
         la = 0
         call env_int('QUICK_CFMM_HRED', la)
         ! the input keyword CFMM_HRED=n takes precedence over the environment
         if (quick_method%cfmm_hred >= 0) la = quick_method%cfmm_hred
         cfmm_hred = (la /= 0)
         call env_real('QUICK_CFMM_EPSORDER', cfmm_epsorder)
         call env_int('QUICK_CFMM_LKINDS', cfmm_lkinds)
         call env_real('QUICK_CFMM_LTOL', cfmm_ltol)
         if (cfmm_ltol <= 0.0d0) cfmm_ltol = 1.0d-2
      end block
      block
         integer :: st
         st = 0
         call env_int('QUICK_CFMM_STATS', st)
         cfmm_stats = (st /= 0)
      end block
      cfmm_groups = 0
      call env_int('QUICK_CFMM_GROUPS', cfmm_groups)
      if (quick_method%cfmm_groups >= 0) cfmm_groups = quick_method%cfmm_groups
      if (cfmm_groups < 1 .or. cfmm_groups > 3) cfmm_groups = 0
      call env_real('QUICK_CFMM_GWS', cfmm_gws)
      if (cfmm_gws <= 0.0d0) cfmm_gws = merge(1.5d0, cfmm_ws, cfmm_groups == 3)
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
      ! the GPU kernels read the atom near mask only
      if (quick_method%bGPU) cfmm_groups = 0
#endif
      store_i = -1
      sph_i = 1
      call env_int('QUICK_CFMM_SPH', sph_i)
      ! the input keyword CFMM_SPH=n takes precedence over the environment
      if (quick_method%cfmm_sph >= 0) sph_i = quick_method%cfmm_sph
      cfmm_sph = (sph_i /= 0)
      call env_int('QUICK_CFMM_STORE', store_i)
      if (cfmm_lmax < 0 .or. cfmm_lmax > 20) then
         ierr = 1
         return
      endif

      ! component tables, ordered by total order
      ncomp = (cfmm_lmax+1)*(cfmm_lmax+2)*(cfmm_lmax+3)/6
      allocate(cx(ncomp), cy(ncomp), cz(ncomp), cord(ncomp), cfac(ncomp), &
               cidx(0:cfmm_lmax,0:cfmm_lmax,0:cfmm_lmax))
      cidx = 0
      c = 0
      do k = 0, cfmm_lmax
         do ax = k, 0, -1
            do ay = k-ax, 0, -1
               c = c + 1
               cx(c) = ax
               cy(c) = ay
               cz(c) = k - ax - ay
               cord(c) = k
               cidx(cx(c),cy(c),cz(c)) = c
               cfac(c) = 1.0d0 / (fact(cx(c))*fact(cy(c))*fact(cz(c)))
            enddo
         enddo
      enddo

      ! components with x-power <= 1, in component (order) order
      allocate(rcomp(ncomp))
      nred = 0
      do c = 1, ncomp
         if (cx(c) <= 1) then
            nred = nred + 1
            rcomp(nred) = c
         endif
      enddo

      ! home atoms and AO-pair offsets
      allocate(cfmm_home(quick_spl%npair), aoff(quick_spl%npair), &
               afirst(quick_spl%npair), bfirst(quick_spl%npair), &
               na(quick_spl%npair), nb(quick_spl%npair))
      naop = 0
      do p = 1, quick_spl%npair
         ii = quick_spl%ish(p)
         jj = quick_spl%jsh(p)
         cfmm_home(p) = quick_basis%katom(ii)
         ! a shell's functions are ksumtype(sh) .. ksumtype(sh)+Qfbasis(sh,Qfinal(sh))
         afirst(p) = quick_basis%ksumtype(ii)
         bfirst(p) = quick_basis%ksumtype(jj)
         na(p) = quick_basis%Qfbasis(ii, quick_basis%Qfinal(ii)) + 1
         nb(p) = quick_basis%Qfbasis(jj, quick_basis%Qfinal(jj)) + 1
         aoff(p) = naop
         naop = naop + na(p)*nb(p)
      enddo

      ! extents (and the overlap check) from the moments about the home atom;
      ! the moments themselves are stored, if at all, after the lists below
      if (cfmm_epsorder <= 0.0d0) cfmm_epsorder = cfmm_epsbox
      allocate(ext(natom), mtmp(ncomp), pext(quick_spl%npair), extb(natom), extl(natom))
      ext = 0.0d0
      extb = 0.0d0
      extl = 0.0d0
      pext = 0.0d0
      s_check = 0.0d0
      s_max = 0.0d0
      do p = 1, quick_spl%npair
         a = cfmm_home(p)
         do b = 1, nb(p)
            nu = bfirst(p) + b - 1
            do iao = 1, na(p)
               mu = afirst(p) + iao - 1
               call ao_pair_moments(mu, nu, xyz(:,a), mtmp, r, rb, rl)
               extb(a) = max(extb(a), rb)
               extl(a) = max(extl(a), rl)
               ext(a) = max(ext(a), r)
               pext(p) = max(pext(p), r)
               s_check = max(s_check, abs(mtmp(1) - quick_qm_struct%s(max(mu,nu),min(mu,nu))))
               s_max = max(s_max, abs(quick_qm_struct%s(max(mu,nu),min(mu,nu))))
            enddo
         enddo
      enddo

      allocate(binom(0:cfmm_lmax,0:cfmm_lmax))
      binom = 0.0d0
      do a = 0, cfmm_lmax
         binom(a,0) = 1.0d0
         do b = 1, a
            binom(a,b) = binom(a-1,b-1) + merge(binom(a-1,b), 0.0d0, b <= a-1)
         enddo
      enddo

      call build_near_lists()
      if (cfmm_groups > 0) call build_groups()
      call build_tree()
      ! diagnostic: QUICK_CFMM_DUMP=1 writes cfmm_pairs.dat (pair: home atom,
      ! partner atom, extent, Schwarz bound, AO pairs na*nb), cfmm_atoms.dat
      ! (atom: x y z, AOs on the atom) and cfmm_near.dat (atom, number of
      ! near atoms, the near atoms; the atom itself included)
      block
         integer :: dmp, u
         dmp = 0
         call env_int('QUICK_CFMM_DUMP', dmp)
         if (dmp /= 0 .and. master) then
            open(newunit=u, file='cfmm_pairs.dat', status='replace')
            do p = 1, quick_spl%npair
               write(u,'(2i8,2es14.6,i6)') cfmm_home(p), quick_basis%katom(quick_spl%jsh(p)), pext(p), &
                    quick_spl%q(p), na(p)*nb(p)
            enddo
            close(u)
            open(newunit=u, file='cfmm_atoms.dat', status='replace')
            do a = 1, natom
               write(u,'(3es20.12,i6)') xyz(:,a), &
                    quick_basis%last_basis_function(a) - quick_basis%first_basis_function(a) + 1
            enddo
            close(u)
            open(newunit=u, file='cfmm_near.dat', status='replace')
            do a = 1, natom
               write(u,'(i8,i8)', advance='no') a, near_ptr(a+1) - near_ptr(a)
               do k = near_ptr(a), near_ptr(a+1)-1
                  write(u,'(i8)', advance='no') near_list(k)
               enddo
               write(u,*)
            enddo
            close(u)
         endif
      end block
      allocate(cfmm_mark(natom))
      cfmm_mark = .false.
      cfmm_marked = 0
      if (cfmm_fmm) then
         call build_fmm_lists()
      else
         call build_interaction_lists()
      endif
      ! groups: far group pairs can sit inside any near atom pair
      if (cfmm_groups > 0) then
         has_far = .true.
         nfar_atoms = natom
      endif

      ! which pairs this rank needs: home atom its own and with far partners
#ifdef MPIV
      if (bMPI) then
         cf_nrank = quick_comm_size
         cf_rank = quick_comm_rank
      endif
#endif
      allocate(loff(quick_spl%npair), aloc(natom))
      nown = 0
      do a = 1, natom
         aloc(a) = 0
         if (mod(a-1, cf_nrank) == cf_rank) then
            nown = nown + 1
            aloc(a) = nown
         endif
      enddo
      naop = 0
      do p = 1, quick_spl%npair
         a = cfmm_home(p)
         if (mod(a-1, cf_nrank) == cf_rank .and. has_far(a)) then
            loff(p) = naop
            naop = naop + na(p)*nb(p)
         else
            loff(p) = -1
         endif
      enddo

      ! store those moments if they fit in the budget (or as forced)
      nsph = (cfmm_lmax+1)**2
      if (cfmm_sph) call build_sph_basis(ierr)
      if (ierr /= 0) return
      nc_p = merge(nsph, ncomp, cfmm_sph)
      mom_mb = 8.0d0*dble(nc_p)*dble(naop)/1.0d6
      mom_budget_mb = 2000.0d0
      if (quick_method%cfmm_mem >= 0) mom_budget_mb = dble(quick_method%cfmm_mem)
      if (store_i == 1) then
         cfmm_store = .true.
         store_why = 'QUICK_CFMM_STORE=1'
      else if (store_i == 0) then
         cfmm_store = .false.
         store_why = 'QUICK_CFMM_STORE=0'
      else
         cfmm_store = (mom_mb <= mom_budget_mb)
         store_why = 'budget'
      endif
      if (cfmm_store .and. naop > 0) then
         allocate(mom(nc_p, naop))
         if (cfmm_sph) then
            block
               double precision, allocatable :: mc(:,:)
               integer :: i
               allocate(mc(ncomp, maxval(na)*maxval(nb)))
               do p = 1, quick_spl%npair
                  if (loff(p) < 0) cycle
                  call shell_pair_moments(p, xyz(:,cfmm_home(p)), mc)
                  do i = 1, na(p)*nb(p)
                     call cart_to_sph(mc(:,i), mom(:,loff(p)+i), cfmm_lmax)
                  enddo
               enddo
               deallocate(mc)
            end block
         else
            do p = 1, quick_spl%npair
               if (loff(p) < 0) cycle
               call shell_pair_moments(p, xyz(:,cfmm_home(p)), mom(:, loff(p)+1 : loff(p)+na(p)*nb(p)))
            enddo
         endif
      endif
      deallocate(mtmp)

      cfmm_ready = .true.
   end subroutine cfmm_setup


   !------------------------------------------------------------------
   ! Near lists, O(N): geometric neighbours from a cell list, plus
   ! (exchange safety) every atom whose group shares a density-pattern
   ! block with this atom's group. Groups and their inverse are CSR.
   !------------------------------------------------------------------
   subroutine build_near_lists()
      use quick_basis_module, only: quick_basis
      use quick_shellpair_module, only: quick_spl
      use quick_molspec_module, only: natom, xyz

      integer, allocatable :: grp_ptr(:), grp_list(:), mb_ptr(:), mb_list(:)
      integer, allocatable :: stamp(:), tmp(:), cell_head(:), cell_next(:), icell(:,:), fill(:)
      integer :: a, b, p, k, x, y, kk, n, ntmp, ncell(3), c(3), cb(3), dx, dy, dz, m, cap, ngeo
      double precision :: h, lo(3), hi(3), r

      ! pairs by home atom
      allocate(cfmm_hp_ptr(natom+1), cfmm_hp_list(quick_spl%npair), fill(natom))
      cfmm_hp_ptr = 0
      do p = 1, quick_spl%npair
         cfmm_hp_ptr(cfmm_home(p)+1) = cfmm_hp_ptr(cfmm_home(p)+1) + 1
      enddo
      cfmm_hp_ptr(1) = 1
      do a = 1, natom
         cfmm_hp_ptr(a+1) = cfmm_hp_ptr(a+1) + cfmm_hp_ptr(a)
      enddo
      fill = 0
      do p = 1, quick_spl%npair
         a = cfmm_home(p)
         cfmm_hp_list(cfmm_hp_ptr(a) + fill(a)) = p
         fill(a) = fill(a) + 1
      enddo

      ! groups: the atom and the partner atoms of its pairs (deduplicated)
      allocate(stamp(natom), tmp(natom), grp_ptr(natom+1))
      stamp = 0
      allocate(grp_list(natom + quick_spl%npair))
      n = 0
      do a = 1, natom
         grp_ptr(a) = n + 1
         stamp(a) = a
         n = n + 1
         grp_list(n) = a
         do k = cfmm_hp_ptr(a), cfmm_hp_ptr(a+1)-1
            b = quick_basis%katom(quick_spl%jsh(cfmm_hp_list(k)))
            if (stamp(b) /= a) then
               stamp(b) = a
               n = n + 1
               grp_list(n) = b
            endif
         enddo
      enddo
      grp_ptr(natom+1) = n + 1

      ! inverse: atoms Y -> groups B that contain Y
      allocate(mb_ptr(natom+1), mb_list(n))
      mb_ptr = 0
      do k = 1, n
         mb_ptr(grp_list(k)+1) = mb_ptr(grp_list(k)+1) + 1
      enddo
      mb_ptr(1) = 1
      do a = 1, natom
         mb_ptr(a+1) = mb_ptr(a+1) + mb_ptr(a)
      enddo
      fill = 0
      do b = 1, natom
         do k = grp_ptr(b), grp_ptr(b+1)-1
            y = grp_list(k)
            mb_list(mb_ptr(y) + fill(y)) = b
            fill(y) = fill(y) + 1
         enddo
      enddo

      if (cfmm_ksafe) call dnc_patterns_setup()

      ! cell list, cells as wide as the longest geometric cutoff
      h = max(1.0d-6, cfmm_ws * 2.0d0 * maxval(ext))
      lo = minval(xyz(:,1:natom), dim=2)
      hi = maxval(xyz(:,1:natom), dim=2)
      ncell = max(1, int((hi - lo)/h) + 1)
      allocate(cell_head(ncell(1)*ncell(2)*ncell(3)), cell_next(natom), icell(3,natom))
      cell_head = 0
      do a = natom, 1, -1
         icell(:,a) = min(ncell, int((xyz(:,a) - lo)/h) + 1)
         m = icell(1,a) + ncell(1)*((icell(2,a)-1) + ncell(2)*(icell(3,a)-1))
         cell_next(a) = cell_head(m)
         cell_head(m) = a
      enddo

      cap = max(64*natom, 1024)
      allocate(near_ptr(natom+1), near_list(cap))
      stamp = 0
      n = 0
      ngeo = 0
      do a = 1, natom
         near_ptr(a) = n + 1
         ntmp = 0
         call add_near(a)
         c = icell(:,a)
         do dz = -1, 1
            do dy = -1, 1
               do dx = -1, 1
                  cb = c + [dx, dy, dz]
                  if (any(cb < 1) .or. any(cb > ncell)) cycle
                  b = cell_head(cb(1) + ncell(1)*((cb(2)-1) + ncell(2)*(cb(3)-1)))
                  do while (b /= 0)
                     r = sqrt(sum((xyz(:,a) - xyz(:,b))**2))
                     if (b /= a .and. r <= cfmm_ws*(ext(a) + ext(b))) then
                        ngeo = ngeo + 1
                        call add_near(b)
                     endif
                     b = cell_next(b)
                  enddo
               enddo
            enddo
         enddo
         if (cfmm_ksafe) then
            do k = grp_ptr(a), grp_ptr(a+1)-1
               x = grp_list(k)
               do kk = patP%row_ptr(x), patP%row_ptr(x+1)-1
                  y = patP%col_atom(kk)
                  do m = mb_ptr(y), mb_ptr(y+1)-1
                     call add_near(mb_list(m))
                  enddo
               enddo
            enddo
         endif
      enddo
      near_ptr(natom+1) = n + 1
      ngeo_pairs = int(natom,int64)*(natom-1) - ngeo
      nfar_pairs = int(natom,int64)*natom - n

   contains
      subroutine add_near(bb)
         integer, intent(in) :: bb
         integer, allocatable :: grow(:)
         if (stamp(bb) == a) return
         stamp(bb) = a
         if (n == size(near_list)) then
            allocate(grow(2*size(near_list)))
            grow(1:n) = near_list(1:n)
            call move_alloc(grow, near_list)
         endif
         n = n + 1
         near_list(n) = bb
      end subroutine add_near
   end subroutine build_near_lists


   ! Mark the near atoms of atom a in cfmm_mark (no-op if already marked).
   subroutine cfmm_mark_atom(a)
      integer, intent(in) :: a
      integer :: k
      if (a == cfmm_marked) return
      call cfmm_mark_clear()
      do k = near_ptr(a), near_ptr(a+1)-1
         cfmm_mark(near_list(k)) = .true.
      enddo
      cfmm_marked = a
   end subroutine cfmm_mark_atom


   subroutine cfmm_mark_clear()
      integer :: k
      if (cfmm_marked == 0) return
      do k = near_ptr(cfmm_marked), near_ptr(cfmm_marked+1)-1
         cfmm_mark(near_list(k)) = .false.
      enddo
      cfmm_marked = 0
   end subroutine cfmm_mark_clear


   !------------------------------------------------------------------
   ! Octree over the atoms, leaves of at most 8 atoms.
   !------------------------------------------------------------------
   subroutine build_tree()
      use quick_molspec_module, only: natom, xyz
      use quick_files_module, only: iOutFile
      integer, parameter :: leafcap = 8
      integer :: cap, top, n, first, last, k, oct, i, cnt(8), pos(8), ch
      integer, allocatable :: stack(:), buf(:), octof(:)
      double precision :: lo(3), hi(3)
      double precision, allocatable :: nhalf(:)

      cap = 4*natom + 16
      allocate(tperm(natom), nfirst(cap), nlast(cap), nparent(cap), nchild(8,cap), &
               ncent(3,cap), nreff(cap), nrefl(cap), nhalf(cap), atom_leaf(natom), stack(cap), &
               buf(natom), octof(natom))
      tperm = [(i, i = 1, natom)]
      lo = minval(xyz(:,1:natom), dim=2)
      hi = maxval(xyz(:,1:natom), dim=2)
      nnode = 1
      nfirst(1) = 1
      nlast(1) = natom
      nparent(1) = 0
      nchild(:,1) = 0
      ncent(:,1) = 0.5d0*(lo + hi)
      nhalf(1) = 0.5d0*maxval(hi - lo) + 1.0d-6
      top = 1
      stack(1) = 1
      do while (top > 0)
         n = stack(top)
         top = top - 1
         first = nfirst(n)
         last = nlast(n)
         if (last - first + 1 <= leafcap .or. nhalf(n) < 1.0d-3) then
            do k = first, last
               atom_leaf(tperm(k)) = n
            enddo
            cycle
         endif
         cnt = 0
         do k = first, last
            i = tperm(k)
            oct = 1
            if (xyz(1,i) >= ncent(1,n)) oct = oct + 1
            if (xyz(2,i) >= ncent(2,n)) oct = oct + 2
            if (xyz(3,i) >= ncent(3,n)) oct = oct + 4
            octof(k) = oct
            cnt(oct) = cnt(oct) + 1
         enddo
         pos(1) = first
         do oct = 2, 8
            pos(oct) = pos(oct-1) + cnt(oct-1)
         enddo
         do k = first, last
            buf(pos(octof(k))) = tperm(k)
            pos(octof(k)) = pos(octof(k)) + 1
         enddo
         tperm(first:last) = buf(first:last)
         k = first
         do oct = 1, 8
            if (cnt(oct) == 0) cycle
            nnode = nnode + 1
            if (nnode > cap) then
               call PrtErr(iOutFile, 'CFMM: octree capacity exceeded')
               call quick_exit(iOutFile, 1)
            endif
            ch = nnode
            nfirst(ch) = k
            nlast(ch) = k + cnt(oct) - 1
            k = k + cnt(oct)
            nparent(ch) = n
            nchild(:,ch) = 0
            nhalf(ch) = 0.5d0*nhalf(n)
            ncent(1,ch) = ncent(1,n) + merge(0.5d0, -0.5d0, btest(oct-1,0))*nhalf(n)
            ncent(2,ch) = ncent(2,n) + merge(0.5d0, -0.5d0, btest(oct-1,1))*nhalf(n)
            ncent(3,ch) = ncent(3,n) + merge(0.5d0, -0.5d0, btest(oct-1,2))*nhalf(n)
            nchild(oct,n) = ch
            top = top + 1
            stack(top) = ch
         enddo
      enddo
      do n = 1, nnode
         nreff(n) = 0.0d0
         nrefl(n) = 0.0d0
         do k = nfirst(n), nlast(n)
            i = tperm(k)
            nreff(n) = max(nreff(n), sqrt(sum((xyz(:,i) - ncent(:,n))**2)) + extb(i))
            nrefl(n) = max(nrefl(n), sqrt(sum((xyz(:,i) - ncent(:,n))**2)) + extl(i))
         enddo
      enddo
      deallocate(stack, buf, octof, nhalf)
   end subroutine build_tree


   !------------------------------------------------------------------
   ! FMM lists, once per run, by a dual walk of the octree from (root,
   ! root): converted box pairs (m2l_t, m2l_s) and, per target atom, the
   ! direct far atoms in int_ptr/int_ent (entries -b, as in the tree code).
   ! Every ordered atom pair (a,b) with b not near a ends up in exactly one
   ! converted box pair or one direct term.
   !------------------------------------------------------------------
   subroutine build_fmm_lists()
      use quick_molspec_module, only: natom, xyz
      integer, allocatable :: ipos(:), st(:), ss(:), dcnt(:), dfill(:), da(:), db(:), wst(:)
      double precision, allocatable :: rpos(:), reach(:)
      integer :: top, t, sn, k, kk, a, b, i, j, cap, ndir, capd
      double precision :: d
      logical :: lt_leaf, ls_leaf, ok

      allocate(ipos(natom), rpos(nnode), reach(nnode))
      do k = 1, natom
         ipos(tperm(k)) = k
      enddo
      ! rpos: atom-centre radius of a box; reach: longest near-list distance
      ! of its atoms (bounds that avoid the exact near test for far boxes)
      do t = 1, nnode
         rpos(t) = 0.0d0
         reach(t) = 0.0d0
         do k = nfirst(t), nlast(t)
            a = tperm(k)
            rpos(t) = max(rpos(t), sqrt(sum((xyz(:,a) - ncent(:,t))**2)))
            do kk = near_ptr(a), near_ptr(a+1)-1
               reach(t) = max(reach(t), sqrt(sum((xyz(:,a) - xyz(:,near_list(kk)))**2)))
            enddo
         enddo
      enddo

      cap = 1024
      allocate(st(cap), ss(cap), m2l_t(cap), m2l_s(cap))
      capd = max(16*natom, 1024)
      allocate(da(capd), db(capd), wst(nnode), p2l_t(1024), p2l_s(1024))
      nm2p = 0
      np2l = 0
      nm2l = 0
      ndir = 0
      top = 1
      st(1) = 1
      ss(1) = 1
      do while (top > 0)
         t = st(top)
         sn = ss(top)
         top = top - 1
         lt_leaf = all(nchild(:,t) == 0)
         ls_leaf = all(nchild(:,sn) == 0)
         if (t == sn) then
            if (lt_leaf) then
               call atom_pairs(t, sn)
            else
               do i = 1, 8
                  if (nchild(i,t) == 0) cycle
                  do j = 1, 8
                     if (nchild(j,t) == 0) cycle
                     call push_pair(nchild(i,t), nchild(j,t))
                  enddo
               enddo
            endif
            cycle
         endif
         d = sqrt(sum((ncent(:,t) - ncent(:,sn))**2))
         ok = d > cfmm_wsbox*(nreff(t) + nreff(sn))
         if (ok) ok = .not. near_across(t, sn, d)
         if (ok) then
            if (nm2l == size(m2l_t)) call grow2(m2l_t, m2l_s, nm2l)
            nm2l = nm2l + 1
            m2l_t(nm2l) = t
            m2l_s(nm2l) = sn
         else if (lt_leaf) then
            ! leaf target: each of its atoms walks the source box as in the
            ! tree code (whole sub-boxes as box-to-atom terms, else atoms)
            do i = nfirst(t), nlast(t)
               call atom_walk(tperm(i), sn)
            enddo
         else if (ls_leaf) then
            ! leaf source: each of its atoms into the local expansions of
            ! the target's sub-boxes (atom-to-box terms), else atoms
            do j = nfirst(sn), nlast(sn)
               call src_walk(t, tperm(j))
            enddo
         else if (nreff(t) >= nreff(sn)) then
            do i = 1, 8
               if (nchild(i,t) > 0) call push_pair(nchild(i,t), sn)
            enddo
         else
            do j = 1, 8
               if (nchild(j,sn) > 0) call push_pair(t, nchild(j,sn))
            enddo
         endif
      enddo

      ! direct terms by target atom (CSR, entries -b)
      allocate(int_ptr(natom+1), int_ent(max(ndir,1)), has_far(natom), dcnt(natom), dfill(natom))
      dcnt = 0
      do k = 1, ndir
         dcnt(da(k)) = dcnt(da(k)) + 1
      enddo
      int_ptr(1) = 1
      do a = 1, natom
         int_ptr(a+1) = int_ptr(a) + dcnt(a)
      enddo
      dfill = 0
      do k = 1, ndir
         a = da(k)
         int_ent(int_ptr(a) + dfill(a)) = db(k)
         dfill(a) = dfill(a) + 1
      enddo
      ! an atom has far partners iff its near list is not every atom
      do a = 1, natom
         has_far(a) = near_ptr(a+1) - near_ptr(a) < natom
      enddo
      nfar_atoms = count(has_far)
      cfmm_nint_node = nm2l + nm2p + np2l
      cfmm_nint_atom = ndir - nm2p     ! entries are direct atoms or box-to-atom terms
      deallocate(ipos, rpos, reach, st, ss, da, db, dcnt, dfill, wst)

   contains

      subroutine push_pair(x, y)
         integer, intent(in) :: x, y
         integer :: m
         if (top == size(st)) then
            m = top
            call grow2(st, ss, m)
         endif
         top = top + 1
         st(top) = x
         ss(top) = y
      end subroutine push_pair

      subroutine grow2(u, w, n)
         integer, allocatable, intent(inout) :: u(:), w(:)
         integer, intent(in) :: n
         integer, allocatable :: g(:)
         allocate(g(2*size(u)))
         g(1:n) = u(1:n)
         call move_alloc(g, u)
         allocate(g(2*size(w)))
         g(1:n) = w(1:n)
         call move_alloc(g, w)
      end subroutine grow2

      ! does any atom of box x have a near-list partner in box y?
      logical function near_across(x, y, dist) result(yes)
         integer, intent(in) :: x, y
         double precision, intent(in) :: dist
         integer :: kx, kn, bb
         yes = .false.
         if (dist - rpos(x) - rpos(y) > reach(x)) return
         do kx = nfirst(x), nlast(x)
            do kn = near_ptr(tperm(kx)), near_ptr(tperm(kx)+1)-1
               bb = ipos(near_list(kn))
               if (bb >= nfirst(y) .and. bb <= nlast(y)) then
                  yes = .true.
                  return
               endif
            enddo
         enddo
      end function near_across

      ! target atom ax against the subtree of node s0: a node far from ax
      ! (box test, no near partner of ax inside) is a box-to-atom term,
      ! the atoms of a leaf that is not are direct terms (unless near)
      subroutine atom_walk(ax, s0)
         integer, intent(in) :: ax, s0
         integer :: tw, nn, kk2, bb
         double precision :: dd
         call cfmm_mark_atom(ax)
         tw = 1
         wst(1) = s0
         do while (tw > 0)
            nn = wst(tw)
            tw = tw - 1
            dd = sqrt(sum((xyz(:,ax) - ncent(:,nn))**2))
            if (dd > cfmm_wsbox*(extb(ax) + nreff(nn))) then
               if (.not. atom_near_in(ax, nn)) then
                  call push_entry(ax, nn)
                  nm2p = nm2p + 1
                  cycle
               endif
            endif
            if (all(nchild(:,nn) == 0)) then
               do kk2 = nfirst(nn), nlast(nn)
                  bb = tperm(kk2)
                  if (cfmm_mark(bb)) cycle
                  call push_entry(ax, -bb)
               enddo
            else
               do kk2 = 1, 8
                  if (nchild(kk2,nn) > 0) then
                     tw = tw + 1
                     wst(tw) = nchild(kk2,nn)
                  endif
               enddo
            endif
         enddo
         call cfmm_mark_clear()
      end subroutine atom_walk

      ! source atom bx against the subtree of target node t0: a node far
      ! from bx (box test, no near partner of bx inside; the near relation
      ! is symmetric) gets bx in its local expansion, the atoms of a leaf
      ! that is not get direct terms (unless near)
      subroutine src_walk(t0, bx)
         integer, intent(in) :: t0, bx
         integer :: tw, nn, kk2, xx
         double precision :: dd
         call cfmm_mark_atom(bx)
         tw = 1
         wst(1) = t0
         do while (tw > 0)
            nn = wst(tw)
            tw = tw - 1
            dd = sqrt(sum((xyz(:,bx) - ncent(:,nn))**2))
            if (dd > cfmm_wsbox*(extb(bx) + nreff(nn))) then
               if (.not. atom_near_in(bx, nn)) then
                  if (np2l == size(p2l_t)) call grow2(p2l_t, p2l_s, np2l)
                  np2l = np2l + 1
                  p2l_t(np2l) = nn
                  p2l_s(np2l) = bx
                  cycle
               endif
            endif
            if (all(nchild(:,nn) == 0)) then
               do kk2 = nfirst(nn), nlast(nn)
                  xx = tperm(kk2)
                  if (cfmm_mark(xx)) cycle
                  call push_entry(xx, -bx)
               enddo
            else
               do kk2 = 1, 8
                  if (nchild(kk2,nn) > 0) then
                     tw = tw + 1
                     wst(tw) = nchild(kk2,nn)
                  endif
               enddo
            endif
         enddo
         call cfmm_mark_clear()
      end subroutine src_walk

      ! does atom x have a near-list partner inside box y?
      logical function atom_near_in(x, y) result(yes)
         integer, intent(in) :: x, y
         integer :: kn, bb
         yes = .false.
         do kn = near_ptr(x), near_ptr(x+1)-1
            bb = ipos(near_list(kn))
            if (bb >= nfirst(y) .and. bb <= nlast(y)) then
               yes = .true.
               return
            endif
         enddo
      end function atom_near_in

      ! per-target-atom entry: -b direct atom, n > 0 box-to-atom
      subroutine push_entry(ax, e)
         integer, intent(in) :: ax, e
         if (ndir == size(da)) call grow2(da, db, ndir)
         ndir = ndir + 1
         da(ndir) = ax
         db(ndir) = e
      end subroutine push_entry

      ! direct terms between the atoms of two leaves (or one leaf with itself)
      subroutine atom_pairs(x, y)
         integer, intent(in) :: x, y
         integer :: kx, ky, ax
         do kx = nfirst(x), nlast(x)
            ax = tperm(kx)
            call cfmm_mark_atom(ax)
            do ky = nfirst(y), nlast(y)
               if (cfmm_mark(tperm(ky))) cycle
               if (ndir == size(da)) call grow2(da, db, ndir)
               ndir = ndir + 1
               da(ndir) = ax
               db(ndir) = -tperm(ky)
            enddo
         enddo
         call cfmm_mark_clear()
      end subroutine atom_pairs
   end subroutine build_fmm_lists


   !------------------------------------------------------------------
   ! FMM per cycle: box multipoles qn -> local expansions of the target
   ! boxes (M2L, this rank's share of the list, summed over ranks), down
   ! the tree (L2L, parents are numbered before their children), and read
   ! at this rank's atoms (L2P), added into v.
   !------------------------------------------------------------------
   subroutine fmm_local(qn, q, lt, nc, v)
      use quick_molspec_module, only: natom, xyz
#ifdef MPIV
      use quick_mpi_module, only: quick_comm
      use mpi
#endif
      double precision, intent(in) :: qn(:,:), q(:,:)
      integer, intent(in) :: lt, nc
      double precision, intent(inout) :: v(:,:)
      double precision, allocatable :: loc(:,:), lsum(:,:)
      integer :: k, n, a, ierr
      allocate(loc(nc, nnode))
      loc = 0.0d0
      do k = 1, nm2l
         if (mod(k-1, cf_nrank) /= cf_rank) cycle
         call add_term(ncent(:,m2l_t(k)) - ncent(:,m2l_s(k)), nreff(m2l_t(k)) + nrefl(m2l_s(k)), &
                       qn(:,m2l_s(k)), lt, loc(:,m2l_t(k)), 3)
      enddo
      ! atom-to-box terms: source atom multipoles into target-box expansions
      do k = 1, np2l
         if (mod(k-1, cf_nrank) /= cf_rank) cycle
         call add_term(ncent(:,p2l_t(k)) - xyz(:,p2l_s(k)), nreff(p2l_t(k)) + extl(p2l_s(k)), &
                       q(:,p2l_s(k)), lt, loc(:,p2l_t(k)), 4)
      enddo
#ifdef MPIV
      if (cf_nrank > 1) then
         allocate(lsum(nc, nnode))
         call MPI_ALLREDUCE(loc, lsum, nc*nnode, MPI_DOUBLE_PRECISION, MPI_SUM, quick_comm, ierr)
         loc = lsum
         deallocate(lsum)
      endif
#endif
      ! harmonic-reduced: complete each box's own conversions first (L2L
      ! then carries full expansions)
      if (cfmm_hred) then
         do n = 1, nnode
            call complete_tgt(loc(:,n), lt)
         enddo
      endif
      do n = 2, nnode
         call l2l(loc(:,nparent(n)), ncent(:,n) - ncent(:,nparent(n)), lt, nc, loc(:,n))
      enddo
      do a = 1, natom
         if (mod(a-1, cf_nrank) /= cf_rank) cycle
         if (.not. has_far(a)) cycle
         call l2l(loc(:,atom_leaf(a)), xyz(:,a) - ncent(:,atom_leaf(a)), lt, nc, v(:,aloc(a)))
      enddo
      deallocate(loc)
   end subroutine fmm_local


   ! Taylor coefficients (derivatives) about c translated to c+d, added
   ! into vout: V'_a = sum_{g >= a} V_g d^(g-a)/(g-a)!, orders <= lt.
   subroutine l2l(vin, d, lt, nc, vout)
      double precision, intent(in) :: vin(:), d(3)
      integer, intent(in) :: lt, nc
      double precision, intent(inout) :: vout(:)
      integer :: ca, cg, ex, ey, ez
      double precision :: s, px(0:cfmm_lmax), py(0:cfmm_lmax), pz(0:cfmm_lmax)
      px(0) = 1.0d0; py(0) = 1.0d0; pz(0) = 1.0d0
      do ca = 1, lt
         px(ca) = px(ca-1)*d(1); py(ca) = py(ca-1)*d(2); pz(ca) = pz(ca-1)*d(3)
      enddo
      do ca = 1, nc
         s = 0.0d0
         do cg = ca, nc
            ex = cx(cg) - cx(ca); ey = cy(cg) - cy(ca); ez = cz(cg) - cz(ca)
            if (ex < 0 .or. ey < 0 .or. ez < 0) cycle
            s = s + vin(cg) * px(ex)*py(ey)*pz(ez) * cfac(cidx(ex,ey,ez))
         enddo
         vout(ca) = vout(ca) + s
      enddo
   end subroutine l2l


   !------------------------------------------------------------------
   ! Far-field interaction lists, once per run: the same walk as the
   ! far-field sum used to do every cycle (tree: boxes taken as a whole
   ! when clearly far and free of near atoms, else opened; direct: every
   ! atom that is not near), recorded in walk order so that the sum is
   ! unchanged to the last bit.
   !------------------------------------------------------------------
   subroutine build_interaction_lists()
      use quick_molspec_module, only: natom, xyz
      logical, allocatable :: hasnear(:)
      integer, allocatable :: stk(:)
      integer :: a, b, k, n, top, cnt

      allocate(int_ptr(natom+1), has_far(natom))
      allocate(int_ent(max(16*natom, 1024)))
      cnt = 0
      cfmm_nint_node = 0
      cfmm_nint_atom = 0
      if (cfmm_tree) then
         allocate(hasnear(nnode), stk(nnode))
         hasnear = .false.
         do a = 1, natom
            int_ptr(a) = cnt + 1
            call cfmm_mark_atom(a)
            do k = near_ptr(a), near_ptr(a+1)-1
               n = atom_leaf(near_list(k))
               do while (n > 0)
                  if (hasnear(n)) exit
                  hasnear(n) = .true.
                  n = nparent(n)
               enddo
            enddo
            top = 1
            stk(1) = 1
            do while (top > 0)
               n = stk(top)
               top = top - 1
               if (.not. hasnear(n) .and. &
                   sqrt(sum((xyz(:,a) - ncent(:,n))**2)) > cfmm_wsbox*(extb(a) + nreff(n))) then
                  call push(n)
                  cfmm_nint_node = cfmm_nint_node + 1
               else if (all(nchild(:,n) == 0)) then
                  do k = nfirst(n), nlast(n)
                     b = tperm(k)
                     if (cfmm_mark(b)) cycle
                     call push(-b)
                     cfmm_nint_atom = cfmm_nint_atom + 1
                  enddo
               else
                  do k = 1, 8
                     if (nchild(k,n) > 0) then
                        top = top + 1
                        stk(top) = nchild(k,n)
                     endif
                  enddo
               endif
            enddo
            do k = near_ptr(a), near_ptr(a+1)-1
               n = atom_leaf(near_list(k))
               do while (n > 0)
                  if (.not. hasnear(n)) exit
                  hasnear(n) = .false.
                  n = nparent(n)
               enddo
            enddo
         enddo
         deallocate(hasnear, stk)
      else
         do a = 1, natom
            int_ptr(a) = cnt + 1
            call cfmm_mark_atom(a)
            do b = 1, natom
               if (cfmm_mark(b)) cycle
               call push(-b)
               cfmm_nint_atom = cfmm_nint_atom + 1
            enddo
         enddo
      endif
      call cfmm_mark_clear()
      int_ptr(natom+1) = cnt + 1
      do a = 1, natom
         has_far(a) = int_ptr(a+1) > int_ptr(a)
      enddo
      nfar_atoms = count(has_far)

   contains

      subroutine push(e)
         integer, intent(in) :: e
         integer, allocatable :: grow(:)
         if (cnt == size(int_ent)) then
            allocate(grow(2*size(int_ent)))
            grow(1:cnt) = int_ent(1:cnt)
            call move_alloc(grow, int_ent)
         endif
         cnt = cnt + 1
         int_ent(cnt) = e
      end subroutine push
   end subroutine build_interaction_lists


   ! v(1:nc) += sum_b q(b) (-1)^|b| / b! T_(a+b)(r), |a|+|b| <= lt
   subroutine cfmm_stats_reset()
      cfmm_st_n = 0
      cfmm_st_kb = 0.0d0
      cfmm_st_kmax = 0.0d0
   end subroutine cfmm_stats_reset


   ! QUICK_CFMM_STATS=1: the quartet categories of this cycle (this rank's
   ! share on MPI runs; printed by the master)
   subroutine cfmm_stats_print(io)
      integer, intent(in) :: io
      if (.not. cfmm_stats) return
      write(io,'(" CFMM STATS: near by geometry ",i0,"; near by exchange safety: exchange needed ",i0, &
           &", not needed ",i0,"; far by group: exchange only ",i0,", skipped ",i0,"; screened out ",i0, &
           &"; exchange bound sum/max: safety ",es9.2,"/",es9.2,", exchange-only ",es9.2,"/",es9.2)') &
           cfmm_st_n(1), cfmm_st_n(2), cfmm_st_n(3), cfmm_st_n(4), cfmm_st_n(5), cfmm_st_n(6), &
           cfmm_st_kb(1), cfmm_st_kmax(1), cfmm_st_kb(2), cfmm_st_kmax(2)
   end subroutine cfmm_stats_print


   ! Atoms a and b near by geometry alone (no exchange safety).
   logical function cfmm_geo_near(a, b) result(yes)
      use quick_molspec_module, only: xyz
      integer, intent(in) :: a, b
      yes = (a == b) .or. sqrt(sum((xyz(:,a) - xyz(:,b))**2)) <= cfmm_ws*(ext(a) + ext(b))
   end function cfmm_geo_near


   ! One far-field term at order lt, or lower with cfmm_ladapt (see there);
   ! rad: sum of the two radii.
   subroutine add_term(r, rad, q, lt, v, kind)
      double precision, intent(in) :: r(3), rad, q(:)
      integer, intent(in) :: lt, kind
      double precision, intent(inout) :: v(:)
      integer :: l
      double precision :: x, xref
      l = lt
      if (cfmm_ladapt .and. lt > cfmm_lmin .and. btest(cfmm_lkinds, kind-1)) then
         x = rad / sqrt(sum(r**2))
         xref = 1.0d0 / cfmm_wsbox
         if (x < xref) then
            if (x <= 0.0d0) then
               l = cfmm_lmin
            else
               ! lowest l with x^(l+1) <= ltol * xref^(L+1)
               l = ceiling((log(cfmm_ltol) + dble(lt+1) * log(xref)) / log(x) - 1.0d-12) - 1
               l = max(cfmm_lmin, min(lt, l))
            endif
         endif
      endif
      cfmm_nterm = cfmm_nterm + 1
      cfmm_cost_full = cfmm_cost_full + nc6(lt)
      cfmm_cost_used = cfmm_cost_used + nc6(l)
      if (cfmm_hred) then
         call add_interaction_h(r, q, l, v)
      else
         call add_interaction(r, q, l, (l+1)*(l+2)*(l+3)/6, v)
      endif
   contains
      ! (a,b) component pairs with |a|+|b| <= l: binomial(l+6, 6)
      integer(int64) function nc6(ll)
         integer, intent(in) :: ll
         nc6 = int(ll+6,int64)*(ll+5)*(ll+4)*(ll+3)*(ll+2)*(ll+1)/720
      end function nc6
   end subroutine add_term


   ! Harmonic-reduced term: q a reduced source (reduce_src), only the
   ! target components with x-power <= 1 are added (complete_tgt fills
   ! the rest once all terms are in).
   subroutine add_interaction_h(r, q, lt, v)
      double precision, intent(in) :: r(3), q(:)
      integer, intent(in) :: lt
      double precision, intent(inout) :: v(:)
      double precision :: t(0:2,0:lt,0:lt)
      call dtensor_x2(r, lt, t)
      call contract_h(t, q, lt, v)
   end subroutine add_interaction_h


   subroutine contract_h(t, q, lt, v)
      integer, intent(in) :: lt
      double precision, intent(in) :: t(0:2,0:lt,0:lt), q(:)
      double precision, intent(inout) :: v(:)
      double precision :: w((lt+1)**2), s
      integer :: ia, ib, ca, cb, nr
      nr = (lt+1)**2
      do ib = 1, nr
         cb = rcomp(ib)
         w(ib) = q(ib) * cfac(cb)          ! q packed (pack_reduced)
         if (mod(cord(cb),2) == 1) w(ib) = -w(ib)
      enddo
      do ia = 1, nr
         ca = rcomp(ia)
         s = 0.0d0
         do ib = 1, nr
            cb = rcomp(ib)
            if (cord(ca) + cord(cb) > lt) exit
            s = s + w(ib) * t(cx(ca)+cx(cb), cy(ca)+cy(cb), cz(ca)+cz(cb))
         enddo
         v(ca) = v(ca) + s
      enddo
   end subroutine contract_h


   ! Derivative tensor of 1/R for x-power <= 2 only (the recursion in x
   ! needs only lower x-powers), t(i,j,m) with i+j+m <= l.
   subroutine dtensor_x2(r, l, t)
      double precision, intent(in) :: r(3)
      integer, intent(in) :: l
      double precision, intent(out) :: t(0:2,0:l,0:l)
      double precision :: rr(0:2,0:l,0:l,0:l)
      integer :: n, k, i, j, m
      double precision :: r2, rinv, dfact
      r2 = sum(r**2)
      rinv = 1.0d0/sqrt(r2)
      dfact = 1.0d0
      do n = 0, l
         if (n > 0) dfact = dfact * dble(2*n-1)
         rr(0,0,0,n) = (-1.0d0)**n * dfact * rinv**(2*n+1)
      enddo
      do n = l-1, 0, -1
         do k = 1, l-n
            do i = min(k,2), 0, -1
               do j = k-i, 0, -1
                  m = k - i - j
                  if (i > 0) then
                     rr(i,j,m,n) = r(1)*rr(i-1,j,m,n+1)
                     if (i > 1) rr(i,j,m,n) = rr(i,j,m,n) + dble(i-1)*rr(i-2,j,m,n+1)
                  else if (j > 0) then
                     rr(i,j,m,n) = r(2)*rr(i,j-1,m,n+1)
                     if (j > 1) rr(i,j,m,n) = rr(i,j,m,n) + dble(j-1)*rr(i,j-2,m,n+1)
                  else
                     rr(i,j,m,n) = r(3)*rr(i,j,m-1,n+1)
                     if (m > 1) rr(i,j,m,n) = rr(i,j,m,n) + dble(m-1)*rr(i,j,m-2,n+1)
                  endif
               enddo
            enddo
         enddo
      enddo
      do i = 0, 2
         do j = 0, l-i
            do m = 0, l-i-j
               t(i,j,m) = rr(i,j,m,0)
            enddo
         enddo
      enddo
   end subroutine dtensor_x2


   ! A source multipole (orders <= lt) replaced in place by its reduced
   ! representative: every component with x-power >= 2 is moved, with the
   ! factors of the contraction (1/b!, sign), onto the two components with
   ! x-power two lower, highest x first.
   subroutine reduce_src(q, lt)
      double precision, intent(inout) :: q(:)
      integer, intent(in) :: lt
      integer :: l, ax, ay, az, c, c1, c2
      double precision :: w
      do l = 2, lt
         do ax = l, 2, -1
            do ay = l-ax, 0, -1
               az = l - ax - ay
               c = cidx(ax, ay, az)
               if (q(c) == 0.0d0) cycle
               ! the contraction weight is q cfac (times a sign shared by
               ! the whole order); move that weight, then divide back
               w = q(c) * cfac(c)
               c1 = cidx(ax-2, ay+2, az)
               c2 = cidx(ax-2, ay, az+2)
               q(c1) = q(c1) - w / cfac(c1)
               q(c2) = q(c2) - w / cfac(c2)
               q(c) = 0.0d0
            enddo
         enddo
      enddo
   end subroutine reduce_src


   ! Full Cartesian source (orders <= lt, any representative) to its
   ! reduced representative, packed: the (lt+1)^2 components with
   ! x-power <= 1 in rcomp order. qfull is used as scratch.
   subroutine pack_reduced(qfull, qp)
      double precision, intent(inout) :: qfull(:)
      double precision, intent(out) :: qp(:)
      integer :: lt, i
      lt = nint(sqrt(dble(size(qp)))) - 1
      call reduce_src(qfull, lt)
      do i = 1, size(qp)
         qp(i) = qfull(rcomp(i))
      enddo
   end subroutine pack_reduced


   ! packed reduced source back to a full Cartesian vector (zeros elsewhere)
   subroutine unpack_reduced(qp, qfull)
      double precision, intent(in) :: qp(:)
      double precision, intent(out) :: qfull(:)
      integer :: i
      qfull = 0.0d0
      do i = 1, size(qp)
         qfull(rcomp(i)) = qp(i)
      enddo
   end subroutine unpack_reduced


   ! Taylor coefficients with x-power >= 2 from the Laplace equation,
   ! V(a) = -V(a-2x+2y) - V(a-2x+2z), lowest x first; the input holds
   ! only components with x-power <= 1 (those with more are overwritten).
   subroutine complete_tgt(v, lt)
      double precision, intent(inout) :: v(:)
      integer, intent(in) :: lt
      integer :: l, ax, ay, az
      do l = 2, lt
         do ax = 2, l
            do ay = 0, l-ax
               az = l - ax - ay
               v(cidx(ax,ay,az)) = -v(cidx(ax-2,ay+2,az)) - v(cidx(ax-2,ay,az+2))
            enddo
         enddo
      enddo
   end subroutine complete_tgt


   subroutine add_interaction(r, q, lt, nc, v)
      double precision, intent(in) :: r(3), q(:)
      integer, intent(in) :: lt, nc
      double precision, intent(inout) :: v(:)
      double precision :: t(0:lt,0:lt,0:lt), w(nc), s
      integer :: ca, cb
      call dtensor(r, lt, t)
      do cb = 1, nc
         w(cb) = q(cb) * cfac(cb)
         if (mod(cord(cb),2) == 1) w(cb) = -w(cb)
      enddo
      do ca = 1, nc
         s = 0.0d0
         do cb = 1, nc
            if (cord(ca) + cord(cb) > lt) exit
            s = s + w(cb) * t(cx(ca)+cx(cb), cy(ca)+cy(cb), cz(ca)+cz(cb))
         enddo
         v(ca) = v(ca) + s
      enddo
   end subroutine add_interaction


   ! moments about c-d from moments q about c: q'_g = sum_b C(g,b) d^(g-b) q_b
   ! (the caller passes d = R_atom - C_box, giving moments about C_box)
   subroutine m2m(q, d, nc, qout)
      double precision, intent(in) :: q(:), d(3)
      integer, intent(in) :: nc
      double precision, intent(inout) :: qout(:)
      integer :: cg, cb, ex, ey, ez
      double precision :: s, px(0:cfmm_lmax), py(0:cfmm_lmax), pz(0:cfmm_lmax)
      px(0) = 1.0d0; py(0) = 1.0d0; pz(0) = 1.0d0
      do cg = 1, cfmm_lmax
         px(cg) = px(cg-1)*d(1); py(cg) = py(cg-1)*d(2); pz(cg) = pz(cg-1)*d(3)
      enddo
      do cg = 1, nc
         s = 0.0d0
         do cb = 1, cg
            ex = cx(cg) - cx(cb); ey = cy(cg) - cy(cb); ez = cz(cg) - cz(cb)
            if (ex < 0 .or. ey < 0 .or. ez < 0) cycle
            s = s + binom(cx(cg),cx(cb))*binom(cy(cg),cy(cb))*binom(cz(cg),cz(cb)) &
                  * px(ex)*py(ey)*pz(ez) * q(cb)
         enddo
         qout(cg) = qout(cg) + s
      enddo
   end subroutine m2m


   ! Largest |P| outside the DnC density pattern (0 when the exchange
   ! safety assumption holds). Dense loop: prototype only.
   !------------------------------------------------------------------
   ! Near lists as a bit mask for the GPU kernels: bit a*natom + b
   ! (0-based atoms, 32 bits per word) is set when b is near a. The
   ! relation is symmetric. natom^2/8 bytes -- a simple first version;
   ! the near lists themselves are linear in size.
   !------------------------------------------------------------------
   subroutine cfmm_near_mask(mask, nwords)
      use quick_molspec_module, only: natom
      integer, allocatable, intent(out) :: mask(:)
      integer, intent(out) :: nwords
      integer :: a, k
      integer(int64) :: bit

      nwords = int((int(natom,int64)*natom + 31_int64)/32_int64)
      allocate(mask(nwords))
      mask = 0
      do a = 1, natom
         do k = near_ptr(a), near_ptr(a+1)-1
            bit = int(a-1,int64)*natom + (near_list(k)-1)
            mask(bit/32 + 1) = ibset(mask(bit/32 + 1), int(mod(bit, 32_int64)))
         enddo
      enddo
   end subroutine cfmm_near_mask


   double precision function cfmm_pout(dense) result(pmax)
      double precision, intent(in) :: dense(:,:)
      integer :: mu, nu
      pmax = 0.0d0
      if (.not. allocated(patP%ao_atom)) return
      do nu = 1, size(dense,2)
         do mu = 1, size(dense,1)
            if (dnc_pattern_find(patP, patP%ao_atom(mu), patP%ao_atom(nu)) == 0) &
               pmax = max(pmax, abs(dense(mu,nu)))
         enddo
      enddo
   end function cfmm_pout


   subroutine cfmm_report_setup(io)
      use quick_molspec_module, only: natom
      integer, intent(in) :: io
      write(io,'(" CFMM SETUP: L = ",i0,", ws = ",f5.2,", eps = ",es8.1, &
           &", far atom pairs = ",i0," of ",i0," (",i0," geometrically far; exchange safety ",a,")", &
           &", max extent = ",f7.3," bohr")') &
           cfmm_lmax, cfmm_ws, cfmm_eps, nfar_pairs, int(natom,int64)*(natom-1), ngeo_pairs, &
           trim(merge('on ','off',cfmm_ksafe)), maxval(ext)
      write(io,'(" CFMM SETUP: near-list entries = ",i0," (mean ",f8.1," per atom); far sum by ",a, &
           &"; octree nodes = ",i0,", box acceptance wsbox = ",f5.2)') near_ptr(natom+1)-1, &
           dble(near_ptr(natom+1)-1)/dble(natom), trim(merge('tree  ','direct',cfmm_tree)), nnode, cfmm_wsbox
      if (cfmm_groups > 0) write(io,'(" CFMM SETUP: near/far per group (CFMM_GROUPS = ",i0,", gws = ",f4.2,"): ",i0, &
           &" groups (",f0.2," per atom); ",a)') cfmm_groups, cfmm_gws, ngrp, dble(ngrp)/dble(natom), &
           trim(merge('far quartets that need exchange are computed for exchange only ', &
                      'far quartets are skipped (group exchange safety)               ', cfmm_groups /= 2))
      if (cfmm_epsbox /= cfmm_eps) write(io,'(" CFMM SETUP: box test with extents down to epsbox = ",es8.1, &
           &" (max ",f7.3," bohr); near lists with eps")') cfmm_epsbox, maxval(extb)
      if (cfmm_fmm) write(io,'(" CFMM SETUP: full FMM (CFMM_FMM): ",i0," box-to-box conversions (M2L), ",i0, &
           &" box-to-atom (M2P), ",i0," atom-to-box (P2L), ",i0," direct atom terms (",f0.1," per atom)")') &
           nm2l, nm2p, np2l, cfmm_nint_atom, dble(cfmm_nint_atom)/dble(natom)
      write(io,'(" CFMM SETUP: order-0 moments vs overlap matrix: max |M0 - S| = ",es10.3, &
           &"  (max |S| = ",es10.3,")")') s_check, s_max
      write(io,'(" CFMM SETUP: AO-pair moments ",a," (",f0.1," MB per process; budget CFMM_MEM = ",i0, &
           &" MB; ",a,"); atoms with far partners ",i0," of ",i0,"; ",i0," MPI process(es)")') &
           trim(merge('stored    ','recomputed',cfmm_store)), mom_mb, nint(mom_budget_mb), trim(store_why), &
           nfar_atoms, natom, cf_nrank
      if (cfmm_sph) write(io,'(" CFMM SETUP: spherical form (CFMM_SPH): ",i0," components per AO pair", &
           &" instead of ",i0,"; applies to stored moments")') nsph, ncomp
   end subroutine cfmm_report_setup


   !------------------------------------------------------------------
   ! Far-field J from the density dense, truncated at total order lt
   ! (lt <= cfmm_lmax), both triangles. Default: jfar is overwritten
   ! (zero outside the pair list). With add = .true. the far field is
   ! added into jfar (e.g. the Fock matrix itself), each element once, so
   ! no separate nbasis x nbasis matrix is needed. The AO-pair moments are
   ! recomputed here pair by pair (or read from mom with QUICK_CFMM_STORE=1),
   ! so only per-atom multipoles are held. Called by every rank (its own atoms).
   !------------------------------------------------------------------
   subroutine cfmm_jfar(dense, lt, jfar, add, cart)
      use quick_shellpair_module, only: quick_spl
      use quick_molspec_module, only: natom, xyz
#ifdef MPIV
      use quick_mpi_module, only: quick_comm
      use mpi
#endif
      double precision, intent(in) :: dense(:,:)
      integer, intent(in) :: lt
      double precision, intent(inout) :: jfar(:,:)
      logical, intent(in), optional :: add
      ! cart = .true.: Cartesian moments recomputed, whatever is stored (check mode)
      logical, intent(in), optional :: cart

      double precision, allocatable :: q(:,:), v(:,:), qn(:,:), qsum(:,:), mbuf(:,:), vs(:,:)
      double precision, allocatable :: qg(:,:), vg(:,:), vgs(:,:), vp(:), vps(:)
      logical :: grp_on
      integer :: p, a, b, ia, ib, mu, nu, nc, n, k, ierr, ns, nq, nr, kp, g0, j
      double precision, allocatable :: tq(:), tg(:,:), qfull(:,:), ts(:)
      integer(int64) :: o
      double precision :: f, val
      logical :: addmode, stored, sph

      ! stored moments (QUICK_CFMM_STORE=1) or recomputed pair by pair;
      ! stored ones may be in spherical form (CFMM_SPH), and then the atom
      ! multipoles are summed in that form too
      stored = allocated(mom)
      if (present(cart)) then
         if (cart) stored = .false.
      endif
      sph = stored .and. cfmm_sph
      nc = (lt+1)*(lt+2)*(lt+3)/6
      ns = (lt+1)**2
      nq = merge(ns, nc, sph)
      ! harmonic-reduced: every source multipole is held packed, only its
      ! (lt+1)^2 components with x-power <= 1 (rcomp order); else Cartesian
      nr = merge((lt+1)**2, nc, cfmm_hred)
      allocate(q(nr,natom), v(nc,max(nown,1)), mbuf(ncomp, maxval(na)*maxval(nb)))
      grp_on = cfmm_groups > 0
      if (grp_on) then
         allocate(qg(nr,ngrp), vg(nc,ngrp), vp(nc))
         qg = 0.0d0
         vg = 0.0d0
      endif

      ! atom multipoles Q from this rank's pairs (home atom its own, with far
      ! partners); the ranks' parts are summed, every rank needs all of Q
      q = 0.0d0
      if (cfmm_hred) then
         ! atom by atom (pairs by home atom): sum the atom's (and its groups')
         ! moments in a full temporary, then to a Cartesian representative,
         ! reduce and pack; only the packed form is kept
         allocate(tq(nc), tg(nc,32), ts(ns))
         do b = 1, natom
            if (mod(b-1, cf_nrank) /= cf_rank .or. .not. has_far(b)) cycle
            tq = 0.0d0
            if (grp_on) tg = 0.0d0
            do kp = cfmm_hp_ptr(b), cfmm_hp_ptr(b+1)-1
               p = cfmm_hp_list(kp)
               if (loff(p) < 0) cycle
               f = 2.0d0
               if (quick_spl%ish(p) == quick_spl%jsh(p)) f = 1.0d0
               if (.not. stored) call shell_pair_moments(p, xyz(:,b), mbuf)
               do ib = 1, nb(p)
                  nu = bfirst(p) + ib - 1
                  do ia = 1, na(p)
                     mu = afirst(p) + ia - 1
                     if (stored) then
                        o = loff(p) + (ib-1)*na(p) + ia
                        tq(1:nq) = tq(1:nq) + f * dense(mu,nu) * mom(1:nq,o)
                        if (grp_on) tg(1:nq,cfmm_gloc(p)+1) = tg(1:nq,cfmm_gloc(p)+1) + f * dense(mu,nu) * mom(1:nq,o)
                     else
                        tq(1:nc) = tq(1:nc) + f * dense(mu,nu) * mbuf(1:nc,(ib-1)*na(p)+ia)
                        if (grp_on) tg(1:nc,cfmm_gloc(p)+1) = tg(1:nc,cfmm_gloc(p)+1) &
                             + f * dense(mu,nu) * mbuf(1:nc,(ib-1)*na(p)+ia)
                     endif
                  enddo
               enddo
            enddo
            ! spherical sums (stored moments in spherical form) to Cartesian first
            if (sph) then
               ts(1:ns) = tq(1:ns)
               call sph_to_cart(ts, tq, lt)
            endif
            call pack_reduced(tq, q(:,b))
            if (grp_on) then
               do j = 0, agrp_ptr(b+1) - agrp_ptr(b) - 1
                  if (sph) then
                     ts(1:ns) = tg(1:ns,j+1)
                     call sph_to_cart(ts, tg(:,j+1), lt)
                  endif
                  call pack_reduced(tg(:,j+1), qg(:,agrp_ptr(b)+j))
               enddo
            endif
         enddo
         deallocate(tq, tg, ts)
      else
      do p = 1, quick_spl%npair
         if (loff(p) < 0) cycle
         b = cfmm_home(p)
         f = 2.0d0
         if (quick_spl%ish(p) == quick_spl%jsh(p)) f = 1.0d0
         if (.not. stored) call shell_pair_moments(p, xyz(:,b), mbuf)
         do ib = 1, nb(p)
            nu = bfirst(p) + ib - 1
            do ia = 1, na(p)
               mu = afirst(p) + ia - 1
               if (stored) then
                  o = loff(p) + (ib-1)*na(p) + ia
                  q(1:nq,b) = q(1:nq,b) + f * dense(mu,nu) * mom(1:nq,o)
                  if (grp_on) qg(1:nq,cfmm_grp(p)) = qg(1:nq,cfmm_grp(p)) + f * dense(mu,nu) * mom(1:nq,o)
               else
                  q(1:nc,b) = q(1:nc,b) + f * dense(mu,nu) * mbuf(1:nc,(ib-1)*na(p)+ia)
                  if (grp_on) qg(1:nc,cfmm_grp(p)) = qg(1:nc,cfmm_grp(p)) + f * dense(mu,nu) * mbuf(1:nc,(ib-1)*na(p)+ia)
               endif
            enddo
         enddo
      enddo
      endif
      ! number of values per source the ranks exchange: packed (hred), the
      ! spherical moments (sph), or Cartesian
      if (cfmm_hred) nq = nr
#ifdef MPIV
      if (cf_nrank > 1) then
         allocate(qsum(nq,natom))
         call MPI_ALLREDUCE(q(1:nq,:), qsum, nq*natom, MPI_DOUBLE_PRECISION, MPI_SUM, quick_comm, ierr)
         q(1:nq,:) = qsum
         deallocate(qsum)
         if (grp_on) then
            allocate(qsum(nq,ngrp))
            call MPI_ALLREDUCE(qg(1:nq,:), qsum, nq*ngrp, MPI_DOUBLE_PRECISION, MPI_SUM, quick_comm, ierr)
            qg(1:nq,:) = qsum
            deallocate(qsum)
         endif
      endif
#endif
      ! spherical atom multipoles back to a Cartesian representative (same
      ! contraction with every 1/R term), for the tree and the interactions
      if (sph .and. .not. cfmm_hred) then
         allocate(qsum(ns,1))
         do b = 1, natom
            qsum(1:ns,1) = q(1:ns,b)
            call sph_to_cart(qsum(:,1), q(:,b), lt)
         enddo
         if (grp_on) then
            do k = 1, ngrp
               qsum(1:ns,1) = qg(1:ns,k)
               call sph_to_cart(qsum(:,1), qg(:,k), lt)
            enddo
         endif
         deallocate(qsum)
      endif

      ! box multipoles (tree), then the potential at this rank's atoms from
      ! the interaction lists built at setup
      v = 0.0d0
      if (cfmm_tree .and. cfmm_hred) then
         ! box multipoles from the packed atom multipoles (unpacked one at a
         ! time), then reduced and packed themselves
         allocate(qfull(nc,nnode), tq(nc), qn(nr,nnode))
         qfull = 0.0d0
         do b = 1, natom
            if (.not. has_far(b)) cycle
            call unpack_reduced(q(:,b), tq)
            n = atom_leaf(b)
            do while (n > 0)
               call m2m(tq, xyz(:,b) - ncent(:,n), nc, qfull(:,n))
               n = nparent(n)
            enddo
         enddo
         do n = 1, nnode
            call pack_reduced(qfull(:,n), qn(:,n))
         enddo
         deallocate(qfull, tq)
      else if (cfmm_tree) then
         allocate(qn(nc,nnode))
         qn = 0.0d0
         do b = 1, natom
            if (.not. has_far(b)) cycle
            n = atom_leaf(b)
            do while (n > 0)
               call m2m(q(:,b), xyz(:,b) - ncent(:,n), nc, qn(:,n))
               n = nparent(n)
            enddo
         enddo
      endif
      do a = 1, natom
         if (mod(a-1, cf_nrank) /= cf_rank) cycle
         do k = int_ptr(a), int_ptr(a+1)-1
            n = int_ent(k)
            if (n > 0) then
               call add_term(xyz(:,a) - ncent(:,n), extl(a) + nrefl(n), qn(:,n), lt, v(:,aloc(a)), 2)
            else
               call add_term(xyz(:,a) - xyz(:,-n), extl(a) + extl(-n), q(:,-n), lt, v(:,aloc(a)), 1)
            endif
         enddo
      enddo
      ! harmonic-reduced: the remaining Taylor coefficients of these terms
      ! (before the FMM adds its full local expansions)
      if (cfmm_hred) then
         do a = 1, natom
            if (aloc(a) > 0) call complete_tgt(v(:,aloc(a)), lt)
         enddo
      endif
      if (cfmm_fmm) call fmm_local(qn, q, lt, nc, v)
      if (allocated(qn)) deallocate(qn)

      ! J(far) for this rank's pairs (summed over ranks with the Fock matrix)
      addmode = .false.
      if (present(add)) addmode = add
      if (.not. addmode) jfar = 0.0d0
      ! far group pairs inside near atom pairs: potentials per target group
      if (grp_on) then
         call group_far(qg, lt, nc, vg)
         if (cfmm_hred) then
            do k = 1, ngrp
               if (mod(ghome(k)-1, cf_nrank) == cf_rank) call complete_tgt(vg(:,k), lt)
            enddo
         endif
      endif
      ! spherical: the potential's Taylor coefficients V/a! in the same basis
      if (sph) then
         if (grp_on) then
            allocate(vgs(ns,ngrp), vps(ns))
            do k = 1, ngrp
               if (mod(ghome(k)-1, cf_nrank) /= cf_rank) cycle
               call cart_to_sph(vg(1:nc,k)*cfac(1:nc), vgs(:,k), lt)
            enddo
         endif
         allocate(vs(ns,max(nown,1)))
         do a = 1, natom
            if (mod(a-1, cf_nrank) /= cf_rank) cycle
            call cart_to_sph(v(1:nc,aloc(a))*cfac(1:nc), vs(:,aloc(a)), lt)
         enddo
      endif
      do p = 1, quick_spl%npair
         if (loff(p) < 0) cycle
         a = cfmm_home(p)
         if (.not. stored) call shell_pair_moments(p, xyz(:,a), mbuf)
         if (grp_on) then
            if (sph) then
               vps(1:ns) = vs(1:ns,aloc(a)) + vgs(1:ns,cfmm_grp(p))
            else
               vp(1:nc) = (v(1:nc,aloc(a)) + vg(1:nc,cfmm_grp(p))) * cfac(1:nc)
            endif
         endif
         do ib = 1, nb(p)
            nu = bfirst(p) + ib - 1
            do ia = 1, na(p)
               mu = afirst(p) + ia - 1
               if (grp_on) then
                  if (sph) then
                     o = loff(p) + (ib-1)*na(p) + ia
                     val = sum(mom(1:ns,o) * vps(1:ns))
                  else if (stored) then
                     o = loff(p) + (ib-1)*na(p) + ia
                     val = sum(mom(1:nc,o) * vp(1:nc))
                  else
                     val = sum(mbuf(1:nc,(ib-1)*na(p)+ia) * vp(1:nc))
                  endif
               else if (sph) then
                  o = loff(p) + (ib-1)*na(p) + ia
                  val = sum(mom(1:ns,o) * vs(1:ns,aloc(a)))
               else if (stored) then
                  o = loff(p) + (ib-1)*na(p) + ia
                  val = sum(mom(1:nc,o) * v(1:nc,aloc(a)) * cfac(1:nc))
               else
                  val = sum(mbuf(1:nc,(ib-1)*na(p)+ia) * v(1:nc,aloc(a)) * cfac(1:nc))
               endif
               if (addmode) then
                  ! a pair of one shell visits (mu,nu) and (nu,mu): add once
                  if (quick_spl%ish(p) == quick_spl%jsh(p) .and. nu < mu) cycle
                  jfar(mu,nu) = jfar(mu,nu) + val
                  if (mu /= nu) jfar(nu,mu) = jfar(nu,mu) + val
               else
                  jfar(mu,nu) = val
                  jfar(nu,mu) = val
               endif
            enddo
         enddo
      enddo

      deallocate(q, v, mbuf)
      if (allocated(vs)) deallocate(vs)
      if (allocated(qg)) deallocate(qg, vg, vp)
      if (allocated(vgs)) deallocate(vgs, vps)
   end subroutine cfmm_jfar


   !------------------------------------------------------------------
   ! Groups of shell pairs per home atom and, per group and near atom,
   ! the bit mask of that atom's groups that are near (option 2 or 3).
   !------------------------------------------------------------------
   subroutine build_groups()
      use quick_basis_module, only: quick_basis
      use quick_shellpair_module, only: quick_spl
      use quick_molspec_module, only: natom, xyz
      use quick_files_module, only: iOutFile
      double precision, parameter :: eedge(4) = [3.0d0, 5.0d0, 7.0d0, 9.0d0]
      double precision, parameter :: dedge(4) = [0.5d0, 3.0d0, 5.0d0, 7.0d0]
      integer :: lmap(0:24), a, b, k, kk, kn, p, eb, db, lkey, g, h, j, x, y, m, nn
      integer, allocatable :: gat_ptr(:), gat_list(:), stamp(:), mark(:), amark(:)
      integer(int64) :: tot
      double precision :: d, r
      logical :: nr

      allocate(cfmm_grp(quick_spl%npair), cfmm_gloc(quick_spl%npair), agrp_ptr(natom+1))
      ngrp = 0
      do a = 1, natom
         agrp_ptr(a) = ngrp + 1
         lmap = -1
         nn = 0
         do k = cfmm_hp_ptr(a), cfmm_hp_ptr(a+1)-1
            p = cfmm_hp_list(k)
            eb = 1
            do kk = 1, 4
               if (pext(p) > eedge(kk)) eb = kk + 1
            enddo
            if (cfmm_groups == 1) then
               lkey = 0
            else if (cfmm_groups == 2) then
               b = quick_basis%katom(quick_spl%jsh(p))
               d = sqrt(sum((xyz(:,a) - xyz(:,b))**2))
               db = 1
               do kk = 1, 4
                  if (d > dedge(kk)) db = kk + 1
               enddo
               lkey = (eb-1)*5 + db - 1
            else
               lkey = eb - 1
            endif
            if (lmap(lkey) < 0) then
               lmap(lkey) = nn
               nn = nn + 1
            endif
            cfmm_gloc(p) = lmap(lkey)
            cfmm_grp(p) = agrp_ptr(a) + lmap(lkey)
         enddo
         ngrp = ngrp + nn
      enddo
      agrp_ptr(natom+1) = ngrp + 1
      allocate(gext(ngrp), ghome(ngrp))
      gext = 0.0d0
      do a = 1, natom
         ghome(agrp_ptr(a):agrp_ptr(a+1)-1) = a
      enddo
      do p = 1, quick_spl%npair
         gext(cfmm_grp(p)) = max(gext(cfmm_grp(p)), pext(p))
      enddo

      ! the atoms of each group (home atom and partner atoms): for the
      ! group exchange safety (option 2) and, in every option, to keep near
      ! two groups that share an atom (see below)
      if (.true.) then
         allocate(gat_ptr(ngrp+1), gat_list(ngrp + quick_spl%npair), stamp(natom), mark(natom), amark(natom))
         amark = 0
         gat_ptr = 0
         do p = 1, quick_spl%npair
            gat_ptr(cfmm_grp(p)+1) = gat_ptr(cfmm_grp(p)+1) + 1
         enddo
         ! fill with dedup: group by group via its home atom's pairs
         stamp = 0
         m = 0
         do a = 1, natom
            do g = agrp_ptr(a), agrp_ptr(a+1)-1
               gat_ptr(g) = m + 1
               m = m + 1
               gat_list(m) = a
               stamp(a) = g
               do k = cfmm_hp_ptr(a), cfmm_hp_ptr(a+1)-1
                  p = cfmm_hp_list(k)
                  if (cfmm_grp(p) /= g) cycle
                  b = quick_basis%katom(quick_spl%jsh(p))
                  if (stamp(b) /= g) then
                     stamp(b) = g
                     m = m + 1
                     gat_list(m) = b
                  endif
               enddo
            enddo
         enddo
         gat_ptr(ngrp+1) = m + 1
         mark = 0
      endif

      ! masks
      allocate(cfmm_goff(ngrp))
      tot = 0
      do a = 1, natom
         do g = agrp_ptr(a), agrp_ptr(a+1)-1
            cfmm_goff(g) = tot
            tot = tot + (near_ptr(a+1) - near_ptr(a))
         enddo
      enddo
      allocate(cfmm_gmask(max(tot,1_int64)))
      cfmm_gmask = 0
      do a = 1, natom
         do g = agrp_ptr(a), agrp_ptr(a+1)-1
            if (cfmm_groups == 2 .and. cfmm_ksafe) then
               ! atoms in a density-pattern block with any atom of group g
               do k = gat_ptr(g), gat_ptr(g+1)-1
                  x = gat_list(k)
                  do kk = patP%row_ptr(x), patP%row_ptr(x+1)-1
                     mark(patP%col_atom(kk)) = g
                  enddo
               enddo
            endif
            do k = gat_ptr(g), gat_ptr(g+1)-1
               amark(gat_list(k)) = g
            enddo
            do kn = near_ptr(a), near_ptr(a+1)-1
               b = near_list(kn)
               r = sqrt(sum((xyz(:,a) - xyz(:,b))**2))
               m = 0
               do h = agrp_ptr(b), agrp_ptr(b+1)-1
                  j = h - agrp_ptr(b)
                  nr = (b == a) .or. r <= cfmm_gws*(gext(g) + gext(h))
                  if (.not. nr .and. cfmm_groups == 2 .and. cfmm_ksafe) then
                     do k = gat_ptr(h), gat_ptr(h+1)-1
                        if (mark(gat_list(k)) == g) then
                           nr = .true.
                           exit
                        endif
                     enddo
                  endif
                  ! groups sharing an atom stay near: a quartet whose pairs
                  ! share a shell (necessarily on a shared atom) is always
                  ! computed in full by the pair driver, so its group pair
                  ! must not also get a multipole term
                  if (.not. nr) then
                     do k = gat_ptr(h), gat_ptr(h+1)-1
                        if (amark(gat_list(k)) == g) then
                           nr = .true.
                           exit
                        endif
                     enddo
                  endif
                  if (nr) m = ibset(m, j)
               enddo
               cfmm_gmask(cfmm_goff(g) + (kn - near_ptr(a)) + 1) = m
            enddo
         enddo
      enddo
      if (allocated(gat_ptr)) deallocate(gat_ptr, gat_list, stamp, mark, amark)
      if (maxval(agrp_ptr(2:natom+1) - agrp_ptr(1:natom)) > 32) then
         call PrtErr(iOutFile, 'CFMM_GROUPS: more than 32 groups on one atom')
         call quick_exit(iOutFile, 1)
      endif
      allocate(kbuf(4*maxval(na)*maxval(nb)))
   end subroutine build_groups


   !------------------------------------------------------------------
   ! Far group pairs inside near atom pairs: for this rank's target
   ! atoms A, every near atom B /= A and every group h of B that is far
   ! from target group g adds T(R_A - R_B) Q(h) into vg(:,g).
   !------------------------------------------------------------------
   subroutine group_far(qg, lt, nc, vg)
      use quick_molspec_module, only: natom, xyz
      double precision, intent(in) :: qg(:,:)
      integer, intent(in) :: lt, nc
      double precision, intent(inout) :: vg(:,:)
      double precision :: t(0:lt,0:lt,0:lt), t2(0:2,0:lt,0:lt)
      integer :: a, b, kn, g, h, m
      logical :: have_t
      ngterm = 0
      do a = 1, natom
         if (mod(a-1, cf_nrank) /= cf_rank) cycle
         do kn = near_ptr(a), near_ptr(a+1)-1
            b = near_list(kn)
            if (b == a) cycle
            have_t = .false.
            do g = agrp_ptr(a), agrp_ptr(a+1)-1
               m = cfmm_gmask(cfmm_goff(g) + (kn - near_ptr(a)) + 1)
               do h = agrp_ptr(b), agrp_ptr(b+1)-1
                  if (btest(m, h - agrp_ptr(b))) cycle
                  if (.not. have_t) then
                     if (cfmm_hred) then
                        call dtensor_x2(xyz(:,a) - xyz(:,b), lt, t2)
                     else
                        call dtensor(xyz(:,a) - xyz(:,b), lt, t)
                     endif
                     have_t = .true.
                  endif
                  if (cfmm_hred) then
                     call contract_h(t2, qg(:,h), lt, vg(:,g))
                  else
                     call add_interaction_t(t, qg(:,h), lt, nc, vg(:,g))
                  endif
                  ngterm = ngterm + 1
               enddo
            enddo
         enddo
      enddo
   end subroutine group_far


   ! add_interaction with the derivative tensor t of 1/R already built
   subroutine add_interaction_t(t, q, lt, nc, v)
      integer, intent(in) :: lt, nc
      double precision, intent(in) :: t(0:lt,0:lt,0:lt), q(:)
      double precision, intent(inout) :: v(:)
      double precision :: w(nc), s
      integer :: ca, cb
      do cb = 1, nc
         w(cb) = q(cb) * cfac(cb)
         if (mod(cord(cb),2) == 1) w(cb) = -w(cb)
      enddo
      do ca = 1, nc
         s = 0.0d0
         do cb = 1, nc
            if (cord(ca) + cord(cb) > lt) exit
            s = s + w(cb) * t(cx(ca)+cx(cb), cy(ca)+cy(cb), cz(ca)+cz(cb))
         enddo
         v(ca) = v(ca) + s
      enddo
   end subroutine add_interaction_t


   !------------------------------------------------------------------
   ! Exchange-only digestion of quartet (p|q) (option 3): the density
   ! blocks of the two pairs, P(I,J) and P(K,L) (both triangles), which
   ! feed only its Coulomb terms when the four shells are distinct, are
   ! zeroed for the digestion and restored after it.
   !------------------------------------------------------------------
   subroutine cfmm_kmask_on(p, q)
      use quick_calculated_module, only: quick_qm_struct
      integer, intent(in) :: p, q
      integer :: n
      n = 0
      call save_block(p)
      call save_block(q)
   contains
      subroutine save_block(pp)
         integer, intent(in) :: pp
         integer :: i, j
         do j = bfirst(pp), bfirst(pp)+nb(pp)-1
            do i = afirst(pp), afirst(pp)+na(pp)-1
               kbuf(n+1) = quick_qm_struct%dense(i,j)
               kbuf(n+2) = quick_qm_struct%dense(j,i)
               n = n + 2
               quick_qm_struct%dense(i,j) = 0.0d0
               quick_qm_struct%dense(j,i) = 0.0d0
            enddo
         enddo
      end subroutine save_block
   end subroutine cfmm_kmask_on


   subroutine cfmm_kmask_off(p, q)
      use quick_calculated_module, only: quick_qm_struct
      integer, intent(in) :: p, q
      integer :: n
      ! restore in reverse order (a block of one shell is its own transpose)
      n = 2*(na(p)*nb(p) + na(q)*nb(q))
      call restore_block(q)
      call restore_block(p)
   contains
      subroutine restore_block(pp)
         integer, intent(in) :: pp
         integer :: i, j
         do j = bfirst(pp)+nb(pp)-1, bfirst(pp), -1
            do i = afirst(pp)+na(pp)-1, afirst(pp), -1
               quick_qm_struct%dense(j,i) = kbuf(n)
               quick_qm_struct%dense(i,j) = kbuf(n-1)
               n = n - 2
            enddo
         enddo
      end subroutine restore_block
   end subroutine cfmm_kmask_off


   !------------------------------------------------------------------
   ! sh: per order l an orthonormal basis (rows) of the harmonic
   ! polynomials of degree l, as vectors of monomial coefficients in the
   ! component order of cx/cy/cz: the null space of the Laplacian from
   ! degree l to l-2, from the eigenvectors of D^T D with eigenvalue 0
   ! (exactly 2l+1 of them).
   !------------------------------------------------------------------
   subroutine build_sph_basis(ierr)
      integer, intent(inout) :: ierr
      integer :: l, c0, nl, i, j, c, r, lwork, info
      double precision, allocatable :: d(:,:), g(:,:), w(:), work(:)
      allocate(sh(nsph, ncomp))
      sh = 0.0d0
      do l = 0, cfmm_lmax
         c0 = l*(l+1)*(l+2)/6           ! components of order < l
         nl = (l+1)*(l+2)/2
         if (l < 2) then
            do i = 1, nl
               sh(l*l + i, c0 + i) = 1.0d0
            enddo
            cycle
         endif
         ! Laplacian of each monomial of order l, as coefficients of order l-2
         allocate(d((l-1)*l/2, nl), g(nl,nl), w(nl))
         d = 0.0d0
         do j = 1, nl
            c = c0 + j
            if (cx(c) >= 2) then
               r = cidx(cx(c)-2, cy(c), cz(c)) - (l-2)*(l-1)*l/6
               d(r,j) = d(r,j) + dble(cx(c)*(cx(c)-1))
            endif
            if (cy(c) >= 2) then
               r = cidx(cx(c), cy(c)-2, cz(c)) - (l-2)*(l-1)*l/6
               d(r,j) = d(r,j) + dble(cy(c)*(cy(c)-1))
            endif
            if (cz(c) >= 2) then
               r = cidx(cx(c), cy(c), cz(c)-2) - (l-2)*(l-1)*l/6
               d(r,j) = d(r,j) + dble(cz(c)*(cz(c)-1))
            endif
         enddo
         g = matmul(transpose(d), d)
         lwork = -1
         allocate(work(1))
         call dsyev('V', 'U', nl, g, nl, w, work, lwork, info)
         lwork = int(work(1))
         deallocate(work)
         allocate(work(lwork))
         call dsyev('V', 'U', nl, g, nl, w, work, lwork, info)
         ! eigenvalues ascending: the first 2l+1 must be zero, the next not
         if (info /= 0 .or. abs(w(2*l+1)) > 1.0d-8*maxval(abs(w)) .or. &
             (nl > 2*l+1 .and. w(min(nl,2*l+2)) < 1.0d-6)) then
            ierr = 1
            deallocate(d, g, w, work)
            return
         endif
         do i = 1, 2*l+1
            sh(l*l + i, c0+1:c0+nl) = g(:, i)
         enddo
         deallocate(d, g, w, work)
      enddo
   end subroutine build_sph_basis


   ! Cartesian (orders <= lt, component order) to spherical, ms = sh m
   subroutine cart_to_sph(m, ms, lt)
      double precision, intent(in) :: m(:)
      double precision, intent(out) :: ms(:)
      integer, intent(in) :: lt
      integer :: l, c0, nl
      do l = 0, lt
         c0 = l*(l+1)*(l+2)/6
         nl = (l+1)*(l+2)/2
         ms(l*l+1 : l*l+2*l+1) = matmul(sh(l*l+1 : l*l+2*l+1, c0+1:c0+nl), m(c0+1:c0+nl))
      enddo
   end subroutine cart_to_sph


   ! spherical to a Cartesian representative, m = sh^T ms
   subroutine sph_to_cart(ms, m, lt)
      double precision, intent(in) :: ms(:)
      double precision, intent(out) :: m(:)
      integer, intent(in) :: lt
      integer :: l, c0, nl
      do l = 0, lt
         c0 = l*(l+1)*(l+2)/6
         nl = (l+1)*(l+2)/2
         m(c0+1:c0+nl) = matmul(transpose(sh(l*l+1 : l*l+2*l+1, c0+1:c0+nl)), ms(l*l+1 : l*l+2*l+1))
      enddo
   end subroutine sph_to_cart


   !------------------------------------------------------------------
   ! t(i,j,k) = d^i/dX^i d^j/dY^j d^k/dZ^k (1/|R|), i+j+k <= l,
   ! McMurchie-Davidson recursion with R^(n)_000 = (-1)^n (2n-1)!!/R^(2n+1).
   !------------------------------------------------------------------
   subroutine dtensor(r, l, t)
      double precision, intent(in) :: r(3)
      integer, intent(in) :: l
      double precision, intent(out) :: t(0:l,0:l,0:l)
      double precision :: rr(0:l,0:l,0:l,0:l)
      integer :: n, k, i, j, m
      double precision :: r2, rinv, dfact

      rr = 0.0d0
      r2 = sum(r**2)
      rinv = 1.0d0/sqrt(r2)
      dfact = 1.0d0
      do n = 0, l
         if (n > 0) dfact = dfact * dble(2*n-1)
         rr(0,0,0,n) = (-1.0d0)**n * dfact * rinv**(2*n+1)
      enddo
      do n = l-1, 0, -1
         do k = 1, l-n
            do i = k, 0, -1
               do j = k-i, 0, -1
                  m = k - i - j
                  if (i > 0) then
                     rr(i,j,m,n) = r(1)*rr(i-1,j,m,n+1)
                     if (i > 1) rr(i,j,m,n) = rr(i,j,m,n) + dble(i-1)*rr(i-2,j,m,n+1)
                  else if (j > 0) then
                     rr(i,j,m,n) = r(2)*rr(i,j-1,m,n+1)
                     if (j > 1) rr(i,j,m,n) = rr(i,j,m,n) + dble(j-1)*rr(i,j-2,m,n+1)
                  else
                     rr(i,j,m,n) = r(3)*rr(i,j,m-1,n+1)
                     if (m > 1) rr(i,j,m,n) = rr(i,j,m,n) + dble(m-1)*rr(i,j,m-2,n+1)
                  endif
               enddo
            enddo
         enddo
      enddo
      t = 0.0d0
      do i = 0, l
         do j = 0, l-i
            do m = 0, l-i-j
               t(i,j,m) = rr(i,j,m,0)
            enddo
         enddo
      enddo
   end subroutine dtensor


   !------------------------------------------------------------------
   ! Moments of phi_mu phi_nu about h, all components |a| <= cfmm_lmax,
   ! from QUICK's contracted Cartesian functions (dcoeff includes the
   ! normalization, as in the overlap matrix). rext: extent of the pair's
   ! charge about h, down to cfmm_eps.
   !------------------------------------------------------------------
   subroutine ao_pair_moments(mu, nu, h, m, rext, rextb, rextl)
      use quick_basis_module, only: quick_basis, aexp, dcoeff, itype, ncontract
      use quick_molspec_module, only: xyz
      integer, intent(in) :: mu, nu
      double precision, intent(in) :: h(3)
      double precision, intent(out) :: m(:)
      double precision, intent(out) :: rext
      ! extent down to cfmm_epsbox (box test)
      double precision, intent(out), optional :: rextb, rextl

      integer :: i, j, c, d
      double precision :: a, b, pexp, pc(3), ra(3), rb(3), w, m1(0:cfmm_lmax,3), kab, g

      ra = xyz(:,quick_basis%ncenter(mu))
      rb = xyz(:,quick_basis%ncenter(nu))
      m = 0.0d0
      rext = 0.0d0
      if (present(rextb)) rextb = 0.0d0
      if (present(rextl)) rextl = 0.0d0
      do i = 1, ncontract(mu)
         a = aexp(i,mu)
         do j = 1, ncontract(nu)
            b = aexp(j,nu)
            pexp = a + b
            pc = (a*ra + b*rb)/pexp
            kab = exp(-a*b/pexp*sum((ra-rb)**2))
            w = dcoeff(i,mu)*dcoeff(j,nu)
            do d = 1, 3
               do c = 0, cfmm_lmax
                  m1(c,d) = mom1d(itype(d,mu), itype(d,nu), c, a, b, ra(d), rb(d), h(d))
               enddo
            enddo
            do c = 1, ncomp
               m(c) = m(c) + w * kab * m1(cx(c),1) * m1(cy(c),2) * m1(cz(c),3)
            enddo
            g = abs(w) * kab * (3.14159265358979324d0/pexp)**1.5d0
            if (g > cfmm_eps) then
               rext = max(rext, sqrt(sum((pc-h)**2)) + sqrt(log(g/cfmm_eps)/pexp) &
                    + 0.5d0*dble(sum(itype(:,mu)) + sum(itype(:,nu)))/sqrt(pexp))
            endif
            if (present(rextl)) then
               if (g > cfmm_epsorder) rextl = max(rextl, sqrt(sum((pc-h)**2)) + sqrt(log(g/cfmm_epsorder)/pexp) &
                    + 0.5d0*dble(sum(itype(:,mu)) + sum(itype(:,nu)))/sqrt(pexp))
            endif
            if (present(rextb)) then
               if (g > cfmm_epsbox) rextb = max(rextb, sqrt(sum((pc-h)**2)) + sqrt(log(g/cfmm_epsbox)/pexp) &
                    + 0.5d0*dble(sum(itype(:,mu)) + sum(itype(:,nu)))/sqrt(pexp))
            endif
         enddo
      enddo
   end subroutine ao_pair_moments


   ! int (x-A)^l1 (x-B)^l2 (x-H)^n exp(-a(x-A)^2 - b(x-B)^2) dx, without the
   ! exp(-ab/p (A-B)^2) factor (applied by the caller in 3D).
   !------------------------------------------------------------------
   ! Moments of every AO pair of shell pair p about h, mb(:, (ib-1)*na+ia)
   ! for mu = afirst+ia-1, nu = bfirst+ib-1. The functions of a shell share
   ! their exponents and contraction length, so the one-dimensional
   ! moments are tabulated once per primitive pair and per power of x, y,
   ! z, instead of once per AO pair; the result is the same as
   ! ao_pair_moments for each AO pair, operation by operation.
   !------------------------------------------------------------------
   subroutine shell_pair_moments(p, h, mb)
      use quick_basis_module, only: quick_basis, aexp, dcoeff, itype, ncontract
      use quick_molspec_module, only: xyz
      integer, intent(in) :: p
      double precision, intent(in) :: h(3)
      double precision, intent(out) :: mb(:,:)
      integer :: i, j, c, d, ia, ib, mu, nu, mu0, nu0, la, lb, pa, pb, o
      double precision :: a, b, pexp, ra(3), rb(3), w, kab
      double precision, allocatable :: tab(:,:,:,:)

      mu0 = afirst(p)
      nu0 = bfirst(p)
      la = maxval(itype(:, mu0:mu0+na(p)-1))
      lb = maxval(itype(:, nu0:nu0+nb(p)-1))
      allocate(tab(0:cfmm_lmax, 0:la, 0:lb, 3))
      ra = xyz(:,quick_basis%ncenter(mu0))
      rb = xyz(:,quick_basis%ncenter(nu0))
      mb = 0.0d0
      do i = 1, ncontract(mu0)
         a = aexp(i,mu0)
         do j = 1, ncontract(nu0)
            b = aexp(j,nu0)
            pexp = a + b
            kab = exp(-a*b/pexp*sum((ra-rb)**2))
            do d = 1, 3
               do pb = 0, lb
                  do pa = 0, la
                     call mom1d_orders(pa, pb, a, b, ra(d), rb(d), h(d), tab(:,pa,pb,d))
                  enddo
               enddo
            enddo
            do ib = 1, nb(p)
               nu = nu0 + ib - 1
               do ia = 1, na(p)
                  mu = mu0 + ia - 1
                  w = dcoeff(i,mu)*dcoeff(j,nu)
                  o = (ib-1)*na(p) + ia
                  do c = 1, ncomp
                     mb(c,o) = mb(c,o) + w * kab * tab(cx(c),itype(1,mu),itype(1,nu),1) &
                          * tab(cy(c),itype(2,mu),itype(2,nu),2) * tab(cz(c),itype(3,mu),itype(3,nu),3)
                  enddo
               enddo
            enddo
         enddo
      enddo
      deallocate(tab)
   end subroutine shell_pair_moments


   !------------------------------------------------------------------
   ! mom1d for n = 0 .. cfmm_lmax at once: the polynomial of mom1d is
   ! built in the same order (powers of A, then of B, then n factors for
   ! the moment), so keeping it and adding one factor per order gives the
   ! same values as mom1d(l1, l2, n, ...) for every n, without rebuilding.
   !------------------------------------------------------------------
   subroutine mom1d_orders(l1, l2, a, b, xa, xb, xh, val)
      integer, intent(in) :: l1, l2
      double precision, intent(in) :: a, b, xa, xb, xh
      double precision, intent(out) :: val(0:cfmm_lmax)
      double precision :: pexp, xp, poly(0:l1+l2+cfmm_lmax), tmp(0:l1+l2+cfmm_lmax)
      double precision :: g(0:l1+l2+cfmm_lmax)
      integer :: deg, k, n

      pexp = a + b
      xp = (a*xa + b*xb)/pexp
      do k = 0, l1+l2+cfmm_lmax, 2
         g(k) = gmom(k, pexp)
      enddo
      poly = 0.0d0
      poly(0) = 1.0d0
      deg = 0
      call mult(l1, xp - xa)
      call mult(l2, xp - xb)
      do n = 0, cfmm_lmax
         if (n > 0) call mult(1, xp - xh)
         val(n) = 0.0d0
         do k = 0, deg, 2
            val(n) = val(n) + poly(k) * g(k)
         enddo
      enddo
   contains
      subroutine mult(l, d)
         integer, intent(in) :: l
         double precision, intent(in) :: d
         integer :: i, j
         do i = 1, l
            tmp(0:deg+1) = 0.0d0
            do j = 0, deg
               tmp(j+1) = tmp(j+1) + poly(j)
               tmp(j)   = tmp(j)   + poly(j)*d
            enddo
            deg = deg + 1
            poly(0:deg) = tmp(0:deg)
         enddo
      end subroutine mult
   end subroutine mom1d_orders


   double precision function mom1d(l1, l2, n, a, b, xa, xb, xh) result(val)
      integer, intent(in) :: l1, l2, n
      double precision, intent(in) :: a, b, xa, xb, xh
      double precision :: pexp, xp, poly(0:l1+l2+n), tmp(0:l1+l2+n)
      integer :: deg, k

      pexp = a + b
      xp = (a*xa + b*xb)/pexp
      poly = 0.0d0
      poly(0) = 1.0d0
      deg = 0
      call mult(l1, xp - xa)
      call mult(l2, xp - xb)
      call mult(n,  xp - xh)
      val = 0.0d0
      do k = 0, deg, 2
         val = val + poly(k) * gmom(k, pexp)
      enddo
   contains
      subroutine mult(l, d)
         integer, intent(in) :: l
         double precision, intent(in) :: d
         integer :: i, j
         do i = 1, l
            tmp(0:deg+1) = 0.0d0
            do j = 0, deg
               tmp(j+1) = tmp(j+1) + poly(j)
               tmp(j)   = tmp(j)   + poly(j)*d
            enddo
            deg = deg + 1
            poly(0:deg) = tmp(0:deg)
         enddo
      end subroutine mult
   end function mom1d


   ! int t^k exp(-p t^2) dt, k even
   double precision function gmom(k, p) result(g)
      integer, intent(in) :: k
      double precision, intent(in) :: p
      integer :: i
      g = sqrt(3.14159265358979324d0/p)
      do i = 1, k/2
         g = g * dble(2*i-1) / (2.0d0*p)
      enddo
   end function gmom


   double precision function fact(n) result(f)
      integer, intent(in) :: n
      integer :: i
      f = 1.0d0
      do i = 2, n
         f = f * dble(i)
      enddo
   end function fact


   subroutine env_int(name, v)
      character(len=*), intent(in) :: name
      integer, intent(inout) :: v
      character(len=32) :: s
      integer :: stat, ios, tmp
      call get_environment_variable(name, s, status=stat)
      if (stat /= 0) return
      read(s,*,iostat=ios) tmp
      if (ios == 0) v = tmp
   end subroutine env_int


   subroutine env_real(name, v)
      character(len=*), intent(in) :: name
      double precision, intent(inout) :: v
      character(len=32) :: s
      integer :: stat, ios
      double precision :: tmp
      call get_environment_variable(name, s, status=stat)
      if (stat /= 0) return
      read(s,*,iostat=ios) tmp
      if (ios == 0) v = tmp
   end subroutine env_real

end module quick_cfmm_module
