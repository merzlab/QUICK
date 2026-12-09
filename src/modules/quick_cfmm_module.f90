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
! the master rank only. The AO-pair moments are stored when they fit   !
! in CFMM_MEM (MB, default 2000), else recomputed when needed, so that !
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

   ! AO-pair moments: stored (master only) when they fit in the memory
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
   ! A box is used as a whole only when it is clearly far: distance >
   ! wsbox (ext(A) + nreff(n)). With wsbox = ws the box expansion only
   ! just converges and is much less accurate than the atom terms.
   ! (Ala)40 strand, L = 10, energy vs plain DnC: wsbox 2: -4.1e-5 Ha,
   ! wsbox 3: -2.4e-7 Ha, direct atom sum: -7e-8 Ha.
   double precision, save :: cfmm_wsbox = 3.0d0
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
      double precision :: r
      double precision, allocatable :: mtmp(:)
      integer :: ksafe_i, tree_i, store_i, sph_i, nc_p

      if (cfmm_ready) return
      call env_int('QUICK_CFMM_L', cfmm_lmax)
      ! the input keyword CFMM_L=n takes precedence over the environment
      if (quick_method%cfmm_l >= 0) cfmm_lmax = quick_method%cfmm_l
      call env_real('QUICK_CFMM_WS', cfmm_ws)
      call env_real('QUICK_CFMM_EPS', cfmm_eps)
      call env_real('QUICK_CFMM_WSBOX', cfmm_wsbox)
      ksafe_i = 1
      call env_int('QUICK_CFMM_KSAFE', ksafe_i)
      cfmm_ksafe = (ksafe_i /= 0)
      tree_i = 1
      call env_int('QUICK_CFMM_TREE', tree_i)
      cfmm_tree = (tree_i /= 0)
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
      allocate(ext(natom), mtmp(ncomp))
      ext = 0.0d0
      s_check = 0.0d0
      s_max = 0.0d0
      do p = 1, quick_spl%npair
         a = cfmm_home(p)
         do b = 1, nb(p)
            nu = bfirst(p) + b - 1
            do iao = 1, na(p)
               mu = afirst(p) + iao - 1
               call ao_pair_moments(mu, nu, xyz(:,a), mtmp, r)
               ext(a) = max(ext(a), r)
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
      call build_tree()
      allocate(cfmm_mark(natom))
      cfmm_mark = .false.
      cfmm_marked = 0
      call build_interaction_lists()

      ! which pairs this rank needs: home atom its own and with far partners
#ifdef MPIV
      if (bMPI) then
         cf_nrank = quick_comm_size
         cf_rank = quick_comm_rank
      endif
#endif
      allocate(loff(quick_spl%npair))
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
               ncent(3,cap), nreff(cap), nhalf(cap), atom_leaf(natom), stack(cap), &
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
         do k = nfirst(n), nlast(n)
            i = tperm(k)
            nreff(n) = max(nreff(n), sqrt(sum((xyz(:,i) - ncent(:,n))**2)) + ext(i))
         enddo
      enddo
      deallocate(stack, buf, octof, nhalf)
   end subroutine build_tree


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
                   sqrt(sum((xyz(:,a) - ncent(:,n))**2)) > cfmm_wsbox*(ext(a) + nreff(n))) then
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
   ! so only per-atom multipoles are held. Called by the master only.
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
      integer :: p, a, b, ia, ib, mu, nu, nc, n, k, ierr, ns, nq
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
      allocate(q(nc,natom), v(nc,natom), mbuf(ncomp, maxval(na)*maxval(nb)))

      ! atom multipoles Q from this rank's pairs (home atom its own, with far
      ! partners); the ranks' parts are summed, every rank needs all of Q
      q = 0.0d0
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
               else
                  q(1:nc,b) = q(1:nc,b) + f * dense(mu,nu) * mbuf(1:nc,(ib-1)*na(p)+ia)
               endif
            enddo
         enddo
      enddo
#ifdef MPIV
      if (cf_nrank > 1) then
         allocate(qsum(nq,natom))
         call MPI_ALLREDUCE(q(1:nq,:), qsum, nq*natom, MPI_DOUBLE_PRECISION, MPI_SUM, quick_comm, ierr)
         q(1:nq,:) = qsum
         deallocate(qsum)
      endif
#endif
      ! spherical atom multipoles back to a Cartesian representative (same
      ! contraction with every 1/R term), for the tree and the interactions
      if (sph) then
         allocate(qsum(ns,1))
         do b = 1, natom
            qsum(1:ns,1) = q(1:ns,b)
            call sph_to_cart(qsum(:,1), q(:,b), lt)
         enddo
         deallocate(qsum)
      endif

      ! box multipoles (tree), then the potential at this rank's atoms from
      ! the interaction lists built at setup
      v = 0.0d0
      if (cfmm_tree) then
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
               call add_interaction(xyz(:,a) - ncent(:,n), qn(:,n), lt, nc, v(:,a))
            else
               call add_interaction(xyz(:,a) - xyz(:,-n), q(:,-n), lt, nc, v(:,a))
            endif
         enddo
      enddo
      if (allocated(qn)) deallocate(qn)

      ! J(far) for this rank's pairs (summed over ranks with the Fock matrix)
      addmode = .false.
      if (present(add)) addmode = add
      if (.not. addmode) jfar = 0.0d0
      ! spherical: the potential's Taylor coefficients V/a! in the same basis
      if (sph) then
         allocate(vs(ns,natom))
         do a = 1, natom
            if (mod(a-1, cf_nrank) /= cf_rank) cycle
            call cart_to_sph(v(1:nc,a)*cfac(1:nc), vs(:,a), lt)
         enddo
      endif
      do p = 1, quick_spl%npair
         if (loff(p) < 0) cycle
         a = cfmm_home(p)
         if (.not. stored) call shell_pair_moments(p, xyz(:,a), mbuf)
         do ib = 1, nb(p)
            nu = bfirst(p) + ib - 1
            do ia = 1, na(p)
               mu = afirst(p) + ia - 1
               if (sph) then
                  o = loff(p) + (ib-1)*na(p) + ia
                  val = sum(mom(1:ns,o) * vs(1:ns,a))
               else if (stored) then
                  o = loff(p) + (ib-1)*na(p) + ia
                  val = sum(mom(1:nc,o) * v(1:nc,a) * cfac(1:nc))
               else
                  val = sum(mbuf(1:nc,(ib-1)*na(p)+ia) * v(1:nc,a) * cfac(1:nc))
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
   end subroutine cfmm_jfar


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
   subroutine ao_pair_moments(mu, nu, h, m, rext)
      use quick_basis_module, only: quick_basis, aexp, dcoeff, itype, ncontract
      use quick_molspec_module, only: xyz
      integer, intent(in) :: mu, nu
      double precision, intent(in) :: h(3)
      double precision, intent(out) :: m(:)
      double precision, intent(out) :: rext

      integer :: i, j, c, d
      double precision :: a, b, pexp, pc(3), ra(3), rb(3), w, m1(0:cfmm_lmax,3), kab, g

      ra = xyz(:,quick_basis%ncenter(mu))
      rb = xyz(:,quick_basis%ncenter(nu))
      m = 0.0d0
      rext = 0.0d0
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
