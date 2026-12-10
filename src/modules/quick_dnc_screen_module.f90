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
! quick_dnc_screen_module                                             !
!                                                                     !
! Integral screening data for the divide-and-conquer pair-list Fock   !
! build without the two nshell x nshell tables:                       !
!                                                                     !
!   cutmatrix(I,J)  max |P| over the functions of shells I and J,      !
!                   rebuilt every SCF cycle                            !
!   dcconnect(I,J)  1 if the atoms of shells I and J share a subsystem !
!                                                                     !
! The DnC density is exactly zero outside its pattern (core-core and  !
! core-buffer atom pairs), so cutmatrix is zero outside it; here it is !
! stored per shell pair inside the density-pattern blocks only, and   !
! recomputed from those blocks each cycle. dcconnect is the Fock      !
! pattern (every atom pair inside a subsystem). Both are O(N).        !
!                                                                     !
! The ERI driver needs, for a quartet (IJ|KL), the values for (IJ),   !
! (KL) and the four cross pairs (IK), (IL), (JK), (JL). (IJ) and (KL) !
! come from per-pair arrays; for the cross pairs the pattern rows of   !
! the bra pair's two atoms are spread into per-atom index arrays once  !
! per bra pair (scr_set_bra), so each lookup is O(1).                  !
!                                                                     !
! The first update checks that the starting density has no element   !
! outside the pattern; otherwise this screening would differ from the  !
! dense one, and the run stops.                                        !
!---------------------------------------------------------------------!
module quick_dnc_screen_module

   use iso_fortran_env, only: int64
   use quick_dnc_pattern_module, only: dnc_patterns_setup, dnc_pattern_find, patP, patF

   implicit none
   private

   public :: scr_on, scr_ready, scr_setup, scr_update, scr_check
   public :: scr_dmax, scr_dpair, scr_conn, scr_set_bra, scr_clear_bra, scr_d, scr_c
   public :: screen_check_on, scr_report
   ! QUICK_SCREEN_STATS: counters of the pair-list loop (per Fock build)
   public :: scr_stats, scr_n_visit, scr_n_schwarz, scr_n_comp, scr_n_jonly, scr_n_konly, scr_n_both

   logical, save :: scr_on = .false.
   logical, save :: scr_stats = .false.
   integer(int64), save :: scr_n_visit = 0, scr_n_schwarz = 0, scr_n_comp = 0
   integer(int64), save :: scr_n_jonly = 0, scr_n_konly = 0, scr_n_both = 0
   logical, save :: scr_ready = .false.
   logical, save :: checked_start = .false.

   integer(int64), allocatable, save :: dblk_off(:)     ! (patP%nblk)
   double precision, allocatable, save :: dval(:)       ! shell-pair max |P| per block
   double precision, save :: scr_dmax = 0.0d0
   double precision, allocatable, save :: scr_dpair(:)  ! (npair) value for the pair itself
   logical, allocatable, save :: scr_conn(:)            ! (npair) Fock-pattern pair
   integer, allocatable, save :: shs(:), shf(:)          ! shells of each atom
   integer, allocatable, save :: rowP(:,:)               ! (natom,2) patP block of (slot atom, atom)
   logical, allocatable, save :: rowF(:,:)               ! (natom,2) patF membership
   integer, save :: rowatom(2) = 0

contains

   subroutine scr_setup()
      use quick_basis_module, only: quick_basis
      use quick_shellpair_module, only: quick_spl
      use quick_molspec_module, only: natom
      use quick_divcon_module, only: kshells, kshellf
      integer :: a, b, k, p
      integer(int64) :: n

      if (scr_ready) return
      call dnc_patterns_setup()
      allocate(shs(natom), shf(natom))
      shs = kshells(1:natom)
      shf = kshellf(1:natom)

      allocate(dblk_off(patP%nblk))
      n = 0
      do a = 1, patP%natom
         do k = patP%row_ptr(a), patP%row_ptr(a+1)-1
            b = patP%col_atom(k)
            dblk_off(k) = n
            n = n + int(shf(a)-shs(a)+1, int64) * int(shf(b)-shs(b)+1, int64)
         enddo
      enddo
      allocate(dval(max(n,1_int64)))
      dval = 0.0d0

      allocate(scr_dpair(quick_spl%npair), scr_conn(quick_spl%npair))
      do p = 1, quick_spl%npair
         scr_conn(p) = dnc_pattern_find(patF, quick_basis%katom(quick_spl%ish(p)), &
                                 quick_basis%katom(quick_spl%jsh(p))) > 0
      enddo
      scr_dpair = 0.0d0

      allocate(rowP(natom,2), rowF(natom,2))
      rowP = 0
      rowF = .false.
      rowatom = 0
      scr_ready = .true.
   end subroutine scr_setup


   !------------------------------------------------------------------
   ! Shell-pair density maxima from the density blocks, as the dense
   ! cshell_dnscreen / oshell_dnscreen define them.
   !------------------------------------------------------------------
   subroutine scr_update(dense, denseb)
      use quick_basis_module, only: quick_basis
      use quick_shellpair_module, only: quick_spl
      double precision, intent(in) :: dense(:,:)
      double precision, intent(in), optional :: denseb(:,:)
      integer :: a, b, k, i, j, mu, nu, nsa, mu1, mu2, nu1, nu2, p
      integer(int64) :: o
      double precision :: d

      if (.not. checked_start) then
         call check_outside(dense)
         if (present(denseb)) call check_outside(denseb)
         checked_start = .true.
      endif

      scr_dmax = 0.0d0
      do a = 1, patP%natom
         nsa = shf(a) - shs(a) + 1
         do k = patP%row_ptr(a), patP%row_ptr(a+1)-1
            b = patP%col_atom(k)
            do j = shs(b), shf(b)
               nu1 = quick_basis%ksumtype(j) + quick_basis%Qsbasis(j, quick_basis%Qstart(j))
               nu2 = quick_basis%ksumtype(j) + quick_basis%Qfbasis(j, quick_basis%Qfinal(j))
               do i = shs(a), shf(a)
                  mu1 = quick_basis%ksumtype(i) + quick_basis%Qsbasis(i, quick_basis%Qstart(i))
                  mu2 = quick_basis%ksumtype(i) + quick_basis%Qfbasis(i, quick_basis%Qfinal(i))
                  d = 0.0d0
                  do mu = mu1, mu2
                     do nu = nu1, nu2
                        if (present(denseb)) then
                           d = max(d, abs(dense(nu,mu) + denseb(nu,mu)), abs(dense(nu,mu)), abs(denseb(nu,mu)))
                        else
                           d = max(d, abs(dense(nu,mu)))
                        endif
                     enddo
                  enddo
                  o = dblk_off(k) + int(j - shs(b), int64)*nsa + (i - shs(a)) + 1
                  dval(o) = d
                  scr_dmax = max(scr_dmax, d)
               enddo
            enddo
         enddo
      enddo

      do p = 1, quick_spl%npair
         scr_dpair(p) = lookup(quick_spl%ish(p), quick_spl%jsh(p))
      enddo
   end subroutine scr_update


   ! max |P| between shells x and y via a block search (setup/check use)
   double precision function lookup(x, y) result(v)
      use quick_basis_module, only: quick_basis
      integer, intent(in) :: x, y
      integer :: a, b, k
      a = quick_basis%katom(x)
      b = quick_basis%katom(y)
      k = dnc_pattern_find(patP, a, b)
      if (k == 0) then
         v = 0.0d0
      else
         v = dval(dblk_off(k) + int(y - shs(b), int64)*(shf(a)-shs(a)+1) + (x - shs(a)) + 1)
      endif
   end function lookup


   subroutine check_outside(dense)
      use quick_files_module, only: iOutFile
      double precision, intent(in) :: dense(:,:)
      integer :: mu, nu
      double precision :: pmax
      pmax = 0.0d0
      do nu = 1, size(dense,2)
         do mu = 1, size(dense,1)
            if (dnc_pattern_find(patP, patP%ao_atom(mu), patP%ao_atom(nu)) == 0) &
               pmax = max(pmax, abs(dense(mu,nu)))
         enddo
      enddo
      if (pmax > 0.0d0) then
         write(iOutFile,'(" DnC pair screening: the starting density has elements outside the DnC", &
              &" density pattern (max |P| = ",es10.3,"). Rerun with QUICK_SCREEN_OLD=1.")') pmax
         call PrtErr(iOutFile, 'DnC pair screening: starting density outside the density pattern')
         call quick_exit(iOutFile, 1)
      endif
   end subroutine check_outside


   ! Spread the pattern rows of the bra pair's atoms into rowP/rowF.
   subroutine scr_set_bra(a1, a2)
      integer, intent(in) :: a1, a2
      call set_slot(1, a1)
      call set_slot(2, a2)
   end subroutine scr_set_bra


   subroutine set_slot(s, a)
      integer, intent(in) :: s, a
      integer :: k
      if (rowatom(s) == a) return
      call clear_slot(s)
      do k = patP%row_ptr(a), patP%row_ptr(a+1)-1
         rowP(patP%col_atom(k), s) = k
      enddo
      do k = patF%row_ptr(a), patF%row_ptr(a+1)-1
         rowF(patF%col_atom(k), s) = .true.
      enddo
      rowatom(s) = a
   end subroutine set_slot


   subroutine clear_slot(s)
      integer, intent(in) :: s
      integer :: k, a
      a = rowatom(s)
      if (a == 0) return
      do k = patP%row_ptr(a), patP%row_ptr(a+1)-1
         rowP(patP%col_atom(k), s) = 0
      enddo
      do k = patF%row_ptr(a), patF%row_ptr(a+1)-1
         rowF(patF%col_atom(k), s) = .false.
      enddo
      rowatom(s) = 0
   end subroutine clear_slot


   subroutine scr_clear_bra()
      call clear_slot(1)
      call clear_slot(2)
   end subroutine scr_clear_bra


   ! max |P| between shell x (on the slot's atom) and shell y
   double precision function scr_d(s, x, y) result(v)
      use quick_basis_module, only: quick_basis
      integer, intent(in) :: s, x, y
      integer :: a, b, k
      b = quick_basis%katom(y)
      k = rowP(b, s)
      if (k == 0) then
         v = 0.0d0
      else
         a = rowatom(s)
         v = dval(dblk_off(k) + int(y - shs(b), int64)*(shf(a)-shs(a)+1) + (x - shs(a)) + 1)
      endif
   end function scr_d


   ! whether the slot's atom and the atom of shell y share a subsystem
   logical function scr_c(s, y) result(c)
      use quick_basis_module, only: quick_basis
      integer, intent(in) :: s, y
      c = rowF(quick_basis%katom(y), s)
   end function scr_c


   !------------------------------------------------------------------
   ! QUICK_SCREEN_CHECK: compare with the dense tables, every shell pair.
   !------------------------------------------------------------------
   subroutine scr_check(io)
      use quick_basis_module, only: quick_basis, jshell, cutmatrix
      use quick_divcon_module, only: dcconnect
      integer, intent(in) :: io
      integer :: i, j, nbad
      double precision :: dd
      dd = 0.0d0
      nbad = 0
      do j = 1, jshell
         do i = 1, jshell
            dd = max(dd, abs(lookup(i, j) - cutmatrix(i, j)))
            if ((dnc_pattern_find(patF, quick_basis%katom(i), quick_basis%katom(j)) > 0) &
                .neqv. (dcconnect(i, j) == 1)) nbad = nbad + 1
         enddo
      enddo
      write(io,'(" PAIR SCREENING CHECK: max |dmax(pattern) - cutmatrix| = ",es10.3, &
           &", shell pairs where the Fock pattern and dcconnect disagree = ",i0, &
           &", max cutmatrix = ",es10.3)') dd, nbad, maxval(cutmatrix)
   end subroutine scr_check

   subroutine scr_report(io)
      use quick_basis_module, only: jshell, cutmatrix
      use quick_divcon_module, only: dcconnect
      integer, intent(in) :: io
      write(io,'(" DnC PAIR SCREENING: on the DnC patterns, ",i0," shell-pair density values (",f0.3, &
           &" MB); dense tables allocated: cutmatrix ",a,", dcconnect ",a," (",f0.3," MB together if dense)")') &
           size(dval), 8.0d0*size(dval)/1.0d6, trim(merge('yes','no ',allocated(cutmatrix))), &
           trim(merge('yes','no ',allocated(dcconnect))), 12.0d0*dble(jshell)**2/1.0d6
   end subroutine scr_report


   ! QUICK_SCREEN_CHECK set in the environment
   logical function screen_check_on() result(on)
      integer :: stat
      call get_environment_variable('QUICK_SCREEN_CHECK', status=stat)
      on = (stat == 0 .or. stat == -1)
   end function screen_check_on

end module quick_dnc_screen_module
