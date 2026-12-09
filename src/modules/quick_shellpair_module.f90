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
! quick_shellpair_module                                              !
!                                                                     !
! The list of significant shell pairs: every pair (I,J), I <= J, whose !
! Schwarz bound Q_IJ = max sqrt((ij|ij)) over the pair's AOs can make  !
! any two-electron integral exceed the integral cutoff at some point  !
! of the SCF. It replaces the dense Ycutoff(nshell,nshell) table: the  !
! number of such pairs grows linearly with the system, nshell^2 does   !
! not.                                                                 !
!                                                                     !
! Pairs are stored sorted by Q, largest first, so a loop over ket      !
! pairs can stop at the first pair whose bound is too small.           !
!                                                                     !
! Each pair also carries its primitive-pair data, the per-pair         !
! replacement for the dense Apri, Kpri, Ppri, cutprim (jbasis^2) and   !
! Xcoeff (jbasis^2 x 16) tables. For pair p with shells I = ish(p),    !
! J = jsh(p), primitive ips of I and jps of J:                         !
!                                                                     !
!   q = poff(p) + (jps-1)*kprim(I) + ips          (prim_index)          !
!   Apri(q), Kpri(q), cutprim(q), Ppri(1:3,q)                          !
!                                                                     !
! and for angular slots it1 of I, it2 of J (Qstart..Qfinal):           !
!                                                                     !
!   Xcoeff(xoff(p) + ((it2-Qstart(J))*ni + (it1-Qstart(I)))*np + ...)  !
!                                                  (x_index)            !
!                                                                     !
! with ni = Qfinal(I)-Qstart(I)+1 and np = kprim(I)*kprim(J): only the !
! slots a pair actually has are stored (1 for s-s, 4 for sp-sp),       !
! not the dense table's 16.                                           !
!                                                                     !
! Built by build_shell_pair_list (quick_cutoff_module).                !
!---------------------------------------------------------------------!
module quick_shellpair_module

   use iso_fortran_env, only: int64

   implicit none
   private

   public :: shell_pair_list, quick_spl, free_shell_pair_list, prim_index, x_index
   public :: spl_active, spl_pij, spl_pkl

   type :: shell_pair_list
      integer :: npair = 0
      double precision :: tau = 0.0d0       ! pairs with Q <= tau were dropped
      double precision :: qmax = 0.0d0      ! largest Q of any pair (a diagonal one)
      double precision :: rext = 0.0d0      ! distance cutoff factor used for candidates
      integer, allocatable :: ish(:), jsh(:)        ! (npair) the two shells, ish <= jsh
      double precision, allocatable :: q(:)         ! (npair) Schwarz bound, descending

      ! primitive-pair data, see the module header for the layout
      integer(int64) :: nprim = 0                   ! primitive pairs stored
      integer(int64) :: nx = 0                      ! Xcoeff values stored
      integer(int64), allocatable :: poff(:)        ! (npair) offset into Apri/Kpri/Ppri/cutprim
      integer(int64), allocatable :: xoff(:)        ! (npair) offset into Xcoeff
      integer, allocatable :: ni(:), nj(:)          ! (npair) angular slots of I and J
      double precision, allocatable :: Apri(:), Kpri(:), cutprim(:)
      double precision, allocatable :: Ppri(:,:)    ! (3, nprim)
      double precision, allocatable :: Xcoeff(:)    ! (nx)
   end type shell_pair_list

   type(shell_pair_list), save :: quick_spl

   ! Set by the pair-list ERI driver around each call of cshell/oshell:
   ! when spl_active, those routines read the primitive-pair data of
   ! pairs spl_pij (bra) and spl_pkl (ket) from quick_spl instead of the
   ! dense tables.
   logical, save :: spl_active = .false.
   integer, save :: spl_pij = 0, spl_pkl = 0

contains

   ! index of primitive pair (ips of I, jps of J) of pair p, I = ish(p)
   pure integer(int64) function prim_index(spl, p, ips, jps, kprim_i) result(q)
      type(shell_pair_list), intent(in) :: spl
      integer, intent(in) :: p, ips, jps, kprim_i
      q = spl%poff(p) + int(jps-1,int64)*kprim_i + ips
   end function prim_index


   ! index into Xcoeff of primitive pair (ips, jps) and angular slots
   ! (it1 - Qstart(I), it2 - Qstart(J)), both counted from 0
   pure integer(int64) function x_index(spl, p, ips, jps, kprim_i, kprim_j, i1, i2) result(x)
      type(shell_pair_list), intent(in) :: spl
      integer, intent(in) :: p, ips, jps, kprim_i, kprim_j, i1, i2
      x = spl%xoff(p) + int(i2*spl%ni(p) + i1, int64) * int(kprim_i*kprim_j, int64) &
          + int(jps-1,int64)*kprim_i + ips
   end function x_index


   subroutine free_shell_pair_list(spl)
      type(shell_pair_list), intent(inout) :: spl
      if (allocated(spl%ish))     deallocate(spl%ish)
      if (allocated(spl%jsh))     deallocate(spl%jsh)
      if (allocated(spl%q))       deallocate(spl%q)
      if (allocated(spl%poff))    deallocate(spl%poff)
      if (allocated(spl%xoff))    deallocate(spl%xoff)
      if (allocated(spl%ni))      deallocate(spl%ni)
      if (allocated(spl%nj))      deallocate(spl%nj)
      if (allocated(spl%Apri))    deallocate(spl%Apri)
      if (allocated(spl%Kpri))    deallocate(spl%Kpri)
      if (allocated(spl%cutprim)) deallocate(spl%cutprim)
      if (allocated(spl%Ppri))    deallocate(spl%Ppri)
      if (allocated(spl%Xcoeff))  deallocate(spl%Xcoeff)
      spl%npair = 0
      spl%nprim = 0
      spl%nx = 0
      spl%tau = 0.0d0
      spl%qmax = 0.0d0
      spl%rext = 0.0d0
   end subroutine free_shell_pair_list

end module quick_shellpair_module
