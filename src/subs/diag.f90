#include "util.fh"

  !---------------------------------------------------------------------!
  ! Written by Chi Jin on 02/16/2021                                    !
  !                                                                     !
  ! Copyright (C) 2020-2021 Merz lab                                    !
  ! Copyright (C) 2020-2021 Götz lab                                    !
  !                                                                     !
  ! This Source Code Form is subject to the terms of the Mozilla Public !
  ! License, v. 2.0. If a copy of the MPL was not distributed with this !
  ! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
  !_____________________________________________________________________!

  !---------------------------------------------------------------------!
  ! This source file contains methods required for MKL or OPENBLAS      !
  ! installation. The subroutine provides an alternative diagonalizer   !
  ! as a wrapper of the dsyev function built in MKL and OPENBLAS.       !
  !                                                                     !
  !---------------------------------------------------------------------!

! LDA is the leading dimension of A and EVEC, N the order of the problem
! actually solved. LDA >= N lets a caller hand over the leading N x N block of
! a larger array -- a single fragment's block of ODCSub(NNMax,NNMax,np), say --
! without first packing it into an N x N staging buffer. dsyevd takes LDA
! natively, so the only change here is that the copy into EVEC is of the
! leading block rather than the whole array.
SUBROUTINE CPU_DIAG(A, LDA, N, EVAL, EVEC, IERROR)
  implicit none

  integer, intent(in) :: LDA, N
  integer, intent(out) :: IERROR
  double precision, intent(in) :: A(LDA,*)
  double precision, intent(out) :: EVEC(LDA,*)
  double precision, intent(out) :: EVAL(N)

  integer :: LWMAX, LWORK, LIWORK
  integer, allocatable, dimension(:) :: IWORK
  double precision, allocatable, dimension(:):: WORK

  LWMAX = 1+2*N+6*N**2
  ! dsyevd overwrites its matrix with the eigenvectors, so the input has to be
  ! copied regardless of LDA. Only the leading N x N block is touched; any
  ! padding rows and columns of EVEC are left alone, which is what a caller
  ! passing a sub-block of a bigger array expects.
  EVEC(1:N,1:N) = A(1:N,1:N)

  ! IERROR is an intent(out) error flag and MAT_DIAG now treats a non-zero
  ! value as fatal, so it must be defined on every path out of here -- the
  ! N == 1 shortcut below returns without ever reaching dsyevd.
  IERROR = 0

  ! Taken before the work arrays are allocated: the shortcut needs neither,
  ! and returning from between the allocate and the deallocate leaked them.
  if(N == 1)then
     EVAL(1) = A(1,1)
     EVEC(1,1) = 1.0D0
     RETURN
  endif

  allocate(IWORK(LWMAX))
  allocate(WORK(LWMAX))

  ! Query the optimal workspace
  LWORK = -1
  LIWORK = -1
  call dsyevd('Vectors', 'Upper', N, EVEC, LDA, EVAL, WORK, LWORK, &
          IWORK, LIWORK, IERROR)
  LWORK = min(LWMAX, int(WORK(1)))
  LIWORK = min(LWMAX, IWORK(1))

  ! Solve eigenproblem
  call dsyevd('Vectors', 'Upper', N, EVEC, LDA, EVAL, WORK, LWORK, &
          IWORK, LIWORK, IERROR)

  deallocate(IWORK)
  deallocate(WORK)

  RETURN
end SUBROUTINE CPU_DIAG
