#include "util.fh"
!
!       mat_diag.f90
!
!       Architecture agnostic wrapper for generalized
!       eigen-decompisition via LAPACK-style interface.
!
!       Created by Vikrant Tripathy on 01/16/26.
!
!-----------------------------------------------------------

! MAT_DIAG(A, LDA, N, eval, evec)
!
! LDA is the leading dimension of A and evec, N the order of the problem.
! LDA >= N lets a caller pass the leading N x N block of a larger array
! directly -- one fragment's block of ODCSub(NNMax,NNMax,np), for instance --
! instead of first copying it into an N x N staging buffer.
!
! This replaced an (N, M) pair that was only ever called with N == M, so
! every existing call site reads the same either way: MAT_DIAG(X, d, d, ...)
! now means LDA = d, N = d, which is what it did before.
!
! evec shares A's leading dimension rather than taking its own. That matches
! LAPACK, where the eigenvectors come back in the matrix that was passed in,
! and keeps the interface to one dimension argument. A caller wanting a
! compact N x N evec out of an LDA-strided A has to copy it itself.
subroutine MAT_DIAG(A, LDA, N, eval, evec)
#if defined(HIP) || defined(HIP_MPIV)
#if defined(WITH_MAGMA)
     use quick_magma_module, only: magmaDIAG
#elif defined(WITH_ROCSOLVER)
     use quick_rocsolver_module, only: rocDIAG
#endif
#endif
    use iso_fortran_env, only: error_unit
    use quick_exception_module, only: RaiseException
    implicit none

    integer, intent(in) :: LDA, N
    double precision, intent(in) :: A(LDA,*)
    double precision, intent(out) :: eval(N)
    double precision, intent(out) :: evec(LDA,*)

    integer :: IERROR, ierr
    logical :: isopen
#if (defined(HIP) || defined(HIP_MPIV)) && (defined(WITH_MAGMA) || defined(WITH_ROCSOLVER))
    ! Staging buffer for the MAGMA / rocSOLVER backends, which still take a
    ! compact N x N matrix. See the comment at their call below.
    double precision, allocatable :: Apack(:,:), Vpack(:,:)
#endif

    ! Every backend below returns an error flag, but this wrapper used to
    ! declare IERROR purely as a scratch variable and discard it. A failed
    ! eigensolve returns meaningless eigenvalues, and an SCF built on top of
    ! them does not blow up -- it converges smoothly onto a wrong answer, which
    ! is far harder to notice than a crash. Treat any non-zero flag as fatal.
    IERROR = 0

#if defined(HIP) || defined(HIP_MPIV)
#if defined(WITH_MAGMA) || defined(WITH_ROCSOLVER)
    ! These two still take a compact N x N matrix, so when LDA > N the block
    ! is packed here and the result unpacked afterwards. Deliberately NOT
    ! pushed into the backends: neither MAGMA nor rocSOLVER can be built or
    ! run in the environment this change was made in, and a blind edit to
    ! their device transfers is a worse trade than one host-side copy on a
    ! path that is already copying to the device. The CUDA and CPU backends
    ! below honour LDA directly, so nothing is copied there.
    if (LDA == N) then
#if defined(WITH_MAGMA)
       call magmaDIAG(A, N, N, eval, evec, IERROR)
#else
       call rocDIAG(A, N, N, eval, evec, IERROR)
#endif
    else
       allocate(Apack(N,N), Vpack(N,N))
       Apack(1:N,1:N) = A(1:N,1:N)
#if defined(WITH_MAGMA)
       call magmaDIAG(Apack, N, N, eval, Vpack, IERROR)
#else
       call rocDIAG(Apack, N, N, eval, Vpack, IERROR)
#endif
       evec(1:N,1:N) = Vpack(1:N,1:N)
       deallocate(Apack, Vpack)
    endif
#else
    ! CPU fallback for older HIP versions with poor rocSOLVER performance
    call CPU_DIAG(A, LDA, N, eval, evec, IERROR)
#endif
#elif defined(CUDA) || defined(CUDA_MPIV)
    ! CUDA_DIAG reports cuSOLVER's devInfo, which is the ONLY way a
    ! cusolverDnDsyevd non-convergence becomes visible: the routine still
    ! returns CUSOLVER_STATUS_SUCCESS in that case. See quick_cusolver.c.
    call CUDA_DIAG(A, LDA, N, eval, evec, IERROR)
#else
    ! CPU-based diagonalization via LAPACK-style libraries (bundled or external)
    call CPU_DIAG(A, LDA, N, eval, evec, IERROR)
#endif

    if (IERROR /= 0) then
       write(error_unit,'("MAT_DIAG: eigensolver FAILED, info = ",i0, &
             & ", matrix dimension = ",i0)') IERROR, N
       write(error_unit,'("MAT_DIAG: the returned eigenvalues and eigenvectors are NOT valid.")')
       flush(error_unit)

       inquire(unit=OUTFILEHANDLE, opened=isopen)
       if (isopen) then
          write(OUTFILEHANDLE,'(" MAT_DIAG: eigensolver FAILED, info = ",i0, &
                & ", matrix dimension = ",i0)') IERROR, N
          write(OUTFILEHANDLE,'(" MAT_DIAG: the returned eigenvalues and eigenvectors are NOT valid.")')
       endif

       ierr = 49
       call RaiseException(ierr)
    endif

end subroutine MAT_DIAG
