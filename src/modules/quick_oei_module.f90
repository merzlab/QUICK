#include "util.fh"
!---------------------------------------------------------------------!
! Created by Madu Manathunga on 03/24/2021                            !
!                                                                     !
! Previous contributors: Yipu Miao, Xio He, Alessandro Genoni,        !
!                         Ken Ayers & Ed Brothers                     !
!                                                                     ! 
! Copyright (C) 2021-2022 Merz lab                                    !
! Copyright (C) 2021-2022 Götz lab                                    !
!                                                                     !
! This Source Code Form is subject to the terms of the Mozilla Public !
! License, v. 2.0. If a copy of the MPL was not distributed with this !
! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
!_____________________________________________________________________!

!---------------------------------------------------------------------!
! This module contains all one electron integral (oei) & oei gradient ! 
! code.                                                               !
!---------------------------------------------------------------------!

module quick_oei_module

  implicit none
  private

  public :: get1eEnergy, get1e, attrashellopt, ekinetic, kineticO, attrashell
  public :: bCalc1e

  logical :: bCalc1e = .false.

contains

#define OEI
#include "./include/attrashell.fh"
#undef OEI

  !------------------------------------------------
  ! get1eEnergy
  !------------------------------------------------
   subroutine get1eEnergy(deltaO)
      !------------------------------------------------
      ! This subroutine is to get 1e integral
      !------------------------------------------------
      use quick_calculated_module, only: quick_qm_struct
      use quick_method_module,only: quick_method
      use quick_timer_module, only:timer_begin, timer_end, timer_cumer
      use quick_basis_module, only: nbasis

      implicit none

      logical, intent(in) :: deltaO
      double precision :: sum2mat

     RECORD_TIME(timer_begin%tE)
  
     if(.not. deltaO) quick_qm_struct%E1e=0.0d0
     quick_qm_struct%E1e=quick_qm_struct%E1e+sum2mat(quick_qm_struct%dense,quick_qm_struct%oneElecO,nbasis)


     if (quick_method%unrst) then
       quick_qm_struct%E1e = quick_qm_struct%E1e+sum2mat(quick_qm_struct%denseb,quick_qm_struct%oneElecO,nbasis)
     endif

     quick_qm_struct%Eel=quick_qm_struct%E1e

     RECORD_TIME(timer_end%tE)
     timer_cumer%TE=timer_cumer%TE+timer_end%TE-timer_begin%TE
  
  end subroutine get1eEnergy

subroutine get1e(deltaO)
   use quick_basis_module, only: nbasis, jshell, quick_basis
   ! DEACTIVATED with the pair/distance boundary (see quick_mm_embed_module.f90):
   ! use quick_mm_embed_module, only: mm_pair_set_charges, mm_pair_restore_charges, mm_pair_begin
   use quick_timer_module, only: timer_begin, timer_end, timer_cumer
   use quick_calculated_module, only: quick_qm_struct
   use quick_method_module, only: quick_method
   use quick_files_module, only: iOutFile
#if defined(GPU) || defined(MPIV_GPU)
   ! For the compact per-fragment operator gather below. quick_divcon_module
   ! has no use statements of its own, so this introduces no cycle.
   use quick_divcon_module, only: GPUUseCompactO, GPUCompactOBuf, GPUFragOffset
#endif
#ifdef CEW
   use quick_cew_module, only : quick_cew, quick_cew_prescf
#endif
   use quick_mpi_module, only: master
#if defined(MPIV)
   use quick_basis_module, only: mpi_nbasis, mpi_nbasisn, mpi_jshell, mpi_jshelln
   use quick_mpi_module, only: bMPI, quick_comm_rank, MIN_1E_MPI_BASIS
   use mpi
#endif
   
   implicit none

   integer :: Ibas, IIsh, JJsh, i

   double precision :: temp2d(nbasis,nbasis)
   double precision :: trhc
   ! integer :: mmierr_oei              ! DEACTIVATED: MMEMBED charge-substitution guard
   logical, intent(in) :: deltaO

   !------------------------------------------------
   ! This subroutine is to obtain Hcore, and store it
   ! to oneElecO so we don't need to calculate it repeatly for
   ! every scf cycle
   !------------------------------------------------


#ifdef MPIV
   if ((.not.bMPI).or.(nbasis.le.MIN_1E_MPI_BASIS)) then
#endif

     if (master) then
       RECORD_TIME(timer_begin%T1e)
       if(bCalc1e) then

         !=================================================================
         ! Step 1. evaluate 1e integrals
         !-----------------------------------------------------------------
         ! The first part is kinetic part
         ! O(I,J) =  F(I,J) = "KE(I,J)" + IJ
         !-----------------------------------------------------------------
         RECORD_TIME(timer_begin%T1eT)
         do Ibas=1,nbasis
            call kineticO(Ibas)
         enddo
         RECORD_TIME(timer_end%T1eT)


         !-----------------------------------------------------------------
         ! The second part is attraction part
         !-----------------------------------------------------------------
         RECORD_TIME(timer_begin%T1eV)

#if defined(GPU)
         if(.not. quick_method%hasF) then
           call gpu_get_oei(quick_qm_struct%o)

           ! With the compact per-fragment operator, gpu_get_oei leaves the
           ! attraction term in that buffer instead of folding it into o: a
           ! basis pair shared by several fragments sits in each of their
           ! blocks with the same value, so it has to be read back by
           ! assignment rather than summed, which is what GatherCompactO does.
           !
           ! This has to happen here and not in the caller. The lines just
           ! below cache o as oneElecO, and every later SCF cycle restores
           ! Hcore from that cache rather than recomputing it, so an attraction
           ! term gathered any later would be missing from the operator for the
           ! whole run -- silently, since the result is simply a Fock matrix
           ! with no nuclear attraction.
           if (GPUUseCompactO) then
              call gpu_download_compact_o(GPUCompactOBuf)
              call GatherCompactO(GPUCompactOBuf, GPUFragOffset)
           endif
         else

           do IIsh=1,jshell
              do JJsh=IIsh,jshell
                 call attrashell(IIsh,JJsh)
              enddo
           enddo
         endif
#else
         ! DEACTIVATED: the per-shell-pair charge substitution that MMPAIR and
         ! the distance boundary needed. See the note in
         ! quick_mm_embed_module.f90 -- a pair-dependent one-electron
         ! Hamiltonian is not the Hamiltonian of any physical system; this was
         ! measured and confirmed not viable. MMSUBSYS is unaffected: it builds
         ! its per-fragment Hcore in src/dnc/mm_embed_hcore.f90, where every
         ! element of a block sees the same nuclei.
         !
         ! if (quick_method%mmembed .and. (quick_method%mmscope .eq. 2 .or. &
         !     quick_method%mmcutoff .gt. 0.0d0)) then
         !    ! MM charges are the resting state the per-pair flip assumes.
         !    call mm_pair_begin()
         !    do IIsh=1,jshell
         !       do JJsh=IIsh,jshell
         !          call mm_pair_set_charges(quick_basis%katom(IIsh), &
         !                                   quick_basis%katom(JJsh))
         !          call attrashell(IIsh,JJsh)
         !       enddo
         !    enddo
         !    mmierr_oei = 0
         !    call mm_pair_restore_charges(iOutFile, mmierr_oei)
         !    if (mmierr_oei /= 0) then
         !       call PrtErr(iOutFile,'The MMEMBED one-electron charge substitution did nothing.')
         !       call quick_exit(iOutFile,1)
         !    endif
         ! else
         do IIsh=1,jshell
            do JJsh=IIsh,jshell
               call attrashell(IIsh,JJsh)
            enddo
         enddo
         ! endif
#endif

         RECORD_TIME(timer_end%T1eV)

         timer_cumer%T1eT=timer_cumer%T1eT+timer_end%T1eT-timer_begin%T1eT
         timer_cumer%T1eV=timer_cumer%T1eV+timer_end%T1eV-timer_begin%T1eV

#ifdef CEW
         if ( quick_cew%use_cew ) then
            
            RECORD_TIME(timer_begin%Tcew)

            call quick_cew_prescf()

            RECORD_TIME(timer_end%Tcew)

            timer_cumer%Tcew=timer_cumer%Tcew+timer_end%Tcew-timer_begin%Tcew

         end if
#endif
         
         call copySym(quick_qm_struct%o,nbasis)

         quick_qm_struct%oneElecO(:,:) = quick_qm_struct%o(:,:)

         ! Hcore is kinetic energy plus nuclear attraction. The kinetic part is
         ! positive definite and the attraction is what makes a molecule bind,
         ! so the trace of the sum is negative for any real system -- strongly
         ! so, since the core functions sit deep. A non-negative trace means
         ! the attraction is absent or wrong, not that the molecule is unusual.
         !
         ! That is worth testing because the two halves are computed by
         ! different code on different hardware: the kinetic part always on the
         ! host, the attraction through gpu_get_oei on a GPU build and through
         ! attrashell otherwise. If the GPU path returns nothing, the operator
         ! silently becomes kinetic only -- positive definite, so every orbital
         ! energy comes out positive and the energy with it, which is a long way
         ! downstream from the cause.
         trhc = 0.0d0
         do i = 1, nbasis
            trhc = trhc + quick_qm_struct%oneElecO(i,i)
         enddo
         if (trhc .ge. 0.0d0) then
            call PrtWrn(iOutFile,'The one-electron matrix has a non-negative trace.')
            write(iOutFile,'("|          trace(Hcore) = ",es16.8," over ",i0," basis functions.")') &
                  trhc, nbasis
            write(iOutFile,'("|          Hcore is kinetic plus nuclear attraction, so this trace")')
            write(iOutFile,'("|          cannot be positive for a real molecule. The attraction")')
            write(iOutFile,'("|          term is missing or wrong; on a GPU build it comes from")')
            write(iOutFile,'("|          gpu_get_oei, on a CPU build from attrashell.")')
            write(iOutFile,'(a)')
            call flush(iOutFile)
         endif

         if (quick_method%debug) then
                write(iOutFile,*) "ONE ELECTRON MATRIX"
                write(iOutFile,'(" trace(Hcore) = ",es16.8)') trhc
                call PriSym(iOutFile,nbasis,quick_qm_struct%oneElecO,'f14.8')
         endif
         bCalc1e=.false.

       else
         if (.not. deltaO) quick_qm_struct%o(:,:)=quick_qm_struct%oneElecO(:,:)
       endif
       RECORD_TIME(timer_end%t1e)

       timer_cumer%T1e=timer_cumer%T1e+timer_end%T1e-timer_begin%T1e
       timer_cumer%TOp = timer_cumer%TOp+timer_end%T1e-timer_begin%T1e
       timer_cumer%TSCF = timer_cumer%TSCF+timer_end%T1e-timer_begin%T1e

     endif

     ! Cleared on EVERY rank, not just master. The MPI branch below already
     ! does this unconditionally; here it sat inside the if(master) above, so
     ! on the one configuration that routes every rank through this branch
     ! under MPI (nbasis <= MIN_1E_MPI_BASIS) every non-master rank kept
     ! bCalc1e true for the whole run. That was harmless while nothing read the
     ! flag per-rank -- the block it guards is master-only anyway -- but
     ! dnc_scf_operator.f90 now reads it to decide whether the GPU still has a
     ! consumer this cycle, and a flag meaning "first cycle" on one rank and
     ! "every cycle" on another cannot be used for that. Idempotent on master,
     ! which has already set it false.
     bCalc1e = .false.
#ifdef MPIV
   else
    RECORD_TIME(timer_begin%t1e)
    if(bCalc1e) then

      !------- MPI/ ALL NODES -------------------

      !=================================================================
      ! Step 1. evaluate 1e integrals
      ! This job is only done on master node since it won't cost much resource
      ! and parallel will even waste more than it saves
      !-----------------------------------------------------------------
      ! The first part is kinetic part
      ! O(I,J) =  F(I,J) = "KE(I,J)" + IJ
      !-----------------------------------------------------------------
      RECORD_TIME(timer_begin%T1eT)

      do i=1,mpi_nbasisn(quick_comm_rank)
         Ibas=mpi_nbasis(quick_comm_rank,i)
         call kineticO(Ibas)
      enddo
      RECORD_TIME(timer_end%T1eT)

      !-----------------------------------------------------------------
      ! The second part is attraction part
      !-----------------------------------------------------------------
      RECORD_TIME(timer_begin%T1eV)

#if defined(MPIV_GPU)
      if(.not. quick_method%hasF) then
        call gpu_get_oei(quick_qm_struct%o)

        ! Same as the serial branch above: with the compact per-fragment
        ! operator, gpu_get_oei leaves the attraction term in oCompact
        ! instead of folding it into o, so it has to be gathered back
        ! explicitly. This call was missing from this MPI-specific branch,
        ! which left quick_qm_struct%o kinetic-only (no nuclear attraction)
        ! for every MPI+GPU+compact-O run.
        if (GPUUseCompactO) then
           call gpu_download_compact_o(GPUCompactOBuf)
           call GatherCompactO(GPUCompactOBuf, GPUFragOffset)
        endif
      else
        do i=1,mpi_jshelln(quick_comm_rank)
           IIsh=mpi_jshell(quick_comm_rank,i)
           do JJsh=IIsh,jshell
              call attrashell(IIsh,JJsh)
           enddo
        enddo
      endif
#else
      do i=1,mpi_jshelln(quick_comm_rank)
         IIsh=mpi_jshell(quick_comm_rank,i)
         do JJsh=IIsh,jshell
            call attrashell(IIsh,JJsh)
         enddo
      enddo
#endif
      RECORD_TIME(timer_end%T1eV)

#ifdef CEW

         if ( quick_cew%use_cew ) then

            RECORD_TIME(timer_begin%Tcew)

            call quick_cew_prescf()

            RECORD_TIME(timer_end%Tcew)

            timer_cumer%Tcew=timer_cumer%Tcew+timer_end%Tcew-timer_begin%Tcew

         endif
#endif

      call copySym(quick_qm_struct%o,nbasis)

      quick_qm_struct%oneElecO(:,:) = quick_qm_struct%o(:,:)

      ! Same check as the serial branch above: Hcore cannot have a non-negative
      ! trace for a real molecule, so this catches a missing attraction term
      ! here too, where the work was spread over ranks and gathered.
      trhc = 0.0d0
      do i = 1, nbasis
         trhc = trhc + quick_qm_struct%oneElecO(i,i)
      enddo
      if (trhc .ge. 0.0d0 .and. master) then
         call PrtWrn(iOutFile,'The one-electron matrix has a non-negative trace.')
         write(iOutFile,'("|          trace(Hcore) = ",es16.8," over ",i0," basis functions.")') &
               trhc, nbasis
         write(iOutFile,'("|          The nuclear attraction term is missing or wrong.")')
         write(iOutFile,'(a)')
         call flush(iOutFile)
      endif

      bCalc1e=.false.
      !------- END MPI/ALL NODES ------------
     else
       if (.not. deltaO) quick_qm_struct%o(:,:)=quick_qm_struct%oneElecO(:,:)
     endif


     RECORD_TIME(timer_end%t1e)
     timer_cumer%T1e=timer_cumer%T1e+timer_end%T1e-timer_begin%T1e
     timer_cumer%T1eT=timer_cumer%T1eT+timer_end%T1eT-timer_begin%T1eT
     timer_cumer%T1eV=timer_cumer%T1eV+timer_end%T1eV-timer_begin%T1eV

   endif
#endif
end subroutine get1e


subroutine kineticO(IBAS)

   !------------------------------------------------
   ! This subroutine is to get 1e integral Operator
   !------------------------------------------------
   use quick_calculated_module, only: quick_qm_struct
   use quick_basis_module, only: quick_basis, itype, dcoeff, aexp, ncontract, nbasis
   use quick_method_module, only: quick_method
   use quick_overlap_module, only: gpt, opf
   use quick_molspec_module, only: xyz

   implicit none
   
   double precision :: ai, aj, F, OJI, xyzxi, xyzxj, xyzyi, xyzyj, xyzzi, xyzzj
   double precision :: Px, Py, Pz
   integer :: Icon, ix, iy, iz, Jbas, Jcon, jx, jy, jz

   integer Ibas 
   integer g_count
   double precision g_table(200)
   double precision :: valopf

   ix = itype(1,Ibas)
   iy = itype(2,Ibas)
   iz = itype(3,Ibas)
   xyzxi = xyz(1,quick_basis%ncenter(Ibas))
   xyzyi = xyz(2,quick_basis%ncenter(Ibas))
   xyzzi = xyz(3,quick_basis%ncenter(Ibas))

   do Jbas=Ibas,nbasis

      jx = itype(1,Jbas)
      jy = itype(2,Jbas)
      jz = itype(3,Jbas)
      xyzxj = xyz(1,quick_basis%ncenter(Jbas))
      xyzyj = xyz(2,quick_basis%ncenter(Jbas))
      xyzzj = xyz(3,quick_basis%ncenter(Jbas))

      g_count = ix+iy+iz+jx+jy+jz+2

      OJI = 0.d0 
      do Icon=1,ncontract(ibas)
         ai = aexp(Icon,Ibas)

         do Jcon=1,ncontract(jbas)
            F = dcoeff(Jcon,Jbas)*dcoeff(Icon,Ibas)
           aj = aexp(Jcon,Jbas)

           valopf = opf(ai, aj, dcoeff(Jcon,Jbas), dcoeff(Icon,Ibas), xyzxi, xyzyi, xyzzi, xyzxj, xyzyj, xyzzj)

           if(abs(valopf) .gt. quick_method%coreIntegralCutoff) then 

             ! The first part is the kinetic energy.
             call gpt(aj,ai,xyzxj,xyzyj,xyzzj,xyzxi,xyzyi,xyzzi,Px,Py,Pz,g_count,g_table)

              OJI = OJI + F*ekinetic(aj,   ai, &
                  jx,   jy,   jz,&
                  ix,   iy,   iz, &
                  xyzxj,xyzyj,xyzzj,&
                  xyzxi,xyzyi,xyzzi,Px,Py,Pz,g_table)
           endif
         enddo
      enddo
      quick_qm_struct%o(Jbas,Ibas) = OJI
   enddo

end subroutine kineticO

double precision function ekinetic(a,b,i,j,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table)
   use quick_overlap_module, only: overlap_core
   implicit none
   double precision :: kinetic
   double precision :: a,b
   integer :: i,j,k,ii,jj,kk,g,g_count
   double precision :: Ax,Ay,Az,Bx,By,Bz
   double precision :: Px,Py,Pz

   double precision :: xi,xj,xk,g_table(200)

   ! The purpose of this subroutine is to calculate the kinetic energy
   ! of an electron  distributed between gtfs with orbital exponents a
   ! and b on A and B with angular momentums defined by i,j,k (a's x, y
   ! and z exponents, respectively) and ii,jj,and kk on B.

   ! The first step is to see if this function is zero due to symmetry.
   ! If it is not, reset kinetic to 0.

   kinetic = (1+(-1)**(i+ii))*(1+(-1)**(j+jj))*(1+(-1)**(k+kk)) &
         +(Ax-Bx)**2 + (Ay-By)**2 + (Az-Bz)**2
   if (kinetic .ne. 0.d0) then
      kinetic=0.d0

      ! Kinetic energy is the integral of an orbital times the second derivative
      ! over space of the other orbital.  For GTFs, this means that it is just a
      ! sum of various overlap integrals with the powers adjusted.

      xi = dble(i)
      xj = dble(j)
      xk = dble(k)

      kinetic = kinetic &
            +        (-1.d0+     xi)*xi  *overlap_core(a,b,i-2,j,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table) &
            - 2.d0*a*( 1.d0+2.d0*xi)     *overlap_core(a,b,i  ,j,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table) &
            + 4.d0*(a**2.d0)             *overlap_core(a,b,i+2,j,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table)
      kinetic = kinetic &
            +         (-1.d0+     xj)*xj *overlap_core(a,b,i,j-2,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table) &
            - 2.d0*a* ( 1.d0+2.d0*xj)    *overlap_core(a,b,i,j  ,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table) &
            + 4.d0*(a**2.d0)             *overlap_core(a,b,i,j+2,k,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table)
      kinetic = kinetic &
            +         (-1.d0+     xk)*xk *overlap_core(a,b,i,j,k-2,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table) &
            - 2.d0*a* ( 1.d0+2.d0*xk)    *overlap_core(a,b,i,j,k  ,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table) &
            + 4.d0*(a**2.d0)             *overlap_core(a,b,i,j,k+2,ii,jj,kk,Ax,Ay,Az,Bx,By,Bz,Px,Py,Pz,g_table)
   endif
   ekinetic = kinetic*(-0.5d0)  *exp(-((a*b*((Ax-Bx)**2.d0 + (Ay-By)**2.d0+(Az-Bz)**2.d0))/(a+b)))

   return
end function ekinetic

end module quick_oei_module
