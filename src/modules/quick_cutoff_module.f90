!---------------------------------------------------------------------!
! Created by Madu Manathunga on 01/26/2021                            !
!                                                                     !
! Previous contributors: Yipu Miao, Xio He, Alessandro Genoni,        !
!                         Ken Ayers & Ed Brothers                     !
!                                                                     !
! Copyright (C) 2020-2021 Merz lab                                    !
! Copyright (C) 2020-2021 Götz lab                                    !
!                                                                     !
! This Source Code Form is subject to the terms of the Mozilla Public !
! License, v. 2.0. If a copy of the MPL was not distributed with this !
! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
!_____________________________________________________________________!

#include "util.fh"

! Xiao HE 07/07/07
! Schwartz cutoff is implemented here. (ab|cd)**2<=(ab|ab)*(cd|cd)
! Reference: Strout DL and Scuseria JCP 102(1995),8448.

module quick_cutoff_module
  implicit none

  private
  public :: cshell_density_cutoff,oshell_density_cutoff
  public :: cshell_dnscreen,oshell_dnscreen
  public :: schwarzoff
  public :: build_shell_pair_list, check_shell_pair_list

  ! temporary variables required only for subroutines in this module
  double precision, dimension(:), allocatable :: X44
  double precision, dimension(:,:), allocatable :: X4444

  ! Primitive-pair data of the one shell pair (II,JJ) that shellcutoff is
  ! working on, filled by set_local_pair. While lp_on is set, shellcutoff,
  ! classcutoff and classprim read these instead of the dense Apri, Ppri
  ! and Xcoeff tables, and shellcutoff writes the primitive bounds to
  ! lp_cut instead of the dense cutprim. Indexed by the primitive numbers
  ! within the shells, (ips of II, jps of JJ).
  logical :: lp_on = .false.
  double precision, dimension(:,:), allocatable :: lp_A, lp_K, lp_cut
  double precision, dimension(:,:,:), allocatable :: lp_P
  double precision, dimension(:,:,:,:), allocatable :: lp_X


contains


subroutine allocate_quick_cutoff
  use quick_basis_module, only: maxcontract

  implicit none
  
  if(.not. allocated(X44)) allocate(X44(maxcontract**4))
  if(.not. allocated(X4444)) allocate(X4444(maxcontract,maxcontract))

  X44 = 0.0d0
  X4444 = 0.0d0  

end subroutine allocate_quick_cutoff


subroutine allocate_local_pair
  use quick_basis_module, only: maxcontract

  implicit none

  allocate(lp_A(maxcontract,maxcontract), lp_K(maxcontract,maxcontract), &
           lp_cut(maxcontract,maxcontract), lp_P(3,maxcontract,maxcontract), &
           lp_X(maxcontract,maxcontract,0:3,0:3))
  lp_X = 0.0d0

end subroutine allocate_local_pair


subroutine deallocate_local_pair
  implicit none

  if(allocated(lp_A)) deallocate(lp_A, lp_K, lp_cut, lp_P, lp_X)
  lp_on = .false.

end subroutine deallocate_local_pair


! Primitive-pair data of shell pair (ics,jcs) into lp_A, lp_K, lp_P and
! lp_X, with the expressions and the order of operations of
! get_eri_precomputables, so the values match the dense tables bit for bit.
subroutine set_local_pair(ics, jcs)
  use quick_basis_module, only: quick_basis
  use quick_molspec_module, only: xyz

  implicit none

  integer, intent(in) :: ics, jcs
  integer :: ipp, jps, it1, it2, i
  double precision :: AA, BB, XYZA(3), XYZB(3), DAB, Kp

  do jps = 1, quick_basis%kprim(jcs)
     do ipp = 1, quick_basis%kprim(ics)
        AA = quick_basis%gcexpo(ipp, quick_basis%ksumtype(ics))
        BB = quick_basis%gcexpo(jps, quick_basis%ksumtype(jcs))
        lp_A(ipp,jps) = AA + BB
        do i = 1, 3
           XYZA(i) = xyz(i, quick_basis%katom(ics))
           XYZB(i) = xyz(i, quick_basis%katom(jcs))
        enddo
        DAB = dsqrt((xyz(1,quick_basis%katom(ics))-xyz(1,quick_basis%katom(jcs)))**2 + &
                    (xyz(2,quick_basis%katom(ics))-xyz(2,quick_basis%katom(jcs)))**2 + &
                    (xyz(3,quick_basis%katom(ics))-xyz(3,quick_basis%katom(jcs)))**2 )
        do i = 1, 3
           lp_P(i,ipp,jps) = (XYZA(i)*AA + XYZB(i)*BB)/(AA+BB)
        enddo
        Kp = dexp(-AA*BB/(AA+BB)*(DAB**2))/(AA+BB)
        lp_K(ipp,jps) = Kp
        do it2 = quick_basis%Qstart(jcs), quick_basis%Qfinal(jcs)
           do it1 = quick_basis%Qstart(ics), quick_basis%Qfinal(ics)
              lp_X(ipp,jps,it1,it2) = Kp * &
                   quick_basis%gccoeff(ipp, quick_basis%ksumtype(ics)+it1) * &
                   quick_basis%gccoeff(jps, quick_basis%ksumtype(jcs)+it2)
           enddo
        enddo
     enddo
  enddo

end subroutine set_local_pair


subroutine deallocate_quick_cutoff
  implicit none

  if(allocated(X44)) deallocate(X44)
  if(allocated(X4444)) deallocate(X4444)

end subroutine deallocate_quick_cutoff


subroutine schwarzoff
  use quick_basis_module, only: nshell, jbasis, YCutoff, cutprim, dc_eri_onthefly
  use quick_mpi_module, only: master
#if defined(MPIV)
  use quick_mpi_module, only: bMPI, quick_comm, quick_mpi_error, mpi_bcast_dp_chunked
  use mpi
#endif

  implicit none

  integer :: ii,jj
  double precision :: Ymaxtemp

  if (master) then

  call allocate_quick_cutoff

  do II=1,nshell
     do JJ=II,nshell
        call shellcutoff(II,JJ,Ymaxtemp)
        Ycutoff(II,JJ)=dsqrt(Ymaxtemp)  ! Ycutoff(II,JJ) stands for (IJ|IJ)
        Ycutoff(JJ,II)=dsqrt(Ymaxtemp)
     enddo
  enddo

  call deallocate_quick_cutoff

  endif

#ifdef MPIV
      if (bMPI) then
         call MPI_BCAST(YCutoff,nshell*nshell,mpi_double_precision,0,quick_comm,quick_mpi_error)
         ! cutprim isn't computed/allocated at all when dc_eri_onthefly()
         ! -- primitive-level screening is dropped entirely on that path
         ! (see shellcutoff below), so skip broadcasting it. Still
         ! broadcast for gpu_eri_onthefly(): GPU jobs (flag or not) always
         ! need cutprim (gpu_upload_cutoff_matrix). jbasis^2 can exceed
         ! INT32_MAX for large systems (e.g. jbasis~60,678 for
         ! T4-Lysozyme -> jbasis^2~3.68e9), same class of overflow fixed
         ! in get_eri_precomputables/eri.fh -- chunk it the same way
         ! rather than a single MPI_BCAST.
         if (.not. dc_eri_onthefly()) &
            call mpi_bcast_dp_chunked(cutprim(1,1), &
                  int(jbasis,kind=8)*int(jbasis,kind=8), 0, quick_comm, quick_mpi_error)
         call MPI_BARRIER(quick_comm,quick_mpi_error)
      endif
#endif

end subroutine schwarzoff


subroutine shellcutoff(II,JJ,Ymax)
   use quick_basis_module, only: quick_basis, Yxiao, Yxiaotemp, Yxiaoprim, cutprim, Apri, Ppri, &
                                 dc_eri_onthefly, gpu_eri_onthefly, eri_onthefly_pair
   use quick_molspec_module, only: xyz
   use quick_params_module, only: Sumindex

   implicit none

   integer :: ii, jj, KK, LL, M, NII1, NII2, NJJ1, NJJ2, NKK1, NKK2, NLL1, NLL2
   integer :: NNAB, NNCD, NABCDTYPE, NNA, NNC, NABCD, ITT
   integer :: JJJ, III, LLL, KKK, Nprij, Nprii, Nprik, Npril
   integer :: iitemp, I2, I1, IIxiao, JJxiao, I, J, K, L
   ! onthefly: true when Apri/Ppri aren't allocated, so AB/P must be
   ! recomputed via eri_onthefly_pair instead of read from them --
   ! true for either on-the-fly mode (CPU dc_eri_onthefly, or GPU
   ! gpu_eri_onthefly, which also skips Apri/Ppri's allocation; see
   ! allocate_basis). fill_cutprim: true when cutprim itself should be
   ! computed and stored -- GPU jobs always need cutprim regardless of
   ! gpu_eri_onthefly() (gpu_upload_cutoff_matrix), so this stays tied
   ! to dc_eri_onthefly() alone, decoupled from onthefly above.
   logical :: onthefly, fill_cutprim
   double precision :: Ymax, AB, CD, ROU, ABCD, ABCDxiao, RPQ, XXXtemp, T, Ymaxprim

  double precision P(3),Q(3),W(3),KAB,KCD
  integer, parameter :: NN = 13
  double precision FM(0:13)
  double precision RA(3),RB(3),RC(3),RD(3)

  double precision Qtemp(3),WQtemp(3),CDtemp,ABcom,Ptemp(3),WPtemp(3),ABtemp,CDcom,ABCDtemp

  COMMON /VRRcom/Qtemp,WQtemp,CDtemp,ABcom,Ptemp,WPtemp,ABtemp,CDcom,ABCDtemp

  COMMON /COM1/RA,RB,RC,RD

  KK=II
  LL=JJ

  onthefly = dc_eri_onthefly() .or. gpu_eri_onthefly()
  ! The shell-pair list builder (lp_on) needs the primitive bounds for
  ! its per-pair cutprim, on every path.
  fill_cutprim = (.not. dc_eri_onthefly()) .or. lp_on

  Ymax=0.0d0

  do M=1,3
     RA(M)=xyz(M,quick_basis%katom(II))
     RB(M)=xyz(M,quick_basis%katom(JJ))
     RC(M)=xyz(M,quick_basis%katom(KK))
     RD(M)=xyz(M,quick_basis%katom(LL))
  enddo

  NII1=quick_basis%Qstart(II)
  NII2=quick_basis%Qfinal(II)
  NJJ1=quick_basis%Qstart(JJ)
  NJJ2=quick_basis%Qfinal(JJ)
  NKK1=quick_basis%Qstart(KK)
  NKK2=quick_basis%Qfinal(KK)
  NLL1=quick_basis%Qstart(LL)
  NLL2=quick_basis%Qfinal(LL)

  NNAB=(NII2+NJJ2)
  NNCD=(NKK2+NLL2)

  NABCDTYPE=NNAB*10+NNCD

  NNAB=sumindex(NNAB)
  NNCD=sumindex(NNCD)

  NNA=Sumindex(NII1-1)+1

  NNC=Sumindex(NKK1-1)+1

  NABCD=NII2+NJJ2+NKK2+NLL2
  ITT=0

  do JJJ=1,quick_basis%kprim(JJ)
     Nprij=quick_basis%kstart(JJ)+JJJ-1
     do III=1,quick_basis%kprim(II)
        Nprii=quick_basis%kstart(II)+III-1
        if (lp_on) then
           AB=lp_A(III,JJJ)
        else if (onthefly) then
           call eri_onthefly_pair(II,III,JJ,JJJ,AB,P)
        else
           AB=Apri(Nprii,Nprij)
        endif
        ABtemp=0.5d0/AB
        do M=1,3
           if (lp_on) then
              P(M)=lp_P(M,III,JJJ)
           else if (.not. onthefly) then
              P(M)=Ppri(M,Nprii,Nprij)
           endif
           Ptemp(M)=P(M)-RA(M)
        enddo
        do LLL=1,quick_basis%kprim(LL)
           Npril=quick_basis%kstart(LL)+LLL-1
           do KKK=1,quick_basis%kprim(KK)
              Nprik=quick_basis%kstart(KK)+KKK-1
              if (lp_on) then
                 CD=lp_A(KKK,LLL)
              else if (onthefly) then
                 call eri_onthefly_pair(KK,KKK,LL,LLL,CD,Q)
              else
                 CD=Apri(Nprik,Npril)
              endif
              ABCD=AB+CD
              ROU=AB*CD/ABCD
              RPQ=0.0d0
              ABCDxiao=dsqrt(ABCD)

              CDtemp=0.5d0/CD
              ABcom=AB/ABCD
              CDcom=CD/ABCD
              ABCDtemp=0.5d0/ABCD

              do M=1,3
                 if (lp_on) then
                    Q(M)=lp_P(M,KKK,LLL)
                 else if (.not. onthefly) then
                    Q(M)=Ppri(M,Nprik,Npril)
                 endif
                 W(M)=(P(M)*AB+Q(M)*CD)/ABCD
                 XXXtemp=P(M)-Q(M)
                 RPQ=RPQ+XXXtemp*XXXtemp
                 Qtemp(M)=Q(M)-RC(M)
                 WQtemp(M)=W(M)-Q(M)
                 WPtemp(M)=W(M)-P(M)
              enddo
              T=RPQ*ROU

              call FmT(NABCD,T,FM)
              do iitemp=0,NABCD
                 Yxiaotemp(1,1,iitemp)=FM(iitemp)/ABCDxiao
              enddo

              ITT=ITT+1

              call vertical(NABCDTYPE)

              do I2=NNC,NNCD
                 do I1=NNA,NNAB
                    Yxiao(ITT,I1,I2)=Yxiaotemp(I1,I2,0)
                 enddo
              enddo

              if(KKK.eq.III.and.JJJ.eq.LLL)then

                 do I2=NNC,NNCD
                    do I1=NNA,NNAB
                       Yxiaoprim(III,JJJ,I1,I2)=Yxiaotemp(I1,I2,0)
                    enddo
                 enddo

              endif
           enddo
        enddo
     enddo
  enddo
  ! cutprim isn't computed/allocated at all when dc_eri_onthefly() --
  ! primitive-level screening is dropped entirely on that path (see the
  ! always-pass keepprim gate in cshell/oshell/iclass_cshell/iclass_oshell,
  ! eri.fh), so skip this block, which exists only to fill cutprim. GPU
  ! jobs still need cutprim filled even when gpu_eri_onthefly() skips
  ! Apri/Ppri above (gated by onthefly, not fill_cutprim), since
  ! gpu_upload_cutoff_matrix reads it as a dense buffer regardless.
  if (fill_cutprim) then
  do IIxiao=1,quick_basis%kprim(II)
     Nprii=quick_basis%kstart(II)+IIxiao-1
     do JJxiao=1,quick_basis%kprim(JJ)
        Nprij=quick_basis%kstart(JJ)+JJxiao-1

        Ymaxprim=0.0d0
        do I=NII1,NII2
           if(I.eq.0)then
              NNA=1
           else
              NNA=Sumindex(I-1)+1
           endif
           do J=NJJ1,NJJ2
              NNAB=SumINDEX(I+J)
              K=I
              L=J
              NNC=NNA
              NNCD=SumIndex(K+L)
              call classprim(I,J,K,L,II,JJ,KK,LL,NNA,NNC,NNAB,NNCD,Ymaxprim,IIxiao,JJxiao)
           enddo
        enddo

        if (lp_on) then
           lp_cut(IIxiao,JJxiao)=dsqrt(Ymaxprim)
        else
           cutprim(Nprii,Nprij)=dsqrt(Ymaxprim)
        endif

     enddo
  enddo
  endif

  do I=NII1,NII2
     if(I.eq.0)then
        NNA=1
     else
        NNA=Sumindex(I-1)+1
     endif


     do J=NJJ1,NJJ2
        NNAB=SumINDEX(I+J)
        NNC=NNA
        K=I
        L=J
        NNCD=SumIndex(K+L)
        call classcutoff(I,J,K,L,II,JJ,KK,LL,NNA,NNC,NNAB,NNCD,Ymax)
     enddo


  enddo

end subroutine shellcutoff


subroutine classcutoff(I,J,K,L,II,JJ,KK,LL,NNA,NNC,NNAB,NNCD,Ymax)
  use quick_basis_module, only: quick_basis, Yxiao, dc_eri_onthefly, gpu_eri_onthefly, eri_onthefly_xcoeff
  use quick_params_module, only: trans
  use quick_constants_module, only: X0

  implicit none

  integer :: i, j, k, l, ii, jj, kk, ll, III, JJJ, KKK, LLL, nna, nnc, nnab, nncd
  integer :: M, M1, M3, MA, MAB, MCD, MCX, MM1, MM2, NBI1, NBI2, NBJ1, NBJ2, NBK1, NBK2, NBL1, NBL2
  integer :: Nprii, Nprij, Nprik, Npril
  logical :: onthefly
  double precision :: X2, Y, Y1, Y2, Ytemp, Ymax

  double precision store(120,120)
  INTEGER NA(3),NB(3),NC(3),ND(3)
  double precision P(3),Q(3),W(3),KAB,KCD
  integer, parameter :: NN = 13
  double precision FM(0:13)
  double precision RA(3),RB(3),RC(3),RD(3)
!  double precision X44(100000)

  double precision coefangxiaoL(20),coefangxiaoR(20)
  integer angxiaoL(20),angxiaoR(20),numangularL,numangularR

  double precision AA,BB,CC,DD,AB,CD,ROU,ABCD

  integer IJtype, itemp, ITT, ixiao, jtemp, jxiao, KLtype
  double precision ctemp

  COMMON /COM1/RA,RB,RC,RD
  COMMON /COM2/AA,BB,CC,DD,AB,CD,ROU,ABCD
  COMMON /COM4/P,Q,W
  COMMON /COM5/FM

  common /xiaostore/store

  ! Xcoeff is allocated under the same gate as Apri/Kpri/Ppri (see
  ! allocate_basis) -- skip reading it, same as those, for either
  ! on-the-fly mode.
  onthefly = dc_eri_onthefly() .or. gpu_eri_onthefly()

  ITT=0
  do JJJ=1,quick_basis%kprim(JJ)
     Nprij=quick_basis%kstart(JJ)+JJJ-1
     do III=1,quick_basis%kprim(II)
        Nprii=quick_basis%kstart(II)+III-1

        if (lp_on) then
           X2=X0*lp_X(III,JJJ,I,J)
        else if (onthefly) then
           X2=X0*eri_onthefly_xcoeff(II,III,JJ,JJJ,I,J)
        else
           X2=X0*quick_basis%Xcoeff(Nprii,Nprij,I,J)
        endif
        do LLL=1,quick_basis%kprim(LL)
           Npril=quick_basis%kstart(LL)+LLL-1
           do KKK=1,quick_basis%kprim(KK)
              Nprik=quick_basis%kstart(KK)+KKK-1
              ITT=ITT+1
              if (lp_on) then
                 X44(ITT)=X2*lp_X(KKK,LLL,K,L)
              else if (onthefly) then
                 X44(ITT)=X2*eri_onthefly_xcoeff(KK,KKK,LL,LLL,K,L)
              else
                 X44(ITT)=X2*quick_basis%Xcoeff(Nprik,Npril,K,L)
              endif
            enddo
        enddo
     enddo
  enddo
  do MM2=NNC,NNCD
     do MM1=NNA,NNAB
        Ytemp=0.0d0
        do itemp=1,ITT
           Ytemp=Ytemp+X44(itemp)*Yxiao(itemp,MM1,MM2)
        enddo
        store(MM1,MM2)=Ytemp
     enddo
  enddo

 NBI1=quick_basis%Qsbasis(II,I)
  NBI2=quick_basis%Qfbasis(II,I)
  NBJ1=quick_basis%Qsbasis(JJ,J)
  NBJ2=quick_basis%Qfbasis(JJ,J)
  NBK1=quick_basis%Qsbasis(KK,K)
  NBK2=quick_basis%Qfbasis(KK,K)
  NBL1=quick_basis%Qsbasis(LL,L)
  NBL2=quick_basis%Qfbasis(LL,L)

  do III=quick_basis%ksumtype(II)+NBI1,quick_basis%ksumtype(II)+NBI2
     do JJJ=quick_basis%ksumtype(JJ)+NBJ1,quick_basis%ksumtype(JJ)+NBJ2
        KKK=III
        LLL=JJJ

        if((I.eq.0.and.J.eq.0.and.K.eq.0.and.L.eq.0).or. &
             (I.eq.1.and.J.eq.0.and.K.eq.1.and.L.eq.0))then

           do M=1,3
              NA(M)=quick_basis%KLMN(M,III)
              NC(M)=quick_basis%KLMN(M,KKK)
           enddo

           M1=trans(NA(1),NA(2),NA(3))
           M3=trans(NC(1),NC(2),NC(3))
           Y=store(M1,M3)

        elseif(I.eq.0.and.J.eq.1.and.K.eq.0.and.L.eq.1)then

           do M=1,3
              NB(M)=quick_basis%KLMN(M,JJJ)
              ND(M)=quick_basis%KLMN(M,LLL)
           enddo
           M1=trans(NB(1),NB(2),NB(3))
           M3=trans(ND(1),ND(2),ND(3))

           do itemp=1,3
              if(ND(itemp).ne.0)then
                 ctemp=(RC(itemp)-RD(itemp))
                 Y1=store(M1,M3)+ctemp*store(M1,1)
                 Y2=store(1,M3)+ctemp*store(1,1)
                 goto 117
              endif
           enddo
117        continue

           do jtemp=1,3
              if(NB(jtemp).ne.0)then
                 Y=Y1+(RA(jtemp)-RB(jtemp))*Y2
                 goto 118
              endif
           enddo
118        continue

        elseif(I.eq.1.and.J.eq.1.and.K.eq.1.and.L.eq.1)then

           do M=1,3
              NA(M)=quick_basis%KLMN(M,III)
              NB(M)=quick_basis%KLMN(M,JJJ)
              NC(M)=quick_basis%KLMN(M,KKK)
              ND(M)=quick_basis%KLMN(M,LLL)
           enddo

           MA=trans(NA(1),NA(2),NA(3))
           MAB=trans(NA(1)+NB(1),NA(2)+NB(2),NA(3)+NB(3))
           MCX=trans(NC(1),NC(2),NC(3))
           MCD=trans(NC(1)+ND(1),NC(2)+ND(2),NC(3)+ND(3))

           do itemp=1,3
              if(ND(itemp).ne.0)then
                 ctemp=(RC(itemp)-RD(itemp))
                 Y1=store(MAB,MCD)+ctemp*store(MAB,MCX)
                 Y2=store(MA,MCD)+ctemp*store(MA,MCX)
                 goto 141
              endif
           enddo
141        continue

           do jtemp=1,3
              if(NB(jtemp).ne.0)then
                 Y=Y1+(RA(jtemp)-RB(jtemp))*Y2
                 goto 142
              endif
           enddo
142        continue

        elseif((I.eq.2.and.J.eq.0.and.K.eq.2.and.L.eq.0).or. &
             (I.eq.0.and.J.eq.2.and.K.eq.0.and.L.eq.2).or. &
             (I.eq.2.and.J.eq.1.and.K.eq.2.and.L.eq.1).or. &
             (I.eq.1.and.J.eq.2.and.K.eq.1.and.L.eq.2).or. &
             (I.eq.2.and.J.eq.2.and.K.eq.2.and.L.eq.2).or. &
             (I.eq.3.and.J.eq.0.and.K.eq.3.and.L.eq.0).or. &
             (I.eq.0.and.J.eq.3.and.K.eq.0.and.L.eq.3).or. &
             (I.eq.3.and.J.eq.1.and.K.eq.3.and.L.eq.1).or. &
             (I.eq.1.and.J.eq.3.and.K.eq.1.and.L.eq.3).or. &
             (I.eq.3.and.J.eq.2.and.K.eq.3.and.L.eq.2).or. &
             (I.eq.2.and.J.eq.3.and.K.eq.2.and.L.eq.3).or. &
             (I.eq.3.and.J.eq.3.and.K.eq.3.and.L.eq.3))then

           IJtype=10*I+J
           KLtype=10*K+L

           call lefthrr(RA,RB,quick_basis%KLMN(1:3,III),quick_basis%KLMN(1:3,JJJ),IJtype,coefangxiaoL,angxiaoL,numangularL)
           call lefthrr(RC,RD,quick_basis%KLMN(1:3,KKK),quick_basis%KLMN(1:3,LLL),KLtype,coefangxiaoR,angxiaoR,numangularR)

           Y=0.0d0
           do ixiao=1,numangularL
              do jxiao=1,numangularR
                 Y=Y+coefangxiaoL(ixiao)*coefangxiaoR(jxiao)*store(angxiaoL(ixiao),angxiaoR(jxiao))
              enddo
           enddo

           Y=Y*quick_basis%cons(III)*quick_basis%cons(JJJ)*quick_basis%cons(KKK)*quick_basis%cons(LLL)

        endif
        Ytemp=dabs(Y)
        if(dabs(Ytemp).gt.Ymax) Ymax=Ytemp

     enddo
  enddo

End subroutine classcutoff


subroutine classprim(I,J,K,L,II,JJ,KK,LL,NNA,NNC,NNAB,NNCD,Ymax1,IIIxiao,JJJxiao)
  use quick_basis_module, only: quick_basis, Yxiaoprim, gpu_eri_onthefly, eri_onthefly_xcoeff
  use quick_params_module, only: trans
  use quick_constants_module, only: X0

  implicit none

  integer :: i, j, k, l, ii, jj, kk, ll, III, JJJ, KKK, LLL, nna, nnc, nnab, nncd, iiixiao, jjjxiao
  integer :: M, M1, M3, MA, MAB, MCD, MCX, MM1, MM2, NBI1, NBI2, NBJ1, NBJ2, NBK1, NBK2, NBL1, NBL2
  integer :: Nprii, Nprij, Nprik, Npril
  double precision :: X2, Y, Y1, Y2, Ytemp, Ymax1

  double precision store(120,120)
  INTEGER NA(3),NB(3),NC(3),ND(3)
  double precision P(3),Q(3),W(3),KAB,KCD
  integer, parameter :: NN = 13
  double precision FM(0:13)
  double precision RA(3),RB(3),RC(3),RD(3)
!  double precision X44(12960)
!  double precision X4444(MAXPRIM,MAXPRIM)

  double precision coefangxiaoL(20),coefangxiaoR(20)
  integer angxiaoL(20),angxiaoR(20),numangularL,numangularR

  double precision AA,BB,CC,DD,AB,CD,ROU,ABCD

  integer IJtype, itemp, ITT, ixiao, jtemp, jxiao, KLtype
  double precision ctemp

  COMMON /COM1/RA,RB,RC,RD
  COMMON /COM2/AA,BB,CC,DD,AB,CD,ROU,ABCD
  COMMON /COM4/P,Q,W
  COMMON /COM5/FM

  common /xiaostore/store


  ! classprim is only called from shellcutoff's fill_cutprim block, i.e.
  ! when .not. dc_eri_onthefly() -- but that block also runs for GPU
  ! jobs under gpu_eri_onthefly() (cutprim must still be filled there),
  ! where quick_basis%Xcoeff isn't allocated (see allocate_basis), so
  ! fall back to the on-the-fly per-pair equivalent in that case.
  ITT=0
  do JJJ=1,quick_basis%kprim(JJ)
     Nprij=quick_basis%kstart(JJ)+JJJ-1
     do III=1,quick_basis%kprim(II)
        Nprii=quick_basis%kstart(II)+III-1
        if (lp_on) then
           X2=X0*lp_X(III,JJJ,I,J)
        else if (gpu_eri_onthefly()) then
           X2=X0*eri_onthefly_xcoeff(II,III,JJ,JJJ,I,J)
        else
           X2=X0*quick_basis%Xcoeff(Nprii,Nprij,I,J)
        endif
        X4444(III,JJJ)=X2
     enddo
  enddo

  do MM2=NNC,NNCD
     do MM1=NNA,NNAB
        Ytemp=Yxiaoprim(IIIxiao,JJJxiao,MM1,MM2)*X4444(IIIxiao,JJJxiao)**2.0d0
        store(MM1,MM2)=Ytemp
     enddo
  enddo

  NBI1=quick_basis%Qsbasis(II,I)
  NBI2=quick_basis%Qfbasis(II,I)
  NBJ1=quick_basis%Qsbasis(JJ,J)
  NBJ2=quick_basis%Qfbasis(JJ,J)
  NBK1=quick_basis%Qsbasis(KK,K)
  NBK2=quick_basis%Qfbasis(KK,K)
  NBL1=quick_basis%Qsbasis(LL,L)
  NBL2=quick_basis%Qfbasis(LL,L)

  do III=quick_basis%ksumtype(II)+NBI1,quick_basis%ksumtype(II)+NBI2
     do JJJ=quick_basis%ksumtype(JJ)+NBJ1,quick_basis%ksumtype(JJ)+NBJ2
        KKK=III
        LLL=JJJ

        if((I.eq.0.and.J.eq.0.and.K.eq.0.and.L.eq.0).or. &
             (I.eq.1.and.J.eq.0.and.K.eq.1.and.L.eq.0))then

           do M=1,3
              NA(M)=quick_basis%KLMN(M,III)
              NC(M)=quick_basis%KLMN(M,KKK)
           enddo

           M1=trans(NA(1),NA(2),NA(3))
           M3=trans(NC(1),NC(2),NC(3))
           Y=store(M1,M3)

        elseif(I.eq.0.and.J.eq.1.and.K.eq.0.and.L.eq.1)then

           do M=1,3
              NB(M)=quick_basis%KLMN(M,JJJ)
              ND(M)=quick_basis%KLMN(M,LLL)
           enddo
           M1=trans(NB(1),NB(2),NB(3))
           M3=trans(ND(1),ND(2),ND(3))

           do itemp=1,3
              if(ND(itemp).ne.0)then
                 ctemp=(RC(itemp)-RD(itemp))
                 Y1=store(M1,M3)+ctemp*store(M1,1)
                 Y2=store(1,M3)+ctemp*store(1,1)
                 goto 117
              endif
           enddo
117        continue

           do jtemp=1,3
              if(NB(jtemp).ne.0)then
                 Y=Y1+(RA(jtemp)-RB(jtemp))*Y2
                 goto 118
              endif
           enddo
118        continue

        elseif(I.eq.1.and.J.eq.1.and.K.eq.1.and.L.eq.1)then

           do M=1,3
              NA(M)=quick_basis%KLMN(M,III)
              NB(M)=quick_basis%KLMN(M,JJJ)
              NC(M)=quick_basis%KLMN(M,KKK)
              ND(M)=quick_basis%KLMN(M,LLL)
           enddo
           MA=trans(NA(1),NA(2),NA(3))
           MAB=trans(NA(1)+NB(1),NA(2)+NB(2),NA(3)+NB(3))
           MCX=trans(NC(1),NC(2),NC(3))
           MCD=trans(NC(1)+ND(1),NC(2)+ND(2),NC(3)+ND(3))

          do itemp=1,3
              if(ND(itemp).ne.0)then
                 ctemp=(RC(itemp)-RD(itemp))
                 Y1=store(MAB,MCD)+ctemp*store(MAB,MCX)
                 Y2=store(MA,MCD)+ctemp*store(MA,MCX)
                 goto 141
              endif
           enddo
141        continue

           do jtemp=1,3
              if(NB(jtemp).ne.0)then
                 Y=Y1+(RA(jtemp)-RB(jtemp))*Y2
                 goto 142
              endif
           enddo
142        continue

        elseif((I.eq.2.and.J.eq.0.and.K.eq.2.and.L.eq.0).or. &
             (I.eq.0.and.J.eq.2.and.K.eq.0.and.L.eq.2).or. &
             (I.eq.2.and.J.eq.1.and.K.eq.2.and.L.eq.1).or. &
             (I.eq.1.and.J.eq.2.and.K.eq.1.and.L.eq.2).or. &
             (I.eq.2.and.J.eq.2.and.K.eq.2.and.L.eq.2).or. &
             (I.eq.3.and.J.eq.0.and.K.eq.3.and.L.eq.0).or. &
             (I.eq.0.and.J.eq.3.and.K.eq.0.and.L.eq.3).or. &
             (I.eq.3.and.J.eq.1.and.K.eq.3.and.L.eq.1).or. &
             (I.eq.1.and.J.eq.3.and.K.eq.1.and.L.eq.3).or. &
             (I.eq.3.and.J.eq.2.and.K.eq.3.and.L.eq.2).or. &
             (I.eq.2.and.J.eq.3.and.K.eq.2.and.L.eq.3).or. &
             (I.eq.3.and.J.eq.3.and.K.eq.3.and.L.eq.3))then

           IJtype=10*I+J
           KLtype=10*K+L

           call lefthrr(RA,RB,quick_basis%KLMN(1:3,III),quick_basis%KLMN(1:3,JJJ),IJtype,coefangxiaoL,angxiaoL,numangularL)
           call lefthrr(RC,RD,quick_basis%KLMN(1:3,KKK),quick_basis%KLMN(1:3,LLL),KLtype,coefangxiaoR,angxiaoR,numangularR)

           Y=0.0d0
           do ixiao=1,numangularL
              do jxiao=1,numangularR
                 Y=Y+coefangxiaoL(ixiao)*coefangxiaoR(jxiao)* &
                      store(angxiaoL(ixiao),angxiaoR(jxiao))
              enddo
           enddo

           Y=Y*quick_basis%cons(III)*quick_basis%cons(JJJ)*quick_basis%cons(KKK)*quick_basis%cons(LLL)

        endif

        Ytemp=dabs(Y)
        if(dabs(Ytemp).gt.Ymax1)Ymax1=Ytemp

     enddo
  enddo

end subroutine classprim


#define OSHELL
#include "./include/cutoff.fh"
#undef OSHELL
#include "./include/cutoff.fh"


!---------------------------------------------------------------------!
! build_shell_pair_list                                               !
!                                                                     !
! Fill quick_spl with every shell pair (I,J), I <= J, whose Schwarz    !
! bound Q_IJ exceeds tau, without visiting all nshell^2 pairs.         !
!                                                                     !
! tau: a quartet is computed when Q_IJ Q_KL DNmax > integralCutoff,    !
! with Q_KL <= Qmax and DNmax <= 4 max|P|. adjust_Cutoff tightens the  !
! cutoff to 1e-11 as the density converges, so with the tightest value !
! the SCF can reach and |P| <= 2, a pair with Q_IJ below              !
! cut/(8 Qmax) can never contribute. tau keeps another factor 10.      !
!                                                                     !
! Candidates: Q_IJ carries exp(-ab/(a+b) R^2) for the most diffuse    !
! primitives a, b of the two shells, and ab/(a+b) >= min(a,b)/2, so a  !
! pair on atoms R apart is negligible once R^2 > 2 ln(1/eps)/min(a,b), !
! eps = 1e-3 tau. Atom pairs are found with a cell list, so the search !
! is linear in the number of atoms; Q is then computed with            !
! shellcutoff, exactly as schwarzoff does, for the candidates only.    !
!                                                                     !
! The primitive-pair data are computed per pair (set_local_pair), so   !
! the dense tables of getEriPrecomputables and schwarzoff are not      !
! needed. Runs on the master, like schwarzoff.                         !
!---------------------------------------------------------------------!
subroutine build_shell_pair_list(ierr)
  use quick_basis_module, only: quick_basis, nshell, jbasis
  use quick_molspec_module, only: xyz, natom
  use quick_method_module, only: quick_method
  use quick_constants_module, only: TEN_TO_MINUS11
  use quick_shellpair_module, only: quick_spl, free_shell_pair_list, prim_index, x_index
  use quick_files_module, only: iOutFile
  use quick_mpi_module, only: master
  use iso_fortran_env, only: int64

  implicit none
  integer, intent(inout) :: ierr

  integer, allocatable :: sh_first(:), sh_last(:), cell_head(:), cell_next(:), icell(:,:)
  integer, allocatable :: ish(:), jsh(:), order(:)
  double precision, allocatable :: amin_sh(:), amin_at(:), q(:)
  integer :: ii, jj, ips, a, b, cap, np, ncell(3), c(3), cb(3), dx, dy, dz, m, ib, j0
  double precision :: ymax, qv, cutmin, eps, rfac, h, lo(3), hi(3), r2, amin_all

  call free_shell_pair_list(quick_spl)
  call allocate_quick_cutoff
  call allocate_local_pair
  lp_on = .true.

  ! shell ranges per atom; shells are numbered atom by atom
  allocate(sh_first(natom), sh_last(natom), amin_sh(nshell), amin_at(natom))
  sh_first = 0
  sh_last = -1
  amin_at = huge(1.0d0)
  do ii = 1, nshell
     a = quick_basis%katom(ii)
     if (ii > 1) then
        if (a < quick_basis%katom(ii-1)) then
           ierr = 1
           write(iOutFile,'(" build_shell_pair_list: shells are not ordered by atom")')
           return
        endif
     endif
     if (sh_first(a) == 0) sh_first(a) = ii
     sh_last(a) = ii
     amin_sh(ii) = huge(1.0d0)
     do ips = 1, quick_basis%kprim(ii)
        amin_sh(ii) = min(amin_sh(ii), quick_basis%gcexpo(ips, quick_basis%ksumtype(ii)))
     enddo
     amin_at(a) = min(amin_at(a), amin_sh(ii))
  enddo

  ! threshold from the diagonal pairs
  quick_spl%qmax = 0.0d0
  do ii = 1, nshell
     call set_local_pair(ii, ii)
     call shellcutoff(ii, ii, ymax)
     quick_spl%qmax = max(quick_spl%qmax, dsqrt(ymax))
  enddo
  cutmin = min(quick_method%integralCutoff, TEN_TO_MINUS11)
  quick_spl%tau = cutmin / (80.0d0 * max(quick_spl%qmax, 1.0d0))
  eps = 1.0d-3 * quick_spl%tau
  rfac = 2.0d0 * log(1.0d0/eps)
  quick_spl%rext = rfac

  ! cell list over atoms, cells as large as the longest candidate distance
  amin_all = minval(amin_at)
  h = dsqrt(rfac/amin_all)
  lo = minval(xyz(:,1:natom), dim=2)
  hi = maxval(xyz(:,1:natom), dim=2)
  ncell = max(1, int((hi - lo)/h) + 1)
  allocate(cell_head(ncell(1)*ncell(2)*ncell(3)), cell_next(natom), icell(3,natom))
  cell_head = 0
  do a = natom, 1, -1
     icell(:,a) = min(ncell, int((xyz(:,a) - lo)/h) + 1)
     m = cell_index(icell(:,a))
     cell_next(a) = cell_head(m)
     cell_head(m) = a
  enddo

  cap = max(16*nshell, 1024)
  allocate(ish(cap), jsh(cap), q(cap))
  np = 0
  do a = 1, natom
     if (sh_first(a) == 0) cycle
     c = icell(:,a)
     do dz = -1, 1
     do dy = -1, 1
     do dx = -1, 1
        cb = c + [dx, dy, dz]
        if (any(cb < 1) .or. any(cb > ncell)) cycle
        b = cell_head(cell_index(cb))
        do while (b /= 0)
           if (b >= a .and. sh_first(b) /= 0) then
              r2 = sum((xyz(:,a) - xyz(:,b))**2)
              if (r2 <= rfac/min(amin_at(a), amin_at(b))) then
                 do ii = sh_first(a), sh_last(a)
                    j0 = sh_first(b)
                    if (b == a) j0 = ii
                    do jj = j0, sh_last(b)
                       if (r2 > rfac/min(amin_sh(ii), amin_sh(jj))) cycle
                       call set_local_pair(ii, jj)
                       call shellcutoff(ii, jj, ymax)
                       qv = dsqrt(ymax)
                       if (qv <= quick_spl%tau) cycle
                       if (np == cap) call grow()
                       np = np + 1
                       ish(np) = ii
                       jsh(np) = jj
                       q(np) = qv
                    enddo
                 enddo
              endif
           endif
           b = cell_next(b)
        enddo
     enddo
     enddo
     enddo
  enddo

  ! largest bound first
  allocate(order(np))
  call sort_desc(q(1:np), order)
  quick_spl%npair = np
  allocate(quick_spl%ish(np), quick_spl%jsh(np), quick_spl%q(np))
  quick_spl%ish = ish(order)
  quick_spl%jsh = jsh(order)
  quick_spl%q   = q(order)

  call fill_pair_primitive_data()

  call deallocate_local_pair
  call deallocate_quick_cutoff

  if (master) then
  write(iOutFile,'(" SHELL PAIR LIST: ",i0," of ",i0," pairs kept (",f6.2," %), Q > ",es9.2, &
       &", Qmax = ",es9.2)') quick_spl%npair, int(nshell,int64)*(nshell+1)/2, &
       100.0d0*dble(quick_spl%npair)/(0.5d0*dble(nshell)*dble(nshell+1)), quick_spl%tau, quick_spl%qmax
  write(iOutFile,'(" SHELL PAIR LIST: ",f0.1," MB of pair data, ",i0," primitive pairs, ",i0, &
       &" Xcoeff values (the dense tables hold ",f0.1," MB)")') &
       8.0d0*(6*quick_spl%nprim + quick_spl%nx + 3*np)/1.0d6, quick_spl%nprim, quick_spl%nx, &
       8.0d0*(dble(jbasis)**2*(6+16) + dble(nshell)**2)/1.0d6
  endif

contains

  ! Primitive-pair data of every listed pair, copied from set_local_pair;
  ! cutprim from the primitive Schwarz integrals of shellcutoff, which is
  ! run again for the listed pairs (the candidate loop does not keep them).
  subroutine fill_pair_primitive_data()
    integer :: p, ics, jcs, jps, ipp, it1, it2, nij
    integer(int64) :: qq, xx
    double precision :: ydum

    allocate(quick_spl%poff(np), quick_spl%xoff(np), quick_spl%ni(np), quick_spl%nj(np))
    quick_spl%nprim = 0
    quick_spl%nx = 0
    do p = 1, np
       ics = quick_spl%ish(p)
       jcs = quick_spl%jsh(p)
       nij = quick_basis%kprim(ics) * quick_basis%kprim(jcs)
       quick_spl%ni(p) = quick_basis%Qfinal(ics) - quick_basis%Qstart(ics) + 1
       quick_spl%nj(p) = quick_basis%Qfinal(jcs) - quick_basis%Qstart(jcs) + 1
       quick_spl%poff(p) = quick_spl%nprim
       quick_spl%xoff(p) = quick_spl%nx
       quick_spl%nprim = quick_spl%nprim + nij
       quick_spl%nx = quick_spl%nx + int(nij,int64) * quick_spl%ni(p) * quick_spl%nj(p)
    enddo
    allocate(quick_spl%Apri(quick_spl%nprim), quick_spl%Kpri(quick_spl%nprim), &
             quick_spl%cutprim(quick_spl%nprim), quick_spl%Ppri(3,quick_spl%nprim), &
             quick_spl%Xcoeff(quick_spl%nx))

    do p = 1, np
       ics = quick_spl%ish(p)
       jcs = quick_spl%jsh(p)
       call set_local_pair(ics, jcs)
       call shellcutoff(ics, jcs, ydum)
       do jps = 1, quick_basis%kprim(jcs)
          do ipp = 1, quick_basis%kprim(ics)
             qq = prim_index(quick_spl, p, ipp, jps, quick_basis%kprim(ics))
             quick_spl%Apri(qq) = lp_A(ipp,jps)
             quick_spl%Kpri(qq) = lp_K(ipp,jps)
             quick_spl%Ppri(:,qq) = lp_P(:,ipp,jps)
             quick_spl%cutprim(qq) = lp_cut(ipp,jps)
             do it2 = quick_basis%Qstart(jcs), quick_basis%Qfinal(jcs)
                do it1 = quick_basis%Qstart(ics), quick_basis%Qfinal(ics)
                   xx = x_index(quick_spl, p, ipp, jps, quick_basis%kprim(ics), quick_basis%kprim(jcs), &
                                it1 - quick_basis%Qstart(ics), it2 - quick_basis%Qstart(jcs))
                   quick_spl%Xcoeff(xx) = lp_X(ipp,jps,it1,it2)
                enddo
             enddo
          enddo
       enddo
    enddo
  end subroutine fill_pair_primitive_data

  integer function cell_index(cc)
    integer, intent(in) :: cc(3)
    cell_index = cc(1) + ncell(1)*((cc(2)-1) + ncell(2)*(cc(3)-1))
  end function cell_index

  subroutine grow()
    integer, allocatable :: ti(:)
    double precision, allocatable :: tq(:)
    allocate(ti(2*cap))
    ti(1:cap) = ish; call move_alloc(ti, ish)
    allocate(ti(2*cap))
    ti(1:cap) = jsh; call move_alloc(ti, jsh)
    allocate(tq(2*cap))
    tq(1:cap) = q; call move_alloc(tq, q)
    cap = 2*cap
  end subroutine grow

end subroutine build_shell_pair_list


!---------------------------------------------------------------------!
! check_shell_pair_list                                               !
!                                                                     !
! Compare quick_spl with the dense Ycutoff from schwarzoff and print a !
! summary: every pair with Ycutoff > tau must be in the list, with the !
! same bound. Only meaningful while the dense table still exists.      !
!---------------------------------------------------------------------!
subroutine check_shell_pair_list(io)
  use quick_basis_module, only: nshell, jbasis, Ycutoff, quick_basis, Apri, Kpri, Ppri, cutprim
  use quick_shellpair_module, only: quick_spl, prim_index, x_index
  use iso_fortran_env, only: int64

  implicit none
  integer, intent(in) :: io

  integer :: ii, jj, p, ndense, nmissed, ics, jcs, ipp, jps, NA, NB, it1, it2
  integer(int64) :: qq, xx
  double precision :: dq, dprim, dx
  logical, allocatable :: listed(:,:)

  allocate(listed(nshell,nshell))
  listed = .false.
  dq = 0.0d0
  do p = 1, quick_spl%npair
     listed(quick_spl%ish(p), quick_spl%jsh(p)) = .true.
     dq = max(dq, abs(quick_spl%q(p) - Ycutoff(quick_spl%ish(p), quick_spl%jsh(p))))
  enddo
  ndense = 0
  nmissed = 0
  do jj = 1, nshell
     do ii = 1, jj
        if (Ycutoff(ii,jj) > quick_spl%tau) then
           ndense = ndense + 1
           if (.not. listed(ii,jj)) nmissed = nmissed + 1
        endif
     enddo
  enddo

  write(io,'(" SHELL PAIR LIST CHECK: ",i0," dense pairs above threshold, ",i0, &
       &" missing from the list, max |dQ| = ",es9.2)') ndense, nmissed, dq

  ! per-pair primitive data against the dense tables, for every listed pair;
  ! on the on-the-fly path (dc_eri_onthefly) the dense tables don't exist
  if (.not. (allocated(Apri) .and. allocated(cutprim) .and. allocated(quick_basis%Xcoeff))) then
     write(io,'(" PRIMITIVE PAIR DATA: ",i0," primitive pairs, ",i0," Xcoeff values;", &
          &" no dense primitive tables to compare with (on-the-fly integrals)")') quick_spl%nprim, quick_spl%nx
     return
  endif
  dprim = 0.0d0
  dx = 0.0d0
  do p = 1, quick_spl%npair
     ics = quick_spl%ish(p)
     jcs = quick_spl%jsh(p)
     do jps = 1, quick_basis%kprim(jcs)
        do ipp = 1, quick_basis%kprim(ics)
           NA = quick_basis%kstart(ics) + ipp - 1
           NB = quick_basis%kstart(jcs) + jps - 1
           qq = prim_index(quick_spl, p, ipp, jps, quick_basis%kprim(ics))
           dprim = max(dprim, abs(quick_spl%Apri(qq) - Apri(NA,NB)), abs(quick_spl%Kpri(qq) - Kpri(NA,NB)), &
                       abs(quick_spl%cutprim(qq) - cutprim(NA,NB)), maxval(abs(quick_spl%Ppri(:,qq) - Ppri(:,NA,NB))))
           do it2 = quick_basis%Qstart(jcs), quick_basis%Qfinal(jcs)
              do it1 = quick_basis%Qstart(ics), quick_basis%Qfinal(ics)
                 xx = x_index(quick_spl, p, ipp, jps, quick_basis%kprim(ics), quick_basis%kprim(jcs), &
                              it1 - quick_basis%Qstart(ics), it2 - quick_basis%Qstart(jcs))
                 dx = max(dx, abs(quick_spl%Xcoeff(xx) - quick_basis%Xcoeff(NA,NB,it1,it2)))
              enddo
           enddo
        enddo
     enddo
  enddo
  write(io,'(" PRIMITIVE PAIR DATA: ",i0," primitive pairs, ",i0," Xcoeff values (dense: ",i0, &
       &" and ",i0,"); max |diff| vs dense: Apri/Kpri/Ppri/cutprim ",es9.2,", Xcoeff ",es9.2)') &
       quick_spl%nprim, quick_spl%nx, int(jbasis,int64)**2, 16_int64*int(jbasis,int64)**2, dprim, dx
end subroutine check_shell_pair_list


! order(:) such that v(order) is descending (heapsort; npair can be 1e7)
subroutine sort_desc(v, order)
  implicit none
  double precision, intent(in) :: v(:)
  integer, intent(out) :: order(:)
  integer :: n, i, last, t

  n = size(v)
  order = [(i, i = 1, n)]
  do i = n/2, 1, -1
     call sift(i, n)
  enddo
  do last = n, 2, -1
     t = order(1); order(1) = order(last); order(last) = t
     call sift(1, last-1)
  enddo
contains
  ! min-heap on v, so popping to the end leaves v(order) descending
  subroutine sift(start, nend)
    integer, intent(in) :: start, nend
    integer :: root, child, s
    root = start
    do
       child = 2*root
       if (child > nend) exit
       if (child < nend) then
          if (v(order(child+1)) < v(order(child))) child = child + 1
       endif
       if (v(order(child)) < v(order(root))) then
          s = order(root); order(root) = order(child); order(child) = s
          root = child
       else
          exit
       endif
    enddo
  end subroutine sift
end subroutine sort_desc


end module quick_cutoff_module
