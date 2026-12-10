#include "util.fh"

  subroutine uscf_operatordc(deltaO)
  !-------------------------------------------------------
  !  The purpose of this subroutine is to form the operator matrix
  !  for a full Hartree-Fock/DFT calculation, i.e. the Fock matrix.  The
  !  Fock matrix is as follows:  O(I,J) =  F(I,J) = KE(I,J) + IJ attraction
  !  to each atom + repulsion_prim
  !  with each possible basis  - 1/2 exchange with each
  !  possible basis. Note that the Fock matrix is symmetric.
  !  This code now also does all the HF energy calculation. Ed.
  !-------------------------------------------------------
     use quick_calculated_module, only: quick_qm_struct
     use quick_method_module, only: quick_method
     use quick_scratch_module, only: quick_scratch
     use quick_basis_module, only: nbasis, jshell, cutmatrix, dense_prim_tables
#if defined(MPIV)
     use quick_basis_module, only: mpi_jshelln, mpi_jshell
#endif
     use quick_timer_module, only: timer_begin, timer_end, timer_cumer
     use quick_cutoff_module, only: oshell_density_cutoff
     use quick_dnc_screen_module, only: scr_on, scr_update, scr_check, screen_check_on
     use quick_files_module, only: iOutFile
     use quick_eri_oshell_module, only: getOshellEriDC, getOshellEriEnergy, getOshellEriDCPairs
     use quick_shellpair_module, only: quick_spl
     use quick_oei_module, only:get1eEnergy, get1e
     use quick_mpi_module, only: master

#if defined(MPIV)
     use quick_mpi_module, only: bMPI, quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
     use mpi
#endif
  
     implicit none
  !   double precision oneElecO(nbasis,nbasis)
     logical, intent(in) :: deltaO
     integer II,JJ,KK,LL,NBI1,NBI2,NBJ1,NBJ2,NBK1,NBK2,NBL1,NBL2, I, J
     common /hrrstore/II,JJ,KK,LL,NBI1,NBI2,NBJ1,NBJ2,NBK1,NBK2,NBL1,NBL2
     double precision tst, te, tred
#ifdef MPIV
     integer ierror
     double precision :: Eelsum, Excsum, aelec, belec
  
     quick_scratch%osum=0.0d0
     quick_scratch%obsum=0.0d0
     Eelsum=0.0d0
     Excsum=0.0d0
     aelec=0.0d0
     belec=0.0d0
#endif
  
     quick_qm_struct%o  = 0.0d0
     quick_qm_struct%ob = 0.0d0
     quick_qm_struct%Eel=0.0d0
  
  !-----------------------------------------------------------------
  !  Step 1. evaluate 1e integrals
  !-----------------------------------------------------------------
  
  !  if only calculate operation difference
     if (deltaO) then
  !     save density matrix
        quick_qm_struct%denseSave(:,:) = quick_qm_struct%dense(:,:)
        quick_qm_struct%densebSave(:,:) = quick_qm_struct%denseb(:,:)
  
        quick_qm_struct%dense=quick_qm_struct%dense-quick_qm_struct%denseOld
        quick_qm_struct%denseb=quick_qm_struct%denseb-quick_qm_struct%densebOld

        ! FIX: restore oSave/obSave on master only under MPI, same bug and
        ! same fix as scf_operatordc (dnc_scf_operator.f90). quick_qm_struct%o
        ! and %ob were already zeroed above (every rank); each rank then
        ! accumulates only its own partial slice of the fresh two-electron
        ! contributions, and the MPI_REDUCE(SUM) further down sums every
        ! rank's o/ob together. Restoring the complete oSave/obSave on EVERY
        ! rank here made that reduce sum nranks copies of them instead of
        ! one, growing the operator (and total energy) by ~nranks every
        ! cycle once this deltaO path activates (jscf>=ncyc, default cycle
        ! 3) -- confirmed on ene_c2h5rad_uhf_631gss_divcon_atom, the one UHF
        ! test among the 4 that kept failing after the RHF-only fix.
#if defined(MPIV)
        if (bMPI .and. .not.master) then
           ! leave quick_qm_struct%o/%ob at the zero set above
        else
#endif
        if(quick_method%dft)then
          quick_qm_struct%o=quick_qm_struct%oSave-quick_qm_struct%oxc
          quick_qm_struct%ob=quick_qm_struct%obSave-quick_qm_struct%obxc
        else
          quick_qm_struct%o(:,:) = quick_qm_struct%oSave(:,:)
          quick_qm_struct%ob(:,:) = quick_qm_struct%obSave(:,:)
        endif
#if defined(MPIV)
        endif
#endif
     endif

     ! Pair-list screening data: on the DnC patterns when scr_on, else the
     ! dense cutmatrix. QUICK_SCREEN_CHECK keeps both and compares them.
     if (scr_on) then
        call scr_update(quick_qm_struct%dense, quick_qm_struct%denseb)
        ! the dense cutmatrix exists only for the check modes that keep the
        ! old tables (QUICK_SCREEN_CHECK, QUICK_PAIR_ERI_CHECK, ...); keep
        ! it current for them, and compare when asked
        if (allocated(cutmatrix)) then
           call oshell_density_cutoff
           if (screen_check_on()) call scr_check(iOutFile)
        endif
     else
        call oshell_density_cutoff
     endif
   
#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif
  
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
     if (quick_method%bGPU) then

        if (quick_method%DivCon .and. quick_method%densdiis .and. &
            .not.quick_method%dcmp2only .and. .not.quick_method%MP2 .and. &
            .not.quick_method%grad .and. .not.quick_method%opt .and. &
            .not.quick_method%freq .and. master) then
           write(iOutfile,'(" @ DEBUG [DnC+DENSDIIS, single-point, open-shell]: uploading dense &
              &O/P/Ob/Pb to GPU this iteration, nbasis=",i0,", ~",f10.3," GB each (~",f10.3, &
              &" GB combined for all 4)")') &
              nbasis, dble(nbasis)*dble(nbasis)*8.0d0/1024.0d0**3, &
              4.0d0*dble(nbasis)*dble(nbasis)*8.0d0/1024.0d0**3
           call flush(iOutfile)
        endif

        call gpu_upload_calculated(quick_qm_struct%o,quick_qm_struct%co, &
        quick_qm_struct%vec,quick_qm_struct%dense)
        call gpu_upload_cutoff(cutmatrix,quick_method%integralCutoff,quick_method%primLimit,quick_method%DMCutoff,&
                               quick_method%coreIntegralCutoff)
        call gpu_upload_calculated_beta(quick_qm_struct%ob,quick_qm_struct%denseb)
     endif
#endif

     call get1e(deltaO)
     
     if (.not. deltaO) then
       quick_qm_struct%ob(:,:) = quick_qm_struct%o(:,:)
     endif
  
     if(quick_method%printEnergy) call get1eEnergy(deltaO)

!     if (quick_method%nodirect) then
!#ifdef CUDA
!        call gpu_addint(quick_qm_struct%o, intindex, intFileName)
!#else
!#ifndef MPI
        !call addInt
!#endif
!#endif
!     else
  !-----------------------------------------------------------------
  ! Step 2. evaluate 2e integrals
  !-----------------------------------------------------------------
  !
  ! The previous two terms are the one electron part of the Fock matrix.
  ! The next two terms define the two electron part.
  !-----------------------------------------------------------------

  !  Start the timer for 2e-integrals
     RECORD_TIME(timer_begin%T2e)

#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
        if (quick_method%bGPU) then   
       
           call gpu_get_oshell_eri(deltaO, quick_qm_struct%o, quick_qm_struct%ob)

        else                                  
#endif
  !  Schwartz cutoff is implemented here. (ab|cd)**2<=(ab|ab)*(cd|cd)
  !  Reference: Strout DL and Scuseria JCP 102(1995),8448.
  
#if defined MPIV && !defined CUDA_MPIV && !defined HIP_MPIV
  !  Every nodes will take about jshell/nodes shells integrals such as 1 water, which has 
  !  4 jshell, and 2 nodes will take 2 jshell respectively.
     if(bMPI) then
        if (quick_spl%npair > 0) then
           ! pair-list build, bra pairs dealt round-robin over the ranks
           call getOshellEriDCPairs(quick_comm_rank+1, quick_comm_size)
        else
           if (.not. dense_prim_tables) then
              call PrtErr(iOutFile, 'DnC Fock build: empty shell-pair list and no dense tables')
              call quick_exit(iOutFile, 1)
           endif
           do i=1,mpi_jshelln(quick_comm_rank)
              ii=mpi_jshell(quick_comm_rank,i)
              call getOshellEriDC(II)
           enddo
        endif
     else
        if (quick_spl%npair > 0) then
           call dnc_two_electron_serial_open()
        else
           if (.not. dense_prim_tables) then
              call PrtErr(iOutFile, 'DnC Fock build: empty shell-pair list and no dense tables')
              call quick_exit(iOutFile, 1)
           endif
           do II=1,jshell
              call getOshellEriDC(II)
           enddo
        endif
     endif
#else
        if (quick_spl%npair > 0) then
           call dnc_two_electron_serial_open()
        else
           if (.not. dense_prim_tables) then
              call PrtErr(iOutFile, 'DnC Fock build: empty shell-pair list and no dense tables')
              call quick_exit(iOutFile, 1)
           endif
           do II=1,jshell
              call getOshellEriDC(II)
           enddo
        endif
#endif
  
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
        endif                             
#endif
!     endif
  
  !  Remember the operator is symmetric
     call copySym(quick_qm_struct%o,nbasis)
     call copySym(quick_qm_struct%ob,nbasis)

  !  recover density if calculate difference
     if (deltaO) quick_qm_struct%dense(:,:) = quick_qm_struct%denseSave(:,:)
     if (deltaO) quick_qm_struct%denseb(:,:) = quick_qm_struct%densebSave(:,:)
  
  !  Give the energy, E=1/2*sigma[i,j](Pij*(Fji+Hcoreji))
     if(quick_method%printEnergy) call getOshellEriEnergy

#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif
  
  !  Terminate the timer for 2e-integrals
     RECORD_TIME(timer_end%T2e)
  
  !  add the time to cumer
     timer_cumer%T2e=timer_cumer%T2e+timer_end%T2e-timer_begin%T2e
  
  !-----------------------------------------------------------------
  !  Step 3. If DFT, evaluate the exchange/correlation contribution 
  !          to the operator
  !-----------------------------------------------------------------
  
#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif
  
     if (quick_method%DFT) then
  
  !  Start the timer for exchange correlation calculation
        RECORD_TIME(timer_begin%TEx)
  
  !  Calculate exchange correlation contribution & add to operator    
        call get_oshell_xc(deltaO)
  
  !  Remember the operator is symmetric
        call copySym(quick_qm_struct%o,nbasis)
        call copySym(quick_qm_struct%ob,nbasis)
  
#ifdef MPIV
     call MPI_BARRIER(quick_comm,quick_mpi_error)
#endif
  
  !  Stop the exchange correlation timer
        RECORD_TIME(timer_end%TEx)
  
  !  Add time total time
        timer_cumer%TEx=timer_cumer%TEx+timer_end%TEx-timer_begin%TEx
     endif

#ifdef MPIV
  !  MPI reduction operations
  
     call MPI_BARRIER(quick_comm,quick_mpi_error)
  
     RECORD_TIME(timer_begin%TEred)
  
     if (quick_method%DFT) then
     call MPI_REDUCE(quick_qm_struct%Exc, Excsum, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     call MPI_REDUCE(quick_qm_struct%aelec, aelec, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
     call MPI_REDUCE(quick_qm_struct%belec, belec, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
  
     if(master) then
       quick_qm_struct%Exc = Excsum
       quick_qm_struct%aelec  = aelec
       quick_qm_struct%belec  = belec
     endif
     endif
  
     call MPI_REDUCE(quick_qm_struct%o, quick_scratch%osum, nbasis*nbasis, mpi_double_precision, MPI_SUM, 0, &
     quick_comm, IERROR)
     call MPI_REDUCE(quick_qm_struct%ob, quick_scratch%obsum, nbasis*nbasis, mpi_double_precision, MPI_SUM, 0, &
     quick_comm, IERROR)

     call MPI_REDUCE(quick_qm_struct%Eel, Eelsum, 1, mpi_double_precision, MPI_SUM, 0, quick_comm, IERROR)
  
     if(master) then
       quick_qm_struct%o(:,:)  = quick_scratch%osum(:,:)
       quick_qm_struct%ob(:,:) = quick_scratch%obsum(:,:)
       quick_qm_struct%Eel     = Eelsum
     endif

     ! FIX: broadcast the fully-combined alpha/beta operators to every rank
     ! -- see the matching fix in dnc_scf_operator.f90 (scf_operatordc) for
     ! the full explanation. Without this, oSave/obSave (saved below) only
     ! ever held each rank's own partial GPU/MPI partition slice instead of
     ! the complete previous Fock matrices, breaking the deltaO
     ! acceleration restore at the top of the next cycle.
     call MPI_BCAST(quick_qm_struct%o, nbasis*nbasis, mpi_double_precision, 0, quick_comm, quick_mpi_error)
     call MPI_BCAST(quick_qm_struct%ob, nbasis*nbasis, mpi_double_precision, 0, quick_comm, quick_mpi_error)

     RECORD_TIME(timer_end%TEred)
     timer_cumer%TEred=timer_cumer%TEred+timer_end%TEred-timer_begin%TEred

#endif

     ! Save the fully-combined operators for the deltaO acceleration path's
     ! restore at the top of the next cycle (see dnc_scf_operator.f90 for
     ! the full explanation).
     quick_qm_struct%oSave(:,:) = quick_qm_struct%o(:,:)
     quick_qm_struct%obSave(:,:) = quick_qm_struct%ob(:,:)

    return
  
contains

  !-----------------------------------------------------------------
  ! Serial pair-list two-electron build.
  !-----------------------------------------------------------------
  subroutine dnc_two_electron_serial_open()
     call getOshellEriDCPairs(1, 1)
  end subroutine dnc_two_electron_serial_open

  end subroutine uscf_operatordc
  
  subroutine get_oshell_xc(deltaO)
  !----------------------------------------------------------------
  !  The purpose of this subroutine is to calculate the exchange
  !  correlation contribution to the Fock operator. 
  !  The angular grid code came from CCL.net.  The radial grid
  !  formulas (position and wieghts) is from Gill, Johnson and Pople,
  !  Chem. Phys. Lett. v209, n 5+6, 1993, pg 506-512.  The weighting scheme
  !  is from Stratmann, Scuseria, and Frisch, Chem. Phys. Lett., v 257,
  !  1996, pg 213-223.
  !
  !  The actual element is:
  !  F alpha mu nu = Integral((df/drhoa Phimu Phinu)+
  !  (2 df/dgaa Grad(rho a) + df/dgab Grad(rho b)) doT Grad(Phimu Phinu))
  !  where F alpha mu nu is the the alpha spin portion of the operator matrix
  !  element mu, nu,
  !  df/drhoa is the derivative of the functional by the alpha density,
  !  df/dgaa is the derivative of the functional by the alpha gradient
  !  invariant, i.e. the dot product of the gradient of the alpha
  !  density with itself.
  !  df/dgab is the derivative of the functional by the dot product of
  !  the gradient of the alpha density with the beta density.
  !  Grad(Phimu Phinu) is the gradient of Phimu times Phinu. 
  !----------------------------------------------------------------
     use quick_calculated_module, only: quick_qm_struct
     use quick_method_module, only: quick_method
     use quick_basis_module, only: nbasis, phixiao, dphidxxiao, dphidyxiao, dphidzxiao
     use quick_gridpoints_module
     use quick_dft_module, only: b3lypf, b3lyp_e, becke, becke_e, lyp, lyp_e
     use xc_f90_types_m
     use xc_f90_lib_m

#if defined(MPIV)
     use quick_mpi_module, only: bMPI, master, quick_comm, quick_comm_rank, quick_mpi_error
     use mpi
#endif

     implicit none

     !integer II,JJ,KK,LL,NBI1,NBI2,NBJ1,NBJ2,NBK1,NBK2,NBL1,NBL2, I, J
     !common /hrrstore/II,JJ,KK,LL,NBI1,NBI2,NBJ1,NBJ2,NBK1,NBK2,NBL1,NBL2

     logical, intent(in) :: deltaO
     double precision, dimension(2) :: libxc_rho
     double precision, dimension(3) :: libxc_sigma
     double precision, dimension(1) :: libxc_exc
     double precision, dimension(2) :: libxc_vrho
     double precision, dimension(3) :: libxc_vsigma
     type(xc_f90_pointer_t), dimension(quick_method%nof_functionals) :: xc_func
     type(xc_f90_pointer_t), dimension(quick_method%nof_functionals) :: xc_info   
     integer :: iatm, ibas, ibin, icount, ifunc, igp, jbas, jcount, ierror 
!     double precision :: density, densityb, densitysum, dfdgaa, dfdgaa2, dfdgab, dfdgbb,&
!     dfdgab2, dfdr, dfdrb, dfdr2, dphi2dx, dphi2dy, dphi2dz, dphidx, dphidy, dphidz, &
!     gax, gay, gaz, gbx, gby, gbz, gridx, gridy, gridz, phi, phi2, quicktest, &
!     sigma, sswt, temp, tempgx, tempgy, tempgz, tsttmp_exc, tsttmp_vrhoa, &
!     tsttmp_vsigmaa, weight, xdot, ydot, zdot, xiaodot, zkec, Ex, Ec, Eelxc
 
      double precision :: density, densityb, densitysum, dfdgaa, dfdgaa2, dfdgab, dfdgbb, &
      dfdgab2, dfdr, dfdrb, dfdr2, dphi2dx, dphi2dy, dphi2dz, dphidx, dphidy, dphidz, &
      gax, gay, gaz, gbx, gby, gbz, gaa, gab, gbb, gridx, gridy, gridz, phi, phi2, quicktest, &
      sigma, sswt, temp, tempgx, tempgy, tempgz, tsttmp_exc, tsttmp_vrhoa, &
      tsttmp_vsigmaa, weight, xdot, ydot, zdot, xiaodot, zkec, Ex, Ec, Eelxc, excpp, &
      xdotb, ydotb, zdotb

 
#ifdef MPIV
     integer :: i, ii, irad_end, irad_init, jj
#endif
  
     quick_qm_struct%Exc=0.0d0
     quick_qm_struct%aelec=0.d0
     quick_qm_struct%belec=0.d0
  
  
#if defined CUDA || defined CUDA_MPIV || defined HIP || defined HIP_MPIV
  
     if(quick_method%bGPU) then
        if(deltaO) then
          call gpu_upload_density_matrix(quick_qm_struct%dense)
          call gpu_upload_beta_density_matrix(quick_qm_struct%denseb)
        endif

        quick_qm_struct%oxc=quick_qm_struct%o
        quick_qm_struct%obxc=quick_qm_struct%ob

        call gpu_get_oshell_xc(quick_qm_struct%Exc, quick_qm_struct%aelec, quick_qm_struct%belec, quick_qm_struct%o, &
        quick_qm_struct%ob)

        quick_qm_struct%oxc=quick_qm_struct%o-quick_qm_struct%oxc
        quick_qm_struct%obxc=quick_qm_struct%ob-quick_qm_struct%obxc

     endif
#else
 
     quick_qm_struct%oxc=0.0d0
     quick_qm_struct%obxc=0.0d0   
 
     if(quick_method%uselibxc) then
  !  Initiate the libxc functionals
        do ifunc=1, quick_method%nof_functionals
          call xc_f90_func_init(xc_func(ifunc), xc_info(ifunc), &
          quick_method%functional_id(ifunc),XC_POLARIZED)
        enddo
     endif
  
  
#if defined MPIV && !defined CUDA_MPIV && !defined HIP_MPIV
        if(bMPI) then
           irad_init = quick_dft_grid%igridptll(quick_comm_rank+1)
           irad_end = quick_dft_grid%igridptul(quick_comm_rank+1)
        else
           irad_init = 1
           irad_end = quick_dft_grid%nbins
        endif
     do Ibin=irad_init, irad_end
     
#else
      do Ibin=1, quick_dft_grid%nbins
#endif
  
          Igp=quick_dft_grid%bin_counter(Ibin)+1
  
          do while(Igp < quick_dft_grid%bin_counter(Ibin+1)+1)
  
             gridx=quick_dft_grid%gridxb(Igp)
             gridy=quick_dft_grid%gridyb(Igp)
             gridz=quick_dft_grid%gridzb(Igp)
  
             sswt=quick_dft_grid%gridb_sswt(Igp)
             weight=quick_dft_grid%gridb_weight(Igp)
             Iatm=quick_dft_grid%gridb_atm(Igp)
  
              if (weight < quick_method%DMCutoff ) then
                 continue
              else
  
                 icount=quick_dft_grid%basf_counter(Ibin)+1
                 do while (icount < quick_dft_grid%basf_counter(Ibin+1)+1)
                 Ibas=quick_dft_grid%basf(icount)+1
                    call pteval_new_imp(gridx,gridy,gridz,phi,dphidx,dphidy, &
                    dphidz,Ibas,icount)
                    phixiao(Ibas)=phi
                    dphidxxiao(Ibas)=dphidx
                    dphidyxiao(Ibas)=dphidy
                    dphidzxiao(Ibas)=dphidz
  
                    icount=icount+1
                 enddo
  
  !  Next, evaluate the densities at the grid point and the gradient
  !  at that grid point.
  
  !               call denspt(gridx,gridy,gridz,density,densityb,gax,gay,gaz, &
  !               gbx,gby,gbz)
  
                 call denspt_oshell(gridx,gridy,gridz,density,densityb,gax,gay,gaz, &
                 gbx,gby,gbz,Ibin)
  
                 if ((density < quick_method%DMCutoff) .and. (densityb < quick_method%DMCutoff)) then
                    continue
                 else
  
  !  This allows the calculation of the derivative of the functional with regard to the 
  !  density (dfdr), with regard to the alpha-alpha density invariant (df/dgaa), and the
  !  alpha-beta density invariant.
 
                    gaa = (gax*gax+gay*gay+gaz*gaz)
                    gbb = (gbx*gbx+gby*gby+gbz*gbz)
                    gab = (gax*gbx+gay*gby+gaz*gbz)
               
                    libxc_rho(1)=density
                    libxc_rho(2)=densityb
               
                    libxc_sigma(1)=gaa
                    libxc_sigma(2)=gab
                    libxc_sigma(3)=gbb
               
                    excpp=0.0d0
                    dfdr=0.0d0
                    dfdrb=0.0d0
               
                    dfdgaa=0.0d0
                    dfdgab=0.0d0
                    dfdgbb=0.0d0 
  
                    if(quick_method%uselibxc) then
                       do ifunc=1, quick_method%nof_functionals
                          select case(xc_f90_info_family(xc_info(ifunc)))
                             case(XC_FAMILY_LDA)
                                call xc_f90_lda_exc_vxc(xc_func(ifunc),1,libxc_rho(1), &
                                libxc_exc(1), libxc_vrho(1))
                                libxc_vsigma(1) = 0.0d0
                                libxc_vsigma(2) = 0.0d0
                                libxc_vsigma(3) = 0.0d0
                             case(XC_FAMILY_GGA, XC_FAMILY_HYB_GGA)
                                call xc_f90_gga_exc_vxc(xc_func(ifunc),1,libxc_rho(1), libxc_sigma(1), &
                                libxc_exc(1), libxc_vrho(1), libxc_vsigma(1))
                          end select
  
                          excpp=excpp+libxc_exc(1)
                          dfdr=dfdr+libxc_vrho(1)
                          dfdrb=dfdrb+libxc_vrho(2)
                        
                          dfdgaa=dfdgaa+libxc_vsigma(1)
                          dfdgab=dfdgab+libxc_vsigma(2)
                          dfdgbb=dfdgbb+libxc_vsigma(3)
                       enddo

                       zkec=(density+densityb)*excpp 
  
  !  Calculate the first term in the dot product shown above,
  !  i.e.: (2 df/dgaa Grad(rho a) + df/dgab Grad(rho b)) doT Grad(Phimu Phinu))

                       xdot = 2.d0*dfdgaa*gax + dfdgab*gbx
                       ydot = 2.d0*dfdgaa*gay + dfdgab*gby
                       zdot = 2.d0*dfdgaa*gaz + dfdgab*gbz
          
                       xdotb = 2.d0*dfdgbb*gbx + dfdgab*gax
                       ydotb = 2.d0*dfdgbb*gby + dfdgab*gay
                       zdotb = 2.d0*dfdgbb*gbz + dfdgab*gaz
  
                    elseif(quick_method%BLYP) then
  
                    !   call becke_E(density, densityb, gax, gay, gaz, gbx, gby,gbz, Ex)
                    !   call lyp_e(density, densityb, gax, gay, gaz, gbx, gby, gbz,Ec)
  
                    !   zkec=Ex+Ec
                       
                    !   call becke(density, gax, gay, gaz, gbx, gby, gbz, dfdr, dfdgaa, dfdgab)
                    !   call lyp(density, densityb, gax, gay, gaz, gbx, gby, gbz, dfdr2, dfdgaa2, dfdgab2)
  
                    !   dfdr = dfdr + dfdr2
                    !   dfdgaa = dfdgaa + dfdgaa2
                    !   dfdgab = dfdgab + dfdgab2
  
                    !   xdot = 2.d0*dfdgaa*gax + dfdgab*gbx
                    !   ydot = 2.d0*dfdgaa*gay + dfdgab*gby
                    !   zdot = 2.d0*dfdgaa*gaz + dfdgab*gbz
  
                    elseif(quick_method%B3LYP) then
  
                    !   call b3lyp_e(densitysum, sigma, zkec)
                    !   call b3lypf(densitysum, sigma, dfdr, xiaodot)
  
                    !   xdot=xiaodot*gax
                    !   ydot=xiaodot*gay
                    !   zdot=xiaodot*gaz
  
                    endif

                    quick_qm_struct%Exc = quick_qm_struct%Exc + zkec*weight
  
                    quick_qm_struct%aelec = weight*density+quick_qm_struct%aelec
                    quick_qm_struct%belec = weight*densityb+quick_qm_struct%belec
  
  !  Now loop over basis functions and compute the addition to the matrix element.
  !                  do Ibas=1,nbasis
                    icount=quick_dft_grid%basf_counter(Ibin)+1
                    do while (icount < quick_dft_grid%basf_counter(Ibin+1)+1)
                    Ibas=quick_dft_grid%basf(icount)+1
  
                       phi=phixiao(Ibas)
                       dphidx=dphidxxiao(Ibas)
                       dphidy=dphidyxiao(Ibas)
                       dphidz=dphidzxiao(Ibas)
                       quicktest = DABS(dphidx+dphidy+dphidz+phi)
  
                       if (quicktest < quick_method%XCCutoff ) then
                          continue
                       else
                          jcount=icount
                          do while(jcount<quick_dft_grid%basf_counter(Ibin+1)+1)
                          Jbas = quick_dft_grid%basf(jcount)+1
                          !do Jbas=Ibas,nbasis
                             phi2=phixiao(Jbas)
                             dphi2dx=dphidxxiao(Jbas)
                             dphi2dy=dphidyxiao(Jbas)
                             dphi2dz=dphidzxiao(Jbas)
                             temp = phi*phi2
                             tempgx = phi*dphi2dx + phi2*dphidx
                             tempgy = phi*dphi2dy + phi2*dphidy
                             tempgz = phi*dphi2dz + phi2*dphidz
                             quick_qm_struct%oxc(Jbas,Ibas)=quick_qm_struct%oxc(Jbas,Ibas)+(temp*dfdr+&
                             xdot*tempgx+ydot*tempgy+zdot*tempgz)*weight

                             quick_qm_struct%obxc(Jbas,Ibas)=quick_qm_struct%obxc(Jbas,Ibas)+(temp*dfdrb+&
                             xdotb*tempgx+ydotb*tempgy+zdotb*tempgz)*weight

                             jcount=jcount+1
                          enddo
                       endif
                       icount=icount+1
                    enddo
                 endif
              endif
           !enddo
  
           Igp=Igp+1
        enddo
     enddo
  
     if(quick_method%uselibxc) then
  !  Uninitilize libxc functionals
        do ifunc=1, quick_method%nof_functionals
           call xc_f90_func_end(xc_func(ifunc))
        enddo
     endif

  !  Update KS operators
     quick_qm_struct%o=quick_qm_struct%o+quick_qm_struct%oxc
     quick_qm_struct%ob=quick_qm_struct%ob+quick_qm_struct%obxc

#endif

  !  Add the exchange correlation energy to total electronic energy
     quick_qm_struct%Eel    = quick_qm_struct%Eel+quick_qm_struct%Exc
  
     return
  
  end subroutine get_oshell_xc
