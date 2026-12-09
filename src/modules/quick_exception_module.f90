!---------------------------------------------------------------------!
! Created by Madu Manathunga on 02/25/2020                            !
!                                                                     !
! Copyright (C) 2020-2021 Merz lab                                    !
! Copyright (C) 2020-2021 Götz lab                                    !
!                                                                     !
! This Source Code Form is subject to the terms of the Mozilla Public !
! License, v. 2.0. If a copy of the MPL was not distributed with this !
! file, You can obtain one at http://mozilla.org/MPL/2.0/.            !
!_____________________________________________________________________!

!---------------------------------------------------------------------!
! This module performs exception handling in QUICK.                   !
!_____________________________________________________________________!

#include "util.fh"

module quick_exception_module

  implicit none
  private
  public :: RaiseException

  interface RaiseException
    module procedure raise_exception
  end interface

contains

  ! raises exceptions
  subroutine raise_exception(ierr)

    implicit none
    integer, intent(inout) :: ierr

    if (ierr /= 0) then
      call print_exception(ierr)
      call quick_exit(OUTFILEHANDLE,1)
    endif

  end subroutine raise_exception

  ! picks an error message and prints
  subroutine print_exception(ierr)

    implicit none
    integer, intent(in) :: ierr
    character(len=200) :: msg = ''

    select case(ierr)

    case(10)
      msg='f basis functions are currently not supported.'

    case(11)
      msg='UHF/UDFT is currently not implemented.'

    case(12)
      msg='Failed to overwrite file.'

    case(13)
      msg='Failed to open input file.'

    case(14)
      msg='Failed to open output file.'

    case(15)
      msg='Failed to open basis file.'

    case(16)
#if defined(RESTART_HDF5)
      msg='Failed to open .h5 file.'
#else
      msg='Failed to open .dat file.'
#endif

    case(17)
      msg='Failed to open file.'

    case(18)
      msg='Atom out of range for core.'

    case(19)
      msg='Systems with unpaired electrons require UHF/UDFT calculations.'

    case(20)
      msg='Higher multiplicities require UHF/UDFT calculations.'

    case(21)
      msg='Incorrect number of electrons for a doublet.'

    case(22)
      msg='Incorrect number of electrons for a triplet.'

    case(23)
      msg='Incorrect number of electrons for a quadruplet.'

    case(24)
      msg='No CUDA enabled devices found.'
 
    case(25)
      msg='Illegal device ID.'

    case(26)
      msg='CUDA version required for selected device is less than 1.3.'

    case(27)
      msg='CUDA 1.3 (or higher) enabled device not found.'

    case(28)
      msg='Device microarchitecture must be higher than 1.3.'

    case(29)
      msg='Microarchitecture of selected device is less than 3.0.'

    case(30)
      msg='Insufficient memory available on selected device.'

    case(31)
      msg='LIBXC keyword must be followed by a functional name.'

    case(32)
      msg='Requested LIBXC functional does not exist.'

    case(33)
      msg='SCF failed to converge. ALLOW_BAD_SCF keyword must be specified to proceed with geometry optimization.'

    case(34)
      msg='Dispersion correction unavailable for DFT functional being used.'

    case(35)
      msg='Requested export file format is not available.'

    case(36)
      msg='Support for F functions is disabled. Please recompile the code with support for F functions.'

    case(37)
      msg='G functions are not supported. Please choose a different basis set.'

    case(38)
      msg='Support for F functions is currently not available in cEW-enabled QM/MM.'      

    case(39)
      msg='Support for F functions is currently not available for GPU accelerated UHF/UDFT gradients.'

    case(40)
      msg='Matrix inversion failed during calculation of ESP charges.'

    case(41)
      msg='No of points out of range while creating vanderwaals surface for ESP charge calculation.'

    case(42)
      msg='Number of launched processes is greater than the available number of GPUs. Please &
              &relaunch with lower number of processes.'

    case(43)
      msg='Divide and conquer Fermi level search failed to converge. The assembled density &
              &matrix does not hold the correct number of electrons, so the energy is not &
              &meaningful. ALLOW_BAD_SCF keyword must be specified to proceed anyway.'

    case(44)
      msg='MFCC fragment setup failed. The fragment geometry produced by the MFCC &
              &fragmentation could not be turned into a valid closed shell molecule.'

    case(45)
      msg='MFCC could not determine or apply the atom reordering it needs. Every hydrogen &
              &must be adjacent to the heavy atom it is bonded to.'

    case(46)
      msg='Divide and conquer cannot run with a near-linearly-dependent basis. The canonical &
              &orthogonalisation that removes the dependency produces delocalised basis &
              &functions, which cannot be partitioned into atom-based subsystems. Use a basis &
              &without the dependency, or run without DIVCON.'

    case(47)
      msg='Divide and conquer does not compute the exchange-correlation term, so it cannot be &
              &combined with DFT. The call to get_xc is absent from the divide and conquer &
              &operator build, which leaves the Fock matrix without any XC contribution and the &
              &energy badly wrong rather than merely approximate. Use HF with DIVCON, or DFT &
              &without it.'

    case(48)
      msg='A file was opened with no name. The name was blank by the time it reached &
              &quick_open, which normally means set_quick_files never ran in that context.'

    case(49)
      msg='The eigensolver failed to diagonalize a matrix. The eigenvalues and eigenvectors &
              &it returned are not valid, so any density built from them is meaningless. On &
              &GPU builds this is most often cuSOLVER reporting non-convergence through &
              &devInfo for a large matrix, which the divide and conquer per-subsystem &
              &diagonalization is the usual way to reach. See the MAT_DIAG message above for &
              &the solver info code and the matrix dimension.'

    case(50)
      msg='The MM embedding charge list (MMEMBED) could not be used. Either the file was &
              &missing or unparseable, it did not hold exactly one charge per atom, or the &
              &per-fragment QM/MM partition failed its consistency checks. The message above &
              &says which. A count mismatch almost always means the charges were generated &
              &in pdb order rather than QUICK internal order, which with MFCC differ.'

    case(51)
      msg='MMEMBED was given an atom ordering QUICK cannot use as supplied: either the atoms &
              &had to be reordered internally, or the input geometry and the pdb are not the &
              &same atoms in the same order. Because the .mmchg charge list is positional, &
              &running anyway would place every charge on the wrong atom and still converge. &
              &The message above says which case applies and how to regenerate the inputs.'

    case(52)
      msg='The MMEMBED per-fragment one-electron Hamiltonian failed its consistency check. &
              &With MM charges set equal to the nuclear charges every fragment Hamiltonian &
              &must equal the global one exactly; a non-zero difference means the per-fragment &
              &build is wrong. See the report above for the measured deviation.'

    case(53)
      msg='MMPAIR or mmcutoff= was requested, but the pair and distance QM/MM boundaries are &
              &deactivated: both were implemented, measured, and confirmed not viable. A &
              &pair-dependent one-electron Hamiltonian is not the Hamiltonian of any physical &
              &system -- every matrix element sees its own set of nuclei, so the attraction it &
              &carries cannot balance the repulsion the integral screen retains. On the glycine &
              &hexamer at DNCRB=4 the error against plain divide and conquer is -6.66 Hartree for &
              &MMSUBSYS, +399 for MMPAIR, and +213 / +20 Hartree for a distance boundary at 10 / &
              &18 Angstrom. Use MMSUBSYS, the default, where one nuclear configuration serves a &
              &whole fragment. The code is kept in the tree, commented out, as a record.'

    case(55)
      msg='MMEMBED requires DENSDIIS. The per-fragment operator build leaves no single global &
              &operator for the ordinary DIIS to extrapolate, so without DENSDIIS the &
              &extrapolation is discarded and the density departs from the standard divide and &
              &conquer result from the second cycle on. Add DENSDIIS to the keyword line.'

    case(56)
      msg='MMEMBED was asked for a distance boundary but mmcutoff= was not a positive radius. The &
              &distance boundary needs an explicit radius in Angstrom, for example mmcutoff=10.0.'

    case(57)
      msg='The MMEMBED one-electron charge substitution never fired: the MM charges differ from the &
              &nuclear charges, yet no atom was switched during the one-electron pass. The per-pair &
              &charge flip rests on MM charges being the baseline, so the run would have used bare &
              &nuclei and been wrong by hundreds of Hartree. Refused rather than reported.'

    case(58)
      msg='The MMANNIH boundary-charge diagnostic could not run: the covalent bond lists or the &
              &per-fragment QM mask were not allocated, or the fragment index was out of range. &
              &The bond lists are built in inidivcon for BONDCOMPLETE or MMANNIH; if neither is &
              &set they do not exist, which is a programming error rather than an input error.'

    case(59)
      msg='The DnC subsystem cap geometry (DNCCAP) could not be built: the covalent bond lists &
              &or the per-fragment QM mask were not allocated, or two bonded atoms were found at &
              &the same position so no cap direction exists.'

    case default
      msg='Unknown error.'

    end select

    call PrtErr(OUTFILEHANDLE, trim(msg))

  end subroutine

end module quick_exception_module
