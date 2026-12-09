#include "util.fh"
!
! mfcc_fragment_scf.f90
!
! Computes the per-fragment densities that the MFCC initial guess is
! assembled from. mfcc() (mfcc_start.f90) has already produced the fragment,
! cap and connection geometries; this routine runs a small closed-shell HF
! calculation on each of them and stores the converged density blocks in
! mfccdens*, which MFCC_initial_guess then sums into the global density.
!
! The pattern follows getmolsad (quick_sad_guess_module.f90): save the global
! molecule and method, substitute the sub-molecule, build its basis, converge
! it, harvest the density, then restore. Like the SAD guess this runs before
! getMol, so it must not depend on anything getMol populates.
!
! readbasis returns the fragment-local basis range for a given atom range,
! which is exactly mfccbases/mfccbasef; no separate bookkeeping is needed.
!

subroutine mfcc_fragment_scf(ierr)
   use quick_exception_module
   use quick_mfcc_repeat_module, only: mfcc_rpt_assign, mfcc_rpt_repof
   use quick_sad_guess_module, only: getSadGuess
   use quick_basis_module, only: atomBasis, atomDens, quick_basis, nbasis, cutprim
   use quick_constants_module, only: bohr, symbol, symbol_max
   use quick_files_module, only: iOutFile
   use quick_method_module, only: quick_method, quick_method_type
   use quick_molspec_module, only: quick_molspec, quick_molspec_type, natom, xyz
   use quick_calculated_module, only: quick_qm_struct, dealloc
   use quick_mfcc_module, only: nmfcccap, &
                                 mfcc_etot, mfcc_esign, mfcc_etot_valid, &
                                 npmfcc, nmfccextra, kxiaoconnect, mfcccord, mfccatom, &
                                 mfccatomcap, mfccatomcon, mfccatomcon2, mfccatomconi, mfccatomconj, &
                                 mfccatomxiaocon, mfccatomxiaocon2, mfccbases, mfccbasef, &
                                 mfccbasescap, mfccbasefcap, mfccbasesconi, mfccbasefconi, &
                                 mfccbasesconj, mfccbasefconj, mfccstartcon, mfccdens, &
                                 mfcccordcon, mfcccordcon2, mfcccharge, mfccchargecap, &
                                 mfccatomxiao, mfccatomxiaocap, mfccatomxiaoconi, mfccatomxiaoconj, &
                                 mfccstart, mfccfinal, mfccstartcap, mfccfinalcap, &
                                 mfccstartconi, mfccfinalconi, mfccstartconj, mfccfinalconj, &
                                 mfccfinalcon, mfcccordcap, mfcccordconi, mfcccordconj, &
                                 mfccdenscap, mfccdensconi, mfccdensconj, mfccdenscon
   use quick_mpi_module, only: bMPI, master
#ifdef MPIV
   use quick_mpi_module, only: quick_comm, quick_comm_rank, quick_comm_size, quick_mpi_error
   use mpi
#endif
   implicit none

   integer, intent(inout) :: ierr

   integer :: k, i, nat, maxbas, ncon, nb_frag
   integer :: natomsaved, nbs, nbf, nloc
   integer :: nbi, nbj, nati, natj, icbi, icbf, jcbi, jcbf
   logical :: mfcc_con_ok
   ! A combined connection block holds an I part and a J part, so it is bounded
   ! by twice whatever mfcc_start sized the per block arrays to. That is no
   ! longer a fixed 100, so this cannot be a fixed 200 either.
   integer :: MFCC_MAXAT
   double precision, allocatable :: concord(:,:)
   character(len=2), allocatable :: consym(:)
   logical :: MPIsaved, mastersaved, real_master
   integer :: myrank, nranks
   integer :: commsaved, ranksaved, sizesaved
   integer :: gpuranksaved, gpusizesaved
   integer :: nd1, nd2, nd3, nc1, nc2, nc3
   logical :: do_rpt
   double precision, allocatable :: xyzsaved(:,:)
   type(quick_method_type) :: quick_method_save
   type(quick_molspec_type) :: quick_molspec_save

   if (npmfcc .le. 0) return

   MFCC_MAXAT = 2*size(mfcccord,2)
   allocate(concord(3,MFCC_MAXAT), consym(MFCC_MAXAT), stat=ierr)
   if (ierr /= 0) then
      call PrtErr(iOutFile,'Could not allocate the MFCC connection scratch arrays.')
      ierr = 34
      return
   endif
   ierr = 0

   ! ---------------------------------------------------------------
   ! Save the global state. getmolsad relies on getMol rebuilding the
   ! molecule afterwards; we are in the same position in the run, so the
   ! same assumption holds.
   ! ---------------------------------------------------------------
   quick_method_save = quick_method
   quick_molspec_save = quick_molspec
   natomsaved = natom
   MPIsaved = bMPI
   mastersaved = master
   real_master = master
   myrank = 0
   nranks = 1
   allocate(xyzsaved(3,natom))
   xyzsaved = xyz(1:3,1:natom)

   ! Fragments are ordinary closed-shell HF molecules. Turn off everything
   ! that does not apply to them, in particular divide and conquer, or the
   ! fragment SCF would recurse into the method we are producing a guess for.
   bMPI = .false.
#ifdef MPIV
   ! Each rank solves whole sub-molecules by itself, which takes more than
   ! clearing bMPI.
   !
   ! First, electdiis sets diisdone only inside if(master), and with bMPI off
   ! the broadcast that would carry it to the others never happens, so a
   ! non-master rank spins in the SCF loop for ever. Forcing master true makes
   ! each rank self-contained.
   !
   ! Second, and less obviously, the MPI reductions in scf_operator sit inside
   ! a bare #ifdef MPIV with no bMPI test, so every Fock build unconditionally
   ! sums quick_qm_struct%o across quick_comm. With each rank holding a
   ! complete and different sub-molecule that sum is meaningless: the first
   ! fragment started at -729 instead of -235 and never converged. Pointing
   ! quick_comm at MPI_COMM_SELF turns those reductions into local no-ops
   ! without touching the shared operator, which every other calculation uses.
   if (MPIsaved) then
      myrank = quick_comm_rank
      nranks = quick_comm_size
      commsaved = quick_comm
      ranksaved = quick_comm_rank
      sizesaved = quick_comm_size
      quick_comm = MPI_COMM_SELF
      quick_comm_rank = 0
      quick_comm_size = 1
      master = .true.

      ! gpu->mpi_comm_rank/size are a separate C-side copy (set once at job
      ! start by mgpu_init_device, main.f90) that mgpu_eri_greedy_distribute/
      ! mgpu_oei_greedy_distribute key off of to split shell pairs across
      ! ranks. Left at their original (rank, N) values here, each rank would
      ! keep computing only its own ~1/N slice of every fragment's own
      ! two-electron integrals, with no real reduction left under
      ! MPI_COMM_SELF to recombine the rest: every fragment's Fock build
      ! silently loses (N-1)/N of its 2e contribution. Confirmed via
      ! debug instrumentation in mgpu_eri_greedy_distribute (tot_pcore for
      ! this rank consistently ~nitems/4 on a 4-rank cudampi Trp-cage MFCC
      ! run, 2026-11-04) before this was understood or fixed.
#if defined(GPU) || defined(MPIV_GPU)
      if (quick_method%bGPU) then
         call mgpu_get_rank_size(gpuranksaved, gpusizesaved)
         call mgpu_set_rank_size(0, 1)
      endif
#endif
   endif
#endif
   quick_method%HF = .true.
   quick_method%DFT = .false.
   quick_method%UNRST = .false.
   quick_method%divcon = .false.
   quick_method%dcmp2only = .false.
   quick_method%MP2 = .false.
   quick_method%opt = .false.
   quick_method%grad = .false.
   quick_method%ZMAT = .false.
   quick_method%nodirect = .false.
   quick_molspec%imult = 1

   if (real_master) call PrtAct(ioutfile,"Begin MFCC fragment densities")

   ! Each fragment SCF below is seeded from a superposition of atomic densities
   ! (mfcc_sad_fragment_density), which needs atomDens/atomBasis. In practice
   ! main.f90 has already built them: it calls getSadGuess before the MFCC phase
   ! and getSadDense, which frees them, not until getMol afterwards. But the MFCC
   ! branch of the keyword reader is written to clear quick_method%SAD, and if it
   ! ever takes effect that call would be skipped and every fragment would fall
   ! back to a flat diagonal -- the guess that stopped T4 lysozyme's fourth
   ! fragment from converging at all. Build them here rather than depend on
   ! another routine's flag. The whole molecule is still installed at this point,
   ! which is what getmolsad needs to enumerate the element types, and it saves
   ! and restores the global state itself.
   if (.not.allocated(atomDens) .or. .not.allocated(atomBasis)) then
      call getSadGuess(ierr)
      if (ierr /= 0) goto 900
   endif

   ! main.f90 allocates this once, for the whole job, right after getMol
   ! (gpu_allocate_scratch -> the devSim.store/store2/YVerticalTemp workspace
   ! the OEI/ERI kernels use for Hermite/recursion intermediates). It is sized
   ! only from fixed launch-config constants (blocks * threads * STOREDIM),
   ! never from natom/nbasis, so one allocation covers every fragment; no need
   ! to repeat it per fragment the way gpu_setup/gpu_upload_* above must be.
   ! Without it, the kernels index through whatever devSim.store was at job
   ! start (unallocated at this point, since mfcc_fragment_scf runs before
   ! getMol/main.f90's own gpu_allocate_scratch call) -- compute-sanitizer
   ! caught this as an "Invalid __global__ write", address ~23TB before the
   ! nearest real allocation, inside getOEI_kernel (gly6, GPU MFCC, 2026-10-09).
   ! Freed again below (gpu_deallocate_scratch) so main.f90's own call still
   ! gets a clean allocation for the real job.
#if defined(GPU) || defined(MPIV_GPU)
   if (quick_method%bGPU) then
      call gpu_allocate_scratch(.false.)
   endif
#endif

   ! ---------------------------------------------------------------
   ! With RPT, work out which standalone fragments are copies of which before
   ! anything else. The grouping needs only the fragment geometries, which
   ! mfcc_start has already produced, and knowing it here lets Pass 1 skip the
   ! copies as well: a copy's basis is its representative's, so sizing it would
   ! mean running readbasis thousands of times for an answer already known. That
   ! sizing pass, not the SCF, is what dominated the standalone fragments once
   ! their SCFs were no longer being run.
   !
   ! The assignment is a function of the geometries alone, so every rank
   ! computes the same one without communicating.
   ! ---------------------------------------------------------------
   do_rpt = (quick_method%mfccrpt .and. nmfccextra .gt. 0)
   if (do_rpt) then
      ! mfcc() has normally done this already, to write the collapsed xyz;
      ! mfcc_rpt_assign is then a no-op and we simply read its answer. Calling
      ! it here too keeps this routine correct on its own, for instance when
      ! FRAGXYZ is off and no xyz was written.
      call mfcc_rpt_assign(ierr)
      if (ierr /= 0) goto 900
   endif

   ! ---------------------------------------------------------------
   ! Pass 1: build each fragment basis to learn how large the density
   ! blocks must be. readbasis is cheap next to the SCF, so paying for it
   ! twice is preferable to guessing a bound or over-allocating.
   ! ---------------------------------------------------------------
   maxbas = 0
   do k = 1, npmfcc+nmfccextra
      if (do_rpt .and. k .gt. npmfcc) then
         if (mfcc_rpt_repof(k-npmfcc) .gt. 0) cycle  ! a copy, sized with its representative
      endif
      call deallocate_calculated
      call mfcc_set_submol(mfccatom(k),mfcccord(1,1,k),mfccatomxiao(1,k),mfcccharge(k),ierr)
      if (ierr /= 0) goto 900
      call readbasis(natom,mfccstart(k),mfccfinal(k),nbs,nbf,ierr)
      if (ierr /= 0) goto 900
      maxbas = max(maxbas,nbasis)
   enddo

   do k = 1, nmfcccap
      call deallocate_calculated
      call mfcc_set_submol(mfccatomcap(k),mfcccordcap(1,1,k),mfccatomxiaocap(1,k),mfccchargecap(k),ierr)
      if (ierr /= 0) goto 900
      call readbasis(natom,mfccstartcap(k),mfccfinalcap(k),nbs,nbf,ierr)
      if (ierr /= 0) goto 900
      maxbas = max(maxbas,nbasis)
   enddo

   ! Connection blocks are sized here too: they can be larger than any fragment
   ! or cap, and the combined I+J block needs room for both.
   !
   ! First validate the geometry mfcc_start produced. The i==2 branch of the
   ! connection construction hardcodes mm=9, an atom index from some other
   ! system, so for a contact involving residue 2 it yields a negative atom
   ! count. That code has never run before now. If any block is malformed the
   ! whole connection layer is disabled rather than partially applied, since
   ! MFCC_initial_guess consumes blocks 1..nconuse contiguously.
   mfcc_con_ok = (kxiaoconnect .gt. 0)
   do k = 1, kxiaoconnect
      if (mfccatomconi(k) .le. 0 .or. mfccatomconj(k) .le. 0 .or. &
          mfccatomcon(k)  .le. 0 .or. mfccatomcon2(k) .le. 0) then
         mfcc_con_ok = .false.
         if (real_master) write(ioutfile,'(" MFCC connection block ",i4," has an invalid atom count (", &
               &4(i6))') k,mfccatomconi(k),mfccatomconj(k),mfccatomcon(k),mfccatomcon2(k)
      endif
   enddo

   if (kxiaoconnect .gt. 0 .and. .not.mfcc_con_ok) then
      call PrtWrn(iOutFile,'MFCC connection geometry is malformed; connection terms are disabled.')
      write(ioutfile,'("|          The connection construction in mfcc_start.f90 produced an")')
      write(ioutfile,'("|          invalid atom count for at least one block. Its i==2 branch")')
      write(ioutfile,'("|          hardcodes an atom index (mm=9) and cannot be correct in")')
      write(ioutfile,'("|          general. The guess falls back to the two term formula.")')
      write(ioutfile,'(a)')
      call flush(ioutfile)
      kxiaoconnect = 0
   endif

   do k = 1, kxiaoconnect
      call deallocate_calculated
      call mfcc_set_submol(mfccatomconi(k),mfcccordconi(1,1,k),mfccatomxiaoconi(1,k),0,ierr)
      if (ierr /= 0) goto 900
      call readbasis(natom,mfccstartconi(k),mfccfinalconi(k),nbs,nbf,ierr)
      if (ierr /= 0) goto 900
      maxbas = max(maxbas,nbasis)

      call deallocate_calculated
      call mfcc_set_submol(mfccatomconj(k),mfcccordconj(1,1,k),mfccatomxiaoconj(1,k),0,ierr)
      if (ierr /= 0) goto 900
      call readbasis(natom,mfccstartconj(k),mfccfinalconj(k),nbs,nbf,ierr)
      if (ierr /= 0) goto 900
      maxbas = max(maxbas,nbasis)
   enddo

   ncon = max(kxiaoconnect,1)
   ! The fragment slots run 1..npmfcc+nmfccextra: the peptide fragments first,
   ! then one standalone fragment per solvent molecule, ion or ligand. The cap
   ! slots only run 1..npmfcc-1, but both density arrays are allocated with the
   ! same first dimension, so size them for the larger of the two. Sized at
   ! npmfcc, every standalone fragment wrote past the end of mfccdens: silent
   ! corruption with a hundred waters, a segfault with four hundred.
   call allocate_MFCC(max(npmfcc+nmfccextra,nmfcccap),ncon,maxbas)

   if (real_master) write(ioutfile,'(" MFCC fragments =",i4,"  standalone =",i6,"  caps =",i4, &
         &"  connections =",i4,"  max basis =",i5)') npmfcc,nmfccextra,nmfcccap,kxiaoconnect,maxbas

   ! ---------------------------------------------------------------
   ! Pass 2: converge each sub-molecule and keep its density.
   ! ---------------------------------------------------------------
   ! Sub-molecules are independent, so each rank solves only its own share.
   ! Dealing them out round robin rather than in contiguous blocks keeps the
   ! load even without sorting: consecutive fragments are similar in size, so
   ! strided assignment spreads the large ones across ranks.
   !
   ! Everything was allocated zeroed, and each rank writes only its own blocks,
   ! so a single sum over ranks at the end reconstructs the full set. That is
   ! why no packing or variable length gather is needed.
   !
   ! The peptide fragments are all different from one another, so they are always
   ! solved one by one. Only the standalone fragments repeat, and only they are
   ! eligible for the RPT shortcut below.
   mfcc_etot = 0.0d0
   mfcc_etot_valid = .true.

   do k = 1, npmfcc
      if (mod(k-1,nranks) .ne. myrank) cycle
      mfcc_esign = 1.0d0
      call mfcc_run_submol(mfccatom(k),mfcccord(1,1,k),mfccatomxiao(1,k),mfcccharge(k), &
            mfccstart(k),mfccfinal(k),mfccbases(k),mfccbasef(k),nb_frag,ierr)
      if (ierr /= 0) goto 900
      ! MFCC_initial_guess reads mfccdens(k,i-mfccbases+1,...) with i starting
      ! at mfccbases, so block index 1 must be the fragment's first *real*
      ! basis function, not its first basis function. Storing from 1 would
      ! include the leading cap hydrogen and shift everything by one.
      nloc = mfccbasef(k)-mfccbases(k)+1
      mfccdens(k,1:nloc,1:nloc) = &
            quick_qm_struct%dense(mfccbases(k):mfccbasef(k),mfccbases(k):mfccbasef(k))
      if (real_master) write(ioutfile,'("   fragment ",i4," basis ",i5," local range ",i5," -",i5)') &
            k,nb_frag,mfccbases(k),mfccbasef(k)
   enddo

   if (nmfccextra .gt. 0) then
      if (do_rpt) then
         ! The repeat shortcut solves one representative and copies its density
         ! to every repetition, so the sub-molecules it stands for never pass
         ! through mfcc_run_submol. Refuse the energy rather than report a sum
         ! that is missing them.
         mfcc_etot_valid = .false.
         call mfcc_rpt_standalone(maxbas,myrank,nranks,real_master,ierr)
         if (ierr /= 0) goto 900
      else
         do k = npmfcc+1, npmfcc+nmfccextra
            if (mod(k-1,nranks) .ne. myrank) cycle
            mfcc_esign = 1.0d0
            call mfcc_run_submol(mfccatom(k),mfcccord(1,1,k),mfccatomxiao(1,k),mfcccharge(k), &
                  mfccstart(k),mfccfinal(k),mfccbases(k),mfccbasef(k),nb_frag,ierr)
            if (ierr /= 0) goto 900
            nloc = mfccbasef(k)-mfccbases(k)+1
            mfccdens(k,1:nloc,1:nloc) = &
                  quick_qm_struct%dense(mfccbases(k):mfccbasef(k),mfccbases(k):mfccbasef(k))
         enddo
      endif
   endif

   do k = 1, nmfcccap
      if (mod(k-1,nranks) .ne. myrank) cycle
      mfcc_esign = -1.0d0
      call mfcc_run_submol(mfccatomcap(k),mfcccordcap(1,1,k),mfccatomxiaocap(1,k),mfccchargecap(k), &
            mfccstartcap(k),mfccfinalcap(k),mfccbasescap(k),mfccbasefcap(k),nb_frag,ierr)
      if (ierr /= 0) goto 900
      nloc = mfccbasefcap(k)-mfccbasescap(k)+1
      mfccdenscap(k,1:nloc,1:nloc) = &
            quick_qm_struct%dense(mfccbasescap(k):mfccbasefcap(k),mfccbasescap(k):mfccbasefcap(k))
      if (real_master) write(ioutfile,'("   cap      ",i4," basis ",i5," local range ",i5," -",i5)') &
            k,nb_frag,mfccbasescap(k),mfccbasefcap(k)
   enddo

   ! ---------------------------------------------------------------
   ! Pass 3: connection blocks. For each non-sequential contact the guess needs
   ! a two-body correction, which MFCC_initial_guess assembles as
   !     D += D(I union J)|I + D(I union J)|J - D(I) - D(J)
   ! so three SCFs per connection: each fragment alone, then the two together.
   ! Only the diagonal sub-blocks of the combined density are used.
   ! ---------------------------------------------------------------
   do k = 1, kxiaoconnect
      if (mod(k-1,nranks) .ne. myrank) cycle

      ! the I fragment on its own
      mfcc_esign = -1.0d0
      call mfcc_run_submol(mfccatomconi(k),mfcccordconi(1,1,k),mfccatomxiaoconi(1,k),0, &
            mfccstartconi(k),mfccfinalconi(k),mfccbasesconi(k),mfccbasefconi(k),nb_frag,ierr)
      if (ierr /= 0) goto 900
      nbi = mfccbasefconi(k)-mfccbasesconi(k)+1
      mfccdensconi(k,1:nbi,1:nbi) = &
            quick_qm_struct%dense(mfccbasesconi(k):mfccbasefconi(k),mfccbasesconi(k):mfccbasefconi(k))

      ! the J fragment on its own
      mfcc_esign = -1.0d0
      call mfcc_run_submol(mfccatomconj(k),mfcccordconj(1,1,k),mfccatomxiaoconj(1,k),0, &
            mfccstartconj(k),mfccfinalconj(k),mfccbasesconj(k),mfccbasefconj(k),nb_frag,ierr)
      if (ierr /= 0) goto 900
      nbj = mfccbasefconj(k)-mfccbasesconj(k)+1
      mfccdensconj(k,1:nbj,1:nbj) = &
            quick_qm_struct%dense(mfccbasesconj(k):mfccbasefconj(k),mfccbasesconj(k):mfccbasefconj(k))

      ! the two together, as one molecule: con holds the I atoms, con2 the J atoms
      nati = mfccatomcon(k)
      natj = mfccatomcon2(k)
      if (nati+natj .gt. MFCC_MAXAT) then
         call PrtErr(iOutFile,'MFCC combined connection block exceeds the per-fragment atom limit.')
         ierr = 44
         goto 900
      endif
      do i = 1, nati
         concord(1:3,i) = mfcccordcon(1:3,i,k)
         consym(i) = mfccatomxiaocon(i,k)
      enddo
      do i = 1, natj
         concord(1:3,nati+i) = mfcccordcon2(1:3,i,k)
         consym(nati+i) = mfccatomxiaocon2(i,k)
      enddo

      ! Two readbasis passes on the same combined molecule, because it returns
      ! one atom-to-basis range per call and both parts' ranges are needed.
      mfcc_esign = 1.0d0
      call mfcc_run_submol(nati+natj,concord,consym,0, &
            mfccstartcon(k),mfccfinalcon(k),icbi,icbf,nb_frag,ierr)
      if (ierr /= 0) goto 900
      call readbasis(natom,nati+mfccstartconj(k)-1,nati+mfccfinalconj(k)-1,jcbi,jcbf,ierr)
      if (ierr /= 0) goto 900

      ! Pack the two diagonal sub-blocks adjacently: MFCC_initial_guess reads the
      ! J part offset by the I block size.
      nbi = icbf-icbi+1
      nbj = jcbf-jcbi+1
      mfccdenscon(k,1:nbi,1:nbi) = quick_qm_struct%dense(icbi:icbf,icbi:icbf)
      mfccdenscon(k,nbi+1:nbi+nbj,nbi+1:nbi+nbj) = quick_qm_struct%dense(jcbi:jcbf,jcbi:jcbf)

      if (real_master) write(ioutfile,'("   connection ",i3," I basis ",i5," J basis ",i5)') k,nbi,nbj
   enddo

   if (real_master) call PrtAct(ioutfile,"Finish MFCC fragment densities")

900 continue

   ! Matches the gpu_allocate_scratch above; unconditional so it also runs on
   ! the error path (goto 900), freeing the fragment-phase scratch so
   ! main.f90's own gpu_allocate_scratch call gets a clean allocation.
#if defined(GPU) || defined(MPIV_GPU)
   if (quick_method%bGPU) then
      call gpu_deallocate_scratch(.false.)
   endif
#endif

#ifdef MPIV
   ! Collect the blocks. quick_comm is still MPI_COMM_SELF at this point, so
   ! restore the real communicator before reducing. Density blocks sum because
   ! every array was zeroed on allocation and each rank filled only its own
   ! slices; the basis range indices take a max for the same reason, unset
   ! entries being zero and real ones positive.
   if (MPIsaved) then
      quick_comm = commsaved
      quick_comm_rank = ranksaved
      quick_comm_size = sizesaved

#if defined(GPU) || defined(MPIV_GPU)
      if (quick_method%bGPU) call mgpu_set_rank_size(gpuranksaved, gpusizesaved)
#endif

      nd1 = size(mfccdens,1); nd2 = size(mfccdens,2); nd3 = size(mfccdens,3)
      call mfcc_reduce_dens(mfccdens,    nd1,nd2,nd3)
      call mfcc_reduce_dens(mfccdenscap, nd1,nd2,nd3)
      call mfcc_reduce_idx(mfccbases,    npmfcc+nmfccextra)
      call mfcc_reduce_idx(mfccbasef,    npmfcc+nmfccextra)
      call mfcc_reduce_idx(mfccbasescap, max(nmfcccap,1))
      call mfcc_reduce_idx(mfccbasefcap, max(nmfcccap,1))
      if (kxiaoconnect .gt. 0) then
         nc1 = size(mfccdenscon,1); nc2 = size(mfccdenscon,2); nc3 = size(mfccdenscon,3)
         call mfcc_reduce_dens(mfccdensconi,nc1,nc2,nc3)
         call mfcc_reduce_dens(mfccdensconj,nc1,nc2,nc3)
         call mfcc_reduce_dens(mfccdenscon, nc1,nc2,nc3)
         call mfcc_reduce_idx(mfccbasesconi,kxiaoconnect)
         call mfcc_reduce_idx(mfccbasefconi,kxiaoconnect)
         call mfcc_reduce_idx(mfccbasesconj,kxiaoconnect)
         call mfcc_reduce_idx(mfccbasefconj,kxiaoconnect)
      endif
   endif
#endif

#ifdef MPIV
   ! The sub-molecules were dealt out across ranks, so each rank holds a partial
   ! signed sum. Reduced here, inside the restored communicator, alongside the
   ! density blocks above.
   if (MPIsaved) then
      call MPI_ALLREDUCE(MPI_IN_PLACE,mfcc_etot,1,mpi_double_precision,mpi_sum, &
            quick_comm,quick_mpi_error)
      call MPI_ALLREDUCE(MPI_IN_PLACE,mfcc_etot_valid,1,mpi_logical,mpi_land, &
            quick_comm,quick_mpi_error)
   endif
#endif

   ! ---------------------------------------------------------------
   ! The MFCC energy. Reported, never used: QUICK takes MFCC as an initial
   ! guess and the global SCF below produces the energy the job returns. This
   ! number exists to be compared against that one, as a measurement of what a
   ! properly capped fragmentation is worth on this system.
   ! ---------------------------------------------------------------
   if (real_master .and. ierr .eq. 0) then
      write(ioutfile,'(a)')
      if (mfcc_etot_valid) then
         write(ioutfile,'(" ======= MFCC FRAGMENTATION ENERGY (measured only) =======")')
         write(ioutfile,'("  fragments          = ",i0)') npmfcc+nmfccextra
         write(ioutfile,'("  concaps            = ",i0)') nmfcccap
         write(ioutfile,'("  connection blocks  = ",i0)') kxiaoconnect
         write(ioutfile,'("  MFCC TOTAL ENERGY  = ",f20.9)') mfcc_etot
         write(ioutfile,'("  sum E(fragment) - sum E(concap) + sum [E(IuJ)-E(I)-E(J)]")')
         write(ioutfile,'("  Compare against this job''s own TOTAL ENERGY below: the")')
         write(ioutfile,'("  difference is the error of a capped fragmentation at this")')
         write(ioutfile,'("  fragment size, and so the ceiling for a capped MMEMBED.")')
         write(ioutfile,'(" =========================================================")')
      else
         write(ioutfile,'(" MFCC fragmentation energy not available: the repeat (RPT)")')
         write(ioutfile,'(" shortcut was used, so some sub-molecules were never solved")')
         write(ioutfile,'(" individually. Re-run without RPT to measure it.")')
      endif
      write(ioutfile,'(a)')
   endif

   ! ---------------------------------------------------------------
   ! Restore the global state.
   !
   ! The basis arrays are left sized for the last fragment, so they must be
   ! released here as well: getMol runs readbasis again for the whole
   ! molecule, and reusing a fragment-sized allocation overflows it.
   ! ---------------------------------------------------------------
   call deallocate_calculated
   call dealloc(quick_qm_struct)

   ! Order matters and follows getmolsad: natom and xyz first, then the derived
   ! types. quick_molspec%natom is a pointer to the natom target, so the
   ! derived-type assignment must not be the thing that defines it.
   natom = natomsaved
   xyz(1:3,1:natom) = xyzsaved
   quick_method = quick_method_save
   quick_molspec = quick_molspec_save
   bMPI = MPIsaved
#ifdef MPIV
   if (MPIsaved) then
      quick_comm = commsaved
      quick_comm_rank = ranksaved
      quick_comm_size = sizesaved
   endif
#endif
   master = mastersaved
   deallocate(xyzsaved)
   if (allocated(concord))     deallocate(concord)
   if (allocated(consym))      deallocate(consym)

end subroutine mfcc_fragment_scf


! mfcc_rpt_assign and mfcc_rpt_zlist moved into quick_mfcc_repeat_module, which
! now owns the RPT grouping as shared module state (mfcc_rpt_repof etc.), since
! both mfcc() (collapsed xyz) and this file's mfcc_rpt_standalone need the same
! answer.


!-------------------------------------------------------
! mfcc_rpt_standalone
!-------------------------------------------------------
! Steps 2 and 3 of the RPT path: solve one sub-molecule per species, then
! produce every other copy from it by rotation. mfcc_rpt_assign has already
! decided which fragment represents which.
!-------------------------------------------------------

subroutine mfcc_rpt_standalone(maxbas,myrank,nranks,real_master,ierr)
   use quick_mfcc_module
   use quick_mfcc_repeat_module
   use quick_files_module, only: iOutFile
   use quick_calculated_module, only: quick_qm_struct
   implicit none

   integer, intent(in) :: maxbas, myrank, nranks
   logical, intent(in) :: real_master
   integer, intent(inout) :: ierr

   integer :: kx, k, ir, nb_frag, nloc, ia
   integer :: nself, nrot
   integer, allocatable :: nbrep(:)                ! basis size of each representative
   double precision, allocatable :: drep(:,:,:)    ! its density
   type(mfcc_layout_type), allocatable :: layrep(:)
   double precision, allocatable :: u(:,:), dtmp(:,:)
   double precision :: t1, t2, t3

   allocate(nbrep(mfcc_rpt_nrep), layrep(mfcc_rpt_nrep), stat=ia)
   if (ia /= 0) then
      ierr = 34
      return
   endif
   nbrep = 0

   ! ---------------------------------------------------------------
   ! Step 2: solve each representative, on every rank.
   ! ---------------------------------------------------------------
   call cpu_time(t1)
   allocate(drep(maxbas,maxbas,mfcc_rpt_nrep), stat=ia)
   if (ia /= 0) then
      ierr = 34
      return
   endif
   drep = 0.0d0

   do ir = 1, mfcc_rpt_nrep
      k = mfcc_rpt_repslot(ir)
      call mfcc_run_submol(mfccatom(k),mfcccord(1,1,k),mfccatomxiao(1,k),mfcccharge(k), &
            mfccstart(k),mfccfinal(k),mfccbases(k),mfccbasef(k),nb_frag,ierr)
      if (ierr /= 0) return
      nbrep(ir) = nb_frag
      drep(1:nb_frag,1:nb_frag,ir) = quick_qm_struct%dense(1:nb_frag,1:nb_frag)
      ! The shell layout has to be taken now, while this sub-molecule is still
      ! the active one: the next mfcc_run_submol releases quick_basis.
      call mfcc_rpt_snapshot_layout(layrep(ir),ierr)
      if (ierr /= 0) return

      if (myrank .eq. 0) then
         nloc = mfccbasef(k)-mfccbases(k)+1
         mfccdens(k,1:nloc,1:nloc) = &
               quick_qm_struct%dense(mfccbases(k):mfccbasef(k),mfccbases(k):mfccbasef(k))
      endif
   enddo

   ! ---------------------------------------------------------------
   ! Step 3: rotate the rest, or solve it if it matched nothing.
   ! ---------------------------------------------------------------
   call cpu_time(t2)
   allocate(u(maxbas,maxbas), dtmp(maxbas,maxbas), stat=ia)
   if (ia /= 0) then
      ierr = 34
      return
   endif

   ! Counted from repof rather than from the loop below, so the figures reported
   ! describe the whole job and not just this rank's share of it.
   nrot = count(mfcc_rpt_repof .gt. 0)
   nself = count(mfcc_rpt_repof .eq. 0)

   do kx = 1, nmfccextra
      k = npmfcc + kx
      if (mfcc_rpt_repof(kx) .lt. 0) cycle                     ! already solved in step 2
      if (mod(kx-1,nranks) .ne. myrank) cycle

      if (mfcc_rpt_repof(kx) .eq. 0) then
         ! Matched no representative: no shortcut available, solve it.
         call mfcc_run_submol(mfccatom(k),mfcccord(1,1,k),mfccatomxiao(1,k),mfcccharge(k), &
               mfccstart(k),mfccfinal(k),mfccbases(k),mfccbasef(k),nb_frag,ierr)
         if (ierr /= 0) return
         nloc = mfccbasef(k)-mfccbases(k)+1
         mfccdens(k,1:nloc,1:nloc) = &
               quick_qm_struct%dense(mfccbases(k):mfccbasef(k),mfccbases(k):mfccbasef(k))
         cycle
      endif

      ir = mfcc_rpt_repof(kx)
      nb_frag = nbrep(ir)
      call mfcc_rpt_ao_rotation(layrep(ir),mfcc_rpt_rotof(1:3,1:3,kx),u(1:nb_frag,1:nb_frag),ierr)
      if (ierr /= 0) return
      call mfcc_rpt_rotate_density(nb_frag,drep(1:nb_frag,1:nb_frag,ir), &
            u(1:nb_frag,1:nb_frag),dtmp(1:nb_frag,1:nb_frag))

      ! Same species, same real-atom range, so the local basis range is the
      ! representative's.
      mfccbases(k) = mfccbases(mfcc_rpt_repslot(ir))
      mfccbasef(k) = mfccbasef(mfcc_rpt_repslot(ir))
      nloc = mfccbasef(k)-mfccbases(k)+1
      mfccdens(k,1:nloc,1:nloc) = dtmp(mfccbases(k):mfccbasef(k),mfccbases(k):mfccbasef(k))
   enddo

   call cpu_time(t3)

   if (real_master) then
      write(ioutfile,'("   RPT: ",i6," standalone fragments, ",i4," distinct species solved")') &
            nmfccextra,mfcc_rpt_nrep
      write(ioutfile,'("        ",i6," reused by rotation, ",i6," solved individually")') nrot,nself
      write(ioutfile,'("        largest superposition rmsd ",es10.3," A")') mfcc_rpt_rmsdmax
      write(ioutfile,'("        cpu: species scf ",f8.2," s   rotate ",f8.2," s")') t2-t1, t3-t2
      if (mfcc_rpt_nrep .ge. MFCC_RPT_MAXREP) then
         call PrtWrn(iOutFile,'RPT reached its representative limit; the remaining &
               &standalone fragments were solved individually.')
      endif
   endif

   if (allocated(layrep)) then
      do ir = 1, mfcc_rpt_nrep
         call mfcc_rpt_free_layout(layrep(ir))
      enddo
      deallocate(layrep)
   endif
   if (allocated(nbrep))   deallocate(nbrep)
   if (allocated(drep))    deallocate(drep)
   if (allocated(u))       deallocate(u)
   if (allocated(dtmp))    deallocate(dtmp)

end subroutine mfcc_rpt_standalone


! mfcc_rpt_zlist moved into quick_mfcc_repeat_module alongside mfcc_rpt_assign,
! its only caller, so that module needs nothing from this file.


!-------------------------------------------------------
! mfcc_set_submol
!-------------------------------------------------------
! Install a fragment as the current molecule: atom count, coordinates and
! atom types. mfcc_start stores coordinates in Angstrom, QUICK works in bohr.
!-------------------------------------------------------

subroutine mfcc_set_submol(nat,cord,sym,icharge,ierr)
   use quick_files_module, only: iOutFile
   use quick_molspec_module, only: quick_molspec, natom, xyz
   use quick_constants_module, only: BOHR
   implicit none

   integer, intent(in) :: nat
   double precision, intent(in) :: cord(3,*)
   character(len=2), intent(in) :: sym(*)
   integer, intent(in) :: icharge          ! formal charge of this sub-molecule
   integer, intent(inout) :: ierr

   integer :: i, iz

   if (nat .le. 0) then
      call PrtErr(iOutFile,'MFCC fragment has no atoms.')
      ierr = 44
      return
   endif

   natom = nat
   quick_molspec%natom = nat
   quick_molspec%nelec = 0

   do i = 1, nat
      call mfcc_symbol_to_z(sym(i),iz,ierr)
      if (ierr /= 0) return
      quick_molspec%iattype(i) = iz
      quick_molspec%chg(i) = dble(iz)
      quick_molspec%nelec = quick_molspec%nelec + iz
      xyz(1,i) = cord(1,i)/BOHR
      xyz(2,i) = cord(2,i)/BOHR
      xyz(3,i) = cord(3,i)/BOHR
   enddo

   ! Apply the formal charge before testing parity. A fragment holding one
   ! charged terminus of a zwitterion is an ion, so the neutral electron count
   ! is odd and only becomes even once the charge is accounted for.
   quick_molspec%nelec = quick_molspec%nelec - icharge
   quick_molspec%molchg = icharge

   if (mod(quick_molspec%nelec,2) .ne. 0) then
      call PrtErr(iOutFile,'MFCC sub-molecule has an odd number of electrons even after &
            &applying its formal charge; only closed shell fragments are supported.')
      ierr = 44
      return
   endif
   quick_molspec%nelecb = quick_molspec%nelec/2
   quick_molspec%imult = 1

end subroutine mfcc_set_submol


!-------------------------------------------------------
! mfcc_run_submol
!-------------------------------------------------------
! Build the basis for one sub-molecule, converge it, and report its basis
! size and the local basis range spanned by its real (non-cap) atoms.
!-------------------------------------------------------

subroutine mfcc_run_submol(nat,cord,sym,icharge,iatstart,iatfinal,ibasstart,ibasfinal,nb,ierr)
   use quick_exception_module
   use quick_cutoff_module, only: schwarzoff
   use quick_eri_cshell_module, only: getEriPrecomputables
   use quick_files_module, only: iOutFile
   use quick_method_module, only: quick_method
#if defined(GPU) || defined(MPIV_GPU)
   use quick_method_module, only: upload
#endif
   use quick_molspec_module, only: quick_molspec, natom, xyz
   use quick_calculated_module, only: quick_qm_struct, alloc, init, dealloc
   use quick_mfcc_module, only: mfcc_etot, mfcc_esign
   use quick_basis_module, only: quick_basis, nbasis, cutprim, Ycutoff, normalize_basis, &
                                  nshell, nprim, jshell, jbasis, maxcontract, ncontract, &
                                  itype, aexp, dcoeff, alloc, dealloc, dc_eri_onthefly, &
                                  gpu_eri_onthefly
   implicit none

   integer, intent(in) :: nat, iatstart, iatfinal, icharge
   double precision, intent(in) :: cord(3,*)
   character(len=2), intent(in) :: sym(*)
   integer, intent(out) :: ibasstart, ibasfinal, nb
   integer, intent(inout) :: ierr

   integer :: i

   ! Fragments differ in size, so the previous fragment's basis arrays must be
   ! released before readbasis rebuilds them. getmolsad gets away without this
   ! because every one of its sub-molecules is a single atom.
   call deallocate_calculated
   call dealloc(quick_qm_struct)

   call mfcc_set_submol(nat,cord,sym,icharge,ierr)
   if (ierr /= 0) return

   ! readbasis returns the basis range spanned by atoms iatstart..iatfinal,
   ! which is what MFCC_initial_guess needs as mfccbases/mfccbasef.
   call readbasis(natom,iatstart,iatfinal,ibasstart,ibasfinal,ierr)
   if (ierr /= 0) return

   nb = nbasis
   if (nbasis .lt. 1) then
      call PrtErr(iOutFile,'No basis functions found for an MFCC fragment.')
      ierr = 44
      return
   endif

   quick_qm_struct%nbasis => nbasis

   ! main.f90 does this whole sequence once, for the real molecule, right
   ! after getMol -- gpu_setup/gpu_upload_xyz/gpu_upload_atom_and_chg sized
   ! by that natom/nbasis, then (after getEriPrecomputables/schwarzoff)
   ! gpu_upload_basis/gpu_upload_cutoff_matrix/gpu_upload_oei. mfcc_fragment_scf
   ! runs before getMol and rebuilds the CPU-side basis per fragment above, but
   ! never told the GPU about any of it, so scf_operator's gpu_get_cshell_eri
   ! ran against whatever gpu_new/gpu_init_device left at job start -- no
   ! basis, no geometry. Segfaulted on the very first fragment (gly6 and
   ! trpcage, GPU MFCC, 2026-10-09). Redone here per fragment, since each one
   ! is a different sub-molecule with its own natom/nbasis/basis set.
#if defined(GPU) || defined(MPIV_GPU)
   if (quick_method%bGPU) then
      call upload(quick_method, ierr)
      call gpu_setup(natom, nbasis, quick_molspec%nElec, quick_molspec%imult, &
                     quick_molspec%molchg, quick_molspec%iAtomType)
      call gpu_upload_xyz(xyz)
      call gpu_upload_atom_and_chg(quick_molspec%iattype, quick_molspec%chg)
   endif
#endif

   ! deallocate_calculated above released quick_basis, and with it the
   ! primitive-pair arrays the ERI engine works through: Apri, Kpri, Ppri,
   ! cutprim and Xcoeff, all dimensioned by jbasis. readbasis sets jbasis but
   ! does not reallocate them, so without this the two-electron contribution
   ! never reaches the Fock matrix and each fragment converges its bare
   ! one-electron Hamiltonian. This mirrors getMol, which allocates and zeroes
   ! them in exactly this order.
   call alloc(quick_basis)
   call alloc(quick_qm_struct)
   ! cutprim/Xcoeff aren't allocated at all when dc_eri_onthefly() -- see
   ! allocate_basis (quick_basis_module.f90) -- so skip zero-initializing
   ! them here, same as getMol.f90. Xcoeff is also unallocated for
   ! gpu_eri_onthefly() (this fragment loop calls getEriPrecomputables/
   ! schwarzoff below regardless of whether GPU on-the-fly upload is
   ! wired in for MFCC), but cutprim stays allocated for GPU regardless,
   ! so the two need separate gates -- same split as getMol.f90.
   if (.not. dc_eri_onthefly()) cutprim = 0.0d0
   if (.not. (dc_eri_onthefly() .or. gpu_eri_onthefly())) quick_basis%Xcoeff = 0.0d0
   call init(quick_qm_struct)
   call normalize_basis()

   ! main calls these two once, after getMol, and mfcc_fragment_scf runs well
   ! before that. Without them Ycutoff is allocated but never filled, so the
   ! Schwarz test rejects every shell quartet and the fragment converges its
   ! bare one-electron Hamiltonian: the electrons collapse onto the most
   ! attractive nuclei and the fragment density is meaningless. They have to be
   ! redone per fragment anyway, since both are sized and valued by the basis.
   call getEriPrecomputables
   call schwarzoff

   ! Second half of the per-fragment GPU upload: the basis and Schwarz
   ! cutoff data that getEriPrecomputables/schwarzoff just computed above,
   ! same order as main.f90.
#if defined(GPU) || defined(MPIV_GPU)
   if (quick_method%bGPU) then
      call gpu_upload_basis(nshell, nprim, jshell, jbasis, maxcontract, &
        ncontract, itype, aexp, dcoeff, &
        quick_basis%first_basis_function, quick_basis%last_basis_function, &
        quick_basis%first_shell_basis_function, quick_basis%last_shell_basis_function, &
        quick_basis%ncenter, quick_basis%kstart, quick_basis%katom, &
        quick_basis%ktype, quick_basis%kprim, quick_basis%kshell,quick_basis%Ksumtype, &
        quick_basis%Qnumber, quick_basis%Qstart, quick_basis%Qfinal, quick_basis%Qsbasis, quick_basis%Qfbasis, &
        quick_basis%gccoeff, quick_basis%cons, quick_basis%gcexpo, quick_basis%KLMN)
      call gpu_upload_cutoff_matrix(Ycutoff, cutPrim)
      call gpu_upload_oei(quick_molspec%nExtAtom, quick_molspec%extxyz, quick_molspec%extchg, ierr)
      if (ierr /= 0) return
   endif
#endif

   ! Starting density for this fragment's SCF.
   !
   ! This used to be a flat diagonal, nelec/nbasis in every diagonal element and
   ! nothing else. That carries no information about which electrons belong to
   ! which atom, so the SCF has to find the whole shell structure from scratch,
   ! and for a fragment of fifty-odd atoms it is a bad enough starting point to
   ! change the outcome: on T4 lysozyme fragment 3 took 59 cycles where the same
   ! molecule from atomic densities takes 14, and fragment 4 -- a glutamate
   ! carboxylate on a dipeptide, with a small HOMO-LUMO gap -- did not converge
   ! at all. It spent all 200 cycles oscillating between -620 and -913 Hartree
   ! with the DIIS error stuck at 1.9, on CPU and GPU alike, and the run died in
   ! the non-convergence guard below. From a superposition of atomic densities
   ! that same fragment converges in 13 cycles.
   !
   ! The atomic densities are already available and cost nothing here. main.f90
   ! runs getSadGuess (= getmolsad) before the MFCC phase, which leaves
   ! atomDens/atomBasis populated for every element in the system; getSadDense,
   ! which consumes and frees them, does not run until getMol, after us. So they
   ! sit there unused for the whole fragment phase.
   !
   ! mfcc_sad_fragment_density falls back to the flat diagonal if they are
   ! missing or if the fragment's basis layout does not match them, so this
   ! still works should the SAD phase ever be skipped for MFCC runs.
   call mfcc_sad_fragment_density()

   ! getEnergy with isGuess=.true. builds X and the nuclear repulsion and
   ! runs the SCF, while skipping the DFT grid and the verbose banners.
   quick_method%scf_conv = .false.
   call getEnergy(.true.,ierr)

   ! gpu_setup (above) freshly "new"s gpu->gpu_basis/gpu->gpu_calculated every
   ! call without freeing the previous fragment's, and gpu_upload_basis/_xyz/
   ! _atom_and_chg/_oei/_cutoff_matrix each "new" their own buffers the same
   ! way. With ~10-20 fragments+caps per MFCC run that leaked enough device
   ! memory that the real job's own GPU diagonalization (CUDA_DIAG) then
   ! failed its cudaMalloc and the DnC Fermi-level search never converged
   ! (gly6, GPU MFCC, 2026-10-09). gpu_cleanup_fragment (gpu.cu) frees exactly
   ! what those upload calls allocated -- everything gpu_cleanup() does except
   ! gpu->gpu_cutoff->cutMatrix, which belongs to the per-SCF-cycle
   ! gpu_upload_cutoff call inside scf_operator, not to this per-fragment
   ! setup; deleting it here segfaulted even though the plain gpu_cleanup()
   ! call is safe in quick_optimizer_module's analogous per-opt-step loop.
   ! Run unconditionally regardless of how getEnergy returned, so every
   ! fragment starts the next gpu_setup from a clean slate.
#if defined(GPU) || defined(MPIV_GPU)
   if (quick_method%bGPU) call gpu_cleanup_fragment()
#endif

   if (ierr /= 0) return

   ! A sub-molecule that ran out of cycles leaves an unconverged density behind,
   ! and nothing downstream can tell: the guess is assembled from it, the SCF
   ! starts from garbage and reports a total energy that is simply wrong. Seen
   ! with MAXDIIS=2, where the charged C-terminal fragment hit the cycle limit
   ! and the run finished quietly at -761.33 instead of -1299.50. Fail here
   ! instead, since the fragment SCFs run before any of that is visible.
   if (.not. quick_method%scf_conv) then
      call PrtErr(iOutFile,'An MFCC sub-molecule SCF did not converge; its density &
            &cannot be used to build the initial guess.')
      ierr = 44
      return
   endif

   ! Accumulate this sub-molecule into the MFCC energy with the sign its caller
   ! set. Etot = Eel + Ecore is the complete molecular energy of the capped
   ! sub-molecule, which is what the inclusion-exclusion expects.
   mfcc_etot = mfcc_etot + mfcc_esign * quick_qm_struct%Etot

end subroutine mfcc_run_submol


!-------------------------------------------------------
! mfcc_sad_fragment_density
!-------------------------------------------------------
! Seed the current sub-molecule's density with a superposition of atomic
! densities, the same guess QUICK uses for an ordinary molecule.
!
! This is get_sad_density_matrix (quick_sad_guess_module) applied to the
! fragment rather than to the whole molecule, with three differences:
!
!   - it does not free atomDens/atomBasis, because every following fragment
!     needs them again and getMol still has its own getSadDense call to make;
!   - it scans the real number of element types instead of a hardcoded ten;
!   - it checks that the atomic blocks tile the fragment's basis exactly, and
!     falls back to a flat diagonal if they do not, rather than writing a
!     misaligned guess.
!
! The element inventory (iatomtype/atom_type_sym) still describes the whole
! system here: mfcc_set_submol replaces the atom list but not the type table,
! and a fragment's elements are always a subset of the system's.
!-------------------------------------------------------

subroutine mfcc_sad_fragment_density()
   use quick_basis_module, only: atomBasis, atomDens, nbasis
   use quick_constants_module, only: symbol
   use quick_calculated_module, only: quick_qm_struct
   use quick_molspec_module, only: quick_molspec, natom
   implicit none

   integer :: iatm, sadatom, i, j, n, nb
   logical :: matched

   quick_qm_struct%dense(1:nbasis,1:nbasis) = 0.0d0

   if (.not.allocated(atomDens) .or. .not.allocated(atomBasis)) goto 100

   n = 0
   do iatm = 1, natom
      matched = .false.
      do sadatom = 1, quick_molspec%iatomtype
         if (symbol(quick_molspec%iattype(iatm)) .ne. quick_molspec%atom_type_sym(sadatom)) cycle
         nb = atomBasis(sadatom)
         ! Writing past the fragment's basis would corrupt whatever follows
         ! quick_qm_struct%dense; bail out to the flat diagonal instead.
         if (nb .le. 0 .or. n+nb .gt. nbasis) goto 100
         do i = 1, nb
            do j = 1, nb
               quick_qm_struct%dense(i+n,j+n) = atomDens(sadatom,i,j)
            enddo
         enddo
         n = n + nb
         matched = .true.
         exit
      enddo
      if (.not.matched) goto 100
   enddo

   ! The atomic blocks have to account for every basis function of the
   ! fragment, or they are not aligned with it.
   if (n .ne. nbasis) goto 100
   return

   ! Fall back to the flat diagonal: a poor guess, but a valid one.
100 continue
   quick_qm_struct%dense(1:nbasis,1:nbasis) = 0.0d0
   do i = 1, nbasis
      quick_qm_struct%dense(i,i) = dble(quick_molspec%nelec)/dble(nbasis)
   enddo

end subroutine mfcc_sad_fragment_density


!-------------------------------------------------------
! mfcc_symbol_to_z
!-------------------------------------------------------
! Map an element symbol onto its atomic number using the table in
! quick_constants_module.
!-------------------------------------------------------

subroutine mfcc_symbol_to_z(sym,iz,ierr)
   use quick_constants_module, only: symbol, symbol_max
   use quick_files_module, only: iOutFile
   implicit none

   character(len=2), intent(in) :: sym
   integer, intent(out) :: iz
   integer, intent(inout) :: ierr

   integer :: i
   character(len=2) :: want

   want = adjustl(sym)
   iz = 0
   do i = 1, SYMBOL_MAX
      if (symbol(i) .eq. want) then
         iz = i
         return
      endif
   enddo

   call PrtErr(iOutFile,'Unrecognised element symbol in an MFCC fragment.')
   ierr = 44

end subroutine mfcc_symbol_to_z


#ifdef MPIV
!-------------------------------------------------------
! mfcc_reduce_dens / mfcc_reduce_idx
!-------------------------------------------------------
! Sum the per-rank density blocks, and max the per-rank basis range indices,
! over the real communicator. Separate routines only because the arrays differ
! in type and rank; both rely on the unwritten entries being exactly zero.
!-------------------------------------------------------

subroutine mfcc_reduce_dens(a,n1,n2,n3)
   use quick_mpi_module, only: quick_comm, quick_mpi_error, mpi_allreduce_sum_dp_chunked
   use mpi
   implicit none
   integer, intent(in) :: n1,n2,n3
   double precision, intent(inout) :: a(n1,n2,n3)
   double precision, allocatable :: tmp(:,:,:)

   allocate(tmp(n1,n2,n3))
   tmp = a
   ! Chunked (see quick_mpi_module.f90): n1*n2*n3 = nfrag*maxbas*maxbas can
   ! exceed INT32_MAX for very large DnC/MFCC systems.
   call mpi_allreduce_sum_dp_chunked(tmp(1,1,1), a(1,1,1), &
         int(n1,kind=8)*int(n2,kind=8)*int(n3,kind=8), quick_comm, quick_mpi_error)
   deallocate(tmp)
end subroutine mfcc_reduce_dens


subroutine mfcc_reduce_idx(a,n)
   use quick_mpi_module, only: quick_comm, quick_mpi_error
   use mpi
   implicit none
   integer, intent(in) :: n
   integer, intent(inout) :: a(n)
   integer, allocatable :: tmp(:)

   if (n .le. 0) return
   allocate(tmp(n))
   tmp = a
   call MPI_ALLREDUCE(tmp,a,n,mpi_integer,MPI_MAX,quick_comm,quick_mpi_error)
   deallocate(tmp)
end subroutine mfcc_reduce_idx
#endif
