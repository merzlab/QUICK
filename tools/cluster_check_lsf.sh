#!/bin/bash
#----------------------------------------------------------------------
# Build one QUICK variant from this checkout and run the regression
# suite, as an LSF job. Meant to confirm that a branch builds and runs
# cleanly in every configuration (serial, MPI, CUDA, CUDA+MPI).
#
# Create the log folder once (LSF does not): mkdir -p logs
# Submit once per variant, from the top of the QUICK checkout:
#
#   KIND=serial  bsub < tools/cluster_check_lsf.sh
#   KIND=mpi     bsub < tools/cluster_check_lsf.sh
#   KIND=cuda    bsub -gpu "num=1" < tools/cluster_check_lsf.sh
#   KIND=cudampi bsub -gpu "num=2" < tools/cluster_check_lsf.sh
#
# CPU builds with GNU compilers, MPICH and OpenBLAS instead of the SDK:
#
#   KIND=serial TOOLCHAIN=gnu bsub < tools/cluster_check_lsf.sh
#   KIND=mpi    TOOLCHAIN=gnu bsub < tools/cluster_check_lsf.sh
#
# bsub passes the submitting shell's environment, so KIND reaches the
# job; options on the bsub command line override the #BSUB lines below
# (for example -q for a CPU queue for serial and mpi). Each job writes
# build-$KIND/, install-$KIND/ and check-$KIND.summary in this checkout.
#
# The CUDA build targets both GPU models of the cluster (A100: ampere,
# H100: hopper), so it runs on whichever node LSF picks.
#
# Lines marked EDIT depend on your cluster.
#----------------------------------------------------------------------
#BSUB -J quick-check
# EDIT: queue
#BSUB -q normal
#BSUB -n 8
#BSUB -R "span[hosts=1]"
# EDIT: wall time (hh:mm); the full suite takes about 1-2 h on one core
#BSUB -W 06:00
#BSUB -o logs/quick-check.%J.log
#BSUB -e logs/quick-check.%J.log

# --- EDIT: environment. QUICK does not use conda; an active conda
# environment (even "base") puts its own linker, compiler variables and
# libraries first and breaks the link, so it is removed below. Only the
# NVIDIA HPC SDK module is needed (compilers, CUDA, Open MPI).
# GPU builds use the CUDA 12 module: with plain "nvhpc" the SDK compilers
# default to CUDA 13.4 and pick up its cuBLAS/cuSOLVER headers
# (math_libs/include), which do not match the CUDA 12.9 runtime.
case ${KIND:-serial} in
  cuda|cudampi) NVHPC_MODULE=${NVHPC_MODULE:-nvhpc-hpcx-cuda12} ;;
  *)            NVHPC_MODULE=${NVHPC_MODULE:-nvhpc} ;;
esac
for v in CC CXX FC F77 F90 CPP LD AR NM RANLIB STRIP CFLAGS CXXFLAGS FFLAGS FCFLAGS \
         CPPFLAGS LDFLAGS DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_FFLAGS CMAKE_ARGS CMAKE_PREFIX_PATH \
         CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_BUILD_SYSROOT; do unset $v; done
strip_conda() { echo "$1" | tr ':' '\n' | grep -v -e conda -e miniforge -e mamba | paste -sd: -; }
PATH=$(strip_conda "$PATH")
LD_LIBRARY_PATH=$(strip_conda "${LD_LIBRARY_PATH:-}")
export PATH LD_LIBRARY_PATH
type module > /dev/null 2>&1 || source /etc/profile.d/modules.sh 2> /dev/null || true
# TOOLCHAIN=gnu (CPU builds only): system gcc/gfortran, MPICH from the
# cluster module and an external OpenBLAS, instead of the NVIDIA SDK.
TOOLCHAIN=${TOOLCHAIN:-nvhpc}
if [ "$TOOLCHAIN" = gnu ]; then
  case ${KIND:-serial} in cuda|cudampi) echo "TOOLCHAIN=gnu is for serial and mpi only"; exit 1 ;; esac
  GNU_MPI_MODULE=${GNU_MPI_MODULE:-mpi/mpich-x86_64}
  OPENBLAS_DIR=${OPENBLAS_DIR:-$HOME/local/lib}
  [ "${KIND:-serial}" = mpi ] && module load "$GNU_MPI_MODULE"
  export LD_LIBRARY_PATH=$OPENBLAS_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  NVHPC_MODULE="none ($( [ "${KIND:-serial}" = mpi ] && echo "$GNU_MPI_MODULE" ))"
  : "${COMPILER_FAMILY:=GNU}" "${CC_BIN:=gcc}" "${CXX_BIN:=g++}" "${FC_BIN:=gfortran}"
else
  module use "$HOME/nvhpc/modulefiles"
  module load "$NVHPC_MODULE"
fi

set -uo pipefail
cd "${LS_SUBCWD:-$(pwd)}"
KIND=${KIND:-serial}

COMPILER_FAMILY=${COMPILER_FAMILY:-PGI}   # PGI = NVIDIA HPC SDK (nvfortran); GNU for gcc/gfortran
# QUICK's build system sets pgcc/pgc++/pgf90 (the SDK's other names for
# nvc/nvc++/nvfortran) for COMPILER=PGI; passing the same names keeps a
# second configure of an existing build folder from resetting its cache.
CC_BIN=${CC_BIN:-pgcc}
CXX_BIN=${CXX_BIN:-pgc++}
FC_BIN=${FC_BIN:-pgf90}
CUDA_ARCH=${CUDA_ARCH:-"ampere hopper"}
NPROC_BUILD=${NPROC_BUILD:-${LSB_DJOB_NUMPROC:-8}}
MPI_LAUNCH=${MPI_LAUNCH:-"mpirun -np 2"}

TOP=$(pwd)
TAG=$KIND; [ "$TOOLCHAIN" = gnu ] && TAG=$KIND-gnu   # keeps GNU and NVIDIA results apart
B=$TOP/build-$TAG
I=$TOP/install-$TAG
SUM=$TOP/check-$TAG.summary
: > "$SUM"
log() { echo "$*" | tee -a "$SUM"; }
# a job that ends early (error, wall-time limit) still says so in the summary
trap 'rc=$?; [ $rc -ne 0 ] && echo "job ended early (exit $rc) $(date); see logs/quick-check.${LSB_JOBID:-?}.log" >> "$SUM"' EXIT

OPTS=(-DCOMPILER=$COMPILER_FAMILY -DCMAKE_BUILD_TYPE=RELEASE -DENABLEF=FALSE
      -DCMAKE_C_COMPILER=$CC_BIN -DCMAKE_CXX_COMPILER=$CXX_BIN -DCMAKE_Fortran_COMPILER=$FC_BIN
      -DCMAKE_INSTALL_PREFIX=$I)
if [ "$TOOLCHAIN" = gnu ]; then
  OB=$(ls "$OPENBLAS_DIR"/libopenblas.so 2>/dev/null || ls "$OPENBLAS_DIR"/libopenblas*.so* 2>/dev/null | head -1)
  [ -n "$OB" ] || { log "OpenBLAS not found in $OPENBLAS_DIR"; exit 1; }
  OPTS+=(-DFORCE_EXTERNAL_LIBS="blas;lapack" -DTRUST_SYSTEM_LIBS=TRUE -DBLAS_LIBRARIES=$OB -DLAPACK_LIBRARIES=$OB)
fi
# The SDK keeps cuBLAS/cuSOLVER in math_libs/, not in the CUDA folder, so
# CMake does not find them on its own. QUICK supports CUDA <= 13.2; the
# SDK default (13.4) is newer, so the newest CUDA 12 of the SDK is used.
# Override with CUDA_VER=13.0 etc.
CUDA_OPTS=()
case $KIND in cuda|cudampi)
  NVROOT=${NVHPC_ROOT:-$(dirname "$(dirname "$(dirname "$(command -v nvfortran)")")")}
  CUDA_VER=${CUDA_VER:-$(ls "$NVROOT/cuda" | grep '^12\.' | sort -V | tail -1)}
  CUDA_DIR=$NVROOT/cuda/$CUDA_VER
  # cuBLAS/cuSOLVER of the same CUDA major version; the SDK layout varies
  # (math_libs/12.9/..., math_libs/12/..., only libcublas.so.12, ...)
  findlib() {
    local maj=${CUDA_VER%%.*} d f
    for d in "$NVROOT/math_libs/$CUDA_VER" "$NVROOT"/math_libs/$maj* "$CUDA_DIR"; do
      [ -d "$d" ] || continue
      f=$(find -L "$d" \( -name "lib$1.so" -o -name "lib$1.so.[0-9]*" \) 2>/dev/null | sort | head -1)
      [ -n "$f" ] && { echo "$f"; return; }
    done
  }
  CUBLAS=${CUBLAS:-$(findlib cublas)}
  CUSOLVER=${CUSOLVER:-$(findlib cusolver)}
  if [ -z "$CUBLAS" ] || [ -z "$CUSOLVER" ]; then
    echo "cuBLAS/cuSOLVER for CUDA $CUDA_VER not found; math_libs has: $(ls "$NVROOT/math_libs" 2>/dev/null | tr '\n' ' ')" >> "$TOP/check-$KIND.summary"
  fi
  export PATH=$CUDA_DIR/bin:$PATH
  export LD_LIBRARY_PATH=$(dirname "${CUBLAS:-/x}"):$CUDA_DIR/lib64:$LD_LIBRARY_PATH
  # CMake's FindCUDA discards -DCUDA_cublas_LIBRARY=... on the first
  # configure (it resets its library cache when it sees a new toolkit
  # folder), so give it the library folders to search instead.
  MATHLIB_DIRS="$(dirname "${CUBLAS:-/x/x}");$(dirname "${CUSOLVER:-/x/x}")"
  export CUDA_LIB_PATH=$(dirname "${CUBLAS:-/x/x}")
  CUDA_OPTS=(-DCUDA_TOOLKIT_ROOT_DIR=$CUDA_DIR "-DCMAKE_LIBRARY_PATH=$MATHLIB_DIRS") ;;
esac

case $KIND in
  serial)  OPTS+=(-DMPI=FALSE -DCUDA=FALSE);                                RT="--serial" ;;
  mpi)     OPTS+=(-DMPI=TRUE  -DCUDA=FALSE);                                RT="--mpi" ;;
  cuda)    OPTS+=(-DMPI=FALSE -DCUDA=TRUE "-DQUICK_USER_ARCH=$CUDA_ARCH");  RT="--cuda" ; OPTS+=("${CUDA_OPTS[@]}") ;;
  cudampi) OPTS+=(-DMPI=TRUE  -DCUDA=TRUE "-DQUICK_USER_ARCH=$CUDA_ARCH");  RT="--cudampi" ; OPTS+=("${CUDA_OPTS[@]}") ;;
  *) echo "unknown KIND=$KIND (serial, mpi, cuda, cudampi)"; exit 1 ;;
esac

log "QUICK check: KIND=$KIND, TOOLCHAIN=$TOOLCHAIN, commit $(git rev-parse --short HEAD 2>/dev/null), host $(hostname), $(date)"
log "module: $NVHPC_MODULE | tools: $(command -v $FC_BIN) ($($FC_BIN --version 2>&1 | head -1)) | ld: $(command -v ld) | mpicc: $(command -v mpicc || echo none) | nvcc: $(command -v nvcc || echo none)"
case $KIND in cuda|cudampi)
  log "CUDA $CUDA_VER: $CUDA_DIR | cublas: ${CUBLAS:-NOT FOUND} | cusolver: ${CUSOLVER:-NOT FOUND}"
  log "GPU(s): ${CUDA_VISIBLE_DEVICES:-?} $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ' ')" ;;
esac

# ---- build -------------------------------------------------------------
cmake -S "$TOP" -B "$B" "${OPTS[@]}" > "$TOP/check-$TAG.configure.log" 2>&1 \
  || { log "CONFIGURE FAILED (see check-$TAG.configure.log)"; exit 1; }
cmake --build "$B" --parallel "$NPROC_BUILD" > "$TOP/check-$TAG.build.log" 2>&1 \
  || { log "BUILD FAILED (see check-$TAG.build.log)"; grep -m20 -i "error" "$TOP/check-$TAG.build.log" >> "$SUM"; exit 1; }
cmake --install "$B" > /dev/null 2>&1 || { log "INSTALL FAILED"; exit 1; }
log "build: OK"

# ---- full regression suite ----------------------------------------------
cd "$I"
set +u; source ./quick.rc; set -u   # quick.rc uses LIBRARY_PATH, unset outside the SDK module
case $KIND in mpi|cudampi) export DO_PARALLEL="$MPI_LAUNCH" ;; esac
# HPC-X (UCX) on one node: use shared memory (and GPU copies) only. On some
# nodes UCX's /proc shared-memory links are refused and its InfiniBand UD
# transport times out inside MPI_Init. Override with UCX_TLS=... if needed.
if [ "$TOOLCHAIN" != gnu ]; then
  case $KIND in
    mpi)     export UCX_POSIX_USE_PROC_LINK=${UCX_POSIX_USE_PROC_LINK:-n} UCX_TLS=${UCX_TLS:-self,sm} ;;
    cudampi) export UCX_POSIX_USE_PROC_LINK=${UCX_POSIX_USE_PROC_LINK:-n} UCX_TLS=${UCX_TLS:-self,sm,cuda_copy} ;;
  esac
  [ -n "${UCX_TLS:-}" ] && log "UCX: UCX_TLS=$UCX_TLS UCX_POSIX_USE_PROC_LINK=$UCX_POSIX_USE_PROC_LINK"
fi
./runtest $RT --full > "$TOP/check-$TAG.runtest.log" 2>&1
log "regression suite:"
grep -A9 "Test Summary" "$TOP/check-$TAG.runtest.log" >> "$SUM" || log "  (no summary - see check-$TAG.runtest.log)"

# ---- smoke test of the new DnC features ---------------------------------
# gly6: plain DnC (the shell loops, as before), PAIRLIST (shell-pair list
# and pattern screening), CFMM (far field; implies PAIRLIST), and CFMM with
# the far field overlapped with the GPU kernels (QUICK_CFMM_OVERLAP=1; on
# CPU builds the same as CFMM). All must give the plain DnC energy. The pattern screening runs on
# CPU builds only; the GPU keeps its own screening.
S=$TOP/check-$TAG.smoke
mkdir -p "$S" && cd "$S"
G="$TOP/test/ene_gly6_rhf_sto3g_divcon_atom.in"
cp "$G" plain.in
sed '1s/$/ PAIRLIST/' "$G" > pairlist.in
sed '1s/$/ CFMM/' "$G" > cfmm.in
cp cfmm.in cfmmov.in
# option 1 + harmonic-reduced form with the quartet statistics (under MPI
# the statistics are summed over the ranks)
sed '1s/$/ CFMM CFMM_GROUPS=1 CFMM_HRED=1/' "$G" > cfmmst.in
case $KIND in
  serial)  RUN="quick" ;;
  mpi)     RUN="$MPI_LAUNCH quick.MPI" ;;
  cuda)    RUN="quick.cuda" ;;
  cudampi) RUN="$MPI_LAUNCH quick.cuda.MPI" ;;
esac
for n in plain pairlist cfmm; do $RUN $n.in > $n.log 2>&1; done
QUICK_CFMM_OVERLAP=1 $RUN cfmmov.in > cfmmov.log 2>&1
QUICK_CFMM_STATS=1 $RUN cfmmst.in > cfmmst.log 2>&1
REF=$(grep 'TOTAL ENERGY' "$TOP/test/saved/ene_gly6_rhf_sto3g_divcon_atom.out" | awk '{print $NF}')
log "smoke test (gly6 DnC, reference $REF):"
for n in plain pairlist cfmm cfmmov cfmmst; do
  log "  $n: E=$(grep 'TOTAL ENERGY' $n.out | awk '{print $NF}')  normal=$(grep -c 'Normal Termination' $n.out)" \
      "  pair-screening line: $(grep -c 'DnC PAIR SCREENING' $n.out)  CFMM lines: $(grep -c '^ CFMM' $n.out)"
done
log "  cfmmst, last cycle: $(grep '^ CFMM: exact quartets' cfmmst.out | tail -1 | sed 's/, max |P|.*//')"
log "  cfmmst, last cycle: $(grep '^ CFMM STATS' cfmmst.out | tail -1 | sed 's/; exchange bound.*//')"
log "done $(date)"
