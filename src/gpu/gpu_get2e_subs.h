//
//  gpu_get2e_subs.h
//  new_quick 2
//
//  Created by Yipu Miao on 6/18/13.
//
//

#include "gpu_common.h"

#undef STOREDIM
#undef VDIM3
#undef VY
#undef LOCSTORE
#if defined(int_sp)
  #define STOREDIM STOREDIM_T
  #define VDIM3 VDIM3_T
#elif defined(int_spd)
  #define STOREDIM STOREDIM_S
  #define VDIM3 VDIM3_S
#else
  #define STOREDIM STOREDIM_L
  #define VDIM3 VDIM3_L
#endif
#define LOCSTORE(A,i1,i2,d1,d2) (A[((i2) * (d1) + (i1)) * gridDim.x * blockDim.x])
#define VY(a,b,c) LOCVY(YVerticalTemp, (a), (b), (c), VDIM1, VDIM2, VDIM3)

#undef FMT_NAME
#define FMT_NAME FmT
#include "gpu_fmt.h"


#if !defined(__gpu_get2e_subs_h_)
  #define __gpu_get2e_subs_h_

/*
 On-the-fly replacement for the expoSum/weightedCenterX/Y/Z (AB/P) lookup tables.
 Only used when devSim.expoSum == NULL (quick_method%gpuOnTheFly DnC jobs);
 mirrors the host-side precompute loop in gpu.cu (and CPU's eri_onthefly_pair)
 exactly, using arrays that are always uploaded (gcexpo, xyz, katom, Ksumtype).
 */
__device__ static inline void onthefly_AB_P(const int ISH, const int JSH, const int primI, const int primJ,
        QUICKDouble &AB, QUICKDouble &Px, QUICKDouble &Py, QUICKDouble &Pz)
{
    int kAtomI = devSim.katom[ISH];
    int kAtomJ = devSim.katom[JSH];
    int KsumtypeI = devSim.Ksumtype[ISH];
    int KsumtypeJ = devSim.Ksumtype[JSH];

    QUICKDouble expoI = LOC2(devSim.gcexpo, primI, KsumtypeI - 1, MAXPRIM, devSim.nbasis);
    QUICKDouble expoJ = LOC2(devSim.gcexpo, primJ, KsumtypeJ - 1, MAXPRIM, devSim.nbasis);

    AB = expoI + expoJ;
    Px = (LOC2(devSim.xyz, 0, kAtomI - 1, 3, devSim.natom) * expoI
            + LOC2(devSim.xyz, 0, kAtomJ - 1, 3, devSim.natom) * expoJ) / AB;
    Py = (LOC2(devSim.xyz, 1, kAtomI - 1, 3, devSim.natom) * expoI
            + LOC2(devSim.xyz, 1, kAtomJ - 1, 3, devSim.natom) * expoJ) / AB;
    Pz = (LOC2(devSim.xyz, 2, kAtomI - 1, 3, devSim.natom) * expoI
            + LOC2(devSim.xyz, 2, kAtomJ - 1, 3, devSim.natom) * expoJ) / AB;
}

/*
 On-the-fly replacement for the Xcoeff lookup table. Only used when
 devSim.Xcoeff == NULL (quick_method%gpuOnTheFly DnC jobs); mirrors the
 host-side precompute loop in gpu.cu's gpu_upload_basis_ exactly (same
 primitive-pair prefactor times the per-angular-momentum contraction
 coefficients), using arrays that are always uploaded (gcexpo, gccoeff,
 xyz, katom, Ksumtype). angI/angJ are the absolute angular-momentum
 class indices (the shell-pair's I/J or K/L, not offset by Qstart).
 */
__device__ static inline QUICKDouble onthefly_Xcoeff(const int ISH, const int JSH, const int primI, const int primJ,
        const int angI, const int angJ)
{
    int kAtomI = devSim.katom[ISH];
    int kAtomJ = devSim.katom[JSH];
    int KsumtypeI = devSim.Ksumtype[ISH];
    int KsumtypeJ = devSim.Ksumtype[JSH];

    QUICKDouble expoI = LOC2(devSim.gcexpo, primI, KsumtypeI - 1, MAXPRIM, devSim.nbasis);
    QUICKDouble expoJ = LOC2(devSim.gcexpo, primJ, KsumtypeJ - 1, MAXPRIM, devSim.nbasis);

    QUICKDouble DIJ = 0.0;
    for (int k = 0; k < 3; k++) {
        QUICKDouble d = LOC2(devSim.xyz, k, kAtomI - 1, 3, devSim.natom)
                - LOC2(devSim.xyz, k, kAtomJ - 1, 3, devSim.natom);
        DIJ += d * d;
    }

    QUICKDouble X = exp(-expoI * expoJ / (expoI + expoJ) * DIJ) / (expoI + expoJ);

    return X0 * X * LOC2(devSim.gccoeff, primI, KsumtypeI + angI - 1, MAXPRIM, devSim.nbasis)
            * LOC2(devSim.gccoeff, primJ, KsumtypeJ + angJ - 1, MAXPRIM, devSim.nbasis);
}

/*
 Redirects an O-matrix Fock-write (row, col are 0-based global basis
 indices, matching every existing atomicAdd(&LOC2(devSim.o, row, col, ...))
 call site) into the compact per-fragment-block buffer instead of the
 dense (nbasis,nbasis) one, for single-point DnC+DENSDIIS jobs (see 9.14
 design notes / gpu_upload_fragmap_ in gpu.cu). devSim.use_compact_o is
 false for every other job, in which case this is byte-identical to the
 original atomicAdd call it replaces -- zero behavior change outside the
 gate.

 Rule (proven bit-for-bit against Odivided's own per-fragment loop on a
 real local DnC+DENSDIIS run before this was written, see inidivcon.f90's
 GatherCompactO comment): write val into EVERY fragment that contains both
 row and col (not just one -- fragments' buffer regions overlap, so a
 given (row,col) pair can legitimately belong to more than one fragment's
 own block, and each needs the same running total). A pair with no common
 fragment is a cross-fragment exchange write that Odivided's own slicing
 already discards -- dropped here too, matching existing behavior exactly
 (this is not a new approximation, just not re-deriving a value nothing
 downstream reads).

 Writes BOTH (lr,lc) and (lc,lr) within each matching fragment's own block
 (skipping the duplicate when lr==lc) so the compact buffer is already
 symmetric on download -- deliberately not relying on whichever triangle
 convention happens to hold for row/col at each of this file's ~34 call
 sites, which is not uniform and not worth re-deriving per site.
 */
__device__ static inline void FOCK_ATOMIC_ADD_O(const int row, const int col, const QUICKDouble val)
{
    if (!devSim.use_compact_o) {
        atomicAdd(&LOC2(devSim.o, row, col, devSim.nbasis, devSim.nbasis), val);
        return;
    }

    int nfr = devSim.fragBasisCount[row];
    int nfc = devSim.fragBasisCount[col];

    for (int kr = 0; kr < nfr; kr++) {
        int fr = LOC2(devSim.fragBasisList, row, kr, devSim.nbasis, devSim.fragMaxOverlap);
        for (int kc = 0; kc < nfc; kc++) {
            int fc = LOC2(devSim.fragBasisList, col, kc, devSim.nbasis, devSim.fragMaxOverlap);
            if (fr == fc) {
                int lr = LOC2(devSim.fragBasisLocalIdx, row, kr, devSim.nbasis, devSim.fragMaxOverlap) - 1;
                int lc = LOC2(devSim.fragBasisLocalIdx, col, kc, devSim.nbasis, devSim.fragMaxOverlap) - 1;
                int nb = devSim.fragNbasis[fr - 1];
                int base = devSim.fragOffset[fr - 1];

                atomicAdd(&devSim.oCompact[base + lc * nb + lr], val);
                if (lr != lc) {
                    atomicAdd(&devSim.oCompact[base + lr * nb + lc], val);
                }
            }
        }
    }
}

  #if !defined(OSHELL)
__device__ static inline bool call_iclass(const int I, const int J, const int K, const int L,
        const int II, const int JJ, const int KK, const int LL)
{
    bool ret = false;

    for (int III = LOC2(devSim.Qsbasis, II, I, devSim.nshell, 4);
            III <= LOC2(devSim.Qfbasis, II, I, devSim.nshell, 4); III++) {
        for (int JJJ = MAX(III, LOC2(devSim.Qsbasis, JJ, J, devSim.nshell, 4));
                JJJ <= LOC2(devSim.Qfbasis, JJ, J, devSim.nshell, 4); JJJ++) {
            for (int KKK = MAX(III, LOC2(devSim.Qsbasis, KK, K, devSim.nshell, 4));
                    KKK <= LOC2(devSim.Qfbasis, KK, K, devSim.nshell, 4); KKK++) {
                for (int LLL = MAX(KKK, LOC2(devSim.Qsbasis, LL, L, devSim.nshell, 4));
                        LLL <= LOC2(devSim.Qfbasis, LL, L, devSim.nshell, 4); LLL++) {
                    if ((III < JJJ && III < KKK && KKK < LLL)
                            || (III < KKK || JJJ <= LLL)) {
                       ret = true;
                       break;
                    }
                }
            }
        }
    }

    return ret;
}
  #endif
#endif


/*
 iclass subroutine is to generate 2-electron intergral using HRR and VRR method, which is the most
 performance algrithem for electron intergral evaluation. See description below for details
 */
#if defined(OSHELL)
  #if defined(int_sp)
__device__ static inline void iclass_oshell_sp
  #elif defined(int_spd)
__device__ static inline void iclass_oshell_spd
  #elif defined(int_spdf)
__device__ static inline void iclass_oshell_spdf
  #elif defined(int_spdf2)
__device__ static inline void iclass_oshell_spdf2
  #elif defined(int_spdf3)
__device__ static inline void iclass_oshell_spdf3
  #elif defined(int_spdf4)
__device__ static inline void iclass_oshell_spdf4
  #elif defined(int_spdf5)
__device__ static inline void iclass_oshell_spdf5
  #elif defined(int_spdf6)
__device__ static inline void iclass_oshell_spdf6
  #elif defined(int_spdf7)
__device__ static inline void iclass_oshell_spdf7
  #elif defined(int_spdf8)
__device__ static inline void iclass_oshell_spdf8
  #elif defined(int_spdf9)
__device__ static inline void iclass_oshell_spdf9
  #elif defined(int_spdf10)
__device__ static inline void iclass_oshell_spdf10
  #endif
#else
  #if defined(int_sp)
__device__ static inline void iclass_sp
  #elif defined(int_spd)
__device__ static inline void iclass_spd
  #elif defined(int_spdf)
__device__ static inline void iclass_spdf
  #elif defined(int_spdf2)
__device__ static inline void iclass_spdf2
  #elif defined(int_spdf3)
__device__ static inline void iclass_spdf3
  #elif defined(int_spdf4)
__device__ static inline void iclass_spdf4
  #elif defined(int_spdf5)
__device__ static inline void iclass_spdf5
  #elif defined(int_spdf6)
__device__ static inline void iclass_spdf6
  #elif defined(int_spdf7)
__device__ static inline void iclass_spdf7
  #elif defined(int_spdf8)
__device__ static inline void iclass_spdf8
  #elif defined(int_spdf9)
__device__ static inline void iclass_spdf9
  #elif defined(int_spdf10)
__device__ static inline void iclass_spdf10
  #endif
#endif
      (const int I, const int J, const int K, const int L,
       const unsigned int II, const unsigned int JJ, const unsigned int KK, const unsigned int LL,
       const QUICKDouble DNMax, QUICKDouble * const YVerticalTemp, QUICKDouble * const store)
{
    QUICKDouble temp;
#if defined(OSHELL)
    QUICKDouble temp2;
#endif

    /*
     kAtom A, B, C ,D is the coresponding atom for shell ii, jj, kk, ll
     and be careful with the index difference between Fortran and C++,
     Fortran starts array index with 1 and C++ starts 0.
     
     RA, RB, RC, and RD are the coordinates for atom katomA, katomB, katomC and katomD,
     which means they are corrosponding coorinates for shell II, JJ, KK, and LL.
     And we don't need the coordinates now, so we will not retrieve the data now.
     */
    QUICKDouble RAx = LOC2(devSim.xyz, 0, devSim.katom[II] - 1, 3, devSim.natom);
    QUICKDouble RAy = LOC2(devSim.xyz, 1, devSim.katom[II] - 1, 3, devSim.natom);
    QUICKDouble RAz = LOC2(devSim.xyz, 2, devSim.katom[II] - 1, 3, devSim.natom);
    QUICKDouble RCx = LOC2(devSim.xyz, 0, devSim.katom[KK] - 1, 3, devSim.natom);
    QUICKDouble RCy = LOC2(devSim.xyz, 1, devSim.katom[KK] - 1, 3, devSim.natom);
    QUICKDouble RCz = LOC2(devSim.xyz, 2, devSim.katom[KK] - 1, 3, devSim.natom);
    
    /*
     kPrimI, J, K and L indicates the primtive gaussian function number
     kStartI, J, K, and L indicates the starting guassian function for shell I, J, K, and L.
     We retrieve from global memory and save them to register to avoid multiple retrieve.
     */
    int kPrimI = devSim.kprim[II];
    int kPrimJ = devSim.kprim[JJ];
    int kPrimK = devSim.kprim[KK];
    int kPrimL = devSim.kprim[LL];
    
    int kStartI = devSim.kstart[II] - 1;
    int kStartJ = devSim.kstart[JJ] - 1;
    int kStartK = devSim.kstart[KK] - 1;
    int kStartL = devSim.kstart[LL] - 1;
    
    /*
     store saves temp contracted integral as [as|bs] type. the dimension should be allocatable but because
     of GPU limitation, we can not do that now.
     
     See M.Head-Gordon and J.A.Pople, Jchem.Phys., 89, No.9 (1988) for VRR algrithem details.
    */
    for (int i = Sumindex[K + 1] + 1; i <= Sumindex[K + L + 2]; i++) {
        for (int j = Sumindex[I + 1] + 1; j <= Sumindex[I + J + 2]; j++) {
            if ( i <= STOREDIM && j <= STOREDIM) {
                LOCSTORE(store, j - 1, i - 1, STOREDIM, STOREDIM) = 0.0;
            }
        }
    }
    
    for (int i = 0; i < kPrimI * kPrimJ; i++) {
        int JJJ = (int) (i / kPrimI);
        int III = (int) (i - kPrimI * JJJ);

        /*
         In the following comments, we have I, J, K, L denote the primitive gaussian function we use, and
         for example, expo(III, ksumtype(II)) stands for the expo for the IIIth primitive guassian function for II shell,
         we use I to express the corresponding index.
         AB = expo(I)+expo(J)
         --->                --->
         ->     expo(I) * xyz (I) + expo(J) * xyz(J)
         P  = ---------------------------------------
         expo(I) + expo(J)
         Those two are pre-calculated in CPU stage.
         
         */
        int ii_start = devSim.prim_start[II];
        int jj_start = devSim.prim_start[JJ];
        
        QUICKDouble AB, Px, Py, Pz;
        if (devSim.expoSum != NULL) {
            AB = LOC2(devSim.expoSum, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
            Px = LOC2(devSim.weightedCenterX, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
            Py = LOC2(devSim.weightedCenterY, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
            Pz = LOC2(devSim.weightedCenterZ, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
        } else {
            onthefly_AB_P(II, JJ, III, JJJ, AB, Px, Py, Pz);
        }
        
        /*
         X1 is the contracted coeffecient, which is pre-calcuated in CPU stage as well.
         cutoffprim is used to cut too small prim gaussian function when bring density matrix into consideration.
         */
        QUICKDouble cutoffPrim = DNMax * LOC2(devSim.cutPrim, kStartI + III, kStartJ + JJJ, devSim.jbasis, devSim.jbasis);
        QUICKDouble X1;
        if (devSim.Xcoeff != NULL) {
            X1 = LOC4(devSim.Xcoeff, kStartI + III, kStartJ + JJJ, I - devSim.Qstart[II], J - devSim.Qstart[JJ],
                    devSim.jbasis, devSim.jbasis, 2, 2);
        } else {
            X1 = onthefly_Xcoeff(II, JJ, III, JJJ, I, J);
        }

        for (int j = 0; j < kPrimK * kPrimL; j++) {
            int LLL = (int) (j / kPrimK);
            int KKK = (int) (j - kPrimK * LLL);
            
            if (cutoffPrim * LOC2(devSim.cutPrim, kStartK + KKK, kStartL + LLL, devSim.jbasis, devSim.jbasis) > devSim.primLimit) {
                /*
                 CD = expo(L)+expo(K)
                 ABCD = 1/ (AB + CD) = 1 / (expo(I)+expo(J)+expo(K)+expo(L))
                 AB * CD      (expo(I)+expo(J))*(expo(K)+expo(L))
                 Rou(Greek Letter) =   ----------- = ------------------------------------
                 AB + CD         expo(I)+expo(J)+expo(K)+expo(L)
                 
                 expo(I)+expo(J)                        expo(K)+expo(L)
                 ABcom = --------------------------------  CDcom = --------------------------------
                 expo(I)+expo(J)+expo(K)+expo(L)           expo(I)+expo(J)+expo(K)+expo(L)
                 
                 ABCDtemp = 1/2(expo(I)+expo(J)+expo(K)+expo(L))
                 */
                int kk_start = devSim.prim_start[KK];
                int ll_start = devSim.prim_start[LL];
                QUICKDouble CD, Qx, Qy, Qz;
                if (devSim.expoSum != NULL) {
                    CD = LOC2(devSim.expoSum, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                    Qx = LOC2(devSim.weightedCenterX, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                    Qy = LOC2(devSim.weightedCenterY, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                    Qz = LOC2(devSim.weightedCenterZ, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                } else {
                    onthefly_AB_P(KK, LL, KKK, LLL, CD, Qx, Qy, Qz);
                }
                QUICKDouble ABCD = 1.0 / (AB + CD);
                
                /*
                 X2 is the multiplication of four indices normalized coeffecient
                 */
                QUICKDouble X2;
                if (devSim.Xcoeff != NULL) {
#if defined(USE_TEXTURE) && defined(USE_TEXTURE_XCOEFF)
                    int2 XcoeffInt2 = tex1Dfetch(tex_Xcoeff, L - devSim.Qstart[LL] +
                            (K - devSim.Qstart[KK] + ((kStartL + LLL) + (kStartK + KKK) * devSim.jbasis) * 2) * 2);
                    X2 = sqrt(ABCD) * X1 * __hiloint2double(XcoeffInt2.y, XcoeffInt2.x);
#else
                    X2 = sqrt(ABCD) * X1 * LOC4(devSim.Xcoeff, kStartK + KKK, kStartL + LLL,
                            K - devSim.Qstart[KK], L - devSim.Qstart[LL], devSim.jbasis, devSim.jbasis, 2, 2);
#endif
                } else {
                    X2 = sqrt(ABCD) * X1 * onthefly_Xcoeff(KK, LL, KKK, LLL, K, L);
                }

                /*
                 Q' is the weighting center of K and L
                 --->           --->
                 ->  ------>       expo(K)*xyz(K)+expo(L)*xyz(L)
                 Q = P'(K,L)  = ------------------------------
                 expo(K) + expo(L)
                 
                 W' is the weight center for I, J, K, L
                 
                 --->             --->             --->            --->
                 ->     expo(I)*xyz(I) + expo(J)*xyz(J) + expo(K)*xyz(K) +expo(L)*xyz(L)
                 W = -------------------------------------------------------------------
                 expo(I) + expo(J) + expo(K) + expo(L)
                 ->  ->  2
                 RPQ =| P - Q |
                 
                 ->  -> 2
                 T = ROU * | P - Q|
                 */
                FmT(I + J + K + L, AB * CD * ABCD * (SQR(Px - Qx) + SQR(Py - Qy) + SQR(Pz - Qz)),
                        YVerticalTemp);

                for (int i = 0; i <= I + J + K + L; i++) {
                    VY(0, 0, i) *= X2;
                }

#if defined(int_sp)
                ERint_vertical_sp
#elif defined(int_spd)
                ERint_vertical_spd
#elif defined(int_spdf)
                ERint_vertical_spdf_1
#elif defined(int_spdf2)
                ERint_vertical_spdf_2
#elif defined(int_spdf3)
                ERint_vertical_spdf_3
#elif defined(int_spdf4)
                ERint_vertical_spdf_4
#elif defined(int_spdf5)
                ERint_vertical_spdf_5
#elif defined(int_spdf6)
                ERint_vertical_spdf_6
#elif defined(int_spdf7)
                ERint_vertical_spdf_7
#elif defined(int_spdf8)
                ERint_vertical_spdf_8
#elif defined(int_spdf9)
                ERint_vertical_spdf_8
#elif defined(int_spdf10)
                ERint_vertical_spdf_8
#endif
                    (I, J, K, L,
                     Px - RAx, Py - RAy, Pz - RAz, (Px * AB + Qx * CD) * ABCD - Px,
                     (Py * AB + Qy * CD) * ABCD - Py, (Pz * AB + Qz * CD) * ABCD - Pz,
                     Qx - RCx, Qy - RCy, Qz - RCz, (Px * AB + Qx * CD) * ABCD - Qx,
                     (Py * AB + Qy * CD) * ABCD - Qy, (Pz * AB + Qz * CD) * ABCD - Qz,
                     0.5 * ABCD, 0.5 / AB, 0.5 / CD, AB * ABCD, CD * ABCD, store, YVerticalTemp);
            }
        }
    }
    
    QUICKDouble RBx = LOC2(devSim.xyz, 0, devSim.katom[JJ] - 1, 3, devSim.natom);
    QUICKDouble RBy = LOC2(devSim.xyz, 1, devSim.katom[JJ] - 1, 3, devSim.natom);
    QUICKDouble RBz = LOC2(devSim.xyz, 2, devSim.katom[JJ] - 1, 3, devSim.natom);
    QUICKDouble RDx = LOC2(devSim.xyz, 0, devSim.katom[LL] - 1, 3, devSim.natom);
    QUICKDouble RDy = LOC2(devSim.xyz, 1, devSim.katom[LL] - 1, 3, devSim.natom);
    QUICKDouble RDz = LOC2(devSim.xyz, 2, devSim.katom[LL] - 1, 3, devSim.natom);
    
    int III1 = LOC2(devSim.Qsbasis, II, I, devSim.nshell, 4);
    int III2 = LOC2(devSim.Qfbasis, II, I, devSim.nshell, 4);
    int JJJ1 = LOC2(devSim.Qsbasis, JJ, J, devSim.nshell, 4);
    int JJJ2 = LOC2(devSim.Qfbasis, JJ, J, devSim.nshell, 4);
    int KKK1 = LOC2(devSim.Qsbasis, KK, K, devSim.nshell, 4);
    int KKK2 = LOC2(devSim.Qfbasis, KK, K, devSim.nshell, 4);
    int LLL1 = LOC2(devSim.Qsbasis, LL, L, devSim.nshell, 4);
    int LLL2 = LOC2(devSim.Qfbasis, LL, L, devSim.nshell, 4);
    
//    QUICKDouble hybrid_coeff = 0.0;
//    if (devSim.method == HF) {
//        hybrid_coeff = 1.0;
//    } else if (devSim.method == B3LYP) {
//        hybrid_coeff = 0.2;
//    } else if (devSim.method == DFT) {
//        hybrid_coeff = 0.0;
//    } else if (devSim.method == LIBXC) {
//        hybrid_coeff = devSim.hyb_coeff;                        
//    }
    
    for (int III = III1; III <= III2; III++) {
        for (int JJJ = MAX(III, JJJ1); JJJ <= JJJ2; JJJ++) {
            QUICKDouble o_JI = 0.0;
#if defined(OSHELL)
            QUICKDouble ob_JI = 0.0;
#endif
            for (int KKK = MAX(III, KKK1); KKK <= KKK2; KKK++) {
                QUICKDouble o_KI = 0.0;
                QUICKDouble o_JK = 0.0;
                QUICKDouble o_JK_MM = 0.0;
#if defined(OSHELL)
                QUICKDouble ob_KI = 0.0;
                QUICKDouble ob_JK = 0.0;
                QUICKDouble ob_JK_MM = 0.0;
#endif

                for (int LLL = MAX(KKK, LLL1); LLL <= LLL2; LLL++) {
                    if (III < KKK
                            || (III == JJJ && III == LLL)
                            || (III == JJJ && III < LLL)
                            || (JJJ == LLL && III < JJJ)
                            || (III == KKK && III < JJJ && JJJ < LLL)) {
#if defined(int_sp)
                        QUICKDouble Y = (QUICKDouble) hrrwhole_sp
#elif defined(int_spd)
                        QUICKDouble Y = (QUICKDouble) hrrwhole
#elif defined(int_spdf1)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_1
#elif defined(int_spdf2)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_2
#elif defined(int_spdf3)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_3
#elif defined(int_spdf4)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_4
#elif defined(int_spdf5)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_5
#elif defined(int_spdf6)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_6
#elif defined(int_spdf7)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_7
#elif defined(int_spdf8)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_8
#elif defined(int_spdf9)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_9
#elif defined(int_spdf10)
                        QUICKDouble Y = (QUICKDouble) hrrwhole2_10
#else
                        QUICKDouble Y = (QUICKDouble) hrrwhole2
#endif
                           (I, J, K, L,
                           III, JJJ, KKK, LLL, store,
                           RAx, RAy, RAz, RBx, RBy, RBz,
                           RCx, RCy, RCz, RDx, RDy, RDz);

                        if (abs(Y) > devSim.integralCutoff)
                        {
#if defined(OSHELL)
                            QUICKDouble DENSELK = (QUICKDouble) (LOC2(devSim.dense, LLL - 1, KKK - 1, devSim.nbasis, devSim.nbasis)
                                    + LOC2(devSim.denseb, LLL - 1, KKK - 1, devSim.nbasis, devSim.nbasis));
                            QUICKDouble DENSEJI = (QUICKDouble) (LOC2(devSim.dense, JJJ - 1, III - 1, devSim.nbasis, devSim.nbasis)
                                    + LOC2(devSim.denseb, JJJ - 1, III - 1, devSim.nbasis, devSim.nbasis));

                            QUICKDouble DENSEKIA = (QUICKDouble) LOC2(devSim.dense, KKK - 1, III - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSEKJA = (QUICKDouble) LOC2(devSim.dense, KKK - 1, JJJ - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELJA = (QUICKDouble) LOC2(devSim.dense, LLL - 1, JJJ - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELIA = (QUICKDouble) LOC2(devSim.dense, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis);

                            QUICKDouble DENSEKIB = (QUICKDouble) LOC2(devSim.denseb, KKK - 1, III - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSEKJB = (QUICKDouble) LOC2(devSim.denseb, KKK - 1, JJJ - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELJB = (QUICKDouble) LOC2(devSim.denseb, LLL - 1, JJJ - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELIB = (QUICKDouble) LOC2(devSim.denseb, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis);
#else
                            QUICKDouble DENSEKI = (QUICKDouble) LOC2(devSim.dense, KKK - 1, III - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSEKJ = (QUICKDouble) LOC2(devSim.dense, KKK - 1, JJJ - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELJ = (QUICKDouble) LOC2(devSim.dense, LLL - 1, JJJ - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELI = (QUICKDouble) LOC2(devSim.dense, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSELK = (QUICKDouble) LOC2(devSim.dense, LLL - 1, KKK - 1, devSim.nbasis, devSim.nbasis);
                            QUICKDouble DENSEJI = (QUICKDouble) LOC2(devSim.dense, JJJ - 1, III - 1, devSim.nbasis, devSim.nbasis);
#endif

                            // ATOMIC ADD VALUE 1
                            temp = (KKK == LLL) ? DENSELK * Y : 2.0 * DENSELK * Y;
                            o_JI += temp;
#if defined(OSHELL)
                            ob_JI += temp;
#endif

                            // ATOMIC ADD VALUE 2
                            if (LLL != JJJ || III != KKK) {
                                temp = (III == JJJ) ? DENSEJI * Y : 2.0 * DENSEJI * Y;
#  if defined(USE_LEGACY_ATOMICS)
                                GPUATOMICADD(&LOC2(devSim.oULL, LLL - 1, KKK - 1, devSim.nbasis, devSim.nbasis), temp, OSCALE);
#  else
                                FOCK_ATOMIC_ADD_O(LLL - 1, KKK - 1, temp);
#  endif
#if defined(OSHELL)
#  if defined(USE_LEGACY_ATOMICS)
                                GPUATOMICADD(&LOC2(devSim.obULL, LLL - 1, KKK - 1, devSim.nbasis, devSim.nbasis), temp, OSCALE);
#  else
                                atomicAdd(&LOC2(devSim.ob, LLL - 1, KKK - 1, devSim.nbasis, devSim.nbasis), temp);
#  endif
#endif
                            }

                            if (devSim.hyb_coeff == 0.0) continue;

                            // ATOMIC ADD VALUE 3
#if defined(OSHELL)
                            temp = (III == KKK && III < JJJ && JJJ < LLL)
                                ? -2.0 * devSim.hyb_coeff * DENSELJA * Y : -(devSim.hyb_coeff * DENSELJA * Y);
                            temp2 = (III == KKK && III < JJJ && JJJ < LLL)
                                ? -2.0 * devSim.hyb_coeff * DENSELJB * Y : -(devSim.hyb_coeff * DENSELJB * Y);
                            o_KI += temp;
                            ob_KI += temp2;
#else
                            temp = (III == KKK && III < JJJ && JJJ < LLL)
                                ? -(devSim.hyb_coeff * DENSELJ * Y) : -0.5 * devSim.hyb_coeff * DENSELJ * Y;
                            o_KI += temp;
#endif

                            // ATOMIC ADD VALUE 4
                            if (KKK != LLL) {
#if defined(OSHELL)
                                temp = -(devSim.hyb_coeff * DENSEKJA * Y);
                                temp2 = -(devSim.hyb_coeff * DENSEKJB * Y);
#  if defined(USE_LEGACY_ATOMICS)
                                GPUATOMICADD(&LOC2(devSim.oULL, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis), temp, OSCALE);
                                GPUATOMICADD(&LOC2(devSim.obULL, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis), temp2, OSCALE);
#  else
                                FOCK_ATOMIC_ADD_O(LLL - 1, III - 1, temp);
                                atomicAdd(&LOC2(devSim.ob, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis), temp2);
#  endif
#else
                                temp = -0.5 * devSim.hyb_coeff * DENSEKJ * Y;
#  if defined(USE_LEGACY_ATOMICS)
                                GPUATOMICADD(&LOC2(devSim.oULL, LLL - 1, III - 1, devSim.nbasis, devSim.nbasis), temp, OSCALE);
#  else
                                FOCK_ATOMIC_ADD_O(LLL - 1, III - 1, temp);
#  endif
#endif
                            }

                            // ATOMIC ADD VALUE 5
#if defined(OSHELL)
                            temp = -(devSim.hyb_coeff * DENSELIA * Y);
                            temp2 = -(devSim.hyb_coeff * DENSELIB * Y);
#else
                            temp = -0.5 * devSim.hyb_coeff * DENSELI * Y;
#endif
                            if ((III != JJJ && III < KKK)
                                    || (III == JJJ && III == KKK && III < LLL)
                                    || (III == KKK && III < JJJ && JJJ < LLL)) {
                                o_JK_MM += temp;
#if defined(OSHELL)
                                ob_JK_MM += temp2;
#endif
                            }

                            // ATOMIC ADD VALUE 5 - 2
                            if (III != JJJ && JJJ == KKK) {
                                o_JK += temp;
#if defined(OSHELL)
                                ob_JK += temp2;
#endif
                            }

                            // ATOMIC ADD VALUE 6
                            if (III != JJJ && KKK != LLL) {
#if defined(OSHELL)
                                temp = -(devSim.hyb_coeff * DENSEKIA * Y);
                                temp2 = -(devSim.hyb_coeff * DENSEKIB * Y);
#else
                                temp = -0.5 * devSim.hyb_coeff * DENSEKI * Y;
#endif
#  if defined(USE_LEGACY_ATOMICS)
                                GPUATOMICADD(&LOC2(devSim.oULL, MAX(JJJ, LLL) - 1, MIN(JJJ, LLL) - 1, devSim.nbasis, devSim.nbasis), temp, OSCALE);
#  else
                                FOCK_ATOMIC_ADD_O(MAX(JJJ, LLL) - 1, MIN(JJJ, LLL) - 1, temp);
#  endif
#if defined(OSHELL)
#  if defined(USE_LEGACY_ATOMICS)
                                GPUATOMICADD(&LOC2(devSim.obULL, MAX(JJJ, LLL) - 1, MIN(JJJ, LLL) - 1, devSim.nbasis, devSim.nbasis), temp2, OSCALE);
#  else
                                atomicAdd(&LOC2(devSim.ob, MAX(JJJ, LLL) - 1, MIN(JJJ, LLL) - 1, devSim.nbasis, devSim.nbasis), temp2);
#  endif
#endif

                                // ATOMIC ADD VALUE 6 - 2
                                if (JJJ == LLL && III != KKK) {
#  if defined(USE_LEGACY_ATOMICS)
                                    GPUATOMICADD(&LOC2(devSim.oULL, LLL - 1, JJJ - 1, devSim.nbasis, devSim.nbasis), temp, OSCALE);
#  else
                                    FOCK_ATOMIC_ADD_O(LLL - 1, JJJ - 1, temp);
#  endif
#if defined(OSHELL)
#  if defined(USE_LEGACY_ATOMICS)
                                    GPUATOMICADD(&LOC2(devSim.obULL, LLL - 1, JJJ - 1, devSim.nbasis, devSim.nbasis), temp2, OSCALE);
#  else
                                    atomicAdd(&LOC2(devSim.ob, LLL - 1, JJJ - 1, devSim.nbasis, devSim.nbasis), temp2);
#  endif
#endif
                                }
                            }
                        }
                    }
                }

#  if defined(USE_LEGACY_ATOMICS)
                GPUATOMICADD(&LOC2(devSim.oULL, KKK - 1, III - 1, devSim.nbasis, devSim.nbasis), o_KI, OSCALE);
                GPUATOMICADD(&LOC2(devSim.oULL, MAX(JJJ, KKK) - 1, MIN(JJJ, KKK) - 1, devSim.nbasis, devSim.nbasis), o_JK_MM, OSCALE);
                GPUATOMICADD(&LOC2(devSim.oULL, JJJ - 1, KKK - 1, devSim.nbasis, devSim.nbasis), o_JK, OSCALE);
#  else
                FOCK_ATOMIC_ADD_O(KKK - 1, III - 1, o_KI);
                FOCK_ATOMIC_ADD_O(MAX(JJJ, KKK) - 1, MIN(JJJ, KKK) - 1, o_JK_MM);
                FOCK_ATOMIC_ADD_O(JJJ - 1, KKK - 1, o_JK);
#  endif
#if defined(OSHELL)
#  if defined(USE_LEGACY_ATOMICS)
                GPUATOMICADD(&LOC2(devSim.obULL, KKK - 1, III - 1, devSim.nbasis, devSim.nbasis), ob_KI, OSCALE);
                GPUATOMICADD(&LOC2(devSim.obULL, MAX(JJJ, KKK) - 1, MIN(JJJ, KKK) - 1, devSim.nbasis, devSim.nbasis), ob_JK_MM, OSCALE);
                GPUATOMICADD(&LOC2(devSim.obULL, JJJ - 1, KKK - 1, devSim.nbasis, devSim.nbasis), ob_JK, OSCALE);
#  else
                atomicAdd(&LOC2(devSim.ob, KKK - 1, III - 1, devSim.nbasis, devSim.nbasis), ob_KI);
                atomicAdd(&LOC2(devSim.ob, MAX(JJJ, KKK) - 1, MIN(JJJ, KKK) - 1, devSim.nbasis, devSim.nbasis), ob_JK_MM);
                atomicAdd(&LOC2(devSim.ob, JJJ - 1, KKK - 1, devSim.nbasis, devSim.nbasis), ob_JK);
#  endif
#endif
            }

#  if defined(USE_LEGACY_ATOMICS)
            GPUATOMICADD(&LOC2(devSim.oULL, JJJ - 1, III - 1, devSim.nbasis, devSim.nbasis), o_JI, OSCALE);
#  else
            FOCK_ATOMIC_ADD_O(JJJ - 1, III - 1, o_JI);
#  endif
#if defined(OSHELL)
#  if defined(USE_LEGACY_ATOMICS)
            GPUATOMICADD(&LOC2(devSim.obULL, JJJ - 1, III - 1, devSim.nbasis, devSim.nbasis), ob_JI, OSCALE);
#  else
            atomicAdd(&LOC2(devSim.ob, JJJ - 1, III - 1, devSim.nbasis, devSim.nbasis), ob_JI);
#  endif
#endif
        }
    }
}


/*
To understand the following comments better, please refer to Figure 2(b) and 2(d) in Miao and Merz 2015 paper. 

 In the following kernel, we treat f orbital into 5 parts.
 
 type:   ss sp ps sd ds pp dd sf pf | df ff |
 ss                                 |       |
 sp                                 |       |
 ps                                 | zone  |
 sd                                 |  2    |
 ds         zone 0                  |       |
 pp                                 |       |
 dd                                 |       |
 sf                                 |       |
 pf                                 |       |
 -------------------------------------------
 df         zone 1                  | z | z |
 ff                                 | 3 | 4 |
 -------------------------------------------
 
 
 because the single f orbital kernel is impossible to compile completely, we treat VRR as:
 
 
 I+J  0 1 2 3 4 | 5 | 6 |
 0 ----------------------
 1|             |       |
 2|   Kernel    |  K2   |
 3|     0       |       |
 4|             |       |
 -----------------------|
 5|   Kernel    | K | K |
 6|     1       | 3 | 4 |
 ------------------------
 
 Their responses for
              I+J          K+L
 Kernel 0:   0-4           0-4
 Kernel 1:   0-4           5,6
 Kernel 2:   5,6           0-4
 Kernel 3:   5             5,6
 Kernel 4:   6             5,6
 
 Integrals in zone need kernel:
 zone 0: kernel 0
 zone 1: kernel 0,1
 zone 2: kernel 0,2
 zone 3: kernel 0,1,2,3
 zone 4: kernel 0,1,2,3,4
 
 so first, kernel 0: zone 0,1,2,3,4 (get2e_kernel()), if no f, then that's it.
 second,   kernel 1: zone 1,3,4(get2e_kernel_spdf())
 then,     kernel 2: zone 2,3,4(get2e_kernel_spdf2())
 then,     kernel 3: zone 3,4(get2e_kernel_spdf3())
 finally,  kernel 4: zone 4(get2e_kernel_spdf4())

 */
#if defined(OSHELL)
  #if defined(int_sp)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_sp()
  #elif defined(int_spd)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spd()
  #elif defined(int_spdf)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf()
  #elif defined(int_spdf2)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf2()
  #elif defined(int_spdf3)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf3()
  #elif defined(int_spdf4)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf4()
  #elif defined(int_spdf5)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf5()
  #elif defined(int_spdf6)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf6()
  #elif defined(int_spdf7)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf7()
  #elif defined(int_spdf8)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf8()
  #elif defined(int_spdf9)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf9()
  #elif defined(int_spdf10)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get_oshell_eri_kernel_spdf10()
  #endif
#else
  #if defined(int_sp)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_sp()
  #elif defined(int_spd)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spd()
  #elif defined(int_spdf)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf()
  #elif defined(int_spdf2)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf2()
  #elif defined(int_spdf3)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf3()
  #elif defined(int_spdf4)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf4()
  #elif defined(int_spdf5)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf5()
  #elif defined(int_spdf6)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf6()
  #elif defined(int_spdf7)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf7()
  #elif defined(int_spdf8)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf8()
  #elif defined(int_spdf9)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf9()
  #elif defined(int_spdf10)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) get2e_kernel_spdf10()
  #endif
#endif
{
    unsigned int offside = blockIdx.x * blockDim.x + threadIdx.x;
    int totalThreads = blockDim.x * gridDim.x;
    
    // jshell and jshell2 defines the regions in i+j and k+l axes respectively.    
    // sqrQshell= Qshell x Qshell; where Qshell is the number of sorted shells (see gpu_upload_basis_ in gpu.cu)
    // for details on sorting. 
#if defined(int_sp)
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell;
#elif defined(int_spd)
/*
 Here we walk through full cutoff matrix.

 --sqrQshell --
 _______________ 
 |             |  |
 |             |  |
 |             | sqrQshell
 |             |  |
 |             |  |
 |_____________|  |

*/
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell;
#elif defined(int_spdf)
/*  
 Here we walk through following region of the cutoff matrix.

 --sqrQshell --
 _______________ 
 |             |  
 |             |  
 |             |  
 |_____________|  
 |             |  | sqrQshell - fStart
 |_____________|  |

*/
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - devSim.fStart;
#elif defined(int_spdf2)
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - devSim.fStart;
#elif defined(int_spdf3)
    QUICKULL jshell0 = (QUICKULL) devSim.fStart;
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell - jshell0;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - jshell0;
#elif defined(int_spdf4)
    QUICKULL jshell0 = (QUICKULL) devSim.fStart;
    QUICKULL jshell00 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell - jshell00;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - jshell0;
#elif defined(int_spdf5)
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - devSim.ffStart;
#elif defined(int_spdf6)
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - devSim.ffStart;
#elif defined(int_spdf7)
    QUICKULL jshell0 = (QUICKULL) devSim.fStart;
    QUICKULL jshell00 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell - jshell0;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - jshell00;
#elif defined(int_spdf8)
    QUICKULL jshell0 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell00 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell - jshell00;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - jshell0;
#elif defined(int_spdf9)
    QUICKULL jshell0 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell00 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell - jshell00;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - jshell0;
#elif defined(int_spdf10)
    QUICKULL jshell0 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell00 = (QUICKULL) devSim.ffStart;
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell - jshell00;
    QUICKULL jshell2 = (QUICKULL) devSim.sqrQshell - jshell0;
#endif

    for (QUICKULL i = offside; i < jshell * jshell2; i+= totalThreads) {
#if defined(int_sp) || defined(int_spd)
        // Zone 0
        QUICKULL a = i / jshell;
        QUICKULL b = i - a * jshell;
#elif defined(int_spdf)
        // Zone 1
        QUICKULL b = i / jshell;
        QUICKULL a = i - b * jshell;
        b += (QUICKULL) devSim.fStart;
#elif defined(int_spdf2)
        // Zone 2
        QUICKULL a = i / jshell;
        QUICKULL b = i - a * jshell;
        a += (QUICKULL) devSim.fStart;
#elif defined(int_spdf3)
        // Zone 3
        QUICKULL a, b;
        if (jshell != 0) {
            a = i / jshell;
            b = i - a * jshell + jshell0;
            a += jshell0;
        } else {
            a = 0;
            b = 0;
        }
#elif defined(int_spdf4)
        // Zone 4
        QUICKULL a, b;
        if (jshell2 != 0) {
            a = i / jshell2;
            b = i - a * jshell2 + jshell0;
            a += jshell00;
        } else {
            a = 0;
            b = 0;
        }
#elif defined(int_spdf5)
        // Zone 5
        QUICKULL b = i / jshell;
        QUICKULL a = i - b * jshell;
        b += (QUICKULL) devSim.ffStart;
#elif defined(int_spdf6)
        // Zone 2
        QUICKULL a = i / jshell;
        QUICKULL b = i - a * jshell;
        a += (QUICKULL) devSim.ffStart;
#elif defined(int_spdf7)
        // Zone 3
        QUICKULL a, b;
        if (jshell != 0) {
            a = i / jshell;
            b = i - a * jshell + jshell00;
            a += jshell0;
        } else {
            a = 0;
            b = 0;
        }
#elif defined(int_spdf8) || defined(int_spdf9) || defined(int_spdf10)
        // Zone 4
        QUICKULL a, b;
        if (jshell2 != 0) {
            a = i / jshell2;
            b = i - a * jshell2 + jshell0;
            a += jshell00;
        } else {
            a = 0;
            b = 0;
        }
#endif

#if defined(MPIV_GPU)
        if (devSim.mpi_bcompute[a] > 0) {
#endif 
        int II = devSim.sorted_YCutoffIJ[a].x;
        int KK = devSim.sorted_YCutoffIJ[b].x;        
        int ii = devSim.sorted_Q[II];
        int kk = devSim.sorted_Q[KK];
        
        if (ii <= kk) {
            int JJ = devSim.sorted_YCutoffIJ[a].y;            
            int LL = devSim.sorted_YCutoffIJ[b].y;

            int iii = devSim.sorted_Qnumber[II];
            int jjj = devSim.sorted_Qnumber[JJ];
            int kkk = devSim.sorted_Qnumber[KK];
            int lll = devSim.sorted_Qnumber[LL];

#if defined(int_sp)
            if (iii < 2 && jjj < 2 && kkk < 2 && lll < 2) {
#endif
#if defined(int_spd)
            if (!(iii < 2 && jjj < 2 && kkk < 2 && lll < 2)) {
#endif
            int jj = devSim.sorted_Q[JJ];
            int ll = devSim.sorted_Q[LL];
            int nshell = devSim.nshell;

            // DnC far field (QUICK_CFMM): skip the quartet if the home atoms
            // of its two pairs (atom of the lower-numbered shell) are far
            // apart; its Coulomb part is added from multipoles on the CPU
            bool cfmm_keep = true;
            if (devSim.cfmm_on) {
                QUICKULL ha = (QUICKULL) (devSim.katom[(ii < jj) ? ii : jj] - 1);
                QUICKULL hk = (QUICKULL) (devSim.katom[(kk < ll) ? kk : ll] - 1);
                QUICKULL bit = ha * (QUICKULL) devSim.natom + hk;
                cfmm_keep = ((devSim.cfmm_near[bit >> 5] >> (bit & 31)) & 1u) != 0;
            }
#if defined(USE_TEXTURE)
            int2 tmpInt2Val;
            QUICKDouble val_ii_jj;
            QUICKDouble val_kk_ll;
#endif
#if defined(USE_TEXTURE) && defined(USE_TEXTURE_CUTMATRIX)
            tmpInt2Val = tex1Dfetch(tex_cutMatrix, ii + jj * nshell);
            val_ii_jj = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            tmpInt2Val = tex1Dfetch(tex_cutMatrix, kk + ll * nshell);
            val_kk_ll = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            tmpInt2Val = tex1Dfetch(tex_cutMatrix, ii + ll * nshell);
            QUICKDouble val_ii_ll = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            tmpInt2Val = tex1Dfetch(tex_cutMatrix, ii + kk * nshell);
            QUICKDouble val_ii_kk = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            tmpInt2Val = tex1Dfetch(tex_cutMatrix, jj + kk * nshell);
            QUICKDouble val_jj_kk = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            tmpInt2Val = tex1Dfetch(tex_cutMatrix, jj + ll * nshell);
            QUICKDouble val_jj_ll = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            QUICKDouble DNMax = MAX(MAX(4.0 * val_ii_jj, 4.0 * val_kk_ll),
                    MAX(MAX(val_ii_ll, val_ii_kk), MAX(val_jj_kk, val_jj_ll)));
#else
            QUICKDouble DNMax = MAX(
                    MAX(4.0 * LOC2(devSim.cutMatrix, ii, jj, nshell, nshell), 4.0 * LOC2(devSim.cutMatrix, kk, ll, nshell, nshell)),
                    MAX(MAX(LOC2(devSim.cutMatrix, ii, ll, nshell, nshell), LOC2(devSim.cutMatrix, ii, kk, nshell, nshell)),
                        MAX(LOC2(devSim.cutMatrix, jj, kk, nshell, nshell), LOC2(devSim.cutMatrix, jj, ll, nshell, nshell))));
#endif

            // DnC fragment-connectivity screening -- CUDA port of eri.fh's
            // getCshellEriDC/getOshellEriDC 6-way dcconnect OR gate. Each
            // DNMax arm is zeroed unless its *complementary* shell pair is
            // fragment-connected (same mapping as the CPU gate: dcconnect(II,JJ)
            // gates the cutMatrix(KK,LL) arm, dcconnect(KK,LL) gates cutMatrix(II,JJ),
            // dcconnect(II,KK)<->cutMatrix(JJ,LL), dcconnect(JJ,LL)<->cutMatrix(II,KK),
            // dcconnect(II,LL)<->cutMatrix(JJ,KK), dcconnect(JJ,KK)<->cutMatrix(II,LL)),
            // mathematically equivalent to the CPU's 6-way OR of per-arm checks.
            // devSim.dcConnect is NULL for non-DnC jobs, so this is a no-op then
            // (today's GPU-DnC behavior, unchanged) -- it is only non-NULL when
            // gpu_upload_dcconnect has uploaded it for a DIVCON/DCMP2only job.
            if (devSim.dcConnect != NULL) {
                DNMax = MAX(
                        MAX(4.0 * LOC2(devSim.cutMatrix, ii, jj, nshell, nshell) * LOC2(devSim.dcConnect, kk, ll, nshell, nshell),
                            4.0 * LOC2(devSim.cutMatrix, kk, ll, nshell, nshell) * LOC2(devSim.dcConnect, ii, jj, nshell, nshell)),
                        MAX(MAX(LOC2(devSim.cutMatrix, ii, ll, nshell, nshell) * LOC2(devSim.dcConnect, jj, kk, nshell, nshell),
                                LOC2(devSim.cutMatrix, ii, kk, nshell, nshell) * LOC2(devSim.dcConnect, jj, ll, nshell, nshell)),
                            MAX(LOC2(devSim.cutMatrix, jj, kk, nshell, nshell) * LOC2(devSim.dcConnect, ii, ll, nshell, nshell),
                                LOC2(devSim.cutMatrix, jj, ll, nshell, nshell) * LOC2(devSim.dcConnect, ii, kk, nshell, nshell))));
            }

#if defined(USE_TEXTURE) && defined(USE_TEXTURE_YCUTOFF)
            tmpInt2Val = tex1Dfetch(tex_YCutoff, kk + ll * nshell);
            val_kk_ll = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            tmpInt2Val = tex1Dfetch(tex_YCutoff, ii + jj * nshell);
            val_ii_jj = __hiloint2double(tmpInt2Val.y, tmpInt2Val.x);

            if (cfmm_keep && (val_kk_ll * val_ii_jj) > devSim.integralCutoff
                    && (val_kk_ll * val_ii_jj * DNMax) > devSim.integralCutoff) {

#else
            if (cfmm_keep && (LOC2(devSim.YCutoff, kk, ll, nshell, nshell) * LOC2(devSim.YCutoff, ii, jj, nshell, nshell))
                    > devSim.integralCutoff
                && (LOC2(devSim.YCutoff, kk, ll, nshell, nshell) * LOC2(devSim.YCutoff, ii, jj, nshell, nshell) * DNMax)
                    > devSim.integralCutoff) {
#endif
#if defined(OSHELL)
  #if defined(int_sp)
                iclass_oshell_sp(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                        devSim.YVerticalTemp + offside, devSim.store + offside);
  #elif defined(int_spd)
                iclass_oshell_spd(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                        devSim.YVerticalTemp + offside, devSim.store + offside);
  #elif defined(int_spdf)
                if ((kkk + lll) <= 6 && (kkk + lll) > 4) {
                    iclass_oshell_spdf(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf2)
                if ((iii + jjj) > 4 && (iii + jjj) <= 6 ) {
                    iclass_oshell_spdf2(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf3)
                if ((iii + jjj) >= 5 && (iii + jjj) <= 6 && (kkk + lll) <= 6 && (kkk + lll) >= 5) {
                    iclass_oshell_spdf3(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf4)
                if ((iii + jjj) == 6 && (kkk + lll) <= 6 && (kkk + lll) >= 5) {
                    iclass_oshell_spdf4(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf5)
                if ((kkk + lll) == 6 && (iii + jjj) >= 4 && (iii + jjj) <= 6) {
                    iclass_oshell_spdf5(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf6)
                if ((iii + jjj) == 6 && (kkk + lll) <= 6 && (kkk + lll) >= 4) {
                    iclass_oshell_spdf6(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf7)
                if ((iii + jjj) >= 5 && (iii + jjj) <= 6 && (kkk + lll) == 6) {
                    iclass_oshell_spdf7(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf8)
                if ((iii + jjj) == 6 && (kkk + lll) == 6) {
                    iclass_oshell_spdf8(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf9)
                if ((iii + jjj) == 6 && (kkk + lll) == 6) {
                    iclass_oshell_spdf9(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf10)
                if ((iii + jjj) == 6 && (kkk + lll) == 6) {
                    iclass_oshell_spdf10(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #endif
#else          
  #if defined(int_sp)
                if (call_iclass(iii, jjj, kkk, lll, ii, jj, kk, ll))
                    iclass_sp(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
  #elif defined(int_spd)
                if (call_iclass(iii, jjj, kkk, lll, ii, jj, kk, ll))
                    iclass_spd(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
  #elif defined(int_spdf)
                if ((kkk + lll) <= 6 && (kkk + lll) > 4) {
                    iclass_spdf(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf2)
                if ((iii + jjj) > 4 && (iii + jjj) <= 6 ) {
                    iclass_spdf2(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf3)
                if ((iii + jjj) >= 5 && (iii + jjj) <= 6 && (kkk + lll) <= 6 && (kkk + lll) >= 5) {
                    iclass_spdf3(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf4)
                if ((iii + jjj) == 6 && (kkk + lll) <= 6 && (kkk + lll) >= 5) {
                    iclass_spdf4(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf5)
                if ((kkk + lll) == 6 && (iii + jjj) >= 4 && (iii + jjj) <= 6) {
                    iclass_spdf5(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf6)
                if ((iii + jjj) == 6 && (kkk + lll) <= 6 && (kkk + lll) >= 4) {
                    iclass_spdf6(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf7)
                if ((iii + jjj) >= 5 && (iii + jjj) <= 6 && (kkk + lll) == 6) {
                    iclass_spdf7(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf8)
                if ((iii + jjj) == 6 && (kkk + lll) == 6) {
                    iclass_spdf8(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf9)
                if ((iii + jjj) == 6 && (kkk + lll) == 6) {
                    iclass_spdf9(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #elif defined(int_spdf10)
                if ((iii + jjj) == 6 && (kkk + lll) == 6) {
                    iclass_spdf10(iii, jjj, kkk, lll, ii, jj, kk, ll, DNMax,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
  #endif
#endif
            }
#if defined(int_sp) || defined(int_spd)
        }
#endif
        }
#if defined(MPIV_GPU)
        }      
#endif        
    }
}


#if defined(COMPILE_GPU_AOINT)
  #if !defined(OSHELL) && !defined(int_sp)
    #if defined(int_spd)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel
    #elif defined(int_spdf)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf
    #elif defined(int_spdf2)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf2
    #elif defined(int_spdf3)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf3
    #elif defined(int_spdf4)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf4
    #elif defined(int_spdf5)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf5
    #elif defined(int_spdf6)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf6
    #elif defined(int_spdf7)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf7
    #elif defined(int_spdf8)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf8
    #elif defined(int_spdf9)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf9
    #elif defined(int_spdf10)
__global__ void __launch_bounds__(SM_2X_2E_THREADS_PER_BLOCK, 1) getAOInt_kernel_spdf10
    #endif
    (QUICKULL intStart, QUICKULL intEnd, ERI_entry* aoint_buffer, int streamID)
{
    unsigned int offside = blockIdx.x * blockDim.x + threadIdx.x;
    int totalThreads = blockDim.x * gridDim.x;
    
    QUICKULL jshell = (QUICKULL) devSim.sqrQshell;
    QUICKULL myInt = (QUICKULL) ((intEnd - intStart + 1) / totalThreads);
    
    if ((intEnd - intStart + 1 - myInt * totalThreads) > offside) myInt++;
    
    for (QUICKULL i = 1; i <= myInt; i++) {
        QUICKULL currentInt = (QUICKULL) totalThreads * (i - 1) + (QUICKULL) offside + intStart;
        QUICKULL a = currentInt / jshell;
        QUICKULL b = currentInt - a * jshell;
        
        int II = devSim.sorted_YCutoffIJ[a].x;
        int JJ = devSim.sorted_YCutoffIJ[a].y;
        int KK = devSim.sorted_YCutoffIJ[b].x;
        int LL = devSim.sorted_YCutoffIJ[b].y;
        
        int ii = devSim.sorted_Q[II];
        int jj = devSim.sorted_Q[JJ];
        int kk = devSim.sorted_Q[KK];
        int ll = devSim.sorted_Q[LL];
        
        if (ii <= kk) {
            int nshell = devSim.nshell;
            
            if ((LOC2(devSim.YCutoff, kk, ll, nshell, nshell) * LOC2(devSim.YCutoff, ii, jj, nshell, nshell))
                    > devSim.leastIntegralCutoff) {
                int iii = devSim.sorted_Qnumber[II];
                int jjj = devSim.sorted_Qnumber[JJ];
                int kkk = devSim.sorted_Qnumber[KK];
                int lll = devSim.sorted_Qnumber[LL];
    #if defined(int_spd)
                iclass_AOInt(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                        devSim.YVerticalTemp + offside, devSim.store + offside);
    #elif defined(int_spdf)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf2)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf2(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf3)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf3(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf4)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf4(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf5)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf5(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf6)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf6(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf7)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf7(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf8)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf8(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf9)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf9(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #elif defined(int_spdf10)
                if ((iii + jjj) > 4 || (kkk + lll) > 4) {
                    iclass_AOInt_spdf10(iii, jjj, kkk, lll, ii, jj, kk, ll, 1.0, aoint_buffer, streamID,
                            devSim.YVerticalTemp + offside, devSim.store + offside);
                }
    #endif
            }
        }
    }
}


/*
 iclass subroutine is to generate 2-electron intergral using HRR and VRR method, which is the most
 performance algrithem for electron intergral evaluation. See description below for details
 */
    #if defined(int_spd)
__device__ static inline void iclass_AOInt
    #elif defined(int_spdf)
__device__ static inline void iclass_AOInt_spdf
    #elif defined(int_spdf2)
__device__ static inline void iclass_AOInt_spdf2
    #elif defined(int_spdf3)
__device__ static inline void iclass_AOInt_spdf3
    #elif defined(int_spdf4)
__device__ static inline void iclass_AOInt_spdf4
    #elif defined(int_spdf5)
__device__ static inline void iclass_AOInt_spdf5
    #elif defined(int_spdf6)
__device__ static inline void iclass_AOInt_spdf6
    #elif defined(int_spdf7)
__device__ static inline void iclass_AOInt_spdf7
    #elif defined(int_spdf8)
__device__ static inline void iclass_AOInt_spdf8
    #elif defined(int_spdf9)
__device__ static inline void iclass_AOInt_spdf9
    #elif defined(int_spdf10)
__device__ static inline void iclass_AOInt_spdf10
    #endif
    (int I, int J, int K, int L, unsigned int II, unsigned int JJ, unsigned int KK, unsigned int LL,
     QUICKDouble DNMax, ERI_entry* aoint_buffer, int streamID, QUICKDouble* YVerticalTemp, QUICKDouble* store)
{
    /*
     kAtom A, B, C ,D is the coresponding atom for shell ii, jj, kk, ll
     and be careful with the index difference between Fortran and C++,
     Fortran starts array index with 1 and C++ starts 0.
     
     RA, RB, RC, and RD are the coordinates for atom katomA, katomB, katomC and katomD,
     which means they are corrosponding coorinates for shell II, JJ, KK, and LL.
     And we don't need the coordinates now, so we will not retrieve the data now.
     */
    QUICKDouble RAx = LOC2(devSim.xyz, 0, devSim.katom[II] - 1, 3, devSim.natom);
    QUICKDouble RAy = LOC2(devSim.xyz, 1, devSim.katom[II] - 1, 3, devSim.natom);
    QUICKDouble RAz = LOC2(devSim.xyz, 2, devSim.katom[II] - 1, 3, devSim.natom);
    
    QUICKDouble RCx = LOC2(devSim.xyz, 0, devSim.katom[KK] - 1, 3, devSim.natom);
    QUICKDouble RCy = LOC2(devSim.xyz, 1, devSim.katom[KK] - 1, 3, devSim.natom);
    QUICKDouble RCz = LOC2(devSim.xyz, 2, devSim.katom[KK] - 1, 3, devSim.natom);
    
    /*
     kPrimI, J, K and L indicates the primtive gaussian function number
     kStartI, J, K, and L indicates the starting guassian function for shell I, J, K, and L.
     We retrieve from global memory and save them to register to avoid multiple retrieve.
     */
    int kPrimI = devSim.kprim[II];
    int kPrimJ = devSim.kprim[JJ];
    int kPrimK = devSim.kprim[KK];
    int kPrimL = devSim.kprim[LL];
    
    int kStartI = devSim.kstart[II] - 1;
    int kStartJ = devSim.kstart[JJ] - 1;
    int kStartK = devSim.kstart[KK] - 1;
    int kStartL = devSim.kstart[LL] - 1;
    
    /*
     store saves temp contracted integral as [as|bs] type. the dimension should be allocatable but because
     of GPU limitation, we can not do that now.
     
     See M.Head-Gordon and J.A.Pople, Jchem.Phys., 89, No.9 (1988) for VRR algrithem details.
     */

    /*
     Initial the neccessary element for
     */
    for (int i = Sumindex[K + 1] + 1; i <= Sumindex[K + L + 2]; i++) {
        for (int j = Sumindex[I + 1] + 1; j <= Sumindex[I + J + 2]; j++) {
            if (i <= STOREDIM && j <= STOREDIM) {
                LOCSTORE(store, j - 1, i - 1, STOREDIM, STOREDIM) = 0.0;
            }
        }
    }
    
    for (int i = 0; i < kPrimI * kPrimJ; i++) {
        int JJJ = (int) i / kPrimI;
        int III = (int) i - kPrimI * JJJ;
        /*
         In the following comments, we have I, J, K, L denote the primitive gaussian function we use, and
         for example, expo(III, ksumtype(II)) stands for the expo for the IIIth primitive guassian function for II shell,
         we use I to express the corresponding index.
         AB = expo(I)+expo(J)
         --->                --->
         ->     expo(I) * xyz (I) + expo(J) * xyz(J)
         P  = ---------------------------------------
         expo(I) + expo(J)
         Those two are pre-calculated in CPU stage.
         
         */
        int ii_start = devSim.prim_start[II];
        int jj_start = devSim.prim_start[JJ];
        
        QUICKDouble AB, Px, Py, Pz;
        if (devSim.expoSum != NULL) {
            AB = LOC2(devSim.expoSum, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
            Px = LOC2(devSim.weightedCenterX, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
            Py = LOC2(devSim.weightedCenterY, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
            Pz = LOC2(devSim.weightedCenterZ, ii_start + III, jj_start + JJJ, devSim.prim_total, devSim.prim_total);
        } else {
            onthefly_AB_P(II, JJ, III, JJJ, AB, Px, Py, Pz);
        }
        
        /*
         X1 is the contracted coeffecient, which is pre-calcuated in CPU stage as well.
         cutoffprim is used to cut too small prim gaussian function when bring density matrix into consideration.
         */
        QUICKDouble cutoffPrim = DNMax * LOC2(devSim.cutPrim, kStartI + III, kStartJ + JJJ, devSim.jbasis, devSim.jbasis);
        QUICKDouble X1;
        if (devSim.Xcoeff != NULL) {
            X1 = LOC4(devSim.Xcoeff, kStartI + III, kStartJ + JJJ,
                    I - devSim.Qstart[II], J - devSim.Qstart[JJ], devSim.jbasis, devSim.jbasis, 2, 2);
        } else {
            X1 = onthefly_Xcoeff(II, JJ, III, JJJ, I, J);
        }

        for (int j = 0; j < kPrimK * kPrimL; j++) {
            int LLL = (int) j / kPrimK;
            int KKK = (int) j - kPrimK * LLL;
            
            if (cutoffPrim * LOC2(devSim.cutPrim, kStartK + KKK, kStartL + LLL, devSim.jbasis, devSim.jbasis) > devSim.primLimit) {
                /*
                 CD = expo(L)+expo(K)
                 ABCD = 1/ (AB + CD) = 1 / (expo(I)+expo(J)+expo(K)+expo(L))
                 
                 `````````````````````````AB * CD      (expo(I)+expo(J))*(expo(K)+expo(L))
                 Rou(Greek Letter) =   ----------- = ------------------------------------
                 `````````````````````````AB + CD         expo(I)+expo(J)+expo(K)+expo(L)
                 
                 ```````````````````expo(I)+expo(J)                        expo(K)+expo(L)
                 ABcom = --------------------------------  CDcom = --------------------------------
                 `````````expo(I)+expo(J)+expo(K)+expo(L)           expo(I)+expo(J)+expo(K)+expo(L)
                 
                 ABCDtemp = 1/2(expo(I)+expo(J)+expo(K)+expo(L))
                 */
                int kk_start = devSim.prim_start[KK];
                int ll_start = devSim.prim_start[LL];
                QUICKDouble CD, Qx, Qy, Qz;
                if (devSim.expoSum != NULL) {
                    CD = LOC2(devSim.expoSum, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                    Qx = LOC2(devSim.weightedCenterX, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                    Qy = LOC2(devSim.weightedCenterY, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                    Qz = LOC2(devSim.weightedCenterZ, kk_start + KKK, ll_start + LLL, devSim.prim_total, devSim.prim_total);
                } else {
                    onthefly_AB_P(KK, LL, KKK, LLL, CD, Qx, Qy, Qz);
                }
                QUICKDouble ABCD = 1.0 / (AB + CD);
                
                /*
                 X2 is the multiplication of four indices normalized coeffecient
                 */
                QUICKDouble X2;
                if (devSim.Xcoeff != NULL) {
                    X2 = sqrt(ABCD) * X1 * LOC4(devSim.Xcoeff, kStartK + KKK, kStartL + LLL,
                            K - devSim.Qstart[KK], L - devSim.Qstart[LL], devSim.jbasis, devSim.jbasis, 2, 2);
                } else {
                    X2 = sqrt(ABCD) * X1 * onthefly_Xcoeff(KK, LL, KKK, LLL, K, L);
                }

                /*
                 Q' is the weighting center of K and L
                 ```````````````````````````--->           --->
                 ->  ------>       expo(K)*xyz(K)+expo(L)*xyz(L)
                 Q = P'(K,L)  = ------------------------------
                 `````````````````````````expo(K) + expo(L)
                 
                 W' is the weight center for I, J, K, L
                 
                 ```````````````--->             --->             --->            --->
                 ->     expo(I)*xyz(I) + expo(J)*xyz(J) + expo(K)*xyz(K) +expo(L)*xyz(L)
                 W = -------------------------------------------------------------------
                 `````````````````````````expo(I) + expo(J) + expo(K) + expo(L)
                 ``````->  ->  2
                 RPQ =| P - Q |
                 
                 ```````````->  -> 2
                 T = ROU * | P - Q|
                 */
                FmT(I + J + K + L, AB * CD * ABCD * (SQR(Px - Qx) + SQR(Py - Qy) + SQR(Pz - Qz)),
                        YVerticalTemp);

                for (int i = 0; i <= I + J + K + L; i++) {
                    VY(0, 0, i) *= X2;
                }
                
    #if defined(int_spd)
                vertical
    #elif defined(int_spdf)
                vertical_spdf
    #elif defined(int_spdf2)
                vertical_spdf2
    #elif defined(int_spdf3)
                vertical_spdf3
    #elif defined(int_spdf4)
                vertical_spdf4
    #elif defined(int_spdf5)
                vertical_spdf5
    #elif defined(int_spdf6)
                vertical_spdf6
    #elif defined(int_spdf7)
                vertical_spdf7
    #elif defined(int_spdf8)
                vertical_spdf8
    #elif defined(int_spdf9)
                vertical_spdf9
    #elif defined(int_spdf10)
                vertical_spdf10
    #endif
                    (I, J, K, L, YVerticalTemp, store,
                     Px - RAx, Py - RAy, Pz - RAz, (Px * AB + Qx * CD) * ABCD - Px,
                     (Py * AB + Qy * CD) * ABCD - Py, (Pz * AB + Qz * CD) * ABCD - Pz,
                     Qx - RCx, Qy - RCy, Qz - RCz, (Px * AB + Qx * CD) * ABCD - Qx,
                     (Py * AB + Qy * CD) * ABCD - Qy, (Pz * AB + Qz * CD) * ABCD - Qz,
                     0.5 * ABCD, 0.5 / AB, 0.5 / CD, AB * ABCD, CD * ABCD);
            }
        }
    }
    
    QUICKDouble RBx = LOC2(devSim.xyz, 0, devSim.katom[JJ] - 1, 3, devSim.natom);
    QUICKDouble RBy = LOC2(devSim.xyz, 1, devSim.katom[JJ] - 1, 3, devSim.natom);
    QUICKDouble RBz = LOC2(devSim.xyz, 2, devSim.katom[JJ] - 1, 3, devSim.natom);
    QUICKDouble RDx = LOC2(devSim.xyz, 0, devSim.katom[LL] - 1, 3, devSim.natom);
    QUICKDouble RDy = LOC2(devSim.xyz, 1, devSim.katom[LL] - 1, 3, devSim.natom);
    QUICKDouble RDz = LOC2(devSim.xyz, 2, devSim.katom[LL] - 1, 3, devSim.natom);
    
    int III1 = LOC2(devSim.Qsbasis, II, I, devSim.nshell, 4);
    int III2 = LOC2(devSim.Qfbasis, II, I, devSim.nshell, 4);
    int JJJ1 = LOC2(devSim.Qsbasis, JJ, J, devSim.nshell, 4);
    int JJJ2 = LOC2(devSim.Qfbasis, JJ, J, devSim.nshell, 4);
    int KKK1 = LOC2(devSim.Qsbasis, KK, K, devSim.nshell, 4);
    int KKK2 = LOC2(devSim.Qfbasis, KK, K, devSim.nshell, 4);
    int LLL1 = LOC2(devSim.Qsbasis, LL, L, devSim.nshell, 4);
    int LLL2 = LOC2(devSim.Qfbasis, LL, L, devSim.nshell, 4);
    
    // Store generated ERI to buffer
    for (int III = III1; III <= III2; III++) {
        for (int JJJ = MAX(III, JJJ1); JJJ <= JJJ2; JJJ++) {
            for (int KKK = MAX(III, KKK1); KKK <= KKK2; KKK++) {
                for (int LLL = MAX(KKK, LLL1); LLL <= LLL2; LLL++) {
                    if ((III < JJJ && III < KKK && KKK < LLL)
                            || (III < KKK || JJJ <= LLL)) {
    #if defined(int_spd)
                        QUICKDouble Y = (QUICKDouble) hrrwhole
    #else
                        QUICKDouble Y = (QUICKDouble) hrrwhole2
    #endif
                            (I, J, K, L,
                              III, JJJ, KKK, LLL, store,
                              RAx, RAy, RAz, RBx, RBy, RBz,
                              RCx, RCy, RCz, RDx, RDy, RDz);
                        
                        if (abs(Y) > devSim.maxIntegralCutoff) {
                            ERI_entry a;
                            a.value = Y;
                            a.IJ = (III - 1) * devSim.nbasis + JJJ - 1;
                            a.KL = (KKK - 1) * devSim.nbasis + LLL - 1;
                            
                            aoint_buffer[atomicAdd(&devSim.intCount[streamID], 1)] = a;
                        }
                    }
                }
            }
        }
    }
}
  #endif
#endif
