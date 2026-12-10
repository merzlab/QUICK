#!/usr/bin/env python3
"""Build a neutral poly-alanine, H-(Ala)n-OH, as a QUICK input.

Backbone from standard bond lengths and angles with fixed (phi, psi) and a
trans peptide bond, placed by the NeRF construction; hydrogens and the
methyl group from idealized sp2/sp3 geometry. Meant for test systems of
controlled size and shape, not for physical accuracy.

usage: build_polyala.py N {helix|strand} out.in [keyword line]
"""
import math
import sys

BOND = {'N-CA': 1.458, 'CA-C': 1.525, 'C-N': 1.329, 'C=O': 1.231,
        'N-H': 1.010, 'C-H': 1.090, 'CA-CB': 1.530, 'C-OH': 1.360, 'O-H': 0.970}
ANG = {'N-CA-C': 111.2, 'CA-C-N': 116.2, 'C-N-CA': 121.7}
PHIPSI = {'helix': (-57.0, -47.0), 'strand': (-139.0, 135.0)}


def sub(a, b): return [a[i] - b[i] for i in range(3)]
def add(a, b): return [a[i] + b[i] for i in range(3)]
def mul(a, s): return [a[i] * s for i in range(3)]
def dot(a, b): return sum(a[i] * b[i] for i in range(3))
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def unit(a):
    n = math.sqrt(dot(a, a))
    return [x / n for x in a]


def place(a, b, c, bond, angle, torsion):
    """Position of d with |cd| = bond, angle bcd, dihedral abcd (degrees)."""
    angle, torsion = math.radians(angle), math.radians(torsion)
    bc = unit(sub(c, b))
    n = unit(cross(sub(b, a), bc))
    m = cross(n, bc)
    d2 = [-bond * math.cos(angle), bond * math.sin(angle) * math.cos(torsion),
          bond * math.sin(angle) * math.sin(torsion)]
    return add(c, add(mul(bc, d2[0]), add(mul(m, d2[1]), mul(n, d2[2]))))


def sp2_h(center, n1, n2, bond):
    """H on an sp2 atom with neighbours n1, n2, in their plane, on the bisector."""
    d = unit(add(unit(sub(center, n1)), unit(sub(center, n2))))
    return add(center, mul(d, bond))


def sp3_pair(center, n1, n2):
    """The two remaining tetrahedral directions at center, given neighbours n1, n2."""
    b1, b2 = unit(sub(n1, center)), unit(sub(n2, center))
    bis = unit(add(b1, b2))
    perp = unit(cross(b1, b2))
    t = math.radians(109.47 / 2.0)
    return (unit(add(mul(bis, -math.cos(t)), mul(perp, math.sin(t)))),
            unit(add(mul(bis, -math.cos(t)), mul(perp, -math.sin(t)))))


def methyl_h(cb, ca, ref):
    """Three H on CB, staggered, given its bond to CA and a reference atom."""
    axis = unit(sub(cb, ca))
    hs = []
    for tor in (60.0, 180.0, 300.0):
        hs.append(place(ref, ca, cb, BOND['C-H'], 109.47, tor))
    return hs


def build(n, shape):
    phi, psi = PHIPSI[shape]
    atoms = []
    # virtual atoms preceding residue 1, to seed the NeRF chain
    cprev = [0.0, 0.0, 0.0]
    caprev = [-1.0, 1.2, 0.0]
    nprev = [-2.3, 0.6, 0.0]
    Ns, CAs, Cs = [], [], []
    a, b, c = nprev, caprev, cprev
    for i in range(n):
        N = place(a, b, c, BOND['C-N'], ANG['CA-C-N'], psi)
        CA = place(b, c, N, BOND['N-CA'], ANG['C-N-CA'], 180.0)
        C = place(c, N, CA, BOND['CA-C'], ANG['N-CA-C'], phi)
        Ns.append(N); CAs.append(CA); Cs.append(C)
        a, b, c = N, CA, C
    nextN = place(Ns[-1], CAs[-1], Cs[-1], BOND['C-N'], ANG['CA-C-N'], psi)
    for i in range(n):
        N, CA, C = Ns[i], CAs[i], Cs[i]
        prevC = Cs[i-1] if i > 0 else cprev
        nxt = Ns[i+1] if i < n - 1 else nextN
        atoms.append(('N', N))
        if i == 0:   # N-terminal NH2: one H where the previous C would be, one on the bisector
            atoms.append(('H', add(N, mul(unit(sub(prevC, N)), BOND['N-H']))))
        atoms.append(('H', sp2_h(N, prevC, CA, BOND['N-H'])))
        dcb, dha = sp3_pair(CA, N, C)
        CB = add(CA, mul(dcb, BOND['CA-CB']))
        atoms.append(('C', CA))
        atoms.append(('H', add(CA, mul(dha, BOND['C-H']))))
        atoms.append(('C', CB))
        for h in methyl_h(CB, CA, N):
            atoms.append(('H', h))
        atoms.append(('C', C))
        atoms.append(('O', sp2_h(C, CA, nxt, BOND['C=O'])))
        if i == n - 1:   # C-terminal OH, where the next N would be
            OH = add(C, mul(unit(sub(nxt, C)), BOND['C-OH']))
            atoms.append(('O', OH))
            atoms.append(('H', place(CA, C, OH, BOND['O-H'], 109.5, 180.0)))
    return atoms


def main():
    n, shape, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    kw = sys.argv[4] if len(sys.argv) > 4 else "HF BASIS=STO-3G cutoff=1.0e-10 denserms=1.0e-6 DIVCON ATOMBASIS DENSDIIS DNCRB=4.0"
    atoms = build(n, shape)
    xyz = [p for _, p in atoms]
    dmin = min(math.dist(xyz[i], xyz[j]) for i in range(len(xyz)) for j in range(i + 1, len(xyz)))
    nonb = min(math.dist(xyz[i], xyz[j]) for i in range(len(xyz)) for j in range(i + 1, len(xyz))
               if math.dist(xyz[i], xyz[j]) > 1.6)
    ext = [max(p[k] for p in xyz) - min(p[k] for p in xyz) for k in range(3)]
    with open(out, 'w') as f:
        f.write(kw + "\n\n")
        for el, p in atoms:
            f.write("%-2s %14.8f %14.8f %14.8f\n" % (el, p[0], p[1], p[2]))
        f.write("\n")
    print("%s: (Ala)%d %s, %d atoms, shortest distance %.3f A, shortest non-bonded %.2f A, extent %.1f x %.1f x %.1f A"
          % (out, n, shape, len(atoms), dmin, nonb, ext[0], ext[1], ext[2]))


if __name__ == '__main__':
    main()
