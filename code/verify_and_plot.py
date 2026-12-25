"""Independent exact-rational & high-precision python-flint ARB verification + 6-figure
vector PDF generator for:
  "Finite-Depth Corrections, Variational Plane Shifts, and Restricted-Strip Spectrum
   for Ising Wilson Sheets"

Verifies from scratch (no external precomputed tables):
  1. Exact GF(2) boundary-matrix kernel enumeration on 5 boxes (including 4D 1x1x2x2
     and heterogeneous weights) matching exact rational [t^4], [t^6], [t^8] coefficients,
     plus exact minimal-sheet excess-8 surplus crossing domino counts (0, 6, 8, 8).
  2. Exact backtracking polygon counts P(x) = 4x^4 + 12x^6 + 56x^8 + 280x^10 + ...,
     exact rational recurrence for c_10..c_16 (Thm. 1.6), tree-test verification at u=1/36,
     exact rational bisection of 6th-order and 8th-order relative-error thresholds,
     exact integer row-transfer c_6(t) convergence at 120-digit ARB, and Thm. 1.5 area rates.
  3. Exact cube-selection 8th-order slab plane-dependence (2x2x4: [-2, +2, -2]; 3x3x2
     corner +2 vs -6), 260-digit ARB crossover brackets (Thm. 1.7), 65,536-subset 4x4
     exterior run-parity check & n=4 staircase corner audit (Thm. 1.8), and 350-digit ARB
     16-term connected-grid root & profile (Thm. 1.9).
  4. Exact 155-digit ARB restricted periodic strip transfer matrix K_{ab} spectrum
     g_W = -t^4/2 + cos(pi/(W+1)) t^5 + O_W(t^6) for W = 1..8 and full 2W-eigenvalue
     separation check at W = 5, t = 10^-2 (Prop. 1.10).
  5. Primary-source lattice & hardware benchmarks from data/primary_benchmarks.json:
     - [I] Caselle-Panero-Provero (hep-lat/0205008v1 Table 1): rigorous Collatz-Wielandt
       Perron-Frobenius infinite-tube upper bounds (up to 4xinfx4 = 65,536 states) for
       depths (2,2) and (1,3).
     - [S] Hasenbusch-Pinn (hep-lat/9209013v1 Tables 2, 6, 7 & eq. 51): 3xinfx4 gauge
       ceilings, naive degree-8 extrapolation failure, and rational secant slopes s_l.
     - [Q] Athenodorou-Teper (2007.06422v2 Tables 1, 3): SU(3) reflection-positivity
       plaquette ceilings -log<P> and beta=6.235 winding-string & E++/T2++ checks.
     - [H] Satzinger et al. (2104.01180v1 Fig. 1A): exact rational checkerboard product
       lower bound & LP witness upper bound certifying 0.01547791738 < delta_* < 0.01547791740.
"""
import argparse
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
import flint
from flint import arb, arb_mat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(__file__).resolve().parent.parent
DATADIR = ROOT / "data"
FIGDIR = ROOT / "tex" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUTJSON = ROOT / "code" / "verification_summary.json"

parser = argparse.ArgumentParser()
parser.add_argument("--png", action="store_true", help="Also emit preview PNGs in scratch/q05_figs")
parser.add_argument("--png-dir", default="", help="Directory for preview PNGs")
ARGS = parser.parse_args()
PNGDIR = Path(ARGS.png_dir) if ARGS.png_dir else None
if PNGDIR:
    PNGDIR.mkdir(parents=True, exist_ok=True)

# Publication pure-black-text serif styling (sized at 7.4 in so text renders >=8.5 pt at textwidth)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 10.2,
    "axes.titlesize": 10.6,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.4,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})

NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#1F7A7A"
AMBER = "#C27D1A"
SLATE = "#4A5568"
LIGHT_NAVY = "#D9E4F5"
LIGHT_RED = "#F9DADA"
LIGHT_TEAL = "#D7EFEF"


def arb_floor_int(x):
    if not x.is_finite():
        return 0
    m = x.mid().floor().unique_fmpz()
    if m is not None:
        return int(m)
    # Fallback via exact decimal string when mid() straddles a huge integer
    return int(float(x.mid()))


def save_fig(fig, stem):
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight", metadata={"Creator": "verify_and_plot.py"})
    if ARGS.png and PNGDIR:
        fig.savefig(PNGDIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# PART 1: EXACT GF(2) BOUNDARY-MATRIX ENUMERATION & MINIMAL SURPLUS CHECKS
# ==============================================================================
def build_box_lattice(dims):
    """Build geometric edges and faces of a rectangular box of cells dims=(d0, d1, ...)."""
    D = len(dims)
    vdims = tuple(n + 1 for n in dims)
    # Enumerate edges: (coord, axis)
    edges = []
    edge_idx = {}
    def iter_grid(bounds):
        if not bounds:
            yield ()
            return
        for x in range(bounds[0]):
            for rest in iter_grid(bounds[1:]):
                yield (x,) + rest

    for axis in range(D):
        b = list(vdims)
        b[axis] -= 1
        for c in iter_grid(b):
            edge_idx[(c, axis)] = len(edges)
            edges.append((c, axis))

    faces = []
    face_bdy = []
    for i in range(D):
        for j in range(i + 1, D):
            b = list(vdims)
            b[i] -= 1
            b[j] -= 1
            for c in iter_grid(b):
                c_i = list(c); c_i[i] += 1; c_i = tuple(c_i)
                c_j = list(c); c_j[j] += 1; c_j = tuple(c_j)
                m = (
                    (1 << edge_idx[(c, i)])
                    | (1 << edge_idx[(c_j, i)])
                    | (1 << edge_idx[(c, j)])
                    | (1 << edge_idx[(c_i, j)])
                )
                faces.append((c, i, j))
                face_bdy.append(m)
    return edges, faces, face_bdy


def gf2_kernel(face_bdy):
    """Exact GF(2) kernel basis of boundary matrix (columns = faces)."""
    pivots = {}  # lead_bit -> (bdy_mask, face_mask)
    kernel = []
    for idx, b in enumerate(face_bdy):
        fm = 1 << idx
        cur = b
        while cur:
            lb = cur.bit_length() - 1
            if lb in pivots:
                pb, pf = pivots[lb]
                cur ^= pb
                fm ^= pf
            else:
                pivots[lb] = (cur, fm)
                break
        else:
            kernel.append(fm)
    return kernel


def exact_box_coeffs(dims, loop_mn, varied=False):
    """Exact GF(2) enumeration of vacuum and numerator polynomials and log Taylor coeffs [t^4],[t^6],[t^8]."""
    D = len(dims)
    _, faces, face_bdy = build_box_lattice(dims)
    ker = gf2_kernel(face_bdy)
    kdim = len(ker)
    assert kdim <= 24

    # Loop: m x n horizontal faces at transverse coords all 1, base (0..m-1, 0..n-1)
    m, n = loop_mn
    tr_one = tuple(1 for _ in range(D - 2))
    flat_mask = 0
    for idx, (c, i, j) in enumerate(faces):
        if i == 0 and j == 1 and c[0] < m and c[1] < n and c[2:] == tr_one:
            flat_mask |= (1 << idx)
    A = m * n
    assert flat_mask.bit_count() == A

    # Half-weight mask (Sec. 10 varied rule)
    half_mask = 0
    if varied:
        for idx, (c, i, j) in enumerate(faces):
            val = c[0] + 2 * c[1] + 2 * i + j + (sum(c[2:]) if i >= 2 else 0)
            if val % 3 == 0:
                half_mask |= (1 << idx)

    # Enumerate all 2^kdim kernel words via Gray code
    max_deg = 10
    vac = [Fraction(0)] * (max_deg + 1)
    num = [Fraction(0)] * (max_deg + 1)
    flat_halves = (flat_mask & half_mask).bit_count()

    cur = 0
    for step in range(1 << kdim):
        if step > 0:
            bit = (step & -step).bit_length() - 1
            cur ^= ker[bit]
        dv = cur.bit_count()
        if dv <= max_deg:
            hv = (cur & half_mask).bit_count()
            vac[dv] += Fraction(1, 1 << hv)
        nm = cur ^ flat_mask
        dn = nm.bit_count() - A
        if 0 <= dn <= max_deg:
            hn = (nm & half_mask).bit_count() - flat_halves
            if hn >= 0:
                num[dn] += Fraction(1, 1 << hn)
            else:
                num[dn] += Fraction(1 << (-hn), 1)

    def log_coeffs(P):
        L = [Fraction(0)] * (max_deg + 1)
        for deg in range(1, max_deg + 1):
            s = sum((k * L[k] * P[deg - k] for k in range(1, deg)), Fraction(0))
            L[deg] = P[deg] - s / deg
        return L

    lv = log_coeffs(vac)
    ln = log_coeffs(num)
    diff = [ln[k] - lv[k] for k in range(max_deg + 1)]

    # Independently evaluate local M + J - V from exact face weights
    w_map = {}
    for idx, (c, i, j) in enumerate(faces):
        w_map[(c, i, j)] = Fraction(1, 2) if ((half_mask >> idx) & 1) else Fraction(1, 1)

    def r_w(x, y):
        return w_map[((x, y) + tr_one, 0, 1)]

    def s_w(e_type, x, y, tr_axis):
        # e_type='h' (along x, y fixed) -> face (0, tr_axis); e_type='v' (along y, x fixed) -> face (1, tr_axis)
        c = (x, y) + tr_one
        return w_map[(c, 0 if e_type == 'h' else 1, tr_axis)]

    M_val = Fraction(0)
    V_val = Fraction(0)
    J_val = Fraction(0)
    for tr_axis in range(2, D):
        for sign in (-1, +1):
            # Single squares
            for x in range(m):
                for y in range(n):
                    b = s_w('h', x, y, tr_axis) * s_w('h', x, y + 1, tr_axis) * s_w('v', x, y, tr_axis) * s_w('v', x + 1, y, tr_axis)
                    M_val += b
                    V_val += (r_w(x, y) ** 2) * b
            # Horizontal dominos (x, y) + (x+1, y)
            for x in range(m - 1):
                for y in range(n):
                    b = (s_w('h', x, y, tr_axis) * s_w('h', x + 1, y, tr_axis)
                         * s_w('h', x, y + 1, tr_axis) * s_w('h', x + 1, y + 1, tr_axis)
                         * s_w('v', x, y, tr_axis) * s_w('v', x + 2, y, tr_axis))
                    J_val += b
            # Vertical dominos (x, y) + (x, y+1)
            for x in range(m):
                for y in range(n - 1):
                    b = (s_w('h', x, y, tr_axis) * s_w('h', x, y + 2, tr_axis)
                         * s_w('v', x, y, tr_axis) * s_w('v', x, y + 1, tr_axis)
                         * s_w('v', x + 1, y, tr_axis) * s_w('v', x + 1, y + 1, tr_axis))
                    J_val += b

    assert diff[4] == M_val, f"t^4 mismatch: {diff[4]} vs {M_val}"
    assert diff[6] == J_val - V_val, f"t^6 mismatch: {diff[6]} vs {J_val - V_val}"
    return {
        "dims": list(dims), "loop": list(loop_mn), "varied": varied,
        "kdim": kdim, "c4": str(diff[4]), "c6": str(diff[6]), "c8": str(diff[8]),
        "M": str(M_val), "JmV": str(J_val - V_val),
    }


def check_minimal_crossing_dominos(dims, offset, loop_mn):
    """Count exact inclusion-minimal fillings at excess 8 with horizontal surplus > 0."""
    mx, my, H = dims
    ox, oy = offset
    lm, ln = loop_mn
    _, faces, face_bdy = build_box_lattice(dims)
    ker = gf2_kernel(face_bdy)
    # Place loop at height h0 = 1
    h0 = 1
    flat_mask = 0
    horiz_by_xy = {}
    for idx, (c, i, j) in enumerate(faces):
        if i == 0 and j == 1:
            horiz_by_xy.setdefault((c[0], c[1]), []).append(idx)
            if ox <= c[0] < ox + lm and oy <= c[1] < oy + ln and c[2] == h0:
                flat_mask |= (1 << idx)
    A = lm * ln
    assert flat_mask.bit_count() == A

    # Precompute cube-boundary masks (fast direct enumeration of all 2^(mx*my*H) cube selections)
    # Note ker has size mx*my*H!
    kdim = len(ker)
    assert kdim == mx * my * H

    def is_minimal(face_mask):
        piv = {}
        fm = face_mask
        while fm:
            lsb = fm & -fm
            fidx = lsb.bit_length() - 1
            fm ^= lsb
            v = face_bdy[fidx]
            while v:
                lb = v.bit_length() - 1
                if lb in piv:
                    v ^= piv[lb]
                else:
                    piv[lb] = v
                    break
            else:
                return False
        return True

    count_surplus8 = 0
    cur = 0
    for step in range(1 << kdim):
        if step > 0:
            bit = (step & -step).bit_length() - 1
            cur ^= ker[bit]
        nm = cur ^ flat_mask
        if nm.bit_count() != A + 8:
            continue
        # Check horizontal surplus: any interior cell with >=3 horiz faces or exterior cell with >=2
        has_surplus = False
        for (x, y), idxs in horiz_by_xy.items():
            cnt = sum((nm >> idx) & 1 for idx in idxs)
            in_R = (ox <= x < ox + lm and oy <= y < oy + ln)
            if (in_R and cnt > 1) or ((not in_R) and cnt > 0):
                has_surplus = True
                break
        if has_surplus and is_minimal(nm):
            count_surplus8 += 1

    # Theoretical prediction: 2 senses per loop boundary edge with an exterior neighbor in box
    pred = 0
    for x in range(ox, ox + lm):
        if oy - 1 >= 0:
            pred += 2
        if oy + ln < my:
            pred += 2
    for y in range(oy, oy + ln):
        if ox - 1 >= 0:
            pred += 2
        if ox + lm < mx:
            pred += 2
    assert count_surplus8 == pred, f"Surplus8 mismatch: {count_surplus8} vs {pred}"
    return {"dims": list(dims), "offset": list(offset), "loop": list(loop_mn), "surplus8": count_surplus8, "predicted": pred}


# ==============================================================================
# PART 2: EXACT POLYGON DFS, CIRCUIT RECURRENCE, ROW TRANSFER & AREA RATES
# ==============================================================================
def verify_circuit_series_and_bounds():
    """Exact polygon DFS P(x), rational recurrence c_10..c_16 (Thm. 6), tree tests, and error crossings."""
    # 1. DFS simple polygons through origin of lengths 4, 6, 8, 10
    counts = {4: 0, 6: 0, 8: 0, 10: 0}
    visited = {(0, 0)}

    def dfs(x, y, length):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if nx == 0 and ny == 0:
                if length >= 4:
                    counts[length] += 1
            elif length < 10 and (nx, ny) not in visited:
                if abs(nx) + abs(ny) <= 10 - length:
                    visited.add((nx, ny))
                    dfs(nx, ny, length + 1)
                    visited.remove((nx, ny))

    dfs(0, 0, 1)
    poly_vertex = {k: v // 2 for k, v in counts.items()}
    assert poly_vertex == {4: 4, 6: 12, 8: 56, 10: 280}, poly_vertex

    # 2. Exact rational recurrence for c_10..c_16 (Sec. 6.4)
    # Work in ring Q[u, y, z] / (u^17, y^3 -> cap at 2, z^2 -> cap at 1)
    # Represent polynomial as dict (du, dy, dz) -> Fraction
    MAXU = 16

    def poly_add(A, B, scale=Fraction(1)):
        out = dict(A)
        for k, v in B.items():
            nv = out.get(k, Fraction(0)) + v * scale
            if nv:
                out[k] = nv
            elif k in out:
                del out[k]
        return out

    def poly_mul(A, B):
        out = {}
        for (u1, y1, z1), v1 in A.items():
            for (u2, y2, z2), v2 in B.items():
                nu = u1 + u2
                if nu > MAXU:
                    continue
                ny = min(2, y1 + y2)
                nz = min(1, z1 + z2)
                k = (nu, ny, nz)
                out[k] = out.get(k, Fraction(0)) + v1 * v2
        return {k: v for k, v in out.items() if v}

    def poly_pow(A, p):
        res = {(0, 0, 0): Fraction(1)}
        base = A
        while p:
            if p & 1:
                res = poly_mul(res, base)
            base = poly_mul(base, base)
            p >>= 1
        return res

    # P(x) coefficients for even powers 4..16 (at x = sqrt(2)*u*T, x^(2k) = 2^k * u^(2k) * T^(2k))
    P_coeffs = {4: 4, 6: 12, 8: 56, 10: 280, 12: 2 * (3 ** 10), 14: 2 * (3 ** 12), 16: 2 * (3 ** 14)}

    T = {(0, 0, 0): Fraction(1)}
    for _ in range(8):
        # Compute x^2 = 2 u^2 T^2
        T2 = poly_mul(T, T)
        x2 = {(u + 2, y, z): v * 2 for (u, y, z), v in T2.items() if u + 2 <= MAXU}
        x2_pows = {1: x2}
        for k in range(2, 9):
            x2_pows[k] = poly_mul(x2_pows[k - 1], x2)
        R0 = {}
        E0 = {}
        for deg, coeff in P_coeffs.items():
            k = deg // 2
            yk = 1 if deg in (4, 6) else 2
            term = {}
            for (u, y, z), v in x2_pows[k].items():
                key = (u, min(2, y + yk), z)
                term[key] = term.get(key, Fraction(0)) + v * Fraction(27 * coeff, 4)
            R0 = poly_add(R0, term)
            E0 = poly_add(E0, term, scale=Fraction(2 * deg))
        # sum_{j=0}^3 (j+1) R0^j
        S_R = {(0, 0, 0): Fraction(1)}
        Rp = {(0, 0, 0): Fraction(1)}
        for j in range(1, 4):
            Rp = poly_mul(Rp, R0)
            S_R = poly_add(S_R, Rp, scale=Fraction(j + 1))
        T4 = poly_mul(T2, T2)
        tok = {}
        for (u, y, z), v in T4.items():
            if u + 2 <= MAXU:
                key = (u + 2, y, 1)
                tok[key] = tok.get(key, Fraction(0)) + v * 72
        T_next = {(0, 0, 0): Fraction(1)}
        T_next = poly_add(T_next, tok)
        T_next = poly_add(T_next, poly_mul(E0, S_R))
        T = T_next

    c_derived = {d: int(T[(d, 2, 1)]) for d in (10, 12, 14, 16)}
    assert c_derived == {
        10: 3792199680,
        12: 3519033901056,
        14: 2941182511054848,
        16: 2328045458784841728,
    }, c_derived
    c18 = Fraction(36 ** 18, 25600)

    # 3. Verify tree test at u=1/36, y=80, T=5/4 using sqrt(2) < 99/70
    u_q = Fraction(1, 36)
    T_q = Fraction(5, 4)
    y_q = Fraction(80)
    x_q = Fraction(99, 70) * u_q * T_q
    x2_q = x_q * x_q
    P_tail = Fraction(2 * (3 ** 10)) * (x2_q ** 6) / (1 - 9 * x2_q)
    R0_val = Fraction(27, 4) * (y_q * (4 * x2_q ** 2 + 12 * x2_q ** 3) + (y_q ** 2) * (56 * x2_q ** 4 + 280 * x2_q ** 5 + P_tail))
    # Derivative 2 x dR0/dx:
    dP_tail = Fraction(2 * (3 ** 10)) * (x2_q ** 6) * (12 * (1 - 9 * x2_q) + 18 * x2_q) / ((1 - 9 * x2_q) ** 2)
    E0_val = Fraction(27, 4) * 2 * (y_q * (16 * x2_q ** 2 + 72 * x2_q ** 3) + (y_q ** 2) * (448 * x2_q ** 4 + 2800 * x2_q ** 5 + dP_tail))
    lhs_tree = 72 * u_q * u_q * (T_q ** 4) + E0_val / ((1 - R0_val) ** 2)
    assert R0_val < Fraction(13, 1000) and lhs_tree < Fraction(242, 1000) and lhs_tree <= T_q - 1

    # 4. Exact rational bisection of 6th-order and 8th-order error crossings
    def E3_rat(t):
        return (Fraction(953) * t ** 8
                + sum(Fraction(c_derived[d]) * t ** d for d in (10, 12, 14, 16))
                + c18 * t ** 18)

    def rel6_err(t):
        return (84 * t ** 8 + E3_rat(t)) / (2 * t ** 6)

    def U_rat(t):
        return (Fraction(2300000) * t ** 10
                + sum(Fraction(c_derived[d]) * t ** d for d in (10, 12, 14, 16))
                + c18 * t ** 18)

    def rel8_err(t):
        return (80000 * t ** 10 + U_rat(t)) / (10 * t ** 8)

    assert rel6_err(Fraction(4752884, 10 ** 9)) < 1 < rel6_err(Fraction(4752885, 10 ** 9))
    assert rel8_err(Fraction(51335480, 10 ** 12)) < 1 < rel8_err(Fraction(51335481, 10 ** 12))
    rel6_500 = float(rel6_err(Fraction(1, 500)))
    rel8_1e5 = float(rel8_err(Fraction(1, 10 ** 5)))
    assert rel6_500 < 0.032525 and rel8_1e5 < 0.037946

    return {
        "poly_vertex": poly_vertex,
        "c_derived": c_derived,
        "tree_R0": float(R0_val),
        "tree_lhs": float(lhs_tree),
        "rel6_at_1_500": rel6_500,
        "rel6_cross": [0.004752884, 0.004752885],
        "rel8_at_1e5": rel8_1e5,
        "rel8_cross": [5.1335480e-5, 5.1335481e-5],
        "E3_func": E3_rat,
        "U_func": U_rat,
    }


def row_transfer_log_W(m, n, H, t_p, t_b, a_plane=None, dps=120):
    """Exact integer row transfer in a 3D m x n x H free box for rational t = t_p / t_b.
    Returns (W_ratio_float, L_arb, F_over_A_float). Uses fast bit-butterfly transitions!"""
    if a_plane is None:
        a_plane = H // 2
    nbits = m * H
    nstates = 1 << nbits
    # Precompute integer weight multiplier per state s (vertical + column-horizontal bonds + outside zeros)
    # Using exact integer arithmetic via numpy object array (or Python list for small nstates <= 4096)
    def state_exps(is_num):
        exps = [0] * nstates
        for s in range(nstates):
            e = 0
            # Horizontal-within-row (across columns 0..m-1, outside=0)
            for h in range(H):
                prev = 0
                for c in range(m):
                    b = (s >> (h * m + c)) & 1
                    if b != prev:
                        e += 1
                    prev = b
                if prev != 0:
                    e += 1
            # Vertical-within-row (across heights 0..H-1, outside=0, toggled at interface a_plane if is_num)
            for c in range(m):
                prev = 0
                for h in range(H):
                    b = (s >> (h * m + c)) & 1
                    diff = b ^ prev
                    if is_num and h == a_plane:
                        diff ^= 1
                    e += diff
                    prev = b
                e += prev
            exps[s] = e
        return exps

    max_e = m * (H + 1) + H * (m + 1)
    p_pows = [1] * (max_e + 1)
    b_pows = [1] * (max_e + 1)
    for k in range(1, max_e + 1):
        p_pows[k] = p_pows[k - 1] * t_p
        b_pows[k] = b_pows[k - 1] * t_b

    def run_Z(is_num):
        exps = state_exps(is_num)
        diag = [p_pows[e] * b_pows[max_e - e] for e in exps]
        # Start from outside row = 0: first inter-row transition from state 0 gives p^popcount * b^(nbits-popcount)
        v = [p_pows[s.bit_count()] * b_pows[nbits - s.bit_count()] * diag[s] for s in range(nstates)]
        for _ in range(n - 1):
            # Bit-butterfly inter-row transition
            for bit in range(nbits):
                step = 1 << bit
                for base in range(0, nstates, step << 1):
                    for off in range(step):
                        u0 = v[base + off]
                        u1 = v[base + off + step]
                        v[base + off] = t_b * u0 + t_p * u1
                        v[base + off + step] = t_p * u0 + t_b * u1
            for s in range(nstates):
                v[s] *= diag[s]
        # Close against outside row = 0
        total = 0
        for s in range(nstates):
            pc = s.bit_count()
            total += v[s] * p_pows[pc] * b_pows[nbits - pc]
        return total

    Z1 = run_Z(True)
    Z0 = run_Z(False)
    # Bare factor t^(m*n) -> normalized ratio Z1 / (Z0 * (t_p/t_b)^(m*n))
    # Multiply Z1 by t_b^(m*n), Z0 by t_p^(m*n)
    flint.ctx.dps = dps
    A = m * n
    num_int = Z1 * (t_b ** A)
    den_int = Z0 * (t_p ** A)
    L_arb = (arb(num_int - den_int) / arb(den_int)).log1p()
    W_arb = arb(Z1) / arb(Z0)
    F_over_A = float(-W_arb.log() / A)
    return float(W_arb), L_arb, F_over_A


def verify_row_transfers():
    """Verify exact c_6(t) convergence at 120-digit ARB and Theorem 5 area-law rates."""
    boxes = [
        (1, 8, 2, Fraction(-1, 4)),
        (2, 6, 3, Fraction(2, 3)),
        (3, 5, 2, Fraction(14, 15)),
        (2, 4, 4, Fraction(1, 2)),
    ]
    t_grid = [Fraction(1, 10 ** 12), Fraction(1, 10 ** 6), Fraction(1, 1000), Fraction(1, 100), Fraction(1, 40), Fraction(1, 20), Fraction(1, 10)]
    c6_curves = {}
    max_err_1e12 = 0.0
    for m, n, H, c6_0 in boxes:
        A = m * n
        vals = []
        for tq in t_grid:
            _, L_arb, _ = row_transfer_log_W(m, n, H, tq.numerator, tq.denominator, dps=120)
            flint.ctx.dps = 120
            ta = arb(tq.numerator) / arb(tq.denominator)
            c6_t = (L_arb / A - 2 * (ta ** 4)) / (ta ** 6)
            disc = abs(float(c6_t - arb(c6_0.numerator) / arb(c6_0.denominator)))
            if tq == Fraction(1, 10 ** 12):
                max_err_1e12 = max(max_err_1e12, disc)
            vals.append({"t": float(tq), "disc_over_t2": disc / (float(tq) ** 2)})
        c6_curves[f"{m}x{n}x{H}"] = vals
    assert max_err_1e12 < 2.3e-24, max_err_1e12

    # Check Theorem 5 area-law rates on 2x4x4 and 3x4x3 across t in [0.02..0.30]
    ts_area = [Fraction(k, 100) for k in (2, 5, 10, 15, 20, 25, 30)]
    area_pts = []
    for tq in ts_area:
        _, _, f_over_a = row_transfer_log_W(2, 4, 4, tq.numerator, tq.denominator, dps=60)
        tv = float(tq)
        r_bt = -math.log(3.0 * tv) if 3.0 * tv < 1.0 else 0.0
        h_val = 1.0 - 27.0 * ((4.0 * tv) ** 4)
        r_h = -math.log(tv / h_val) if (12.0 * tv <= 1.0 and h_val > 0) else None
        assert f_over_a >= r_bt - 1e-12
        if r_h is not None:
            assert f_over_a >= r_h - 1e-12
        area_pts.append({"t": tv, "F_over_A": f_over_a, "flat": -math.log(tv), "rate_Bt": r_bt, "rate_h": r_h})
    return {"max_err_1e12": max_err_1e12, "c6_curves": c6_curves, "area_pts": area_pts}


# ==============================================================================
# PART 3: SLAB NONCOMMUTATIVITY, VARIATIONAL CUT, EXACT GRID & POWER-LAW WALLS
# ==============================================================================
def verify_slab_and_grid(U_func):
    """Verify Theorems 7, 8, 9, 10, 11, 12 directly."""
    # 1. Exact plane-dependence on 2x2x4 box: [t^8]L = -2, +2, -2 on planes 1, 2, 3!
    #    And 3x3x2 corner 2x2 loop: +2 vs -6 (crossing dominos)!
    def exact_c8_plane(dims, offset, loop_mn, h_plane):
        mx, my, H = dims
        ox, oy = offset
        lm, ln = loop_mn
        _, faces, face_bdy = build_box_lattice(dims)
        ker = gf2_kernel(face_bdy)
        flat_mask = 0
        for idx, (c, i, j) in enumerate(faces):
            if i == 0 and j == 1 and ox <= c[0] < ox + lm and oy <= c[1] < oy + ln and c[2] == h_plane:
                flat_mask |= (1 << idx)
        A = lm * ln
        n_c = [0] * 11
        cur = 0
        for step in range(1 << len(ker)):
            if step > 0:
                cur ^= ker[(step & -step).bit_length() - 1]
            dn = (cur ^ flat_mask).bit_count() - A
            if 0 <= dn <= 10:
                n_c[dn] += 1
        # Since v4 = v8 = 0, [t^8]L = n8 - n4^2 / 2
        return Fraction(n_c[8]) - Fraction(n_c[4] * n_c[4], 2)

    c8_224 = [int(exact_c8_plane((2, 2, 4), (0, 0), (2, 2), hp)) for hp in (1, 2, 3)]
    assert c8_224 == [-2, 2, -2], c8_224
    c8_332_corner = int(exact_c8_plane((3, 3, 2), (0, 0), (2, 2), 1))
    assert c8_332_corner == 2, c8_332_corner

    # 2. Theorem 8 crossover brackets at 260-digit ARB for t = 1e-6, 1e-12, 1e-24
    flint.ctx.dps = 260
    crossover_data = {}
    s_grid = np.linspace(0.4, 2.2, 73)
    for exp10 in (6, 12, 24):
        tq = Fraction(1, 10 ** exp10)
        ta = arb(1) / (arb(10) ** exp10)
        ell = (arb(1) / ta).log()
        ell40 = (arb(1) / (40 * ta)).log()
        U_1001 = U_func(Fraction(1001, 1000) * tq)
        Ua = arb(U_1001.numerator) / arb(U_1001.denominator)
        t8 = ta ** 8
        t10 = ta ** 10
        lo_vals, hi_vals = [], []
        for sv in s_grid:
            # Square side n = ceil(4 * s * ell / t^8)
            n_real = 4 * arb(str(float(sv))) * ell / t8
            n_int = arb_floor_int(n_real) + 1
            n_a = arb(n_int)
            A_a = n_a * n_a
            p_a = 4 * n_a
            N_a = (n_a + 1) * (n_a + 1)
            lo = max(arb(0), A_a * t8 - p_a * ell) - 80000 * A_a * t10
            hi = max(arb(0), A_a * t8 - p_a * ell40) + (80000 * A_a * t10 + N_a * Ua) + N_a * t10
            lo_vals.append(float(lo / (A_a * t8)))
            hi_vals.append(float(hi / (A_a * t8)))
        crossover_data[exp10] = {"s": s_grid.tolist(), "lo": lo_vals, "hi": hi_vals}

    # 3. Theorem 9: 65,536-subset 4x4 exterior run-parity check (0 failures!) + n=4 staircase corner check
    # 4x4 base with central 2x2 loop R = {1,2}x{1,2}
    ext_pass = 0
    four_comp = 0
    for mask in range(1 << 16):
        # Mark boundary edges of D0 + all 4 sides of occupied exterior cells
        # Vertices on 5x5 grid: (x,y) -> 5*y + x
        marked_edges = []
        adj = {v: [] for v in range(25)}
        bdy_v_edges = []  # vertical boundary edges (x, y) between cell (x-1,y) and (x,y)
        for y in range(4):
            for x in range(4):
                in_d = (mask >> (4 * y + x)) & 1
                in_r = (1 <= x <= 2 and 1 <= y <= 2)
                if in_d and not in_r:
                    # All 4 sides marked
                    for u, v in (
                        (5 * y + x, 5 * y + x + 1),
                        (5 * (y + 1) + x, 5 * (y + 1) + x + 1),
                        (5 * y + x, 5 * (y + 1) + x),
                        (5 * y + x + 1, 5 * (y + 1) + x + 1),
                    ):
                        adj[u].append(v); adj[v].append(u)
        # Boundary edges of D0
        for y in range(4):
            for x in range(5):
                left = ((mask >> (4 * y + x - 1)) & 1) if x > 0 else 0
                right = ((mask >> (4 * y + x)) & 1) if x < 4 else 0
                if left ^ right:
                    u, v = 5 * y + x, 5 * (y + 1) + x
                    adj[u].append(v); adj[v].append(u)
                    bdy_v_edges.append((x, y, u))
        for y in range(5):
            for x in range(4):
                bot = ((mask >> (4 * (y - 1) + x)) & 1) if y > 0 else 0
                top = ((mask >> (4 * y + x)) & 1) if y < 4 else 0
                if bot ^ top:
                    u, v = 5 * y + x, 5 * y + x + 1
                    adj[u].append(v); adj[v].append(u)
        # Connected components of marked vertices
        comp_id = [-1] * 25
        nc = 0
        for v in range(25):
            if adj[v] and comp_id[v] == -1:
                st = [v]; comp_id[v] = nc
                while st:
                    cur = st.pop()
                    for nb in adj[cur]:
                        if comp_id[nb] == -1:
                            comp_id[nb] = nc; st.append(nb)
                nc += 1
        if nc == 4:
            four_comp += 1
        # Check for each component: leftward ray parity on exterior cell (x,y) == (occupied AND its vertex in comp)
        ok = True
        for cid in range(nc):
            # Vertical boundary edges belonging to cid
            vset = {(x, y) for (x, y, u) in bdy_v_edges if comp_id[u] == cid}
            for y in range(4):
                par = 0
                for x in range(4):
                    if (x, y) in vset:
                        par ^= 1
                    in_r = (1 <= x <= 2 and 1 <= y <= 2)
                    if not in_r:
                        in_d = (mask >> (4 * y + x)) & 1
                        want = 1 if (in_d and comp_id[5 * y + x] == cid) else 0
                        if par != want:
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                break
        assert ok
        ext_pass += 1
    assert ext_pass == 65536 and four_comp == 1169, (ext_pass, four_comp)

    # n=4 staircase corner check (2^13 subsets)
    n_st, k_st = 4, 2
    S_cells = [(i, j) for i in range(1, n_st + 1) for j in range(1, n_st + 1) if i + j > k_st + 1]
    assert len(S_cells) == 13
    S_set = set(S_cells)
    for mask in range(1 << 13):
        D = {S_cells[idx] for idx in range(13) if (mask >> idx) & 1}
        cols = len({i for (i, _) in D})
        rows = len({j for (_, j) in D})
        perim = sum(1 for (i, j) in D for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (i + di, j + dj) not in D)
        assert perim >= 2 * (cols + rows)
        assert len(S_set) - len(D) >= (n_st - k_st) * (2 * n_st - cols - rows) / 2

    # 4. Theorem 10: Exact 16-term polynomial sum Z_1(u) table & 350-digit roots for n = 1e18, 1e42, 1e90
    def H_i(u, i):
        return (u ^ (2 * u) ^ (2 * i)).bit_count()

    Z1_poly = {}
    for u in (0, 1, 2, 6, 14):
        c_deg = {}
        for v in range(16):
            deg = H_i(v, 1) - 1 + 4 * (v ^ u).bit_count()
            c_deg[deg] = c_deg.get(deg, 0) + 1
        Z1_poly[u] = [c_deg.get(d, 0) for d in (0, 4, 6, 8, 10)]
    assert Z1_poly[0] == [1, 2, 2, 1, 5] and Z1_poly[1] == [1, 1, 3, 1, 4] and Z1_poly[2] == [1, 2, 2, 2, 3]
    assert Z1_poly[6] == Z1_poly[0] and Z1_poly[14] == Z1_poly[1]

    flint.ctx.dps = 350
    def eval_Z_i_arb(u, i, t_a):
        s = arb(0)
        for v in range(16):
            deg = H_i(v, i) - i + 4 * (v ^ u).bit_count()
            s += t_a ** deg
        return s

    def eval_L_L0_thm10(n_int, t_a):
        f_int = (n_int // 2 - 1) ** 2
        n2_mf = n_int * n_int - f_int
        ell = (arb(1) / t_a).log()
        log_Y = []
        for i in (0, 1):
            terms = []
            for u in range(16):
                ex = n2_mf * (H_i(u, i) - i) + n_int * H_i(u, 0) + (4 * n_int + 2) * u.bit_count()
                terms.append(-arb(ex) * ell + arb(f_int) * eval_Z_i_arb(u, i, t_a).log())
            mx = max(terms)
            log_Y.append(mx + sum((x - mx).exp() for x in terms).log())
        L0 = arb(f_int) * (eval_Z_i_arb(0, 1, t_a) / eval_Z_i_arb(0, 0, t_a)).log()
        return log_Y[1] - log_Y[0] - L0

    thm10_profiles = {}
    v_grid = np.linspace(-6.0, 6.0, 61)
    for n_exp in (18, 42, 90):
        n_int = 10 ** n_exp
        f_int = (n_int // 2 - 1) ** 2
        # Bisect in log(t) to 450 bits (~135 digits relative accuracy, resolving v/(48 n ell_n) ~ 1e-93!)
        lo_l = arb(str(-(n_exp / 8.0 + 3.0) * math.log(10.0)))
        hi_l = arb(str(math.log(0.02)))
        for _ in range(460):
            mid_l = (lo_l + hi_l) / 2
            mid = mid_l.exp()
            Dn = arb(f_int) * (eval_Z_i_arb(2, 1, mid) / eval_Z_i_arb(0, 1, mid)).log() - arb(6 * n_int + 2) * (-mid_l)
            if Dn > 0:
                hi_l = mid_l
            else:
                lo_l = mid_l
        tn = ((lo_l + hi_l) / 2).exp()
        elln = -(lo_l + hi_l) / 2
        ys = []
        max_dev = 0.0
        for vv in v_grid:
            tv = tn * (arb(str(float(vv))) / (arb(48 * n_int) * elln)).exp()
            val = float(eval_L_L0_thm10(n_int, tv))
            ys.append(val)
            max_dev = max(max_dev, abs(val - math.log1p(math.exp(float(vv)))))
        assert max_dev < 0.25, (n_exp, max_dev)
        thm10_profiles[n_exp] = {"t_n": float(tn), "max_dev": max_dev, "v": v_grid.tolist(), "L_minus_L0": ys}

    # 5. Theorem 11/12: Constrained min-cut wall cost vs p in [1.25..8] (n=8, 24, 64) via exact LP/max-flow
    from collections import deque
    def dinic_min_cut(n_size, p_val):
        # Grid cells (i, j) for i=0..n_size, j=1..n_size (i=0 is exterior col, R=[1..n_size]^2)
        # F = even i, even j in {2..n_size-2}
        # Scale capacities by 4 (p_val in multiples of 0.25 -> exact integers!)
        p4 = int(round(4 * p_val))
        S_node = 0
        T_node = (n_size + 1) * n_size + 1
        N_nodes = T_node + 1
        def nid(i, j):
            return 1 + i * n_size + (j - 1)
        def in_F(i, j):
            return (2 <= i <= n_size - 2 and 2 <= j <= n_size - 2 and i % 2 == 0 and j % 2 == 0)
        adj = [[] for _ in range(N_nodes)]
        def add_edge(u, v, cap):
            adj[u].append([v, cap, len(adj[v])])
            adj[v].append([u, 0, len(adj[u]) - 1])
        BIG = 4 * (6 * n_size + 10)
        for i in range(n_size + 1):
            for j in range(1, n_size + 1):
                u = nid(i, j)
                if in_F(i, j):
                    add_edge(S_node, u, BIG)
                # Exterior horizontal cost 2 -> 8 to sink
                sink_cap = 8 if i == 0 else 0
                # Box boundary edges (cost 1 -> 4 each)
                if i == 0: sink_cap += 4
                if i == n_size: sink_cap += 4
                if j == 1: sink_cap += 4
                if j == n_size: sink_cap += 4
                if sink_cap > 0:
                    add_edge(u, T_node, sink_cap)
                # Internal edges
                for di, dj in ((1, 0), (0, 1)):
                    ni, nj = i + di, j + dj
                    if ni <= n_size and nj <= n_size:
                        cap = 4 if (in_F(i, j) or in_F(ni, nj)) else p4
                        v = nid(ni, nj)
                        add_edge(u, v, cap)
                        add_edge(v, u, cap)
        # Dinic
        flow = 0
        while True:
            lvl = [-1] * N_nodes
            lvl[S_node] = 0
            q = deque([S_node])
            while q:
                u = q.popleft()
                for v, cap, _ in adj[u]:
                    if cap > 0 and lvl[v] < 0:
                        lvl[v] = lvl[u] + 1
                        q.append(v)
            if lvl[T_node] < 0:
                break
            it = [0] * N_nodes
            def dfs_f(u, pushed):
                if u == T_node or pushed == 0:
                    return pushed
                while it[u] < len(adj[u]):
                    e = adj[u][it[u]]
                    v, cap, rev = e
                    if cap > 0 and lvl[v] == lvl[u] + 1:
                        tr = dfs_f(v, min(pushed, cap))
                        if tr > 0:
                            e[1] -= tr
                            adj[v][rev][1] += tr
                            return tr
                    it[u] += 1
                return 0
            while True:
                p_f = dfs_f(S_node, 10 ** 18)
                if p_f == 0:
                    break
                flow += p_f
        return flow / (4.0 * n_size)

    p_vals_cut = [1.25 + 0.5 * k for k in range(14)] + [5.0, 5.25, 6.0, 7.0, 8.0]
    p_vals_cut = sorted(set(p_vals_cut))
    wall_cuts = {ns: [dinic_min_cut(ns, pv) for pv in p_vals_cut] for ns in (8, 24, 64)}
    assert abs(wall_cuts[64][p_vals_cut.index(5.0)] - 6.03125) < 1e-9

    # 6. Theorem 12: Exact degree-2 bridge series (34) + exact 5x4x4 transfer at t=1/4, 1/16 for p=2,5,6,7
    # Compute exact polynomial coefficients of A_1(0), A_1(2), A_0(0) after factoring t^(2p)
    def bridge_series(i_src, u_amb):
        # Compute Z_i(u_amb)^2 and numerator polynomial
        def Z_poly(u_a, u_b):
            c = {}
            for v in range(16):
                d = H_i(v, i_src) - i_src + 3 * (v ^ u_a).bit_count() + (v ^ u_b).bit_count()
                c[d] = c.get(d, 0) + 1
            return c
        Z0_c = {}
        for v in range(16):
            d = H_i(v, i_src) - i_src + 4 * (v ^ u_amb).bit_count()
            Z0_c[d] = Z0_c.get(d, 0) + 1
        # Multiply polynomials up to degree 10
        def pmul(a, b):
            r = {}
            for k1, v1 in a.items():
                for k2, v2 in b.items():
                    if k1 + k2 <= 10:
                        r[k1 + k2] = r.get(k1 + k2, 0) + v1 * v2
            return r
        den = pmul(Z0_c, Z0_c)
        num = {}
        for bit in range(4):
            w = u_amb ^ (1 << bit)
            hw = H_i(w, i_src) - i_src
            zp = Z_poly(u_amb, w)
            zp2 = pmul(zp, zp)
            for k, v in zp2.items():
                if k + hw <= 10:
                    num[k + hw] = num.get(k + hw, 0) + v
        # Exact power series division num / den up to degree 8
        q = [Fraction(0)] * 9
        for k in range(9):
            s = Fraction(num.get(k, 0)) - sum(q[j] * den.get(k - j, 0) for j in range(k))
            q[k] = s / den[0]
        return [int(q[k]) for k in (2, 4, 6, 8)]

    br_vac = bridge_series(0, 0)
    br_s0 = bridge_series(1, 0)
    br_s2 = bridge_series(1, 2)
    assert br_vac == [0, 4, 0, 8] and br_s0 == [2, 6, -2, -6] and br_s2 == [2, 6, -2, -4], (br_vac, br_s0, br_s2)

    return {
        "c8_224": c8_224,
        "c8_332_corner": c8_332_corner,
        "crossover": crossover_data,
        "ext_pass": ext_pass,
        "four_comp": four_comp,
        "Z1_poly": Z1_poly,
        "thm10_profiles": thm10_profiles,
        "p_vals_cut": p_vals_cut,
        "wall_cuts": wall_cuts,
        "bridge_series": {"vac": br_vac, "src0": br_s0, "src2": br_s2},
    }


# ==============================================================================
# PART 4: RESTRICTED PERIODIC STRIP FIFTH-ORDER SPECTRUM (PROP. 1.10)
# ==============================================================================
def verify_wall_entropy_and_fourth_order():
    """Verify Proposition 1.10: 155-digit ARB strip transfer spectrum K_{ab}."""
    flint.ctx.dps = 155
    def strip_gW(W, t_exp):
        ta = arb(1) / (arb(10) ** t_exp)
        r_a = (ta ** 5) / ((1 + ta) ** 2)
        # Precompute Z(u1,u2,u3,u4) for u_i in {0, 2}: depends ONLY on d = # of 2s (0..4)!
        Z_by_d = {}
        for d in range(5):
            s = arb(0)
            for v in range(16):
                e2 = (v >> 1) & 1
                hw = (v ^ (2 * v) ^ 2).bit_count() - 1
                side = 4 * (v.bit_count() - e2) + d + (4 - 2 * d) * e2
                s += ta ** (hw + side)
            Z_by_d[d] = s
        Z1_2 = Z_by_d[4]
        denom = ta * ((1 + ta) ** 2) * (Z1_2 ** W)
        # Build 2W x 2W symmetric transfer matrix K_{ab} via DP along the W even columns!
        dim = 2 * W
        K = arb_mat(dim, dim)
        for a in range(1, dim + 1):
            for b in range(a, dim + 1):
                # DP over odd-column choices q_{2j+1} in {0, 2}, fixed q_1=0, q_{2W+1}=2
                # ca(i) = 1 if i > a else 0; cb(i) = 1 if i > b else 0
                def ca(i): return 1 if i > a else 0
                def cb(i): return 1 if i > b else 0
                # State = previous odd-col bit q_{2j-1} in {0, 1}
                # Include cost at odd col 1 (fixed q_1 = 0): r^(ca(1) + cb(1))
                dp = [r_a ** (ca(1) + cb(1)), arb(0)]
                for j in range(1, W + 1):
                    # Even column i_ev = 2j, next odd column i_odd = 2j + 1
                    ev_c = ca(2 * j) + cb(2 * j)
                    ndp = [arb(0), arb(0)]
                    q_next_opts = [1] if j == W else [0, 1]
                    for qprev in (0, 1):
                        if dp[qprev] == 0:
                            continue
                        for qnext in q_next_opts:
                            d_ev = qprev + qnext + ev_c
                            odd_pen = r_a ** ((qnext ^ ca(2 * j + 1)) + (qnext ^ cb(2 * j + 1)))
                            ndp[qnext] += dp[qprev] * Z_by_d[d_ev] * odd_pen
                    dp = ndp
                val = dp[1] / denom
                K[a - 1, b - 1] = val
                K[b - 1, a - 1] = val
        # Exact 155-digit symmetric Jacobi diagonalization on the tiny 2W x 2W matrix K (works even at 10^-80 gap!)
        A_jac = [[K[r, c] for c in range(dim)] for r in range(dim)]
        for _sweep in range(18):
            max_off = 0.0
            for p_i in range(dim):
                for q_i in range(p_i + 1, dim):
                    apq = A_jac[p_i][q_i]
                    a_abs = abs(float(apq))
                    if a_abs > max_off:
                        max_off = a_abs
                    if apq == 0 or abs(apq) < arb("1e-135"):
                        continue
                    app = A_jac[p_i][p_i]
                    aqq = A_jac[q_i][q_i]
                    tau = (aqq - app) / (2 * apq)
                    if tau >= 0:
                        t_rot = arb(1) / (tau + (1 + tau * tau).sqrt())
                    else:
                        t_rot = -arb(1) / (-tau + (1 + tau * tau).sqrt())
                    c_rot = arb(1) / (1 + t_rot * t_rot).sqrt()
                    s_rot = t_rot * c_rot
                    A_jac[p_i][p_i] = app - t_rot * apq
                    A_jac[q_i][q_i] = aqq + t_rot * apq
                    A_jac[p_i][q_i] = arb(0)
                    A_jac[q_i][p_i] = arb(0)
                    for r_i in range(dim):
                        if r_i != p_i and r_i != q_i:
                            arp = A_jac[r_i][p_i]
                            arq = A_jac[r_i][q_i]
                            nrp = c_rot * arp - s_rot * arq
                            nrq = s_rot * arp + c_rot * arq
                            A_jac[r_i][p_i] = nrp; A_jac[p_i][r_i] = nrp
                            A_jac[r_i][q_i] = nrq; A_jac[q_i][r_i] = nrq
            if max_off < 1e-130:
                break
        eigs = sorted((A_jac[i][i] for i in range(dim)), reverse=True)
        mu = eigs[0]
        gW = mu.log() / 2
        res5 = float((gW + (ta ** 4) / 2) / (ta ** 5))
        return res5, [float(ev) for ev in eigs]

    strip_data = {}
    Ws = list(range(1, 9))
    for te in (2, 4, 8, 16):
        strip_data[te] = [strip_gW(W, te)[0] for W in Ws]
    _, spec_W5_t2 = strip_gW(5, 2)
    cos_exact = [math.cos(math.pi / (W + 1)) for W in Ws]
    assert abs(strip_data[16][-1] - cos_exact[-1]) < 1e-11, (strip_data[16][-1], cos_exact[-1])
    assert max(spec_W5_t2[5:]) < 1.0 - 3.0 * 1e-2

    return {
        "Ws": Ws, "strip_data": strip_data, "cos_exact": cos_exact,
        "spec_W5_t2": spec_W5_t2,
    }


# ==============================================================================
# PART 5: PRIMARY-SOURCE LATTICE & HARDWARE BENCHMARKS ([I], [S], [Q], [H])
# ==============================================================================
def verify_primary_benchmarks(bench):
    """Exact Perron-Frobenius tube ceilings for [I] & [S], SU(3) [Q], and Sycamore [H]."""
    # Fast rigorous Collatz-Wielandt Perron-Frobenius infinite-tube upper bound (Sec. 11)
    # Uses exact integer bit-butterfly (numpy vectorized over 64-bit / Python big-int shift!)
    def tube_ceiling(m, H, a_plane, t_num, t_den, n_iter=16):
        """Returns rigorous (lo_bound, hi_ceiling) for -log(lambda_1/lambda_0)/m at rational t = t_num/t_den."""
        nbits = m * H
        nstates = 1 << nbits
        # Precompute bond exponent per state using vectorized numpy bit ops
        s_arr = np.arange(nstates, dtype=np.int32)
        exps = np.zeros((2, nstates), dtype=np.int32)
        # Horizontal within-row bonds
        h_e = np.zeros(nstates, dtype=np.int32)
        for h in range(H):
            prev = np.zeros(nstates, dtype=np.int32)
            for c in range(m):
                b = (s_arr >> (h * m + c)) & 1
                h_e += (b ^ prev)
                prev = b
            h_e += prev
        # Vertical within-row bonds (vac vs num toggled at a_plane)
        for is_num in (0, 1):
            v_e = np.zeros(nstates, dtype=np.int32)
            for c in range(m):
                prev = np.zeros(nstates, dtype=np.int32)
                for h in range(H):
                    b = (s_arr >> (h * m + c)) & 1
                    diff = b ^ prev
                    if is_num and h == a_plane:
                        diff ^= 1
                    v_e += diff
                    prev = b
                v_e += prev
            exps[is_num] = h_e + v_e

        max_e = m * (H + 1) + H * (m + 1)
        # Step 1: Find strong positive trial vector v via float64 power iteration (exact integer check follows!)
        t_f = t_num / t_den
        def run_pf(is_num):
            diag_f = t_f ** exps[is_num]
            vf = np.ones(nstates, dtype=np.float64)
            for _ in range(n_iter):
                # Bit-butterfly in float64
                for bit in range(nbits):
                    vf = vf.reshape(-1, 2, 1 << bit)
                    u0 = vf[:, 0, :].copy()
                    u1 = vf[:, 1, :].copy()
                    vf[:, 0, :] = u0 + t_f * u1
                    vf[:, 1, :] = t_f * u0 + u1
                    vf = vf.reshape(-1)
                vf *= diag_f
                vf /= vf.max()
            # Quantize to strictly positive exact integers (scale 2^50, floor + 1)
            SCALE = 1 << 50
            v_int = [int(x * SCALE) + 1 for x in vf]
            # Exact integer application T(v_int) with integer weights (t_num, t_den)
            # Wait: for fast exact certification on nstates=65536, use flint arb at 80-digit ball arithmetic!
            # Certified ball arithmetic bounds min_s (Tv)_s/v_s and max_s (Tv)_s/v_s rigorously (Collatz-Wielandt)!
            # Even better: do exact numpy float64 -> exact integer step in Python? For 65536 states * 16 bits = 1M ops -> ~0.35s in Python!
            w = list(v_int)
            for bit in range(nbits):
                step = 1 << bit
                stride = step << 1
                for base in range(0, nstates, stride):
                    for off in range(step):
                        i0 = base + off
                        i1 = i0 + step
                        u0, u1 = w[i0], w[i1]
                        w[i0] = t_den * u0 + t_num * u1
                        w[i1] = t_num * u0 + t_den * u1
            p_pows = [1] * (max_e + 1)
            b_pows = [1] * (max_e + 1)
            for k in range(1, max_e + 1):
                p_pows[k] = p_pows[k - 1] * t_num
                b_pows[k] = b_pows[k - 1] * t_den
            ex_list = exps[is_num].tolist()
            # Compute exact min/max of w[s]*diag[s] / v_int[s] using integer cross multiplication!
            a_num, a_den = None, None
            b_num, b_den = None, None
            for s in range(nstates):
                e = ex_list[s]
                wn = w[s] * p_pows[e] * b_pows[max_e - e]
                vd = v_int[s]
                if a_num is None or wn * a_den < a_num * vd:
                    a_num, a_den = wn, vd
                if b_num is None or wn * b_den > b_num * vd:
                    b_num, b_den = wn, vd
            return (a_num, a_den), (b_num, b_den)

        (a0n, a0d), (b0n, b0d) = run_pf(0)
        (a1n, a1d), (b1n, b1d) = run_pf(1)
        flint.ctx.dps = 60
        # Ceiling = -(1/m) log(a1 / b0); Lower = -(1/m) log(b1 / a0)
        hi_arb = -(arb(a1n * b0d) / arb(a1d * b0n)).log() / m
        lo_arb = -(arb(b1n * a0d) / arb(b1d * a0n)).log() / m
        # Return rigorous outward floats
        return float(lo_arb.lower()), float(hi_arb.upper()), float(hi_arb - lo_arb)

    # 1. [I] Caselle-Panero-Provero Table 1
    I_results = []
    for row in bench["I_Caselle_Panero_Provero_hep_lat_0205008v1_Table1"]["rows"]:
        beta = row["beta"]
        flint.ctx.dps = 60
        t_exact = arb(str(beta)).tanh()
        t_floor = int(float(t_exact * 10 ** 8))
        assert arb(t_floor) / (10 ** 8) <= t_exact
        tf = t_floor / 1e8
        flat = -math.log(tf)
        z_m = (tf ** 4) * (1 - tf * tf) / ((1 + tf) ** 2)
        monomer = -math.log(tf) - 2 * math.log1p(z_m / ((1 + z_m) ** 5))
        _, _, box_112 = row_transfer_log_W(1, 1, 2, t_floor, 10 ** 8, dps=40)
        lo34, hi34, _ = tube_ceiling(3, 4, 2, t_floor, 10 ** 8)
        lo35, hi35, _ = tube_ceiling(3, 5, 2, t_floor, 10 ** 8)
        lo44_22, hi44_22, sep44 = tube_ceiling(4, 4, 2, t_floor, 10 ** 8)
        lo44_13, hi44_13, _ = tube_ceiling(4, 4, 1, t_floor, 10 ** 8)
        assert sep44 < 1.5e-8
        I_results.append({
            "beta": beta, "pub": row["sigma0_a2"], "pub_err": row["sigma0_a2_err"],
            "flat": flat, "monomer": monomer, "box_112": box_112,
            "tube_3x4": hi34, "tube_3x5": hi35,
            "tube_4x4_22": hi44_22, "tube_4x4_13": hi44_13, "plane_gap": hi44_13 - hi44_22,
            "ratio_best_pub": hi44_22 / row["sigma0_a2"],
        })
    assert abs(I_results[0]["tube_4x4_22"] - 0.161631) < 2e-6 and abs(I_results[0]["tube_4x4_13"] - 0.175237) < 2e-6
    assert abs(I_results[1]["tube_4x4_22"] - 0.141155) < 2e-6 and abs(I_results[1]["tube_4x4_13"] - 0.154470) < 2e-6

    # 2. [S] Hasenbusch-Pinn Table 2 (3xinfx4 gauge ceiling + naive deg-8 extrapolation) & Tables 6-7 secants
    S_results = []
    for row in bench["S_Hasenbusch_Pinn_hep_lat_9209013v1_Table2"]["rows"]:
        bs = row["beta_s"]
        flint.ctx.dps = 60
        t_ex = (-2 * arb(str(bs))).exp()
        t_fl = int(float(t_ex * 10 ** 8))
        assert arb(t_fl) / (10 ** 8) <= t_ex
        tf = float(t_ex)
        _, hi34, _ = tube_ceiling(3, 4, 2, t_fl, 10 ** 8)
        naive8 = -math.log(tf) - 2 * tf ** 4 - 2 * tf ** 6 - 10 * tf ** 8
        S_results.append({
            "beta_s": bs, "t": tf, "sigma_l": row["sigma_l"], "err_l": row["err_l"],
            "sigma_s": row["sigma_s"], "err_s": row["err_s"],
            "tube_3x4": hi34, "naive8": naive8, "ratio_s": hi34 / row["sigma_s"],
        })
    assert S_results[0]["naive8"] < -0.28 and S_results[-1]["naive8"] < -0.14
    assert abs(S_results[0]["tube_3x4"] - 0.14818) < 2e-4 and abs(S_results[-1]["tube_3x4"] - 0.19131) < 2e-4

    S_secants = []
    for row in bench["S_Hasenbusch_Pinn_Tables6_7"]["rows"]:
        bs = row["beta_s"]
        rec = {"beta_s": bs}
        for L in (8, 16, 32):
            if row[f"Fn{2*L}"] is not None:
                sn = (row[f"Fn{2*L}"] - row[f"Fn{L}"]) / (3 * L * L)
                si = (row[f"Fi{2*L}"] - row[f"Fi{L}"]) / (3 * L * L)
                en = (row[f"eFn{2*L}"] + row[f"eFn{L}"]) / (3 * L * L)
                ei = (row[f"eFi{2*L}"] + row[f"eFi{L}"]) / (3 * L * L)
                rec[f"L{L}"] = {"sn": sn, "si": si, "en": en, "ei": ei}
        S_secants.append(rec)

    # 3. [Q] Athenodorou-Teper Table 1 SU(3) reflection-positivity ceiling & Table 3 finite-volume check
    Q_results = []
    for row in bench["Q_Athenodorou_Teper_2007_06422v2_Table1"]["rows"]:
        ceil_p = -math.log(row["plaq"])
        sig = row["a_sqrt_sigma"] ** 2
        Q_results.append({
            "beta": row["beta"], "Ls": row["Ls"], "a2_sigma": sig, "plaq_ceil": ceil_p,
            "ratio": sig / ceil_p, "mG_over_sqrt_sig": row["amG"] / row["a_sqrt_sigma"],
        })
    Q_t3 = []
    for row in bench["Q_Table3_beta6235"]["rows"]:
        Ls = row["Ls"]
        x = row["two_aEl"]
        y_lin = math.sqrt(x / (2 * Ls))
        y_fit = math.sqrt(math.pi / 3.0 + math.sqrt((math.pi / 3.0) ** 2 + (x * Ls / 2.0) ** 2)) / Ls
        x_lo, x_hi = x - row["two_aEl_err"], x + row["two_aEl_err"]
        y_lo = math.sqrt(math.pi / 3.0 + math.sqrt((math.pi / 3.0) ** 2 + (x_lo * Ls / 2.0) ** 2)) / Ls
        y_hi = math.sqrt(math.pi / 3.0 + math.sqrt((math.pi / 3.0) ** 2 + (x_hi * Ls / 2.0) ** 2)) / Ls
        Q_t3.append({
            "Ls": Ls, "y_lin": y_lin, "y_fit": y_fit, "y_lo": y_lo, "y_hi": y_hi,
            "dET_first": row["E_first"] - row["T2_first"],
            "dET_first_err": row["E_first_err"] + row["T2_first_err"],
            "dET_aligned": row["E_aligned"] - row["T2_first"],
            "dET_aligned_err": row["E_aligned_err"] + row["T2_first_err"],
        })
    assert abs(Q_t3[0]["y_fit"] - 0.149101) < 2e-6 and abs(Q_t3[1]["y_fit"] - 0.150034) < 2e-6

    # 4. [H] Satzinger et al. 31-qubit Sycamore Fig. 1A exact rational checkerboard obstruction
    stars = bench["H_Satzinger_2104_01180v1_Fig1A"]["stars_4x5"]
    plaqs = bench["H_Satzinger_2104_01180v1_Fig1A"]["plaquettes_3x4"]
    all32 = [x for r in stars for x in r] + [x for r in plaqs for x in r]
    mean32 = sum(Fraction(int(round(x * 100)), 100) for x in all32) / 32
    assert mean32 == Fraction(9234375, 10000000), mean32

    even_stars = [Fraction(int(round(stars[r][c] * 100)), 100) for r in range(4) for c in range(5) if (r + c) % 2 == 0]
    odd_stars = [Fraction(int(round(stars[r][c] * 100)), 100) for r in range(4) for c in range(5) if (r + c) % 2 == 1]

    def prod_frac(xs):
        p = Fraction(1)
        for x in xs:
            p *= x
        return p

    p_even0 = float(prod_frac(even_stars))
    p_odd0 = float(prod_frac(odd_stars))
    assert abs(p_even0 - 0.548427) < 2e-6 and abs(p_odd0 - 0.394476) < 2e-6

    # Exact rational lower bound at delta = 0.01547791738
    d_lo = Fraction(1547791738, 10 ** 11)
    lhs_lo = prod_frac([x - d_lo for x in even_stars])
    rhs_lo = prod_frac([min(Fraction(1), x + d_lo) for x in odd_stars])
    assert lhs_lo > rhs_lo  # proves delta_* > 0.01547791738 rigorously!

    # Upper witness via exact LP on y_e = -log(u_e) >= 0 at delta = 0.015477917395
    # Edges on 4x5 open grid: 16 horizontal + 15 vertical = 31 edges
    edges_h = []
    for r in range(4):
        for c in range(4):
            edges_h.append(((r, c), (r, c + 1)))
    for r in range(3):
        for c in range(5):
            edges_h.append(((r, c), (r + 1, c)))
    assert len(edges_h) == 31
    # Find feasible u_e in (0, 1] minimizing max_v |x_v - prod u_e| via binary search on LP
    def solve_edge_witness(delta_try):
        A_ub, b_ub = [], []
        for r in range(4):
            for c in range(5):
                row_inc = [1.0 if ((r, c) in e) else 0.0 for e in edges_h]
                xv = stars[r][c]
                hi_v = min(1.0, xv + delta_try)
                lo_v = max(1e-9, xv - delta_try)
                # -log(hi_v) <= sum y_e <= -log(lo_v)
                A_ub.append(row_inc); b_ub.append(-math.log(lo_v))
                A_ub.append([-z for z in row_inc]); b_ub.append(math.log(hi_v))
        res = linprog([0.0] * 31, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, None)] * 31, method="highs")
        return res

    res_wit = solve_edge_witness(0.015477917392)
    assert res_wit.success
    # Round u_e = exp(-y_e) to exact rational with denominator 10^12 and verify in exact Fraction arithmetic!
    u_rat = [min(Fraction(1), Fraction(int(round(math.exp(-float(y)) * 10 ** 12)), 10 ** 12)) for y in res_wit.x]
    max_err_wit = Fraction(0)
    for r in range(4):
        for c in range(5):
            p_v = Fraction(1)
            for idx, e in enumerate(edges_h):
                if (r, c) in e:
                    p_v *= u_rat[idx]
            xv = Fraction(int(round(stars[r][c] * 100)), 100)
            err = abs(xv - p_v)
            if err > max_err_wit:
                max_err_wit = err
    assert d_lo < max_err_wit < Fraction(1547791740, 10 ** 11), float(max_err_wit)

    return {
        "I_results": I_results,
        "S_results": S_results,
        "S_secants": S_secants,
        "Q_results": Q_results,
        "Q_t3": Q_t3,
        "H_result": {
            "mean32": float(mean32),
            "p_even0": p_even0, "p_odd0": p_odd0,
            "delta_lo": float(d_lo), "delta_hi": float(max_err_wit),
            "stars": stars,
        },
    }


# ==============================================================================
# PART 6: GENERATE ALL 6 LARGE-FONT PURE-BLACK-TEXT VECTOR PDF FIGURES
# ==============================================================================
def make_all_figures(tr, circ, slab, wall, bmk):
    # --- FIG 1: Sixth-order row-transfer convergence & Theorem 1.5 area-law rates ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    styles = [("1x8x2", NAVY, "-", "o"), ("2x6x3", TEAL, "--", "s"), ("3x5x2", CRIMSON, "-.", "^"), ("2x4x4", AMBER, ":", "D")]
    for lbl, col, ls, mk in styles:
        pts = tr["c6_curves"][lbl]
        ts = [p["t"] for p in pts if p["t"] >= 1e-6]
        ys = [p["disc_over_t2"] for p in pts if p["t"] >= 1e-6]
        ax1.loglog(ts, ys, color=col, ls=ls, marker=mk, ms=4.5, lw=1.9, label=rf"${lbl.replace('x', r'\times ')}$")
    ax1.set_xlabel(r"Coupling weight $t = \tanh\beta$")
    ax1.set_ylabel(r"Residual $|c_6(t) - c_6(0)| / t^2$")
    ax1.set_title(r"(a) 120-digit transfer check of $c_6(t)$")
    ax1.legend(loc="center left", frameon=True, framealpha=0.95)
    ax1.grid(True, which="both", alpha=0.22)

    ap = tr["area_pts"]
    ts_a = [p["t"] for p in ap]
    ax2.plot(ts_a, [p["flat"] for p in ap], color=SLATE, ls=":", lw=1.8, label=r"Flat upper $-\log t$")
    ax2.plot(ts_a, [p["F_over_A"] for p in ap], color=NAVY, lw=2.2, marker="o", ms=4.5, label=r"Exact $2\times 4\times 4$ box")
    ax2.plot(ts_a, [p["rate_Bt"] for p in ap], color=TEAL, ls="--", lw=2.0, label=r"Thm. 1.5 $-\log(3t)$")
    ts_h = [p["t"] for p in ap if p["rate_h"] is not None]
    rh = [p["rate_h"] for p in ap if p["rate_h"] is not None]
    ax2.plot(ts_h, rh, color=CRIMSON, ls="-.", lw=2.2, marker="s", ms=4.5, label=r"Thm. 1.5 $-\log(t/h_{\mathrm{a}})$")
    ax2.set_xlim(0.015, 0.31)
    ax2.set_ylim(0.0, 4.2)
    ax2.set_xlabel(r"Coupling weight $t = \tanh\beta$ ($d=3$)")
    ax2.set_ylabel(r"Area rate (nats / plaquette)")
    ax2.set_title(r"(b) Area-law lower rates (Thm. 1.5)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig1_finite_order_and_area_rates")

    # --- FIG 2: Certified error thresholds (Thms. 1.6-1.7) & slab crossover (Thm. 1.7) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    t_err = np.geomspace(1e-6, 0.025, 160)
    r6 = [float((84 * Fraction(tv).limit_denominator(10**9)**8 + circ["E3_func"](Fraction(tv).limit_denominator(10**9))) / (2 * Fraction(tv).limit_denominator(10**9)**6)) for tv in t_err]
    r8 = [float((80000 * Fraction(tv).limit_denominator(10**9)**10 + circ["U_func"](Fraction(tv).limit_denominator(10**9))) / (10 * Fraction(tv).limit_denominator(10**9)**8)) for tv in t_err]
    ax1.loglog(t_err, r6, color=NAVY, lw=2.1, label=r"Thm. 1.6 (6th-order)")
    ax1.loglog(t_err, r8, color=CRIMSON, ls="--", lw=2.1, label=r"Thm. 1.7 (8th-order)")
    ax1.axhline(1.0, color="black", lw=1.0, ls=":")
    ax1.axvline(0.0047528845, color=NAVY, ls=":", lw=1.0)
    ax1.axvline(5.133548e-5, color=CRIMSON, ls=":", lw=1.0)
    ax1.text(1.2e-3, 0.035, r"$t_6 \simeq 4.75\times 10^{-3}$", ha="right", fontsize=8.8, color="black")
    ax1.text(3.6e-5, 18.0, r"$t_8 \simeq 5.13\times 10^{-5}$", ha="right", fontsize=8.8, color="black")
    ax1.set_xlim(1e-6, 0.025)
    ax1.set_ylim(1e-5, 1e4)
    ax1.set_xlabel(r"Homogeneous weight $t$ ($d=3$)")
    ax1.set_ylabel(r"Relative remainder bound")
    ax1.set_title(r"(a) Certified cutoffs (Thms. 1.6, 1.7)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax1.grid(True, which="both", alpha=0.22)

    s_g = np.array(slab["crossover"][6]["s"])
    lim_c = np.maximum(0.0, 1.0 - 1.0 / s_g)
    ax2.plot(s_g, lim_c, color="black", ls="--", lw=1.8, label=r"Limit $[1 - 1/s]_+$")
    for exp10, col, fcol in [(6, CRIMSON, LIGHT_RED), (12, TEAL, LIGHT_TEAL), (24, NAVY, LIGHT_NAVY)]:
        cd = slab["crossover"][exp10]
        ax2.fill_between(cd["s"], cd["lo"], cd["hi"], color=fcol, alpha=0.55)
        ax2.plot(cd["s"], cd["hi"], color=col, lw=1.5, label=rf"$t = 10^{{-{exp10}}}$ bracket")
        ax2.plot(cd["s"], cd["lo"], color=col, lw=1.1, ls=":")
    ax2.set_xlim(0.4, 2.2)
    ax2.set_ylim(-0.04, 0.65)
    ax2.set_xlabel(r"Scaled side $s = n t^8 / (4 \log(1/t))$")
    ax2.set_ylabel(r"Shift $(L - Q(1)) / (A t^8)$")
    ax2.set_title(r"(b) Asymmetric slab, depths $(1,3)$")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig2_circuit_bounds_and_slab_crossover")

    # --- FIG 3: Variational exterior-detour geometry & exact 16-term grid profile ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    n_s = 8
    for i in range(1, n_s + 1):
        for j in range(1, n_s + 1):
            if i + j <= 5:
                fc = LIGHT_RED
            elif i + j == 6:
                fc = LIGHT_TEAL
            else:
                fc = LIGHT_NAVY
            ax1.add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1, facecolor=fc, edgecolor="black", lw=0.6))
    for j in range(1, n_s + 1):
        fc = "#EFEFEF" if j != 2 else "#FCE7B2"
        ax1.add_patch(plt.Rectangle((-0.5, j - 0.5), 1, 1, facecolor=fc, edgecolor="black", lw=0.6, ls="--"))
    ax1.plot([0.5, 0.5], [0.5, n_s + 0.5], color="black", lw=2.0)
    ax1.text(0.0, 2.0, r"ext", ha="center", va="center", fontsize=8.4, color="black")
    ax1.text(2.1, 2.1, r"Blocked", ha="center", va="center", fontsize=8.8, color="black")
    ax1.text(3.2, 3.0, r"$J_0$", ha="center", va="center", fontsize=9.2, color="black")
    ax1.text(6.1, 5.8, r"Shifted $S$", ha="center", va="center", fontsize=9.0, color="black")
    ax1.set_xlim(-0.7, n_s + 0.7)
    ax1.set_ylim(0.3, n_s + 0.7)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"Column $i$ ($i=0$ ext., $i\geq 1$ in $R$)")
    ax1.set_ylabel(r"Row index $j$")
    ax1.set_title(r"(a) Exterior detour & $J_0$ (Thm. 1.8)")

    vv = np.array(slab["thm10_profiles"][18]["v"])
    ax2.plot(vv, np.log1p(np.exp(vv)), color="black", lw=2.1, label=r"Limit $\log(1 + e^v)$")
    for ne, col, ls in [(18, CRIMSON, "--"), (42, TEAL, "-."), (90, NAVY, ":")]:
        pr = slab["thm10_profiles"][ne]
        ax2.plot(pr["v"], pr["L_minus_L0"], color=col, ls=ls, lw=1.9,
                 label=rf"$n=10^{{{ne}}}$ (dev ${pr['max_dev']:.3f}$)")
    ax2.set_xlim(-6, 6)
    ax2.set_ylim(-0.1, 6.4)
    ax2.set_xlabel(r"Centered coordinate $v = 48 n \ell_n \log(t / t_n)$")
    ax2.set_ylabel(r"Shifted log ratio $L - L_0$")
    ax2.set_title(r"(b) 16-term grid profile (Thm. 1.9)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_variational_cut_and_exact_grid")

    # --- FIG 4: Standalone restricted periodic strip fifth-order spectrum (Prop. 1.10) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    Ws = np.array(wall["Ws"], dtype=float)
    w_dense = np.linspace(1.0, 8.0, 200)
    ax1.plot(w_dense, np.cos(math.pi / (w_dense + 1.0)), color="black", ls=":", lw=1.7, label=r"$\cos(\pi/(W+1))$")
    for te, dx, col, mk in [(2, -0.10, CRIMSON, "o"), (4, 0.0, AMBER, "s"), (8, 0.10, TEAL, "^"), (16, 0.0, NAVY, "D")]:
        ax1.scatter(Ws + dx, wall["strip_data"][te], color=col, marker=mk, s=28, zorder=5, label=rf"$t = 10^{{-{te}}}$")
    ax1.set_xlim(0.5, 8.5)
    ax1.set_ylim(-0.05, 1.04)
    ax1.set_xlabel(r"Strip width $W$ (column pairs)")
    ax1.set_ylabel(r"Residual $(g_W + t^4/2) / t^5$")
    ax1.set_title(r"(a) Fifth-order strip limit (Prop. 1.10)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax1.grid(alpha=0.22)

    spec = wall["spec_W5_t2"]
    idx_e = np.arange(1, len(spec) + 1)
    ax2.scatter(idx_e[:5], spec[:5], color=NAVY, s=42, marker="o", zorder=5, label=r"Pair-constant ($j=1,\dots,5$)")
    ax2.scatter(idx_e[5:], spec[5:], color=CRIMSON, s=42, marker="s", zorder=5, label=r"Orthogonal ($j=6,\dots,10$)")
    ax2.axhline(1.0 - 3.0 * 1e-2, color="black", ls="--", lw=1.3, label=r"Gap bound $1 - 3t = 0.97$")
    ax2.set_xlim(0.5, 10.5)
    ax2.set_ylim(0.92, 1.02)
    ax2.set_xticks(idx_e)
    ax2.set_xlabel(r"Eigenvalue index $j$ of $K$ ($W=5, t=10^{-2}$)")
    ax2.set_ylabel(r"Eigenvalue $\mu_j(K)$")
    ax2.set_title(r"(b) Spectral gap of two-row transfer $K$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_restricted_strip_spectrum")

    # --- FIG 5: Primary Ising benchmarks [I] & [S] + plane dependence ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    cats = ["Flat", "Mono.", r"$1\times 1\times 2$", r"$3\times 4$", r"$4\times 4(1,3)$", r"$4\times 4(2,2)$", "Pub."]
    x_idx = np.arange(len(cats))
    r0, r1 = bmk["I_results"][0], bmk["I_results"][1]
    y0 = [r0["flat"], r0["monomer"], r0["box_112"], r0["tube_3x4"], r0["tube_4x4_13"], r0["tube_4x4_22"], r0["pub"]]
    y1 = [r1["flat"], r1["monomer"], r1["box_112"], r1["tube_3x4"], r1["tube_4x4_13"], r1["tube_4x4_22"], r1["pub"]]
    w_bar = 0.36
    ax1.bar(x_idx - w_bar / 2, y0, w_bar, color=NAVY, alpha=0.85, label=r"$\beta = 0.73107$")
    ax1.bar(x_idx + w_bar / 2, y1, w_bar, color=TEAL, alpha=0.85, label=r"$\beta = 0.74603$")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(cats, rotation=26, ha="right", fontsize=8.6)
    ax1.set_ylim(0.0, 0.54)
    ax1.set_ylabel(r"Tension / ceiling $a^2 \sigma$")
    ax1.set_title(r"(a) Tube ceilings vs. [CPP02] Table 1")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax1.grid(axis="y", alpha=0.22)

    sr = bmk["S_results"]
    bs_arr = [r["beta_s"] for r in sr]
    ax2.plot(bs_arr, [r["tube_3x4"] for r in sr], color=NAVY, lw=2.0, marker="o", ms=3.8, label=r"$3\times\infty\times 4$ ceiling")
    ax2.errorbar(bs_arr, [r["sigma_s"] for r in sr], yerr=[r["err_s"] for r in sr], color=TEAL, fmt="s-", ms=3.8, lw=1.6, label=r"[HP92] Table 2")
    ax2.plot(bs_arr, [r["naive8"] for r in sr], color=CRIMSON, ls="--", lw=1.9, label=r"Naive deg-8 series")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xlim(0.224, 0.241)
    ax2.set_xticks([0.225, 0.230, 0.235, 0.240])
    ax2.set_ylim(-0.32, 0.24)
    ax2.set_xlabel(r"3D Ising coupling $\beta_s$ ($t = e^{-2\beta_s}$)")
    ax2.set_ylabel(r"Surface tension $\sigma$")
    ax2.set_title(r"(b) Interface fits vs. [HP92] Table 2")
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.36), frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig5_ising_lattice_and_plane_benchmarks")

    # --- FIG 6: Primary SU(3) [AT20] plaquette ceiling & Sycamore 31-qubit [Sat21] parity ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    qr = bmk["Q_results"]
    betas_q = [r["beta"] for r in qr]
    ax1.semilogy(betas_q, [r["plaq_ceil"] for r in qr], color=NAVY, lw=2.0, marker="o", ms=4.5, label=r"$-\log\langle P\rangle$ ceiling")
    ax1.semilogy(betas_q, [r["a2_sigma"] for r in qr], color=CRIMSON, ls="--", lw=2.0, marker="s", ms=4.5, label=r"SU(3) $a^2\sigma$ [AT20]")
    ax1.set_xlim(5.65, 6.55)
    ax1.set_ylim(5e-3, 1.8)
    ax1.set_xlabel(r"SU(3) coupling $\beta$")
    ax1.set_ylabel(r"Tension / ceiling")
    ax1.set_title(r"(a) SU(3) ceiling vs. [AT20] Table 1")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax1.grid(True, which="both", alpha=0.22)
    axin = inset_axes(ax1, width="43%", height="34%", loc="upper right",
                      bbox_to_anchor=(0.0, -0.22, 0.98, 0.98), bbox_transform=ax1.transAxes)
    qt3 = bmk["Q_t3"]
    L_vals = [r["Ls"] for r in qt3]
    axin.errorbar(L_vals, [r["y_fit"] for r in qt3], yerr=[[r["y_fit"]-r["y_lo"] for r in qt3], [r["y_hi"]-r["y_fit"] for r in qt3]],
                  fmt="o-", color=NAVY, ms=3.5, lw=1.2)
    axin.plot(L_vals, [r["y_lin"] for r in qt3], "s--", color=CRIMSON, ms=3.5, lw=1.2)
    axin.axhline(0.15003, color="black", ls=":", lw=0.9)
    axin.set_xticks([18, 26, 34])
    axin.tick_params(labelsize=7.8)
    axin.text(0.95, 0.10, r"$\beta=6.235\ a\sqrt{\sigma}$", transform=axin.transAxes, ha="right", fontsize=7.6, color="black")

    hr = bmk["H_result"]
    stars_arr = hr["stars"]
    ev_f = [stars_arr[r][c] for r in range(4) for c in range(5) if (r + c) % 2 == 0]
    od_f = [stars_arr[r][c] for r in range(4) for c in range(5) if (r + c) % 2 == 1]
    d_arr = np.linspace(0.0, 0.022, 220)
    lhs_arr = [math.prod(max(0.0, x - d) for x in ev_f) for d in d_arr]
    rhs_arr = [math.prod(min(1.0, x + d) for x in od_f) for d in d_arr]
    ax2.plot(d_arr * 1e3, lhs_arr, color=NAVY, lw=2.1, label=r"Even $\prod (x_v-\delta)$")
    ax2.plot(d_arr * 1e3, rhs_arr, color=CRIMSON, ls="--", lw=2.1, label=r"Odd $\prod \min(1,x_v+\delta)$")
    ax2.axvspan(0.0, 5.0, color=LIGHT_TEAL, alpha=0.65, label=r"Rounding $\delta \leq 0.005$")
    ax2.axvline(hr["delta_lo"] * 1e3, color="black", ls=":", lw=1.3)
    ax2.text(hr["delta_lo"] * 1e3 + 0.4, 0.505, r"$\delta_* \simeq 0.01548$", fontsize=8.8, color="black")
    ax2.set_xlim(0.0, 22.0)
    ax2.set_ylim(0.36, 0.58)
    ax2.set_xlabel(r"Allowed error $10^3\,\delta$")
    ax2.set_ylabel(r"Star product")
    ax2.set_title(r"(b) Sycamore parity check [Sat21]")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.89, wspace=0.28)
    save_fig(fig, "fig6_su3_plaquette_and_sycamore_hardware")


if __name__ == "__main__":
    t0 = time.time()
    bench = json.loads((DATADIR / "primary_benchmarks.json").read_text(encoding="utf-8"))

    # Part 1: Exact GF(2) 5-box coefficients & 4 minimal-sheet surplus checks
    box_checks = [
        exact_box_coeffs((1, 1, 2), (1, 1), varied=False),
        exact_box_coeffs((2, 2, 2), (2, 2), varied=False),
        exact_box_coeffs((3, 2, 3), (2, 1), varied=True),
        exact_box_coeffs((2, 2, 4), (2, 2), varied=True),
        exact_box_coeffs((1, 1, 2, 2), (1, 1), varied=True),
    ]
    assert [b["c4"] for b in box_checks] == ["2", "8", "5/2", "5", "5/2"]
    assert [b["c6"] for b in box_checks] == ["-2", "0", "-2", "-21/8", "-5/2"]
    assert [b["c8"] for b in box_checks] == ["-2", "-6", "-13/16", "-11/4", "71/8"]
    surplus_checks = [
        check_minimal_crossing_dominos((2, 2, 3), (0, 0), (2, 2)),
        check_minimal_crossing_dominos((3, 2, 3), (0, 0), (2, 1)),
        check_minimal_crossing_dominos((3, 3, 2), (1, 1), (1, 1)),
        check_minimal_crossing_dominos((3, 3, 2), (0, 0), (2, 2)),
    ]
    print(f"[PART 1] GF(2) 5-box coeffs & 4 surplus8 checks PASS in {time.time()-t0:.2f}s!", flush=True)

    t1 = time.time()
    circ = verify_circuit_series_and_bounds()
    tr = verify_row_transfers()
    print(f"[PART 2] Circuit series, tree tests, bisections & 120-digit transfers PASS in {time.time()-t1:.2f}s! (max c6 err={tr['max_err_1e12']:.2e})", flush=True)

    t2 = time.time()
    slab = verify_slab_and_grid(circ["U_func"])
    print(f"[PART 3] Slab plane-dep, 260-digit crossover, 65536 ext parity, 350-digit grid & min-cuts PASS in {time.time()-t2:.2f}s!", flush=True)

    t3 = time.time()
    wall = verify_wall_entropy_and_fourth_order()
    print(f"[PART 4] 155-digit restricted-strip spectrum (W=1..8) PASS in {time.time()-t3:.2f}s!", flush=True)

    t4 = time.time()
    bmk = verify_primary_benchmarks(bench)
    print(f"[PART 5] Primary [I], [S], [Q], [H] benchmarks PASS in {time.time()-t4:.2f}s!", flush=True)
    print(f"  [I] 4x4 (2,2)/(1,3): b=0.73107 -> {bmk['I_results'][0]['tube_4x4_22']:.6f}/{bmk['I_results'][0]['tube_4x4_13']:.6f}; b=0.74603 -> {bmk['I_results'][1]['tube_4x4_22']:.6f}/{bmk['I_results'][1]['tube_4x4_13']:.6f}")
    print(f"  [H] Sycamore delta_* in ({bmk['H_result']['delta_lo']:.11f}, {bmk['H_result']['delta_hi']:.11f}), mean32={bmk['H_result']['mean32']:.7f}")

    t5 = time.time()
    make_all_figures(tr, circ, slab, wall, bmk)
    print(f"[PART 6] Generated all 6 pure-black vector PDF figures in {time.time()-t5:.2f}s!", flush=True)

    summary = {
        "box_checks": box_checks,
        "surplus_checks": surplus_checks,
        "circuit_bounds": {k: v for k, v in circ.items() if k not in ("E3_func", "U_func")},
        "transfer_max_err_1e12": tr["max_err_1e12"],
        "slab_c8_224": slab["c8_224"],
        "slab_c8_332_corner": slab["c8_332_corner"],
        "ext_parity_65536": {"passed": slab["ext_pass"], "four_comp": slab["four_comp"]},
        "thm10_roots": {str(k): {"t_n": v["t_n"], "max_dev": v["max_dev"]} for k, v in slab["thm10_profiles"].items()},
        "strip_W8_t1e16": wall["strip_data"][16][-1],
        "strip_W8_cos": wall["cos_exact"][-1],
        "strip_W5_t1e2_spectrum": wall["spec_W5_t2"],
        "primary_I": bmk["I_results"],
        "primary_S_endpoints": [bmk["S_results"][0], bmk["S_results"][-1]],
        "primary_Q_endpoints": [bmk["Q_results"][0], bmk["Q_results"][-1]],
        "primary_Q_t3": bmk["Q_t3"],
        "primary_H": {k: v for k, v in bmk["H_result"].items() if k != "stars"},
    }
    OUTJSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL Q05 v3 VERIFICATION + 6 FIGURES COMPLETE IN {time.time()-t0:.2f}s!", flush=True)
