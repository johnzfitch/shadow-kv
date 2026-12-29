"""The kernel of weight 1 of the paper Shadow KV (Appendix B): checks of Theorem B.1 and the tables.

Run:   python3 weight_one_tables.py > weight_one_tables.txt        (mpmath only, about one minute)
Out:   the text (kept in weight_one_tables.txt) and weight_one_symbols.csv (the two curves of Figure 2).
Parts: 1 the tables of the paper for k = 3/2 again; 2 accuracy; 3 the formulas of Appendix B; 4 the tables for k = 1;
       5 the two weights side by side; 6 the tables as they are printed in Appendix B of ../02-shadow-kv.tex.

Operator: T_PT is the convolution by (2 cosh((t-s)/2))^(-k) on L2([-L,0], dt).  Only L matters, not the place of the interval.
Method:   Nystrom with q Gauss-Legendre nodes, in mpmath with 34 digits.  The eigenvalues of the symmetric matrix
          sqrt(w_i) K(t_i - t_j) sqrt(w_j) are the sigma_n up to the error of the quadrature, which falls geometrically in q
          because the kernel is analytic.  Every table is computed with q = 40 and with q = 60, and the difference is printed.
          Part 2 has three more checks: two exact sums, and the eigenvalue equation with another quadrature.
          Side results in parts 3 and 5 use 20 digits and fewer nodes; each line says so.
L:        the tables use the printed values L = 0.69, 1.50, 2.66, 4.61, 6.91, 10.0, as the tables of the paper for k = 3/2 do,
          and the column e^L has the same round numbers as there.
All of this is about the operator.  No language model is used.
"""
import csv
import os
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 34
HERE = os.path.dirname(os.path.abspath(__file__))
Q_LOW, Q_HIGH = 40, 60
ONE = mp.mpf(1)
K32 = mp.mpf(3) / 2
LEVELS = [("0.01", ["0.69", "1.50", "2.66", "4.61"]),
          ("0.1", ["0.69", "1.50", "2.66", "4.61", "6.91"]),
          ("0.5", ["0.69", "2.66", "4.61", "6.91", "10.0"]),
          ("1.0", ["0.69", "2.66", "4.61", "6.91", "10.0"])]
ROWS = ["0.69", "1.50", "2.66", "4.61", "6.91", "10.0"]
RATIO = {"0.69": 2, "1.50": 4, "2.66": 14, "4.61": 100, "6.91": 1000, "10.0": 22026}     # e^L as the paper prints it
COUNT_LEVELS = ["0.01", "0.05", "0.1", "0.25", "0.5", "1.0"]

# The four tables of Section 3 of the paper, k = 3/2, as printed (F_0 to F_3 in thousandths).
PAPER_32 = {
    ("0.01", "0.69"): (960, 259, 3, 0), ("0.01", "1.50"): (980, 759, 120, 5),
    ("0.01", "2.66"): (988, 929, 607, 140), ("0.01", "4.61"): (991, 975, 910, 702),
    ("0.1", "0.69"): (706, 34, 0, 0), ("0.1", "1.50"): (833, 240, 13, 1), ("0.1", "2.66"): (888, 569, 134, 16),
    ("0.1", "4.61"): (917, 795, 503, 191), ("0.1", "6.91"): (930, 872, 738, 510),
    ("0.5", "0.69"): (325, 7, 0, 0), ("0.5", "2.66"): (613, 209, 30, 3), ("0.5", "4.61"): (690, 437, 168, 45),
    ("0.5", "6.91"): (725, 578, 361, 172), ("0.5", "10.0"): (745, 662, 525, 362),
    ("1.0", "0.69"): (194, 3, 0, 0), ("1.0", "2.66"): (442, 116, 15, 2), ("1.0", "4.61"): (526, 279, 92, 23),
    ("1.0", "6.91"): (569, 406, 220, 94), ("1.0", "10.0"): (594, 495, 356, 221),
}
# The table of Section 3.6 of the paper, k = 3/2: the number of n with sigma_n >= lambda.
PAPER_32_COUNTS = {"0.69": (1, 1, 1, 0, 0, 0), "1.50": (2, 1, 1, 1, 0, 0), "2.66": (3, 2, 2, 1, 1, 0),
                   "4.61": (4, 3, 3, 2, 1, 1), "6.91": (6, 4, 4, 3, 2, 1), "10.0": (8, 6, 5, 4, 3, 1)}


def title(text):
    print("\n" + text + "\n" + "-" * len(text), flush=True)


# ------------------------------------------------------------------ the operator
def gauss_legendre(q):
    """Nodes and weights of the Gauss-Legendre rule with q points on [-1,1], by Newton's method."""
    xs, ws = [], []
    for i in range(1, q + 1):
        x = mp.cos(mp.pi * (i - ONE / 4) / (q + ONE / 2))
        for _ in range(200):
            p0, p1 = ONE, x
            for n in range(2, q + 1):
                p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
            dp = q * (x * p1 - p0) / (x * x - 1)
            step = p1 / dp
            x -= step
            if abs(step) < mp.mpf(10) ** (-mp.mp.dps + 3):
                break
        p0, p1 = ONE, x
        for n in range(2, q + 1):
            p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
        dp = q * (x * p1 - p0) / (x * x - 1)
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


def kernel(u, k):
    return (2 * mp.cosh(u / 2)) ** (-k)


def matrix(L, k, q, shift=0, weight=None):
    """nodes t, weights w and the matrix sqrt(w_i) K(t_i - t_j) sqrt(w_j) + shift * identity on [-L,0];
    with weight = D the kernel is D(t_i) K D(t_j)"""
    xs, ws = gauss_legendre(q)
    L = mp.mpf(L)
    t = [(x - 1) * L / 2 for x in xs]
    w = [v * L / 2 for v in ws]
    root = [mp.sqrt(v) * (weight(x) if weight else 1) for v, x in zip(w, t)]
    A = mp.matrix(q, q)
    for i in range(q):
        for j in range(i, q):
            A[i, j] = A[j, i] = root[i] * root[j] * kernel(t[i] - t[j], k)
        A[i, i] += shift
    return t, w, A


_SIGMA = {}


def sigmas(L, k, q):
    """sigma_n in decreasing order"""
    key = (mp.nstr(mp.mpf(L), 25), mp.nstr(k, 5), q, mp.mp.dps)
    if key not in _SIGMA:
        _SIGMA[key] = sorted(mp.eigsy(matrix(L, k, q)[2], eigvals_only=True), reverse=True)
    return _SIGMA[key]


def modes(L, k, q, count):
    """sigma_n, nodes, weights, and the values of psi_0 .. psi_(count-1) at the nodes (normalized in L2(dt))"""
    t, w, A = matrix(L, k, q)
    E, Q = mp.eigsy(A)
    order = sorted(range(q), key=lambda i: E[i], reverse=True)
    psi = [[Q[j, i] / mp.sqrt(w[j]) for j in range(q)] for i in order[:count]]
    return [E[i] for i in order], t, w, psi


def fid(s, lam):
    return s / (s + lam)


def thousandths(x):
    return int(mp.nint(x * 1000))


def table(k, lam, rows):
    out = []
    for name in rows:
        s = sigmas(name, k, Q_HIGH)
        r = sum(1 for n in range(4) if s[n] >= lam)
        out.append((name, [fid(s[n], lam) for n in range(4)], ["---", "subject", "+direction", "+location", "+fine detail"][r]))
    return out


def gd(x):
    """Gudermannian function, the integral of 1/cosh from 0 to x"""
    return 2 * mp.atan(mp.tanh(x / 2))


def symbol(xi, k):
    return abs(mp.gamma(mp.mpc(k / 2, xi))) ** 2 / mp.gamma(k)


# ------------------------------------------------------------------ 1. the script against the paper, k = 3/2
title("1. THE TABLES OF SECTION 3 OF THE PAPER (k = 3/2), COMPUTED AGAIN")
print("two entries first:")
s = sigmas("2.66", K32, Q_HIGH)
print("  lambda = 0.1, L = 2.66: sigma_0, sigma_1, sigma_2 = %s, %s, %s (paper: 0.791, 0.132, 0.0155)"
      % tuple(mp.nstr(x, 6) for x in s[:3]))
print("     F_1 = %s (paper: .569)" % mp.nstr(fid(s[1], mp.mpf("0.1")), 8))
s = sigmas("10.0", K32, Q_HIGH)
print("  lambda = 0.5, L = 10.0: F_2 = %s (paper: .525)" % mp.nstr(fid(s[2], mp.mpf("0.5")), 8))
bad = 0
for (lam_name, L_name), printed in sorted(PAPER_32.items()):
    s = sigmas(L_name, K32, Q_HIGH)
    got = tuple(thousandths(fid(s[n], mp.mpf(lam_name))) for n in range(4))
    if got != printed:
        bad += 1
        print("  DIFFERENT: lambda %s, L %s: printed %s, computed %s" % (lam_name, L_name, printed, got))
print("all four tables: %d entries in %d rows, %d rows differ from the paper" % (4 * len(PAPER_32), len(PAPER_32), bad))
bad = 0
for L_name in ROWS:
    s = sigmas(L_name, K32, Q_HIGH)
    got = tuple(sum(1 for x in s if x >= mp.mpf(lam)) for lam in COUNT_LEVELS)
    if got != PAPER_32_COUNTS[L_name]:
        bad += 1
        print("  DIFFERENT: number of modes, L %s: printed %s, computed %s" % (L_name, PAPER_32_COUNTS[L_name], got))
print("numbers of modes (Section 3.6): %d entries, %d rows differ from the paper" % (6 * len(ROWS), bad))
print("so the script computes what the paper means, with L the printed number; the tables for k = 1 follow the same rule")

# ------------------------------------------------------------------ 2. accuracy
title("2. HOW ACCURATE THE EIGENVALUES ARE")
worst = mp.mpf(0)
for k in (ONE, K32):
    for L_name in ROWS:
        lo, hi = sigmas(L_name, k, Q_LOW), sigmas(L_name, k, Q_HIGH)
        worst = max(worst, max(abs(lo[n] - hi[n]) for n in range(8)))
print("largest difference between q = %d and q = %d nodes, sigma_0 to sigma_7, all L, both weights: %s"
      % (Q_LOW, Q_HIGH, mp.nstr(worst, 3)))
print("exact sums at weight 1 (Theorem B.1(c)): sum sigma_n = L/2 and sum sigma_n^2 = 2 log cosh(L/2)")
for L_name in ROWS:
    L = mp.mpf(L_name)
    s = sigmas(L_name, ONE, Q_HIGH)
    print("  L = %5s: sum - L/2 = %9s   sum of squares - 2 log cosh(L/2) = %9s"
          % (L_name, mp.nstr(mp.fsum(s) - L / 2, 3), mp.nstr(mp.fsum(x * x for x in s) - 2 * mp.log(mp.cosh(L / 2)), 3)))
print("the eigenvalue equation at L = 10.0, with another quadrature (tanh-sinh) and psi_n from %d nodes, at t = -L/7 and t = -0.93 L:" % Q_LOW)
L = mp.mpf("10.0")
sigma, t, w, psi = modes(L, ONE, Q_LOW, 4)
with mp.workdps(20):
    def psi_at(n, x):
        return mp.fsum(w[j] * kernel(x - t[j], ONE) * psi[n][j] for j in range(len(t))) / sigma[n]

    for n in range(4):
        res = mp.mpf(0)
        for x in (-L / 7, -L * mp.mpf("0.93")):
            integral = mp.quad(lambda s_: kernel(x - s_, ONE) * psi_at(n, s_), mp.linspace(-L, 0, 6), maxdegree=5)
            res = max(res, abs(integral - sigma[n] * psi_at(n, x)))
        print("  mode %d: sigma = %s, largest |T psi - sigma psi| = %s" % (n, mp.nstr(sigma[n], 18), mp.nstr(res, 3)), flush=True)

# ------------------------------------------------------------------ 3. the formulas of Theorem B.1
title("3. THE FORMULAS OF APPENDIX B (k = 1)")
print("kernel (2 cosh(u/2))^(-1) for the ratios 1, 14, 100 of the two ages: %s"
      % ", ".join(mp.nstr(kernel(mp.log(r), ONE), 4) for r in (1, 14, 100)))
print("the same at k = 3/2: %s" % ", ".join(mp.nstr(kernel(mp.log(r), K32), 4) for r in (1, 14, 100)))
print("Theorem B.1(a), the symbol: Fourier integral of the kernel, pi/cosh(pi xi), and |Gamma(1/2 + i xi)|^2")
for xi in (0, mp.mpf("0.5"), 1, 2):
    with mp.workdps(20):
        integral = 2 * mp.quad(lambda u: mp.cos(xi * u) * kernel(u, ONE), mp.linspace(0, 100, 21))
    closed = mp.pi / mp.cosh(mp.pi * xi)
    print("  xi = %3s: pi/cosh(pi xi) = %s, integral - this = %s, |Gamma|^2 - this = %s"
          % (mp.nstr(xi, 2), mp.nstr(closed, 15), mp.nstr(integral - closed, 2), mp.nstr(symbol(xi, ONE) - closed, 2)))
print("Theorem B.1(b), Cauchy's determinant of 1/(x_i + y_j) in exact fractions, x = 1/7, 1/3, 2, 9 and y = 1/5, 1, 4, 11:")
xs = [Fraction(1, 7), Fraction(1, 3), Fraction(2), Fraction(9)]
ys = [Fraction(1, 5), Fraction(1), Fraction(4), Fraction(11)]


def det(M):
    M = [row[:] for row in M]
    d = Fraction(1)
    for i in range(len(M)):
        p = next(r for r in range(i, len(M)) if M[r][i] != 0)
        if p != i:
            M[i], M[p] = M[p], M[i]
            d = -d
        d *= M[i][i]
        for r in range(i + 1, len(M)):
            f = M[r][i] / M[i][i]
            M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    return d


for size in (2, 3, 4):
    direct = det([[1 / (x + y) for y in ys[:size]] for x in xs[:size]])
    formula = Fraction(1)
    for i in range(size):
        for j in range(i + 1, size):
            formula *= (xs[j] - xs[i]) * (ys[j] - ys[i])
    for i in range(size):
        for j in range(size):
            formula /= xs[i] + ys[j]
    print("  %d points: determinant = %s, equal to the product formula: %s, positive: %s"
          % (size, direct, direct == formula, direct > 0))
print("Theorem B.1(c): sigma_n < pi, sigma_n grows with L, and sigma_n <= (e^L - 1)/2 * q^n with q = (e^L - 1)/(e^L + 3)")
previous = None
for L_name in ROWS:
    L = mp.mpf(L_name)
    s = sigmas(L_name, ONE, Q_HIGH)
    q = (mp.exp(L) - 1) / (mp.exp(L) + 3)
    holds = all(s[n] <= (mp.exp(L) - 1) / 2 * q ** n for n in range(12))
    grows = previous is None or all(s[n] > previous[n] for n in range(8))
    print("  L = %5s: sigma_0 = %s < pi: %s; larger than in the row before (n < 8): %s; bound holds (n < 12): %s"
          % (L_name, mp.nstr(s[0], 6), s[0] < mp.pi, grows, holds))
    print("             q = %s; computed ratios sigma_1/sigma_0 = %s, sigma_8/sigma_7 = %s"
          % (mp.nstr(q, 4), mp.nstr(s[1] / s[0], 3), mp.nstr(s[8] / s[7], 3)))
    previous = s
with mp.workdps(20):
    for L, q in ((20, 56), (40, 80)):
        print("  L = %d (20 digits, %d nodes): sigma_0 to sigma_3 = %s; the limit is pi = 3.14159"
              % (L, q, ", ".join(mp.nstr(x, 5) for x in sigmas(L, ONE, q)[:4])), flush=True)
print("Theorem B.1(d): T_PT 1 = gd((t-a)/2) + gd((b-t)/2) and T_K 1 = log(Y(y+eps)/(eps(y+Y)))/y, for L = 4.61 and Y = 1")
L = mp.mpf("4.61")
a, b, eps, Y = -L, mp.mpf(0), mp.exp(-L), ONE
for x in (a, a + L / 4, (a + b) / 2, b):
    closed = gd((x - a) / 2) + gd((b - x) / 2)
    y = mp.exp(x)
    closed_K = mp.log(Y * (y + eps) / (eps * (y + Y))) / y
    with mp.workdps(20):
        integral = mp.quad(lambda s_: kernel(x - s_, ONE), mp.linspace(a, b, 9))
        integral_K = mp.quad(lambda z: 1 / ((y + z) * z), mp.linspace(eps, Y, 9))
    print("  t = %7s: T_PT 1 = %s (integral - formula = %s);  T_K 1 = %s (integral - formula = %s)"
          % (mp.nstr(x, 5), mp.nstr(closed, 10), mp.nstr(integral - closed, 2), mp.nstr(closed_K, 10), mp.nstr(integral_K - closed_K, 2)))
print("     at the ends T_PT 1 is gd(L/2) = %s, at the midpoint 2 gd(L/4) = %s" % (mp.nstr(gd(L / 2), 10), mp.nstr(2 * gd(L / 4), 10)))
print("overlaps |<v_n, psi_n>| of the closed-form modes v_n of L_k with the modes psi_n, n = 0..4, L = log 100 (20 digits, 32 nodes):")
with mp.workdps(20):
    L = mp.log(100)
    for k in (ONE, K32):
        sigma, t, w, psi = modes(L, k, 32, 5)
        out = []
        for n in range(5):
            if n == 0:
                v = [mp.exp((k - 1) * (x + L) / 2) for x in t]
            else:
                v = [mp.cos(n * mp.pi * (x + L) / L) + (k - 1) * L / (2 * n * mp.pi) * mp.sin(n * mp.pi * (x + L) / L) for x in t]
            norm = mp.sqrt(mp.fsum(w[j] * v[j] ** 2 for j in range(len(t))))
            out.append(abs(mp.fsum(w[j] * v[j] * psi[n][j] for j in range(len(t)))) / norm)
        print("  k = %3s: %s" % (mp.nstr(k, 2), ", ".join(mp.nstr(x, 4) for x in out)), flush=True)
print("fidelity <T (T + lambda)^(-1) v, v> of the cosines v_0, v_1, v_2 at k = 1 and lambda = 0.1 (20 digits):")
with mp.workdps(20):
    lam = mp.mpf("0.1")
    for L, q in ((mp.mpf("2.66"), 32), (mp.mpf("4.61"), 32), (mp.mpf(10), 40), (mp.mpf(20), 56), (mp.mpf(40), 80)):
        t, w, A = matrix(L, ONE, q, shift=lam)
        out = []
        for n in range(3):
            vec = mp.matrix([mp.sqrt(w[j]) * mp.cos(n * mp.pi * (t[j] + L) / L) for j in range(q)])
            solved = mp.lu_solve(A, vec)                       # (T + lambda)^(-1) v
            out.append(1 - lam * mp.fsum(vec[j] * solved[j] for j in range(q)) / mp.fsum(x * x for x in vec))
        print("  L = %5s: %s" % (mp.nstr(L, 4), ", ".join(mp.nstr(x, 5) for x in out)), flush=True)
print("Proposition B.2(d): sigma_n(T_K) >= sigma_n(T_PT) for Y = 1, where T_K = D T_PT D with D = exp(-t/2) (20 digits, 40 nodes)")
with mp.workdps(20):
    for L_name in ("2.66", "6.91"):
        sK = sorted(mp.eigsy(matrix(L_name, ONE, 40, weight=lambda x: mp.exp(-x / 2))[2], eigvals_only=True), reverse=True)
        sPT = sigmas(L_name, ONE, 40)
        print("  L = %s: true for n < 8: %s; sigma_0, sigma_1 of T_K: %s, %s; of T_PT: %s, %s"
              % (L_name, all(sK[n] >= sPT[n] for n in range(8)), mp.nstr(sK[0], 5), mp.nstr(sK[1], 5),
                 mp.nstr(sPT[0], 5), mp.nstr(sPT[1], 5)), flush=True)

# ------------------------------------------------------------------ 4. the tables
title("4. THE TABLES FOR k = 1")
print("one row by hand, lambda = 0.1 and L = 2.66:")
s = sigmas("2.66", ONE, Q_HIGH)
print("  sigma_0, sigma_1, sigma_2 = %s, %s, %s;  F = %s, %s, %s"
      % (tuple(mp.nstr(x, 5) for x in s[:3]) + tuple(mp.nstr(fid(x, mp.mpf("0.1")), 5) for x in s[:3])))
margin = mp.mpf(1)
for lam_name, rows in LEVELS:
    print("\nlambda = %s" % lam_name)
    print("      L    e^L    F_0   F_1   F_2   F_3   resolved        with six decimals                     [the row of the paper for k = 3/2]")
    for name, F, word in table(ONE, mp.mpf(lam_name), rows):
        print("  %5s %6d   %s   %-13s   %s   [%s]" % (name, RATIO[name], "  ".join(".%03d" % thousandths(f) for f in F), word,
                                                      "  ".join("%.6f" % float(f) for f in F),
                                                      " ".join(".%03d" % x for x in PAPER_32[(lam_name, name)])))
        for f in F:
            margin = min(margin, abs(f * 1000 - mp.floor(f * 1000) - mp.mpf("0.5")) / 1000)
print("\nsmallest distance of an entry from a rounding boundary of the third decimal: %s" % mp.nstr(margin, 2))
print("\nnumber of n with sigma_n >= lambda for k = 1, and in brackets the number for k = 3/2 where it is different")
print("      L   lambda = " + "   ".join("%5s" % x for x in COUNT_LEVELS))
closest = mp.mpf(1)
for L_name in ROWS:
    s, s32 = sigmas(L_name, ONE, Q_HIGH), sigmas(L_name, K32, Q_HIGH)
    cells = []
    for lam in COUNT_LEVELS:
        c1 = sum(1 for x in s if x >= mp.mpf(lam))
        c32 = sum(1 for x in s32 if x >= mp.mpf(lam))
        cells.append("%d%s" % (c1, " [%d]" % c32 if c32 != c1 else "    "))
        closest = min(closest, min(abs(x - mp.mpf(lam)) / mp.mpf(lam) for x in s[:12]))
    print("  %5s            %s" % (L_name, "   ".join("%5s" % c for c in cells)))
print("smallest relative distance of a sigma_n from a level: %s" % mp.nstr(closest, 3))
print("\nfirst eigenvalues for k = 1, 25 digits")
for L_name in ROWS:
    print("  L = %5s: %s" % (L_name, "  ".join(mp.nstr(x, 25) for x in sigmas(L_name, ONE, Q_HIGH)[:4])))

# ------------------------------------------------------------------ 5. the two weights side by side
title("5. WEIGHT 1 AND WEIGHT 3/2 SIDE BY SIDE")
print("limit of every sigma_n for long histories: pi = %s at k = 1, Gamma(3/4)^2/Gamma(3/2) = %s at k = 3/2"
      % (mp.nstr(symbol(0, ONE), 6), mp.nstr(symbol(0, K32), 6)))
cross = mp.findroot(lambda x: symbol(x, ONE) - symbol(x, K32), mp.mpf("0.8"))
print("the two symbols are equal at xi = %s, where both are %s; below this xi the symbol of weight 1 is the larger one"
      % (mp.nstr(cross, 5), mp.nstr(symbol(cross, ONE), 5)))
print("sigma_0 to sigma_4:")
for L_name in ROWS:
    s1, s32 = sigmas(L_name, ONE, Q_HIGH), sigmas(L_name, K32, Q_HIGH)
    print("  L = %5s: k = 1:   %s\n             k = 3/2: %s"
          % (L_name, "  ".join("%.5f" % float(x) for x in s1[:5]), "  ".join("%.5f" % float(x) for x in s32[:5])))
print("the rows L in which sigma_n is larger at k = 1 than at k = 3/2 (then F_n is larger too, at every lambda):")
for n in range(4):
    larger = [L_name for L_name in ROWS if sigmas(L_name, ONE, Q_HIGH)[n] > sigmas(L_name, K32, Q_HIGH)[n]]
    print("  n = %d: %s" % (n, ", ".join(larger) if larger else "none"))
gain = [mp.mpf(thousandths(fid(sigmas(L_name, ONE, Q_HIGH)[0], mp.mpf(lam_name))) - PAPER_32[(lam_name, L_name)][0]) / 1000
        for lam_name, rows in LEVELS for L_name in rows]
print("F_0 at k = 1 minus F_0 at k = 3/2, in the 19 rows of the tables as printed: from %s to %s" % (mp.nstr(min(gain), 3), mp.nstr(max(gain), 3)))
print("mass of a doubling of y: log 2 = %s at k = 1; at k = 3/2 from 1/2 to 1: %s, from 1/200 to 1/100: %s"
      % (mp.nstr(mp.log(2), 4), mp.nstr(2 * (1 - mp.sqrt(mp.mpf(1) / 2)), 3), mp.nstr(2 * (mp.sqrt(mp.mpf(1) / 100) - mp.sqrt(mp.mpf(1) / 200)), 3)))
print("1/lambda_1, the constant of the ground-state bound: k = 1: L^2/pi^2; k = 3/2: 1/(1/16 + pi^2/L^2)")
for L_name in ("4.61", "10.0"):
    L = mp.mpf(L_name)
    print("  L = %5s: k = 1: %s, k = 3/2: %s" % (L_name, mp.nstr(L ** 2 / mp.pi ** 2, 4), mp.nstr(1 / (mp.mpf(1) / 16 + mp.pi ** 2 / L ** 2), 4)))
print("cost of one more mode in L on long histories, pi/xi with symbol(xi) = lambda:")
for lam in ("0.01", "0.1", "0.5", "1.0"):
    x1 = mp.acosh(mp.pi / mp.mpf(lam)) / mp.pi                      # pi/cosh(pi xi) = lambda
    x32 = mp.findroot(lambda x: symbol(x, K32) - mp.mpf(lam), mp.mpf("0.9"))
    print("  lambda = %4s: k = 1: %s = pi^2/arccosh(pi/lambda),  k = 3/2: %s" % (lam, mp.nstr(mp.pi / x1, 5), mp.nstr(mp.pi / x32, 5)))


def threshold(n, lam, k, guess):
    """the L at which sigma_n(L) = lam (15 digits, 28 nodes, secant method)"""
    return mp.findroot(lambda L: sigmas(L, k, 28)[n] - lam, (guess, guess + mp.mpf("0.05")), solver="secant", tol=mp.mpf(10) ** (-9))


print("lengths L at which sigma_n reaches lambda, so that mode n becomes resolved (15 digits, 28 nodes):")
with mp.workdps(15):
    for k, name, guesses in ((ONE, "1", (0.2, 2.3, 4.7, 7.1)), (K32, "3/2", (0.3, 2.4, 4.6, 6.8))):
        out = [threshold(n, mp.mpf("0.1"), k, mp.mpf(g)) for n, g in enumerate(guesses)]
        print("  k = %3s, lambda = 0.1, n = 0..3: %s" % (name, ", ".join(mp.nstr(x, 5) for x in out)), flush=True)
    for k, name, guess in ((ONE, "1", 7.6), (K32, "3/2", 10.3)):
        print("  k = %3s, lambda = 1.0, n = 1 (direction): %s" % (name, mp.nstr(threshold(1, ONE, k, mp.mpf(guess)), 4)), flush=True)
    for k, name, guess in ((ONE, "1", 2.1), (K32, "3/2", 3.8)):
        print("  k = %3s, lambda = 1.0, n = 0 (subject): %s" % (name, mp.nstr(threshold(0, ONE, k, mp.mpf(guess)), 4)), flush=True)

with open(os.path.join(HERE, "weight_one_symbols.csv"), "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["xi", "symbol_weight_1", "symbol_weight_3/2"])
    for i in range(0, 41):
        xi = mp.mpf(i) / 20
        out.writerow(["%.2f" % float(xi), "%.4f" % float(symbol(xi, ONE)), "%.4f" % float(symbol(xi, K32))])
print("\nwrote weight_one_symbols.csv")

# ------------------------------------------------------------------ 6. the tables as the paper prints them
title("6. THE TABLES OF APPENDIX B AS PRINTED IN THE PAPER")
PAPER = os.path.join(HERE, "..", "02-shadow-kv.tex")
WORDS = {"---": 0, "subject": 1, "subject only": 1, "+direction": 2, "+location": 3, "+fine detail": 4}
if not os.path.exists(PAPER):
    print("../02-shadow-kv.tex is not there, so this part is left out")
else:
    text = open(PAPER, encoding="utf-8").read()
    if "\\label{app:weightone}" not in text:
        print("the paper has no Appendix B, so this part is left out")
    else:
        lines = text.split("\\label{app:weightone}")[1].split("\n")
        level, entries, rows_read, wrong = None, 0, 0, 0
        for line in lines:
            line = line.strip()
            if line.startswith("% weight 1, lambda = "):
                level = line.split("= ")[1]
            elif line.startswith("% weight 1, number of modes"):
                level = "counts"
            elif line.startswith("\\end{tabular}"):
                level = None
            elif level and line[:1].isdigit() and line.endswith("\\\\"):
                cells = [c.strip() for c in line[:-2].split("&")]
                L_name = cells[0]
                s1, s32 = sigmas(L_name, ONE, Q_HIGH), sigmas(L_name, K32, Q_HIGH)
                rows_read += 1
                if level == "counts":
                    want = []
                    for lam in COUNT_LEVELS:
                        c1 = sum(1 for x in s1 if x >= mp.mpf(lam))
                        c32 = sum(1 for x in s32 if x >= mp.mpf(lam))
                        want.append("%d%s" % (c1, "$^*$" if c1 != c32 else ""))
                    got = cells[1:]
                else:
                    lam = mp.mpf(level)
                    r = sum(1 for n in range(4) if s1[n] >= lam)
                    want = ["%d" % RATIO[L_name]] + [".%03d" % thousandths(fid(s1[n], lam)) for n in range(4)] + [str(r)]
                    got = cells[1:6] + [str(WORDS.get(cells[6], -1))]
                entries += len(want)
                if got != want:
                    wrong += 1
                    print("  DIFFERENT: table %s, L = %s: printed %s, computed %s" % (level, L_name, got, want))
        print("%d rows with %d entries read from Appendix B, %d rows differ from the computed values" % (rows_read, entries, wrong))
        print("(a star in the last table marks a number that differs from the table for k = 3/2; the stars are checked too)")
