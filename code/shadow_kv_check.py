"""Algorithm 1 of the paper Shadow KV, and the numbers that the paper prints about it.

Run:   python3 shadow_kv_check.py            (numpy only, about 20 seconds)
Out:   the text on the screen (kept in shadow_kv_check.txt) and loss_against_r.csv (the figure).

Axis:  y = exp(-alpha * age), now is y = 1, t = log y <= 0.
Modes: psi_n are the eigenfunctions of the convolution by (2 cosh((t-s)/2))^(-k) on L2([-L,0], dt).
       As functions of y they carry the factor y^(-(k-1)/2), so that they are orthonormal for y^(k-2) dy.
       Hence the mass of the interval [a,b] of log y in mode n is int_a^b exp((k-1)t/2) psi_n(t) dt.
All vectors here are synthetic.  No language model is used.
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
K = 1.5
HALF_LIFE = 30.0                       # days
ALPHA = np.log(2) / HALF_LIFE
EPS = 0.01
RNG = np.random.default_rng(20261225)
np.set_printoptions(precision=4, suppress=True, linewidth=120)


# ------------------------------------------------------------------ the algorithm
class Modes:
    """Eigenvalues sigma_n and eigenfunctions psi_n on [-L,0], by Gauss quadrature with q nodes."""

    def __init__(self, L, k=K, q=120):
        x, w = np.polynomial.legendre.leggauss(q)
        self.L, self.k = L, k
        self.t, self.w = (x - 1) * L / 2, w * L / 2
        kernel = (2 * np.cosh((self.t[:, None] - self.t[None, :]) / 2)) ** (-k)
        root = np.sqrt(self.w)
        ev, U = np.linalg.eigh(root[:, None] * kernel * root[None, :])
        order = np.argsort(ev)[::-1]
        self.sigma, self.nodes = ev[order], U[:, order] / root[:, None]
        self.nodes *= np.where(self.nodes[-1] < 0, -1, 1)          # positive at the recent end

    def psi(self, n, t):
        t = np.atleast_1d(t)
        kernel = (2 * np.cosh((t[:, None] - self.t[None, :]) / 2)) ** (-self.k)
        return kernel @ (self.w * self.nodes[:, n]) / self.sigma[n]


GX, GW = np.polynomial.legendre.leggauss(16)


def masses(f, edges, k=K):
    """int exp((k-1)t/2) f(t) dt over each interval between neighbouring edges"""
    a, b = edges[:-1], edges[1:]
    x = a[:, None] + (b - a)[:, None] * (GX + 1) / 2
    val = np.exp((k - 1) * x / 2) * f(x.ravel()).reshape(x.shape)
    return (val @ GW) * (b - a) / 2


def new_session(ages, first, X, ref, lam, eps=EPS, k=K):
    """Lines 7 to 11.  ages: days since the end of each session, oldest first;
    first: days since the start of the oldest session; X: one mean vector for each session."""
    t = np.maximum(-ALPHA * np.concatenate([[first], ages]), np.log(eps))
    M = Modes(-t[0], k)
    r = int(np.sum(M.sigma >= lam))
    m = np.array([masses(lambda u: M.psi(n, u), t, k) for n in range(r)]).reshape(r, len(ages))
    Z = X - ref
    c = m @ Z
    F = M.sigma[:r] / (M.sigma[:r] + lam)
    return M, m, Z, c, F


def decode(m, Z, c, F, lines):
    """Line 12.  a[n,s] = m[n,s] <Z_s, u_n> adds up to |c_n|.  Mode n gets a share of the lines like F_n."""
    a = np.array([m[n] * (Z @ (c[n] / np.linalg.norm(c[n]))) for n in range(len(c))])
    share = np.round(lines * F / F.sum()).astype(int)
    picks = [list(np.argsort(a[n])[::-1][:share[n]]) for n in range(len(c))]
    return a, picks


def head(s):
    print("\n" + s + "\n" + "-" * len(s))


# ------------------------------------------------------------------ 1
def small_example():
    head("1. THE EXAMPLE OF THE PAPER: four sessions, half-life 30 days, lambda = 0.1")
    X = np.array([[1, -1], [1, -1], [1, 1], [1, 1]], float)
    for now in (0, 30):
        ages = np.array([90, 60, 30, 0.0]) + now
        M, m, Z, c, F = new_session(ages, 120 + now, X, 0, 0.1)
        print(f"{now} days later: y =", np.exp(-ALPHA * np.concatenate([[120 + now], ages])),
              f" L = {M.L:.3f}  sigma =", M.sigma[:3], " r =", len(c), " F =", F)
        print("  masses m[n,s]:\n", m)
        print("  c (before the filter):\n", c)
        a, _ = decode(m, Z, c, F, 4)
        print("  contributions a[n,s]:\n", a, " sums", a.sum(1))
        print("  four lines of text, sessions chosen for each mode:", [[int(s) + 1 for s in p] for p in decode(m, Z, c, F, 4)[1]])


# ------------------------------------------------------------------ 2
def exact_projection():
    head("2. THE SUM OVER SESSIONS IS THE PROJECTION OF THE STEP FUNCTION")
    ages = np.sort(RNG.uniform(0, 150, 60))[::-1]
    X = RNG.normal(size=(60, 32))
    M, m, Z, c, F = new_session(ages, ages[0] + 2, X, 0, 0.1)
    edges = -ALPHA * np.concatenate([[ages[0] + 2], ages])
    for n in range(len(c)):
        ref = np.zeros(32)
        for a, b, h in zip(edges[:-1], edges[1:], X):       # midpoint rule with 4000 points
            u = a + (b - a) * (np.arange(4000) + 0.5) / 4000
            ref += h * np.mean(np.exp((K - 1) * u / 2) * M.psi(n, u)) * (b - a)
        print(f"  mode {n}: relative difference from the midpoint rule with 4000 points for each session"
              f" {np.linalg.norm(c[n] - ref) / np.linalg.norm(ref):.1e}")


# ------------------------------------------------------------------ 3
def stored_sums():
    head("3. STORED SUMS GO OUT OF DATE")
    M = Modes(np.log(1 / EPS))
    ages = np.sort(RNG.uniform(0, 150, 60))[::-1]
    X = RNG.normal(size=(60, 32))
    full = np.concatenate([[ages[0] + 2], ages])
    proj = lambda shift, n: masses(lambda u: M.psi(n, u), -ALPHA * (full + shift)) @ X
    print("  relative error if the sums over psi_n of today are used again later, modes 0, 1, 2")
    for shift in (1, 7, 30):
        print(f"  after {shift:2d} days:", " ".join(
            f"{np.linalg.norm(proj(0, n) - proj(shift, n)) / np.linalg.norm(proj(shift, n)):.3f}" for n in range(3)))

    print("  the exact rule for the closed-form modes v_n, 50 steps of one day")
    L = np.log(1 / EPS)
    b = (K - 1) / 2

    def trig(n, shift, H=X, f=full):
        """C_n + i S_n in closed form: int exp((k-1)t/2 + i w (t+L)) dt over each interval"""
        z = b + 1j * n * np.pi / L
        e = -ALPHA * (f + shift)
        return ((np.exp(z * e[1:]) - np.exp(z * e[:-1])) / z * np.exp(1j * n * np.pi)) @ H

    f = full * 0.6                                   # everything stays inside the window of 199 days
    out = []
    for n in range(1, 5):
        G, w = trig(n, 0, f=f), n * np.pi / L
        for _ in range(50):
            G = np.exp(-(b + 1j * w) * ALPHA) * G    # scale by exp(-(k-1)s/2), rotate by w s
        now = trig(n, 50, f=f)
        v = lambda g: g.real + b / w * g.imag        # coefficient on v_n, up to its norm
        out.append(np.linalg.norm(v(G) - v(now)) / np.linalg.norm(v(now)))
    print("  relative error for v_1 to v_4:", " ".join(f"{e:.1e}" for e in out))


# ------------------------------------------------------------------ 4
def one_vector():
    head("4. ONE MEAN VECTOR FOR A SESSION, AGAINST ALL ITS TOKENS")
    M = Modes(np.log(1 / EPS))
    T, d = 2000, 32
    x = (np.arange(T) + 0.5) / T
    for D, name in ((1 / 24, "1 hour"), (1.0, "1 day"), (7.0, "7 days"), (30.0, "30 days")):
        tokens = (2 * x - 1)[:, None] * RNG.normal(size=(1, d)) + RNG.normal(size=(1, d)) + 0.5 * RNG.normal(size=(T, d))
        t = -ALPHA * (20 + D * (1 - x))
        err = []
        for n in range(3):
            exact = (np.exp((K - 1) * t / 2) * M.psi(n, t) * ALPHA * D / T) @ tokens
            mass = masses(lambda u: M.psi(n, u), -ALPHA * np.array([20 + D, 20.0]))[0]
            err.append(np.linalg.norm(mass * tokens.mean(0) - exact) / np.linalg.norm(exact))
        print(f"  session of {name:7s} (length {ALPHA * D:.4f} in log y): relative error of c_0, c_1, c_2",
              " ".join(f"{e:.1e}" for e in err))


# ------------------------------------------------------------------ 5
def two_weights():
    head("5. MASS y^(k-1) AGAINST PETERSSON WEIGHT y^(2-k), 15 WEEKLY SESSIONS")
    e = -ALPHA * 7.0 * np.arange(15, -1, -1)
    y = np.exp(e[1:])
    for k in (1.25, 1.5, 1.75, 2.0):
        mass = (np.exp((k - 1) * e[1:]) - np.exp((k - 1) * e[:-1])) / (k - 1)
        q = mass / y ** (2 - k)
        print(f"  k = {k}: oldest session over newest session, mass {mass[0] / mass[-1]:.4f},"
              f" Petersson weight {(y[0] / y[-1]) ** (2 - k):.4f}, quotient {q[0] / q[-1]:.4f}")


# ------------------------------------------------------------------ 6
def loss_against_r():
    head("6. SHARE OF THE SQUARED NORM THAT IS LOST, r = 1..8 (L = log 100, daily sessions, lambda = 0.1)")
    M, lam = Modes(np.log(1 / EPS)), 0.1
    L = M.L
    days = np.arange(int(L / ALPHA), -1, -1.0)
    edges = np.concatenate([[-L], np.maximum(-ALPHA * days, -L)])
    ages = days
    signals = {"flat": np.ones_like(ages), "slope": 2 * edges[1:] / L + 1,
               "episode": ((ages >= 27) & (ages < 34)).astype(float)}
    F = M.sigma[:8] / (M.sigma[:8] + lam)
    norm = np.diff(np.exp((K - 1) * edges)) / (K - 1)
    m = np.array([masses(lambda u: M.psi(n, u), edges) for n in range(8)])
    rows = []
    for name, h in signals.items():
        total, c2 = norm @ h ** 2, (m @ h) ** 2
        plain = [1 - c2[:r].sum() / total for r in range(1, 9)]
        filt = [1 - ((2 * F - F ** 2) * c2)[:r].sum() / total for r in range(1, 9)]
        print(f"  {name:8s} projection only", " ".join(f"{v:.4f}" for v in plain))
        print(f"  {'':8s} with filter F_n  ", " ".join(f"{v:.4f}" for v in filt))
        rows += [(name, r, plain[r - 1], filt[r - 1]) for r in range(1, 9)]
    with open(os.path.join(HERE, "loss_against_r.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signal", "r", "loss_projection_only", "loss_with_filter"])
        w.writerows(rows)


# ------------------------------------------------------------------ 7
def number_of_modes():
    head("7. r = NUMBER OF MODES WITH sigma_n >= lambda")
    lams = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
    print("     L  " + "".join(f"{l:>7}" for l in lams) + "     sigma_0 .. sigma_3")
    for L in (0.69, 1.50, 2.66, 4.605, 6.91, 10.0):
        s = Modes(L).sigma
        print(f"  {L:5.2f} " + "".join(f"{int(np.sum(s >= l)):7d}" for l in lams) + "     ", s[:4])


# ------------------------------------------------------------------ 8
def synthetic_history():
    head("8. THE WHOLE ALGORITHM ON 150 SYNTHETIC DAILY SESSIONS, d = 256, lambda = 0.1, 10 LINES OF TEXT")
    d, N = 256, 150
    common, person, A, B, ep = np.linalg.qr(RNG.normal(size=(d, 5)))[0].T
    ages = np.arange(N, 0, -1.0)
    s = np.arange(N)
    has_person, in_A, is_ep = s % 3 == 0, ages > 60, ages == 9
    X = 6 * common + 2 * has_person[:, None] * person + 1.5 * in_A[:, None] * A + 1.5 * ~in_A[:, None] * B \
        + 3 * is_ep[:, None] * ep + 0.175 * RNG.normal(size=(N, d))
    print("  every session holds a vector common to all texts (length 6) and noise (length 2.8);\n"
          "  every third session a topic P (2); project A up to 61 days ago, project B since then (1.5);\n"
          "  the session of 9 days ago one episode E (3)")
    for name, ref in (("common vector left in", 0 * common), ("common vector subtracted", 6 * common)):
        M, m, Z, c, F = new_session(ages, N + 1, X, ref, 0.1)
        a, picks = decode(m, Z, c, F, 10)
        print(f"  {name}: r = {len(c)}, F =", F)
        for n in range(len(c)):
            u = c[n] / np.linalg.norm(c[n])
            print(f"    mode {n}: cosine with common, P, A, B, E:",
                  " ".join(f"{u @ v:+.2f}" for v in (common, person, A, B, ep)),
                  "  lines:", ", ".join(f"{ages[i]:.0f}d {'P+' if has_person[i] else ''}{'A' if in_A[i] else 'B'}"
                                        f"{'+E' if is_ep[i] else ''}" for i in picks[n]))


# ------------------------------------------------------------------ 9
def cost():
    head("9. STORAGE AND COST")
    d, layers, T, kv = 8192, 80, 131072, 8 * 128
    cache = 2 * T * kv * layers
    print(f"  70B model, hidden size {d}, {layers} layers, 8 KV heads of dimension 128")
    print(f"  one mean vector, one layer : {d} numbers, {4 * d / 1024:.0f} KB at 32 bits;  200 sessions {200 * 4 * d / 1e6:.1f} MB")
    print(f"  one mean vector, all layers: {d * layers} numbers, {4 * d * layers / 1e6:.2f} MB at 32 bits")
    print(f"  KV cache of {T} tokens   : {cache:.4g} numbers, {2 * cache / 1e9:.1f} GB at 16 bits;"
          f"  quotient at equal precision {cache / (d * layers):.0f}")
    ref = Modes(np.log(1 / EPS), q=400).sigma[:5]
    small = Modes(np.log(1 / EPS), q=60).sigma[:5]
    print(f"  the modes need a symmetric matrix of size 60: sigma_0..sigma_4 differ from those of size 400 by at most"
          f" {np.max(np.abs(small - ref)):.0e}")


# ------------------------------------------------------------------ 10
def weight_from_decay():
    head("10. THE WEIGHT k CANNOT BE READ OFF FROM THE DECAY WITH THE DISTANCE, distances 1..255")
    delta = np.arange(1, 256)
    kernel = lambda k, alpha: np.exp(-k * np.logaddexp(alpha * delta / 2, -alpha * delta / 2))
    for hl in (8, 16, 32, 64):
        target, out = kernel(1.5, np.log(2) / hl), []
        for k in (1.0, 2.0, 3.0):
            best = 0
            for alpha in np.log(2) / hl * np.linspace(0.3, 2.5, 2201):
                g = kernel(k, alpha)
                best = max(best, 1 - np.sum((target - g * (g @ target) / (g @ g)) ** 2) / np.sum((target - target.mean()) ** 2))
            out.append(best)
        print(f"  kernel of weight 3/2, half-life {hl:2d} tokens: R2 of the best fit C (2 cosh(alpha d/2))^(-k), k = 1, 2, 3:",
              " ".join(f"{b:.5f}" for b in out))


if __name__ == "__main__":
    for step in (small_example, exact_projection, stored_sums, one_vector, two_weights, loss_against_r,
                 number_of_modes, synthetic_history, cost, weight_from_decay):
        step()
