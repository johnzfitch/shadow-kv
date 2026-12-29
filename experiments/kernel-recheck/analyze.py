"""Reads what measure.py saved and answers the questions of DESIGN.md.
usage: analyze.py DATADIR OUT.json CONDITION[,CONDITION...] [--heads]       e.g. analyze.py /data/gpt2 results/gpt2.json text,shuffled,untrained"""
import glob, json, os, sys
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares

E = np.unique(np.round(np.geomspace(1, 512, 28)).astype(int)); LO, HI = E[:-1], E[1:]                       # classes of distances 1..511, equally wide in log d
X = np.array([np.exp(np.log(np.arange(a, b)).mean()) for a, b in zip(LO, HI)]); LX = np.log(X)
cosh = lambda z: np.logaddexp(z, -z) - np.log(2)
# parameters: log C, then the log of each rate or exponent, then log b. Everything is fitted in log K.
FORMS = dict(
    line=(lambda t: t[0] - t[1] * LX, [[0, 1]]),
    age=(lambda t: np.logaddexp(t[0] - np.exp(t[1]) * np.log((X + np.exp(t[3])) / (1 + np.exp(t[3]))), t[2]), [[0, r, f, q] for r in (-.7, 0, 1) for f in (-4, -14) for q in (-3, 1)]),
    recency=(lambda t: np.logaddexp(t[0] - 1.5 * cosh(np.exp(t[1]) * X / 2), t[2]), [[0, r, f] for r in (-6, -4, -2, 0) for f in (-3, -12)]),
    power=(lambda t: np.logaddexp(t[0] - np.exp(t[1]) * LX, t[2]), [[0, r, f] for r in (-1, 0, 1) for f in (-4, -14)]),
    exponential=(lambda t: np.logaddexp(t[0] - np.exp(t[1]) * X, t[2]), [[0, r, f] for r in (-6, -4, -2, 0) for f in (-3, -14)]),
    two=(lambda t: np.logaddexp(t[0] - np.exp(t[1]) * X, t[2] - np.exp(t[3]) * X), [[0, r, -2, r - q] for r in (-3, -1, 0) for q in (2, 4)]),
    stretched=(lambda t: t[0] - np.exp(t[1]) * (X ** np.exp(t[2]) - 1), [[0, r, s] for r in (-3, -1, 0) for s in (-1.5, -.5, 0)]))


def classes(p): return np.stack([p[..., a:b].mean(-1) for a, b in zip(LO, HI)], -1)


def fit(form, y):
    """least squares in log K; returns the fitted curve and the parameters"""
    g, S = FORMS[form]; best = None
    for s in S:
        s = np.array(s, float); s[0] += y[0]
        if form in ('age', 'recency', 'power', 'exponential', 'two'): s[2] += y[0]
        n = len(s); lo, hi = np.full(n, -60.), np.full(n, 30.)
        if form not in ('line',): lo[1], hi[1] = -14, 4
        if form in ('age', 'two'): lo[3], hi[3] = -14, 6
        if form == 'stretched': lo[2], hi[2] = -4, 1.5
        h = least_squares(lambda t: np.nan_to_num(g(t) - y, nan=99, posinf=99, neginf=-99), np.clip(s, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale='jac', max_nfev=400)
        if best is None or h.cost < best.cost: best = h
    return g(best.x), best.x


def profiles(d, c, k, half=None, most=None):
    F = sorted(glob.glob(f'{d}/{c}_???.npz'))[:most]; F = F if half is None else F[half::2]
    return classes(np.mean([np.load(f)[k].astype('f8') for f in F], 0)), len(F)


rms = lambda e: float(np.sqrt(np.mean(np.square(e))))


def total(d, c, k):
    """the sum over all heads"""
    (a, n), (b, m) = (profiles(d, c, k, h) for h in (0, 1)); a, b = (np.log(p.mean((0, 1))) for p in (a, b)); s, y0 = np.polyfit(LX, (a + b) / 2, 1); r = {}
    for f in FORMS: q, t = fit(f, a); r[f] = dict(error=round(rms(q - b), 4), parameters=np.round(t, 4).tolist())
    y = np.exp((a + b) / 2)
    return dict(texts=n + m, exponent=round(-float(s), 3), deviation=round(rms((a + b) / 2 - y0 - s * LX), 3), noise=round(rms(a - b), 4), forms=r, distance=np.round(X, 2).tolist(), profile=y.tolist(),
                distance_times_profile_relative=np.round(X * y / (X * y).mean(), 3).tolist())


def interval(d, c, k, draws=1000):
    """95 % interval of the exponent of the straight line, over random choices of the texts"""
    P = np.stack([classes(np.load(f)[k].astype('f8').mean((0, 1))) for f in sorted(glob.glob(f'{d}/{c}_???.npz'))]); r = np.random.default_rng(1); w = (LX - LX.mean()) / ((LX - LX.mean()) ** 2).sum()
    return np.round(np.quantile([-w @ np.log(P[r.integers(0, len(P), len(P))].mean(0)) for _ in range(draws)], [.025, .975]), 3).tolist()


def scales(d, c, k):
    """where the heads look: spread of log d within the heads and between them"""
    F = sorted(glob.glob(f'{d}/{c}_???.npz')); P = np.mean([np.load(f)[k].astype('f8') for f in F], 0).reshape(-1, 512)[:, 1:]; l = np.log(np.arange(1, 512)); M = P.sum(1); W = M / M.sum()
    q = P / M[:, None]; mu = (q * l).sum(1); v = (q * (l - mu[:, None]) ** 2).sum(1); g = np.exp(mu); o = 2. ** np.arange(10); r = np.random.default_rng(0); n = len(P)
    half = [-np.polyfit(LX, np.log(classes(np.pad(P[r.permutation(n)[:n // 2]].mean(0), (1, 0)))), 1)[0] for _ in range(200)]; H = np.load(F[0])['raw'].shape[1]
    lay = [round(float(-np.polyfit(LX, np.log(classes(np.pad(P[i:i + H].mean(0), (1, 0)))), 1)[0]), 2) for i in range(0, n, H)]
    return dict(within=round(float((W * v).sum()), 3), between=round(float((W * (mu - (W * mu).sum()) ** 2).sum()), 3), heads_by_octave_of_their_mean_distance=np.histogram(g, o)[0].tolist(),
                exponent_of_half_the_heads=np.round(np.quantile(half, [.025, .5, .975]), 2).tolist(), exponent_by_layer=lay)


def one(a):
    y, z = a; r = {f: fit(f, y) for f in FORMS if f != 'age'}; return {f: (rms(q - z), t.tolist()) for f, (q, t) in r.items()}


def heads(d, c, k, pool, most=None):
    """every head alone: fitted on one half of the texts, compared on the other"""
    a, b = (np.log(np.maximum(profiles(d, c, k, h, most)[0].reshape(-1, len(X)), 1e-20)) for h in (0, 1)); R = pool.map(one, zip(a, b), chunksize=4); F = [f for f in FORMS if f != 'age']
    e = np.array([[r[f][0] for f in F] for r in R]); four = [F.index(f) for f in ('recency', 'power', 'exponential', 'two')]; ex = np.exp([r['power'][1][1] for r in R]); r2 = 1 - e[:, F.index('power')] ** 2 / b.var(1); i = e[:, four].argmin(1)
    slope = np.array([-np.polyfit(LX, y, 1)[0] for y in (a + b) / 2]); band = (ex >= 1.2) & (ex <= 1.8) & (r2 >= .5)
    return dict(best_of_four={f: int((i == j).sum()) for j, f in enumerate(('recency', 'power', 'exponential', 'two'))}, best={f: int((e.argmin(1) == j).sum()) for j, f in enumerate(F)},
                median_error={f: round(float(np.median(e[:, j])), 3) for j, f in enumerate(F)}, exponent_quartiles=np.round(np.quantile(ex, [0, .25, .5, .75, 1]), 2).tolist(), in_band=int(band.sum()),
                straight_slope_quantiles=np.round(np.quantile(slope, [.05, .25, .5, .75, .95]), 2).tolist(), heads=len(e), errors=np.round(e, 4).tolist(), exponents=np.round(ex, 3).tolist())


if __name__ == '__main__':
    d, out, cs = sys.argv[1:4]; R = {}
    with Pool(4) as pool:
        for c in cs.split(','):
            R[c] = {k: dict(total(d, c, k), exponent_interval=interval(d, c, k), **scales(d, c, k)) for k in ('raw', 'val')}
            for k in ('raw', 'val'): print(os.path.basename(d.rstrip('/')), c, k, 'exponent', R[c][k]['exponent'], R[c][k]['exponent_interval'], 'deviation', R[c][k]['deviation'], {f: v['error'] for f, v in R[c][k]['forms'].items()}, 'within', R[c][k]['within'], 'between', R[c][k]['between'], flush=True)
            if '--heads' in sys.argv:
                R[c]['heads'] = heads(d, c, 'raw', pool, 50 if c != 'untrained' else None); print('   heads', {a: b for a, b in R[c]['heads'].items() if a not in ('errors', 'exponents')}, flush=True)
    json.dump(R, open(out, 'w'))
