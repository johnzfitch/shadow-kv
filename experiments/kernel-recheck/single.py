"""The form of the hypothesis in single heads, and what the measured spread of the heads gives. Not part of the rule.
usage: single.py RUNS OUT.json CONDITION MODEL[,MODEL...]        heads: first 50 texts, fitted on the even ones, compared on the odd ones, as in analyze.py
1. C (d + d0)^(-k) + b takes the place of the power law among the four forms, with its own k, d0 and b in every head, and once with k = 1 held.
2. Every head is replaced by an exponential head with the same total weight and the same mean of log d. What is the exponent of their sum?
3. The stretched exponential C exp(-a d^s) for the sum of the heads, with s allowed to go to 0, where it is the straight line."""
import glob, json, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq, least_squares
from analyze import LX, classes, fit, profiles, rms
from weight import held


def one(a):
    y, z = a; r = {f: rms(fit(f, y)[0] - z) for f in ('recency', 'exponential', 'two')}; q, t = fit('age', y); r['age'] = rms(q - z); r['age, k = 1'] = rms(held(y, 1)[0] - z)
    return r, float(np.exp(t[1]))


def exponential_heads(P):
    d = np.arange(1, 512); l = np.log(d); M = P.sum(1); mu = (P * l).sum(1) / M
    def head(t): e = np.exp(-t * (d - 1.)); return e / e.sum()
    g = lambda t, m: (head(t) * l).sum() - m; Q = np.array([w * head(0. if g(0., m) <= 0 else brentq(g, 0., 50., args=(m,)) if g(50., m) < 0 else 50.) for w, m in zip(M, mu)])
    return -np.polyfit(LX, np.log(classes(np.pad(Q.mean(0), (1, 0)))), 1)[0]


def stretched(a, b):
    """a power d^s with s down to exp(-12)"""
    g = lambda t: t[0] - np.exp(t[1]) * np.expm1(np.exp(t[2]) * LX) / np.exp(t[2]); H = [least_squares(lambda t: g(t) - a, [a[0], r, s], bounds=([-60, -14, -12], [30, 6, 1.5]), x_scale='jac', max_nfev=800) for r in (-2, 0) for s in (-6, -2, 0)]
    h = min(H, key=lambda h: h.cost); return round(rms(g(h.x) - b), 4), round(float(np.exp(h.x[2])), 4)


if __name__ == '__main__':
    runs, out, c, models = sys.argv[1:5]; R = {}
    with Pool(4) as pool:
        for m in models.split(','):
            d = f'{runs}/{m}'; a, b = (np.log(np.maximum(profiles(d, c, 'raw', h, 50)[0].reshape(-1, len(LX)), 1e-20)) for h in (0, 1)); r = pool.map(one, zip(a, b), chunksize=4); k = np.array([x[1] for x in r])
            e = {f: np.array([x[0][f] for x in r]) for f in r[0][0]}; three = np.minimum(np.minimum(e['recency'], e['exponential']), e['two']); best = e['age'] < three
            F = sorted(glob.glob(f'{d}/{c}_???.npz')); P = np.mean([np.load(f)['raw'].astype('f8') for f in F], 0).reshape(-1, 512)[:, 1:]; A, B = (np.log(profiles(d, c, 'raw', h)[0].mean((0, 1))) for h in (0, 1)); s = stretched(A, B)
            R[m] = dict(heads=len(k), best_of_four_free=int(best.sum()), best_of_four_free_and_k_in_band=int((best & (k >= .85) & (k <= 1.15)).sum()), best_of_four_k1=int((e['age, k = 1'] < three).sum()),
                        k_quantiles_where_best=np.round(np.quantile(k[best], [.1, .25, .5, .75, .9]), 2).tolist(), exponent_of_exponential_heads=round(float(exponential_heads(P)), 3), stretched_error=s[0], stretched_s=s[1], k=np.round(k, 3).tolist(),
                        errors={f: np.round(v, 4).tolist() for f, v in e.items()})
            print(m, {x: v for x, v in R[m].items() if x not in ('k', 'errors')}, flush=True)
    json.dump(R, open(out, 'w'))
