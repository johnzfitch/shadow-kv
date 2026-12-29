"""The weight of the sum when an offset and a floor are free: the error of C (d + d0)^(-k) + b with k held at several values and with k free.
usage: weight.py RUNS OUT.json CONDITION MODEL[,MODEL...]        fitted in log K on the even texts, compared on the odd texts, as in analyze.py"""
import json, sys
import numpy as np
from scipy.optimize import least_squares
from analyze import FORMS, X, fit, profiles, rms


def held(y, k):
    """the best fit with the exponent k; parameters log C, log b, log d0"""
    g = lambda t: FORMS['age'][0]([t[0], np.log(k), t[1], t[2]]); best = None
    for f in (-4, -14):
        for q in (-3, 0, 2):
            h = least_squares(lambda t: g(t) - y, [y[0], y[0] + f, q], bounds=([-60, -60, -14], [30, 30, 6]), x_scale='jac', max_nfev=600)
            if best is None or h.cost < best.cost: best = h
    return g(best.x), best.x


if __name__ == '__main__':
    runs, out, c, models = sys.argv[1:5]; R = {}
    for m in models.split(','):
        a, b = (np.log(profiles(f'{runs}/{m}', c, 'raw', h)[0].mean((0, 1))) for h in (0, 1)); q, t = fit('age', a)
        R[m] = dict(free=dict(k=round(float(np.exp(t[1])), 3), offset=round(float(np.exp(t[3])), 2), error=round(rms(q - b), 4)))
        for k in (1, 1.25, 1.5, 2): q, t = held(a, k); R[m][f'k={k}'] = dict(offset=round(float(np.exp(t[2])), 2), error=round(rms(q - b), 4))
        print(m, R[m])
    json.dump(R, open(out, 'w'), indent=1)
