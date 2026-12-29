"""Made-up heads with a known decay, measured in the old way (all queries) and in the new way (fixed queries), and made-up models made of such heads.
usage: check.py OUT.json"""
import json, sys
import numpy as np
from analyze import FORMS, LX, classes, fit, rms

N, R = 1024, 512; I = np.arange(N)[:, None]; D = np.maximum(I - np.arange(N)[None], 0).astype(float); MASK = np.triu(np.ones((N, N), bool), 1)
F4 = ('recency', 'power', 'exponential', 'two')


def attention(score):
    s = score.copy(); s[MASK] = -np.inf; a = np.exp(s - s.max(1, keepdims=True)); return a / a.sum(1, keepdims=True)


def profile(a, rows):
    if rows == 'all': return np.concatenate([[0], [np.diagonal(a, -d)[1:].mean() for d in range(1, 512)]])
    i = np.arange(R, N); return np.concatenate([[0], [a[i, i - d].mean() for d in range(1, 512)]])


SHAPES = dict(uniform=lambda a: 0 * D, recency=lambda a: -1.5 * np.logaddexp(a * D / 2, -a * D / 2), exponential=lambda a: -a * D, power=lambda a: -a * np.log(D + 1))
r = np.random.default_rng(1); out = dict(heads=[], models=[])
for shape, a in (('uniform', 0), ('recency', .01), ('recency', .05), ('recency', .2), ('exponential', .02), ('exponential', .1), ('power', 1.), ('power', 1.5)):
    for noise in (0., 1.):
        A = [attention(SHAPES[shape](a) + noise * r.normal(size=(N, N))) for _ in range(4 if noise else 1)]; o = dict(shape=shape, rate=a, noise=noise)
        for rows in ('all', 'fixed'):
            y, z = (np.log(classes(np.mean([profile(x, rows) for x in A[h::2] or A], 0))) for h in (0, 1)); e = {f: round(rms(fit(f, y)[0] - z), 3) for f in F4}
            o[rows] = dict(best=min(e, key=e.get) if np.ptp(z) > .2 else 'flat', errors=e, falls_by=round(float(np.exp(z[0] - z[-1])), 2), slope=round(float(-np.polyfit(LX, z, 1)[0]), 2))
        out['heads'].append(o); print(shape, a, noise, '| all:', o['all']['best'], o['all']['falls_by'], '| fixed:', o['fixed']['best'], o['fixed']['falls_by'], flush=True)
for name, t in (('rates spread by dt/t', np.geomspace(1 / 1024, 2, 144)), ('rates spread by dt', np.linspace(1 / 1024, 2, 144)), ('one rate', np.full(144, .05)), ('rates spread by t^(1/2) dt/t', np.linspace(1024 ** -.5, 2 ** .5, 144) ** 2)):
    d = np.arange(512.); w = np.exp(-t[:, None] * d); K = np.log(classes((w * ((1 - np.exp(-t)) / (1 - np.exp(-t * R)))[:, None]).mean(0))); K = np.maximum(K, K.max() - 40); e = {f: round(rms(fit(f, K)[0] - K), 3) for f in ('line',) + F4}
    out['models'].append(dict(heads=name, slope=round(float(-np.polyfit(LX, K, 1)[0]), 2), errors=e)); print(name, out['models'][-1]['slope'], e, flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
