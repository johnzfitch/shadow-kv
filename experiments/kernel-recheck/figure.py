"""Writes the data of the figure in Every Context, Section 8.1.   usage: figure.py RUNS RESULTS OUTDIR HEADMODEL
models.dat: the attention summed over the heads, for each model moved so that its straight line passes through SHIFT at distance 1.
heads.dat: single heads of one model, one from each tenth of the heads ordered by their mean distance, and the mean of all heads."""
import glob, json, sys
import numpy as np
from analyze import LX, X, classes

runs, res, out, one = sys.argv[1:5]; M = ['gpt2', 'pythia', 'bloom', 'smol', 'qwen']; col = [X]
for i, m in enumerate(M):
    r = json.load(open(f'{res}/{m}.json'))['new']['raw']; y = np.log(np.array(r['profile'])); s, a = np.polyfit(LX, y, 1); col.append(np.exp(y - a) * 10. ** (-i))
np.savetxt(f'{out}/models.dat', np.array(col).T, fmt='%.5g', header='d ' + ' '.join(M), comments='')
P = np.mean([np.load(f)['raw'].astype('f8') for f in sorted(glob.glob(f'{runs}/{one}/new_???.npz'))], 0).reshape(-1, 512); d = np.arange(1, 512); w = P[:, 1:] / P[:, 1:].sum(1, keepdims=True)
o = np.argsort((w * np.log(d)).sum(1)); pick = o[((np.arange(10) + .5) / 10 * len(o)).astype(int)]
np.savetxt(f'{out}/heads.dat', np.vstack([X, classes(P[pick]), classes(P.mean(0))]).T, fmt='%.5g', header='d ' + ' '.join(f'h{i}' for i in range(10)) + ' all', comments='')
print('heads (layer, head):', [(int(i // np.load(sorted(glob.glob(f'{runs}/{one}/new_???.npz'))[0])['raw'].shape[1]), int(i % np.load(sorted(glob.glob(f'{runs}/{one}/new_???.npz'))[0])['raw'].shape[1])) for i in pick])
