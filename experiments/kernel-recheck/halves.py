"""The exponent for each half of the queries (512 to 767, 768 to 1023), and distance times attention in the last classes.
A key among the first tokens of the text is within reach of the first half only.        usage: halves.py RUNS OUT.json CONDITION MODEL[,MODEL...]"""
import glob, json, sys
import numpy as np
from analyze import LX, X, classes

runs, out, c, models = sys.argv[1:5]; R = {}
for m in models.split(','):
    F = [f for f in sorted(glob.glob(f'{runs}/{m}/{c}_???.npz')) if 'half' in np.load(f).files]; A = np.mean([np.load(f)['half'].astype('f8') for f in F], 0); R[m] = dict(texts=len(F))
    for h, n in enumerate(('queries 512-767', 'queries 768-1023')):
        p = classes(A[:, :, h].mean((0, 1))); R[m][n] = dict(exponent=round(-float(np.polyfit(LX, np.log(p), 1)[0]), 3), distance_times_attention=np.round(X * p / (X * p).mean(), 2).tolist())
        print(m, len(F), n, R[m][n]['exponent'], R[m][n]['distance_times_attention'][-6:])
json.dump(R, open(out, 'w'), indent=1)
