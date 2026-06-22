import glob, gzip, sys
import numpy as np
   
files = sorted(glob.glob('/tmp/spar_smoke/fullgame_*.npz.gz'))
if not files:
    print('NO SHARDS — gen step produced nothing')
    sys.exit(1)
   
n_oh = 0
n_tot = 0
vmin, vmax = 1.0, -1.0
for f in files:
    d = np.load(gzip.open(f))
    p = d['policy']
    n_oh += int((p.max(1) >= 0.999).sum())
    n_tot += len(p)
    vmin = min(vmin, float(d['value'].min()))
    vmax = max(vmax, float(d['value'].max()))
    print('shard', f, 'x', d['x'].shape, 'policy', p.shape)
  
print('near-one-hot rows:', n_oh, '/', n_tot, '(low => MCTS-pi soft labels working)')
print('value range:', vmin, vmax)
