"""Attention as a function of distance, from the same query positions at every distance. See DESIGN.md.
usage: measure.py MODEL OUT --corpus brown.zip [--revision REV] [--conditions text,shuffled,untrained,new] [--start 0] [--step 1]
For every text and head we keep three profiles over the distances 0..511, each a mean over the queries 512..1023:
  raw   A[i, i-d]            ren  A[i, i-d] / (1 - A[i, 0])            val  A[i, i-d] |v_{i-d}|, with v the value vector of the head
and, for the first 12 texts, raw for each half of the queries and the mean of log A. Files that exist are not written again."""
import argparse, hashlib, importlib.util, json, os, platform, time
import numpy as np, torch, transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

N, R, FULL = 1024, 512, 12
JOBS = dict(text=range(100), shuffled=range(50), untrained=range(0, 100, 5), new=range(100, 200))
spec = importlib.util.spec_from_file_location('m', os.path.dirname(os.path.abspath(__file__)) + '/../open-models/measure.py'); m0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m0)


def hooks(model, cfg):
    """Handles one layer at a time and keeps only the profiles, so the attention of the whole model is never in memory."""
    H, L = cfg.num_attention_heads, cfg.num_hidden_layers; st = dict(v=None, full=False, out={q: [] for q in ('raw', 'ren', 'val', 'sink', 'half', 'log')})
    i = torch.arange(R, N)[:, None]; j = i - torch.arange(R)[None]; assert int(j.min()) == 1
    def put(kind):
        def f(mod, inp, o):
            o = o[0].float(); n = len(o)
            if kind == 'c_attn': v = o.chunk(3, -1)[2].reshape(n, H, -1)
            elif kind == 'query_key_value': v = o.reshape(n, H, 3, -1)[:, :, 2]
            else: v = o.reshape(n, getattr(cfg, 'num_key_value_heads', None) or H, -1); v = v.repeat_interleave(H // v.shape[1], 1)
            st['v'] = v.norm(dim=-1).T
        return f
    def att(mod, inp, o):
        a = o[1][0].float(); k = st['out']; assert a.shape == (H, N, N) and float((a.sum(-1) - 1).abs().max()) < 1e-2; q = a[:, i, j]; s = a[:, R:, 0]
        k['raw'].append(q.mean(1)); k['ren'].append((q / (1 - s).clamp_min(1e-12)[..., None]).mean(1)); k['val'].append((q * st['v'][:, j]).mean(1)); k['sink'].append(s.mean(1))
        if st['full']: k['half'].append(torch.stack([q[:, :R // 2].mean(1), q[:, R // 2:].mean(1)], 1)); k['log'].append(torch.log(q.clamp_min(1e-30)).mean(1))
    for b in next(m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == L):
        for n, x in list(b.named_modules()):
            c = n.split('.')
            if c[-1] in ('c_attn', 'query_key_value', 'v_proj'): x.register_forward_hook(put(c[-1])); b.get_submodule('.'.join(c[:-1])).register_forward_hook(att)
    return st


def one(model, st, x, full):
    ids = torch.as_tensor(np.asarray(x, dtype='i8'))[None]; st['full'] = full; [v.clear() for v in st['out'].values()]; o = model(ids, use_cache=False); L = model.config.num_hidden_layers
    assert all(len(st['out'][q]) == L for q in ('raw', 'ren', 'val', 'sink'))
    lp = torch.cat([torch.log_softmax(o.logits[0, a:min(a + 128, N - 1)].float(), -1).gather(1, ids[0, a + 1:min(a + 128, N - 1) + 1, None])[:, 0] for a in range(0, N - 1, 128)])
    return dict({a: torch.stack(b) for a, b in st['out'].items() if b}, ids=np.asarray(x), logprob=lp)


def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--corpus', required=True); a.add_argument('--revision'); a.add_argument('--conditions', default='text,shuffled,untrained')
    a.add_argument('--start', type=int, default=0); a.add_argument('--step', type=int, default=1); a = a.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False)
    kw = {} if a.revision is None else dict(revision=a.revision); tok = AutoTokenizer.from_pretrained(a.model, **kw); cfg = AutoConfig.from_pretrained(a.model, **kw); T = m0.corpus(a.corpus, tok, N, 200)
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest(); assert len(T) == 200
    if not os.path.exists(f'{a.out}/meta.json'):
        json.dump(dict(model=a.model, revision=a.revision, config=cfg.to_dict(), files=[t[0] for t in T], genres=[t[1] for t in T], torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(), corpus=sha(a.corpus), script=sha(__file__)),
                  open(f'{a.out}/meta.json', 'w'), indent=1, default=str)
    for c in a.conditions.split(','):
        torch.manual_seed(0); m = AutoModelForCausalLM.from_config(cfg, attn_implementation='eager') if c == 'untrained' else AutoModelForCausalLM.from_pretrained(a.model, attn_implementation='eager', **kw)
        m = m.float().eval(); st = hooks(m, cfg)
        for n, i in list(enumerate(JOBS[c]))[a.start::a.step]:
            f = f'{a.out}/{c}_{i:03d}.npz'; x = np.array(T[i][2]); t0 = time.time()
            if os.path.exists(f): continue
            if c == 'shuffled': x = np.random.default_rng([m0.SEED, i]).permutation(x)
            d = one(m, st, x, n < FULL); np.savez_compressed(f + '.tmp.npz', **{k: v.numpy() if torch.is_tensor(v) else v for k, v in d.items()}); os.replace(f + '.tmp.npz', f)
            print(c, i, round(time.time() - t0, 1), 's  loss', round(float(-d['logprob'].mean()), 3), flush=True)


if __name__ == '__main__': main()
