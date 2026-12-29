"""tools/trip_models/pack_model.py <model.npz> <processes>   Run-time tables of a complete model, the gems shared out over several
processes: <model>.kpack/ {keys, gems, T (gems x cells, uint16 ticks to the pickup, 65535 = no way), A (gems x cells, uint8 action =
heading * 2 + jump, 255 = none), meta (transitions, cells, gems, cell size factor)}. Doomed cells are removed first (kmodel.KModel safe
pass). Idle priority. Run from ml_agent with PYTHONPATH=."""
import sys, os, time, ctypes
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
G_ = {}

def one(M, g):
    n = M.n; h = M._goal_hits(g); T = np.full(n, np.inf); A = np.full(n, 255, dtype=np.uint8)
    if not h: return np.full(n, 65535, dtype=np.uint16), A
    e = np.fromiter(h.keys(), dtype=np.int64); t = np.fromiter(h.values(), dtype=np.float64); s = M.f_src[e]
    o = np.lexsort((t, s)); first = np.ones(len(o), dtype=bool); first[1:] = s[o][1:] != s[o][:-1]; o1 = o[first]
    goal = csr_matrix((t[o1], (np.full(len(o1), n), s[o1])), shape=(n + 1, n + 1))
    T = dijkstra(M.base + goal, directed=True, indices=n)[:n]
    val = M.f_dur + T[M.f_dst]; val[~M.e_ok] = np.inf; val[e] = np.minimum(val[e], t)
    fin = np.flatnonzero(np.isfinite(val))
    if len(fin):
        o = fin[np.lexsort((val[fin], M.f_src[fin]))]; src = M.f_src[o]; first = np.ones(len(o), dtype=bool); first[1:] = src[1:] != src[:-1]
        A[src[first]] = M.f_act[o[first]]
    Tt = np.where(np.isfinite(T), np.minimum(np.round(T / .016), 65534), 65535).astype(np.uint16)
    A[Tt == 65535] = 255
    return Tt, A

def init(src, out):
    try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    except Exception: pass
    from nav.trip_search import kmodel
    M = kmodel.KModel(src); G_['M'] = M; G_['one'] = one
    G_['T'] = np.load(os.path.join(out, 'T.npy.tmp'), mmap_mode='r+'); G_['A'] = np.load(os.path.join(out, 'A.npy.tmp'), mmap_mode='r+')

def work(g):
    T, A = G_['one'](G_['M'], g); G_['T'][g] = T; G_['A'][g] = A
    if g % 8 == 0: G_['T'].flush(); G_['A'].flush()
    return g, float((T != 65535).mean())

def info(_=None):
    M = G_['M']; return bool(M.complete), int((~M.alive).sum()), int(len(M.f_src)), int((~M.e_ok).sum())

def done(_=None):
    G_['T'].flush(); G_['A'].flush(); return True

if __name__ == '__main__':
    import multiprocessing as mp
    src = sys.argv[1]; NP = int(sys.argv[2]); z = np.load(src); keys = z['keys']; gems = z['gems']; n = len(keys); G = len(gems)
    if 'complete' in z and not bool(z['complete'][0]): sys.exit('model not complete: ' + src)
    out = os.path.splitext(src)[0] + '.kpack'; os.makedirs(out, exist_ok=True); w0 = time.perf_counter()
    T = np.lib.format.open_memmap(os.path.join(out, 'T.npy.tmp'), mode='w+', dtype=np.uint16, shape=(G, n)); A = np.lib.format.open_memmap(os.path.join(out, 'A.npy.tmp'), mode='w+', dtype=np.uint8, shape=(G, n)); del T, A
    pool = mp.Pool(NP, initializer=init, initargs=(src, out)); comp, doomed, ne, nd = pool.apply(info)
    print('%s: %d cells (%d doomed), %d transitions (%d into doomed cells), %d gems, %d processes (ready after %.0f s)' % (os.path.basename(src), n, doomed, ne, nd, G, NP, time.perf_counter() - w0), flush=True)
    none = 0; share = 0.; k = 0
    for g, f in pool.imap_unordered(work, range(G)):
        share += f; none += f == 0.; k += 1
        if k < 3 or k % 20 == 0: print('  %d of %d gems done (gem %d: cells with a way %.3f), %.0f s so far' % (k, G, g, f, time.perf_counter() - w0), flush=True)
    for r in [pool.apply_async(done) for _ in range(NP * 3)]: r.get()
    pool.close(); pool.join()
    os.replace(os.path.join(out, 'T.npy.tmp'), os.path.join(out, 'T.npy')); os.replace(os.path.join(out, 'A.npy.tmp'), os.path.join(out, 'A.npy'))
    np.save(os.path.join(out, 'keys.npy'), keys); np.save(os.path.join(out, 'gems.npy'), gems); np.save(os.path.join(out, 'meta.npy'), np.array([float(ne), float(n), float(G), float(z['cx'][0]) if 'cx' in z else 1.]))
    print('DONE kpack %s: %d gems in %.0f s; gems no cell reaches %d; mean share of cells with a way %.3f' % (out, G, time.perf_counter() - w0, none, share / max(G, 1)), flush=True)
