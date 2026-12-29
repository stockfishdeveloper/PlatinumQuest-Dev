"""nav/trip_search/kmodel.py   The offline motion model of a map (built by tools/trip_models) at run time: time-to-go fields and the best first move.

KModel(path): cells (ground states), transitions, gem hits. field(gem index) = seconds from every cell to that gem's pickup by the best chain
of model transitions (one shortest-path pass over the reversed transitions, cached in memory and on disk). cell_of(state) finds the cell of a
live marble state (None in the air / off the model). time(state, gem position) and move(state, gem position) are what the planner hooks use."""
import os, math
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

ZB = .5; SB = 4.; NH = 16


def key_of(p, v):
    sp = math.hypot(v[0], v[1]); hb = int(((math.atan2(v[1], v[0]) + math.pi) / (2 * math.pi)) * 8) % 8 if sp >= 2. else 8
    return (int(math.floor(p[0])), int(math.floor(p[1])), int(round(p[2] / ZB)), hb, 0 if sp < 2. else 1 + min(int((sp - 2.) // SB), 4))


class KModel:
    def __init__(self, path, cache_dir=None, safe=True):
        z = np.load(path); self.path = path; self.keys = z['keys']; self.n = n = len(self.keys); self.gems = z['gems']; self.reps = z['reps']
        self.complete = bool(z['complete'][0]) if 'complete' in z else True
        self.index = {tuple(k): i for i, k in enumerate(self.keys.tolist())}
        src = z['e_src'].astype(np.int64); dst = z['e_dst'].astype(np.int64); dur = z['e_dur'].astype(np.float64); act = z['e_act']
        order = np.argsort(src, kind='stable'); self.f_src = src[order]; self.f_dst = dst[order]; self.f_dur = dur[order]; self.f_act = act[order]
        self.f_ptr = np.searchsorted(self.f_src, np.arange(n + 1))
        inv = np.empty(len(order), dtype=np.int64); inv[order] = np.arange(len(order))
        self.hit_e = inv[z['hit_e'].astype(np.int64)]; self.hit_g = z['hit_g'].astype(np.int64); self.hit_t = z['hit_t'].astype(np.float64)   # forward-order edge index
        # Doomed cells (safe=True, complete models only): a cell none of whose transitions survives (every sampled action leaves the map), and,
        # backwards, every cell all of whose transitions land in doomed cells. Transitions into doomed cells are dropped, with their gem hits:
        # a time-to-go is then finite only along chains that stay on the map, pickup included.
        self.alive = np.ones(n, dtype=bool); self.safe = bool(safe and self.complete)
        if self.safe:
            deg = np.bincount(self.f_src, minlength=n); dead = deg == 0; self.alive[dead] = False
            while dead.any():
                m = dead[self.f_dst]; deg -= np.bincount(self.f_src[m], minlength=n)
                dead = self.alive & (deg <= 0); self.alive[dead] = False
        ok = self.alive[self.f_dst]; self.e_ok = ok
        # reversed transitions, one entry (the quickest) per pair of cells, plus an empty goal node n
        pair = self.f_dst * (n + 1) + self.f_src; o2 = np.lexsort((self.f_dur, pair)); o2 = o2[ok[o2]]; first = np.ones(len(o2), dtype=bool); first[1:] = pair[o2][1:] != pair[o2][:-1]; o2 = o2[first]
        self.base = coo_matrix((self.f_dur[o2], (self.f_dst[o2], self.f_src[o2])), shape=(n + 1, n + 1)).tocsr()
        self.fields = {}; self.hits = {}; self.moves = {}
        self.cache_dir = cache_dir or (os.path.splitext(path)[0] + ('_fields' if self.safe else '_fields_raw')); os.makedirs(self.cache_dir, exist_ok=True)
        gp = self.gems; self._gem_hash = {}
        for i, g in enumerate(gp): self._gem_hash.setdefault((int(round(g[0])), int(round(g[1]))), []).append(i)

    def gem_index(self, pos):
        best = None; bd = .6
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for i in self._gem_hash.get((int(round(pos[0])) + dx, int(round(pos[1])) + dy), ()):
                    d = math.dist(self.gems[i], pos[:3])
                    if d < bd: bd = d; best = i
        return best

    def _goal_hits(self, g):
        h = self.hits.get(g)
        if h is None:
            m = (self.hit_g == g) & self.e_ok[self.hit_e]; h = dict(zip(self.hit_e[m].tolist(), self.hit_t[m].tolist())); self.hits[g] = h
        return h

    def field(self, g):
        T = self.fields.get(g)
        if T is not None: return T
        f = os.path.join(self.cache_dir, 'gem%03d.npy' % g)
        if os.path.exists(f): T = np.load(f)
        else:
            h = self._goal_hits(g); n = self.n
            if not h: T = np.full(n, np.inf, dtype=np.float32)
            else:
                e = np.fromiter(h.keys(), dtype=np.int64); t = np.fromiter(h.values(), dtype=np.float64); s = self.f_src[e]
                o = np.lexsort((t, s)); first = np.ones(len(o), dtype=bool); first[1:] = s[o][1:] != s[o][:-1]; o = o[first]
                goal = csr_matrix((t[o], (np.full(len(o), n), s[o])), shape=(n + 1, n + 1))
                T = dijkstra(self.base + goal, directed=True, indices=n)[:n].astype(np.float32)
            if self.complete:
                np.save(f + '.tmp.npy', T); os.replace(f + '.tmp.npy', f)
        self.fields[g] = T; return T

    def cell_of(self, p, v):
        ky = key_of(p, v); c = self.index.get(ky)
        if c is not None: return c
        x, y, zb, hb, sb = ky
        for dz in (0, -1, 1):
            for ds in (0, -1, 1, -2, 2):
                if not (dz or ds): continue
                s2 = sb + ds
                if s2 < 0 or s2 > 5: continue
                c = self.index.get((x, y, zb + dz, hb if s2 else 8, s2))
                if c is not None: return c
        if hb != 8:
            for dh in (1, -1):
                c = self.index.get((x, y, zb, (hb + dh) % 8, sb))
                if c is not None: return c
        return None

    def time(self, p, v, g):
        """Model seconds from a grounded state to the pickup of gem g (None off the model, inf when the model has no way)."""
        c = self.cell_of(p, v)
        if c is None: return None
        return float(self.field(g)[c])

    def move(self, p, v, g):
        """(heading index of 16, jump flag, model seconds) of the best first transition from the state's cell, or None."""
        c = self.cell_of(p, v)
        if c is None: return None
        mv = self.moves.get((g, c))
        if mv is None:
            T = self.field(g); a, b = self.f_ptr[c], self.f_ptr[c + 1]
            if a == b: mv = False
            else:
                val = self.f_dur[a:b] + T[self.f_dst[a:b]]; val[~self.e_ok[a:b]] = np.inf; h = self._goal_hits(g)
                if h:
                    for e in range(a, b):
                        t = h.get(e)
                        if t is not None and t < val[e - a]: val[e - a] = t
                j = int(np.argmin(val))
                mv = (int(self.f_act[a + j]) // 2, int(self.f_act[a + j]) % 2, float(val[j])) if math.isfinite(val[j]) else False
            self.moves[(g, c)] = mv
        return mv or None


def pack_key(x, y, zb, hb, sb): return ((x + 2048) << 40) | ((y + 2048) << 28) | ((zb + 2048) << 16) | (hb << 8) | sb


class KPack:
    """Run-time form of a model (built by kpack.py): cell keys + two memory-mapped tables per gem spawn point, time-to-go in 16 ms ticks
    (65535 = no way) and the best first action (255 = none). Same calls as KModel: gem_index, time, move."""
    def __init__(self, folder):
        self.path = folder; keys = np.load(os.path.join(folder, 'keys.npy')).astype(np.int64); self.n = len(keys); self.gems = np.load(os.path.join(folder, 'gems.npy'))
        self.index = dict(zip(pack_key(keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3], keys[:, 4]).tolist(), range(self.n)))
        self.T = np.load(os.path.join(folder, 'T.npy'), mmap_mode='r'); self.A = np.load(os.path.join(folder, 'A.npy'), mmap_mode='r')
        meta = np.load(os.path.join(folder, 'meta.npy')); self.n_edges = int(meta[0]); self.complete = True; self.safe = True
        self.cx = float(meta[3]) if len(meta) > 3 else 1.      # cell size factor (kmodel_build_cx.py): horizontal cell = cx u, height bin = 0.5 cx u; 1 = the standard model
        self._gem_hash = {}
        for i, g in enumerate(self.gems): self._gem_hash.setdefault((int(round(g[0])), int(round(g[1]))), []).append(i)
    gem_index = KModel.gem_index

    def cell_of(self, p, v):
        sp = math.hypot(v[0], v[1]); hb = int(((math.atan2(v[1], v[0]) + math.pi) / (2 * math.pi)) * 8) % 8 if sp >= 2. else 8
        if self.cx == 1.: x = int(math.floor(p[0])); y = int(math.floor(p[1]))
        else: x = int(math.floor(p[0] / self.cx)); y = int(math.floor(p[1] / self.cx))
        zb = int(round(p[2] / ZB)) if self.cx == 1. else int(round(p[2] / (ZB * self.cx))); sb = 0 if sp < 2. else 1 + min(int((sp - 2.) // SB), 4)
        ix = self.index; c = ix.get(pack_key(x, y, zb, hb, sb))
        if c is not None: return c
        for dz in (0, -1, 1):
            for ds in (0, -1, 1, -2, 2):
                if not (dz or ds): continue
                s2 = sb + ds
                if s2 < 0 or s2 > 5: continue
                c = ix.get(pack_key(x, y, zb + dz, hb if s2 else 8, s2))
                if c is not None: return c
        if hb != 8:
            for dh in (1, -1):
                c = ix.get(pack_key(x, y, zb, (hb + dh) % 8, sb))
                if c is not None: return c
        return None

    def time(self, p, v, g):
        c = self.cell_of(p, v)
        if c is None: return None
        t = int(self.T[g, c]); return math.inf if t == 65535 else t * .016

    def move(self, p, v, g):
        c = self.cell_of(p, v)
        if c is None: return None
        a = int(self.A[g, c])
        if a == 255: return None
        return (a // 2, a % 2, int(self.T[g, c]) * .016)


def load(base):
    """The model of a map: <base>.kpack (run-time tables) when present, else <base>.npz (full transitions; fields computed on demand)."""
    if os.path.isdir(base + '.kpack') and os.path.exists(os.path.join(base + '.kpack', 'meta.npy')): return KPack(base + '.kpack')
    if os.path.exists(base + '.npz'): return KModel(base + '.npz')
    return None
