"""tools/trip_models/build_model.py <Map> <out.npz> <workers> [max cells]   (env K_CX = cell size factor, default 1)
The offline motion model of a map for the trip search (nav/trip_search), built by several processes: the parent keeps the cell table
(key -> cell, representative states, transitions), the workers (each with its own compiled sim of the map, idle priority) expand batches
of cells. Cells are expanded in creation order and results are merged in submission order, so the model does not depend on worker
timing. Run from ml_agent with PYTHONPATH=. (build_all.sh does both steps and picks the cell size)."""
import sys, os, math, copy, time, ctypes
from array import array
import numpy as np
SEG = 12; NH = 16; MAXT = 188; ZB = .5; SB = 4.; BATCH = 192
CX = float(os.environ.get('K_CX', 1))      # cell size factor (1 = the standard model: 1 u horizontal, 0.5 u height); big maps get 2, 3, ... to stay under the cell limit (kbuild_cx.sh)
REL = (0, 1, -1, 2, -2, 4, -4, 8); RELJ = (0, 2, -2)
G = {}


def key_of(b):
    sp = math.hypot(b[3], b[4]); hb = int(((math.atan2(b[4], b[3]) + math.pi) / (2 * math.pi)) * 8) % 8 if sp >= 2. else 8
    return (int(math.floor(b[0] / CX)), int(math.floor(b[1] / CX)), int(round(b[2] / (ZB * CX))), hb, 0 if sp < 2. else 1 + min(int((sp - 2.) // SB), 4))


def init(name):
    try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    except Exception: pass
    sys.path.insert(0, os.path.join(os.getcwd(), 'tools', 'sim_bench'))
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        import sim_world as W, full_round as FR, hunt_world as H
        from nav.native.marble_sim import _ptr
        a = W.planner_args(name); terrain, engine = W.setup(a, name)
    sim = engine.native_sim; g = a.geometry_terrain
    rows0 = W.load_journal(W.template_journal(name))
    tmpl = copy.deepcopy(FR.go_row(rows0, 1e12)['before']['native']['state'])
    tmpl['held'] = 0; tmpl['effects'] = [[False, 0] for _ in range(6)]; tmpl['velocity'] = [0., 0., 0.]; tmpl['spin'] = [0., 0., 0.]
    GEMS = np.asarray(H.MissionHunt(name).gem_positions, dtype=float)[:, :3]; ghash = {}
    from nav.marble_dynamics import lift_stops as LS      # 2027-01-01 lifts: the approach point of every platform stop is a target too
    extra = LS.lift_points(engine)
    if len(extra): GEMS = np.vstack([GEMS, extra])
    from nav.marble_dynamics import teleports as TP       # 2027-01-01 teleport pads: the floor point under every pad is a target too
    extra = TP.points(engine)
    if len(extra): GEMS = np.vstack([GEMS, extra])
    for gi, gp in enumerate(GEMS):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                ghash.setdefault((int(math.floor(gp[0] / 2.)) + dx, int(math.floor(gp[1] / 2.)) + dy), []).append((gi, float(gp[0]), float(gp[1]), float(gp[2])))
    lo, hi = engine.mission_bounds if engine.mission_bounds is not None else (np.array([-1e9] * 3), np.array([1e9] * 3))
    nodes = g._nodes; NP_ = np.column_stack((g.wxs[nodes[:, 2]], g.wys[nodes[:, 1]], g.walk_z[nodes[:, 0], nodes[:, 1], nodes[:, 2]])).astype(float)
    MOVES = []
    for jump in (0, 1):
        m = np.zeros_like(sim._move); m[0] = 1.; m[1] = 1.; m[3] = float(jump); MOVES.append(m)
    G.update(sim=sim, lib=sim.lib, handle=sim.handle, ptr=_ptr, tmpl=tmpl, R=float(tmpl['radius']), GEMS=GEMS, ghash=ghash, lo=lo, hi=hi, NP=NP_,
             zfloor=max(float(lo[2]), float(NP_[:, 2].min()) - 15.), MOVES=MOVES, YAWS=[math.pi / 4 - 2 * math.pi * k / NH for k in range(NH)],
             cbuf=np.zeros((64, 9)), pbuf=np.zeros(3))


def grounded(b):
    pbuf = G['pbuf']; cbuf = G['cbuf']; _ptr = G['ptr']
    pbuf[:] = b[0:3]; n = G['lib'].ms_contacts(G['handle'], _ptr(pbuf), G['R'] + .03, _ptr(cbuf), 64)
    for i in range(min(n, 64)):
        if cbuf[i, 4] > .6: return True
    return False


def seeds(_=None):
    sim = G['sim']; tmpl = G['tmpl']; R = G['R']; start = np.zeros(68); keys = []; states = []; seen = set()
    for p in G['NP']:
        s = dict(tmpl); s['position'] = [float(p[0]), float(p[1]), float(p[2]) + R + .001]; sim.pack(s, start)
        if not grounded(start): continue
        ky = key_of(start)
        if ky not in seen: seen.add(ky); keys.append(ky); states.append(start.copy())
    return len(G['NP']), np.asarray(keys, dtype=np.int16), np.asarray(states), G['GEMS'], G['zfloor']


def work(batch):
    """batch: (m, 68) source states. Returns the transitions of every source: local source index, action, duration in ticks, index into the
    batch's own list of distinct landing keys (with the first state that reached each), gem hits, dead ends, ticks."""
    lib = G['lib']; handle = G['handle']; _ptr = G['ptr']; sim = G['sim']; MOVES = G['MOVES']; YAWS = G['YAWS']; ghash = G['ghash']; zfloor = G['zfloor']
    lo = G['lo']; hi = G['hi']; hx, hy = float(hi[0]), float(hi[1]); lx, ly = float(lo[0]), float(lo[1]); floor_ = math.floor
    ev = sim._events; nev = ctypes.byref(sim._nev); buf = np.zeros(68); out = np.zeros(68)
    e_src = []; e_act = []; e_dur = []; e_u = []; ukey = {}; ustate = []; h_e = []; h_g = []; h_t = []; dead = 0; ticks = 0
    for c in range(len(batch)):
        src = batch[c]; sp0 = math.hypot(src[3], src[4])
        if sp0 > 6.:
            k0 = int(round(math.atan2(src[4], src[3]) / (2 * math.pi / NH))) % NH
            acts = [((k0 + o) % NH, 0) for o in REL] + [((k0 + o) % NH, 1) for o in RELJ]
        else: acts = [(k, 0) for k in range(NH)] + [(k, 1) for k in range(0, NH, 2)]
        for k, jump in acts:
            yaw = YAWS[k]
            buf[:] = src; buf[10] = yaw; buf[11] = yaw; m = MOVES[jump]; x, y = buf, out; t = 0; ok = True; hits = None
            while True:
                if lib.ms_step(handle, _ptr(x), _ptr(m), 16, _ptr(y), _ptr(ev), 256, nev): ok = False; break
                x, y = y, x; t += 1
                px = x[0]; py = x[1]; pz = x[2]
                if pz < zfloor or px < lx or px > hx or py < ly or py > hy: ok = False; break
                gl = ghash.get((floor_(px * .5), floor_(py * .5)))
                if gl is not None:
                    for gi, gx, gy, gz in gl:
                        if abs(px - gx) <= .64 and abs(py - gy) <= .64 and -.44 <= pz - gz <= .84:
                            if hits is None: hits = {}
                            if gi not in hits: hits[gi] = t
                if t == 1 and jump: m = MOVES[0]
                if t >= SEG and (t >= MAXT or grounded(x)): break
            ticks += t
            if not ok or t >= MAXT: dead += 1; continue
            ky = key_of(x); u = ukey.get(ky)
            if u is None: u = ukey[ky] = len(ustate); ustate.append(x.copy())
            e = len(e_src); e_src.append(c); e_act.append(k * 2 + jump); e_dur.append(t); e_u.append(u)
            if hits:
                for gi, th in hits.items(): h_e.append(e); h_g.append(gi); h_t.append(th)
    return (np.asarray(e_src, dtype=np.int32), np.asarray(e_act, dtype=np.uint8), np.asarray(e_dur, dtype=np.uint16), np.asarray(e_u, dtype=np.int32),
            np.asarray(list(ukey.keys()), dtype=np.int16).reshape(-1, 5), np.asarray(ustate).reshape(-1, 68),
            np.asarray(h_e, dtype=np.int32), np.asarray(h_g, dtype=np.int16), np.asarray(h_t, dtype=np.uint16), dead, ticks)


if __name__ == '__main__':
    import multiprocessing as mp
    try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    except Exception: pass
    name, outp, NW = sys.argv[1], sys.argv[2], int(sys.argv[3]); MAXC = int(sys.argv[4]) if len(sys.argv) > 4 else 20000000
    w0 = time.perf_counter(); pool = mp.Pool(NW, initializer=init, initargs=(name,))
    nnodes, skeys, sstates, GEMS, zfloor = pool.apply(seeds)
    ids = {}; BLK = 65536; blocks = []; nrep = 0
    def add_rep(st):
        global nrep
        if nrep % BLK == 0: blocks.append(np.zeros((BLK, 68)))
        blocks[nrep // BLK][nrep % BLK] = st; nrep += 1; return nrep - 1
    for ky, st in zip(map(tuple, skeys.tolist()), sstates): ids[ky] = add_rep(st)
    print('%s: %d walk nodes, %d seed cells, %d gem spawn points, floor limit %.1f, %d workers (ready after %.0f s)' % (name, nnodes, nrep, len(GEMS), zfloor, NW, time.perf_counter() - w0), flush=True)
    E_src = array('i'); E_act = array('B'); E_dst = array('i'); E_dur = array('H'); Hit_e = array('i'); Hit_g = array('h'); Hit_t = array('H')
    qi = 0; done = 0; dead = 0; ticks = 0; pending = []; lastp = 0; w0 = time.perf_counter()
    def rows(a, b): return np.stack([blocks[i // BLK][i % BLK] for i in range(a, b)])
    while qi < nrep or pending:
        while len(pending) < 3 * NW and qi < nrep and nrep < MAXC:
            b = min(nrep, qi + BATCH); pending.append((qi, b, pool.apply_async(work, (rows(qi, b),)))); qi = b
        if not pending: break
        a, b, res = pending.pop(0); e_src, e_act, e_dur, e_u, ukeys, ustates, h_e, h_g, h_t, dd, tk = res.get(); dead += dd; ticks += tk; done = b
        umap = np.empty(len(ukeys), dtype=np.int32)
        for j, ky in enumerate(map(tuple, ukeys.tolist())):
            d = ids.get(ky)
            if d is None: d = add_rep(ustates[j]); ids[ky] = d
            umap[j] = d
        e0 = len(E_src)
        E_src.frombytes((e_src + a).astype(np.int32).tobytes()); E_act.frombytes(e_act.tobytes()); E_dur.frombytes(e_dur.tobytes()); E_dst.frombytes(umap[e_u].astype(np.int32).tobytes())
        if len(h_e): Hit_e.frombytes((h_e + e0).astype(np.int32).tobytes()); Hit_g.frombytes(h_g.tobytes()); Hit_t.frombytes(h_t.tobytes())
        if done - lastp >= 20000:
            lastp = done; el = time.perf_counter() - w0
            print('  expanded %d of %d cells, edges %d, dead ends %d, gem hits %d, %.1f M ticks, %.0f s (%.0f cells a second)' % (done, nrep, len(E_src), dead, len(Hit_e), ticks / 1e6, el, done / max(el, 1e-9)), flush=True)
    pool.close(); pool.terminate()
    keys = np.zeros((nrep, 5), dtype=np.int16)
    for ky, i in ids.items(): keys[i] = ky
    RP = np.concatenate([b[:, :6].astype(np.float32) for b in blocks])[:nrep]
    np.savez_compressed(outp + '.tmp.npz', keys=keys, reps=RP, e_src=np.frombuffer(E_src, dtype=np.int32), e_act=np.frombuffer(E_act, dtype=np.uint8), e_dst=np.frombuffer(E_dst, dtype=np.int32),
                        e_dur=(np.frombuffer(E_dur, dtype=np.uint16) * .016).astype(np.float32), hit_e=np.frombuffer(Hit_e, dtype=np.int32), hit_g=np.frombuffer(Hit_g, dtype=np.int16),
                        hit_t=(np.frombuffer(Hit_t, dtype=np.uint16) * .016).astype(np.float32), gems=GEMS, complete=np.array([done >= nrep]), params=np.array([SEG, NH, ZB, SB]), cx=np.array([CX]))
    os.replace(outp + '.tmp.npz', outp)
    print('%s %s (cell size %g): %d cells (%d expanded), %d edges, %d gem hits, %.0f s' % ('DONE' if done >= nrep else 'OVER THE CELL LIMIT', name, CX, nrep, done, len(E_src), len(Hit_e), time.perf_counter() - w0), flush=True)
