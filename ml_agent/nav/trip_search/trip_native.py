"""nav/trip_search/trip_native.py   Python side of nav/native/trip_sim.cpp (trip_sim.dll): trip_search_n(...) = the compiled trip search, results of tripcore8.trip_search8a."""
import ctypes, math, os
import numpy as np
from nav.native.marble_sim import DEFAULT_DLL
DLL = os.environ.get('PQ_TRIP_DLL') or str(DEFAULT_DLL.parent / 'trip_sim.dll')
D = ctypes.c_double; I = ctypes.c_int; LL = ctypes.c_longlong; P_ = ctypes.c_void_p
class Args(ctypes.Structure):
    _fields_ = [('gem', D * 3)] + [(k, D) for k in 'lx ly hx hy zfloor box_s bound wgt first_x app_s app_f app_v arr_v arr_a airpen vf umin bmin bpen upen bval bstep bpower bmass breq p0yaw'.split()] + [(k, LL) for k in 'clock0 maxexp maxwork'.split()] + [(k, I) for k in 'seg airn hfast uany uwin uone bwide has_blast held want_pre kmin kmax tries pooln'.split()]
class Out(ctypes.Structure):
    _fields_ = [(k, D) for k in 't speed h est meter pspeed py'.split()] + [('m0', D * 6), ('p0', D * 6), ('row', D * 68), ('nexp', LL), ('work', LL)] + [(k, I) for k in 'found approach nseg npos pre_n pre_nseg pre_npos pre_held leaves'.split()]
class Native:
    """One map: its own copy of the compiled map (the DLL is another module than the planner's), the model hash, scratch."""
    def __init__(self, engine, M, core):
        from nav.native.marble_sim import NativeSim
        self.sim = NativeSim(engine, dll=DLL); L = self.lib = self.sim.lib; self.core = core; self.M = M
        L.ts_model.restype = P_; L.ts_model.argtypes = [P_, I, D]; L.ts_search.restype = I; L.ts_search.argtypes = [P_] * 14
        keys = np.load(os.path.join(M.path, 'keys.npy')).astype(np.int64); KM = __import__('nav.trip_search.kmodel', fromlist=['x']); pk = np.ascontiguousarray(KM.pack_key(keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3], keys[:, 4]).astype(np.int64)); self.tm = L.ts_model(pk.ctypes.data, len(pk), float(M.cx)); self.rows = {}
        NH = core.NH; self.actm = np.zeros((32, 7))
        for k in range(NH):
            for j in (0, 1): a = core.ACT[(k, j)]; self.actm[k * 2 + j, :6] = np.array((D * 6).from_address(a[1])); self.actm[k * 2 + j, 6] = a[2]
        self.usem = np.zeros((NH * 2 * core.HOLD, 7))
        for (k, v), seq in core.USEQ.items():
            for j, ky in enumerate(seq): a = core.ACT[ky]; r = (k * 2 + v) * core.HOLD + j; self.usem[r, :6] = np.array((D * 6).from_address(a[1])); self.usem[r, 6] = a[2]
        self.A = Args(); self.O = Out(); self.s1 = np.zeros((4096, 3), dtype=np.int32); self.p1 = np.zeros((4096, 5)); self.s2 = np.zeros((4096, 3), dtype=np.int32); self.p2 = np.zeros((4096, 5))
        lo, hi = engine.mission_bounds if engine.mission_bounds is not None else (np.array([-1e9] * 3), np.array([1e9] * 3)); self.b = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    def row(self, g):
        r = self.rows.get(g)
        if r is None:
            r = self.M.T[g]
            if not (r.dtype == np.uint16 and r.flags['C_CONTIGUOUS']): r = np.array(r, dtype=np.uint16)      # normally the model's own memory, no copy: a copy cost 20-45 ms at a gem's first search
            self.rows[g] = r
        return r
    def acts(self, segs, n):
        c = self.core; o = []
        for k, jump, j in segs[:n].tolist():
            o += ([(k, 1), (c.BK + k, 0)] + [(k, 0)] * (j - 2)) if jump == 2 else ((c.USEQ[(k, jump - 3)] + [(k, 0)] * (j - c.HOLD)) if jump >= 3 else ([(k, jump)] + [(k, 0)] * (j - 1)))
        return o
def trip_search_n(nt, M, g, gem, start, zfloor, box_s, maxexp, bound=None, wgt=None, approach_s=0., approach_f=1.3, approach_v=15., partial=None, first_x=3., blast=None, held=0, maxwork=1 << 60, seg=3, airn=0):
    c = nt.core; A = nt.A; O = nt.O; row0, m0, p0, py, ck = start
    if blast is not None and not (blast.get('enabled') and not blast.get('frozen') and not blast.get('special') and not any(blast.get(k_) for k_ in ('triple', 'fireball', 'cannon'))): blast = None
    A.gem[:] = [float(v) for v in gem]; A.lx, A.ly, A.hx, A.hy = nt.b; A.zfloor = zfloor; A.box_s = box_s if box_s else 0.; A.bound = 1e18 if bound is None else float(bound); A.wgt = c.WGT if wgt is None else float(wgt); A.first_x = first_x
    A.app_s = approach_s; A.app_f = approach_f; A.app_v = approach_v; A.arr_v = c.ARR_V; A.arr_a = c.ARR_A; A.airpen = c.AIRPEN; A.vf = c.VF; A.umin = c.UMIN[0]; A.bmin = c.BMIN; A.bpen = c.BPEN; A.upen = c.UPEN
    A.has_blast = int(blast is not None); A.bval = float(blast['value']) if blast else 0.; A.bstep = (16. / float(blast['charge_ms'])) if blast and blast.get('charging', True) else 0.; A.bpower = float(blast['power']) if blast else 0.; A.bmass = float(blast.get('mass', 1.)) if blast else 1.; A.breq = float(blast.get('required', 0.)) if blast else 0.
    A.p0yaw = py; A.clock0 = int(ck); A.maxexp = int(min(maxexp, 1 << 60)); A.maxwork = int(min(maxwork, 1 << 60)); A.seg = int(seg); A.airn = int(airn); A.hfast = int(c.HFAST[0]); A.uany = int(c.UANY[0]); A.uwin = int(c.UWIN); A.uone = int(c.UONE[0]); A.bwide = int(c.BWIDE); A.held = int(int(held) in c.UHELD)
    A.want_pre = int(partial is not None); A.kmin = int((partial or {}).get('kmin', 8)); A.kmax = int((partial or {}).get('kmax', 24)); A.tries = int((partial or {}).get('tries', 6)); A.pooln = c.POOLN
    r0 = np.ascontiguousarray(row0, dtype=float); a0 = np.ascontiguousarray(m0, dtype=float); a1 = np.ascontiguousarray(p0, dtype=float); T = nt.row(g)
    nt.lib.ts_search(nt.sim.handle, nt.tm, T.ctypes.data, r0.ctypes.data, a0.ctypes.data, a1.ctypes.data, nt.actm.ctypes.data, nt.usem.ctypes.data, ctypes.addressof(A), ctypes.addressof(O), nt.s1.ctypes.data, nt.p1.ctypes.data, nt.s2.ctypes.data, nt.p2.ctypes.data)
    c.LAST_WORK[0] = int(O.work); x0 = tuple(float(v) for v in r0[:5])
    if partial is not None and O.pre_n:
        partial.update(leaves=int(O.leaves), acts=nt.acts(nt.s2, O.pre_nseg), where=[x0] + [tuple(q) for q in nt.p2[:O.pre_npos].tolist()], n=int(O.pre_n), row=np.array(O.row), m0=np.array(O.m0), p0=np.array(O.p0), py=float(O.py), h=float(O.h), est=float(O.est), meter=float(O.meter), held=bool(O.pre_held), speed=float(O.pspeed))
    if not O.found: return None, int(O.nexp)
    acts = nt.acts(nt.s1, O.nseg); c.LAST_SPEED[0] = float(O.speed); c.LAST_KIND[0] = 'approach' if O.approach else 'pickup'
    c.LAST_BLASTS[0] = sum(1 for a_ in acts if c.BK <= a_[0] < c.UK); c.LAST_USES[0] = sum(1 for a_ in acts if a_[0] >= c.UK and c.ACT[a_][0][6])
    return acts, float(O.t), int(O.nexp), [x0] + [tuple(q) for q in nt.p1[:O.npos].tolist()]
