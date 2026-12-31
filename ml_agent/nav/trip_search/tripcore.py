"""tripcore.py   The trip search itself, without planner hooks (2026-12-28): the 32 actions as planner replies, the compiled-sim
context with addresses taken once, the table-guided exact forward search (trip_search) and the two proposals a plan is offered as.
Imports nothing of the planner's search modules, so a candidate worker can unpickle the proposals cheaply."""
import os, sys, math, time, heapq, ctypes
import numpy as np
from nav.marble_dynamics.bridge import reply, translated
from nav.joystick import action_to_joystick
from nav.native.marble_sim import S_SIZE
_W = sys.modules.get('sim_world')
RPC = (getattr(_W, '_real_perf_counter', None) if _W is not None else None) or time.perf_counter      # the REAL clock (the sim's is virtual)
E = os.environ.get
WGT = float(E('T_WGT', 1.5)); ARR_V = float(E('T_ARR_V', 14.)); ARR_A = float(E('T_ARR_A', 10.))      # a pickup faster than ARR_V is charged the braking time back to it
NH = 16; SEG = 3; MAXR = 47; BRAKE_REPLIES = 20; ROWB = S_SIZE * 8; POOLN = 60000
LAST_SPEED = [0.]      # horizontal speed at the end of the pickup reply of the plan the last search returned

# the 32 actions as planner replies, with their translated moves (reply -> move is the bridge's own function)
ACTM = np.zeros((NH * 2, 6)); ACT = {}
for k in range(NH):
    th = 2 * math.pi * k / NH
    for jump in (0, 1):
        rp = reply(action_to_joystick(math.cos(th), math.sin(th), 1., jump), 0, None)
        mv, cam, _, _ = translated(rp, 0, 0.)
        ACTM[k * 2 + jump] = [mv['x'], mv['y'], mv.get('yaw', 0.), 1. if mv.get('jump') else 0., 0., 0.]
        ACT[(k, jump)] = (rp, ACTM.ctypes.data + (k * 2 + jump) * 48, float(cam[0]['value']))
REL = (0, 1, -1, 2, -2, 4, -4, 8); RELJ = (0, 2, -2)


def move_row(rp, out):
    """A reply as the move array the compiled step takes; returns the camera yaw."""
    mv, cam, _, _ = translated(list(rp), 0, 0.)
    out[:] = [mv['x'], mv['y'], mv.get('yaw', 0.), 1. if mv.get('jump') else 0., 1. if mv.get('use') else 0., 1. if mv.get('trigger1') else 0.]
    return float(cam[0]['value']) if cam else 0.


class Ctx:
    """Per map: compiled sim handles, bounds, scratch arrays with their addresses taken once."""
    def __init__(self, engine):
        self.engine = engine
        sim = engine.native_sim; self.sim = sim; self.lib = sim.lib; self.handle = sim.handle
        lo, hi = engine.mission_bounds if engine.mission_bounds is not None else (np.array([-1e9] * 3), np.array([1e9] * 3))
        self.lx, self.ly, self.hx, self.hy = float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])
        self.cbuf = np.zeros((64, 9)); self.cA = self.cbuf.ctypes.data; self.cmv = memoryview(self.cbuf.reshape(-1))
        self.SC = np.zeros(((MAXR + 4) * 4, S_SIZE)); self.sA = self.SC.ctypes.data; self.smv = memoryview(self.SC.reshape(-1))
        self.POOL = np.zeros((POOLN, S_SIZE)); self.pA = self.POOL.ctypes.data; self.pmv = memoryview(self.POOL.reshape(-1))
        self.BI = np.zeros(S_SIZE); self.biA = self.BI.ctypes.data; self.BO = np.zeros((4, S_SIZE)); self.boA = self.BO.ctypes.data; self.bomv = memoryview(self.BO.reshape(-1))
        self.BR = np.zeros((BRAKE_REPLIES + 2, 6)); self.brA = self.BR.ctypes.data
        self.M0 = np.zeros((2, 6)); self.mA = self.M0.ctypes.data
        self.dv = np.zeros(3); self.dA = self.dv.ctypes.data; self.amb = (ctypes.c_int * 4)()


def fine_key(x, y, z, vx, vy):
    sp = math.hypot(vx, vy)
    return (int(math.floor(x * 2)), int(math.floor(y * 2)), int(round(z / .5)), int(((math.atan2(vy, vx) + math.pi) / (2 * math.pi)) * 16) % 16 if sp >= 1. else 16, int(sp // 1.5))


def trip_search(c, M, g, gem, start, zfloor, t_end, maxexp, bound=None):
    """start = (state row, move in effect (6), pending move (6), pending camera yaw, clock ms). Returns (replies as (heading, jump),
    seconds, expansions, positions at the start of every reply) or (None, expansions). bound: only plans faster than this count."""
    row0, m0, p0, p0yaw, clock0 = start
    lib = c.lib; ms_reply = lib.ms_reply; ms_contacts = lib.ms_contacts; H = c.handle; smv = c.smv; sA = c.sA; cA = c.cA; cmv = c.cmv; dA = c.dA; amb = c.amb
    POOL = c.POOL; pA = c.pA; pmv = c.pmv; SC = c.SC
    c.M0[0] = m0; c.M0[1] = p0; POOL[0] = row0; rad = float(row0[9]) + .03
    gx, gy, gz = gem; lx, ly, hx, hy = c.lx, c.ly, c.hx, c.hy; mtime = M.time; hypot = math.hypot

    def h(x, y, z, vx, vy):
        T = mtime((x, y, z), (vx, vy, 0.), g)
        if T is None: return math.dist((x, y, z), gem) / 18.
        return T

    def grounded(addr):
        n = ms_contacts(H, addr, rad, cA, 64)
        for i in range(min(n, 64)):
            if cmv[i * 9 + 4] > .6: return True
        return False

    def segment(src, m_cur, pm, py, k, jump, n0):
        """One action from a node: SEG replies toward heading k (a jump on the first), then on until the marble is on the ground.
        Returns (replies, move in effect, pending move, pending yaw, hit tick or None, positions after every reply); the last state
        is scratch row 4 x replies - 1. None when the marble leaves the map."""
        a1 = ACT[(k, jump)]; a0 = ACT[(k, 0)]; j = 0; pos = []
        while True:
            out = sA + j * 4 * ROWB
            res = ms_reply(H, src, m_cur, pm, clock0 + (n0 + j) * 64, 1, py, 0, dA, 0, out, amb)
            if (res >> 8) or (res & 0xff) != 4: return None
            b = j * 4 * S_SIZE; hit = None
            for q in range(4):
                o = b + q * S_SIZE; x = smv[o]; y = smv[o + 1]; z = smv[o + 2]
                if z < zfloor or x < lx or x > hx or y < ly or y > hy: return None
                if hit is None and abs(x - gx) <= .64 and abs(y - gy) <= .64 and -.44 <= z - gz <= .84: hit = q
            pos.append((x, y, z)); a = a1 if j == 0 else a0
            m_cur = pm; pm = a[1]; py = a[2]; src = out + 3 * ROWB; j += 1
            if hit is not None: return j, m_cur, pm, py, hit, pos
            if j >= SEG:
                if j >= MAXR: return None
                if grounded(src): return j, m_cur, pm, py, None, pos

    def brake_ok(sidx, m_cur, pm, py, n0):
        BI = c.BI; BO = c.BO; BR = c.BR; iA = c.biA; oA = c.boA; bmv = c.bomv; BI[:] = SC[sidx]; o = 3 * S_SIZE
        for j in range(BRAKE_REPLIES):
            res = ms_reply(H, iA, m_cur, pm, clock0 + (n0 + j) * 64, 1, py, 0, dA, 0, oA, amb)
            if (res >> 8) or (res & 0xff) != 4: return False
            x = bmv[o]; y = bmv[o + 1]; z = bmv[o + 2]
            if z < zfloor or x < lx or x > hx or y < ly or y > hy: return False
            BI[:] = BO[3]; m_cur = pm; vx = bmv[o + 3]; vy = bmv[o + 4]
            if hypot(vx, vy) < 1.5 and grounded(iA): return True
            mv_, cam_, _, _ = translated(reply(action_to_joystick(0., 0., 1., 0, 1, vx, vy), 0, None), 0, 0.)
            BR[j, 0] = mv_['x']; BR[j, 1] = mv_['y']; BR[j, 2] = mv_.get('yaw', 0.); pm = c.brA + j * 48; py = float(cam_[0]['value']) if cam_ else 0.
        return grounded(iA)

    x0 = [float(v) for v in row0[0:5]]; h0 = h(*x0)
    # per node: pool row, move in effect, pending move, pending yaw, parent, segment (heading, jump, replies), positions, replies so far, table time
    n_mc = [c.mA]; n_pm = [c.mA + 48]; n_py = [p0yaw]; n_par = [-1]; n_seg = [None]; n_pos = [()]; n_n = [0]; n_h = [h0]; n_key = [fine_key(*x0)]
    heap = [(WGT * h0, 0)]; best = {n_key[0]: 0}; sol = None if bound is None else (float(bound), -1); nexp = 0; first = None
    while heap and nexp < maxexp and len(n_n) < POOLN - 40:
        if RPC() >= t_end: break
        f, i = heapq.heappop(heap); n0 = n_n[i]
        if sol is not None and n0 * .064 + n_h[i] >= sol[0]: continue
        if best.get(n_key[i], 1 << 30) < n0: continue
        if first is not None and nexp >= max(3 * first, 120): break
        nexp += 1; ra = pA + i * ROWB; o = i * S_SIZE; sp = hypot(pmv[o + 3], pmv[o + 4]); on_ground = grounded(ra)
        if sp > 6.:
            k0 = int(round(math.atan2(pmv[o + 4], pmv[o + 3]) / (2 * math.pi / NH))) % NH
            acts = [((k0 + d) % NH, 0) for d in REL] + ([((k0 + d) % NH, 1) for d in RELJ] if on_ground else [])
        else: acts = [(k, 0) for k in range(NH)] + ([(k, 1) for k in range(0, NH, 2)] if on_ground else [])
        mc_i = n_mc[i]; pm_i = n_pm[i]; py_i = n_py[i]
        for k, jump in acts:
            sg = segment(ra, mc_i, pm_i, py_i, k, jump, n0)
            if sg is None: continue
            j, mc, pm, py, hit, pos = sg; n1 = n0 + j; sidx = 4 * j - 1; so = sidx * S_SIZE
            x = smv[so]; y = smv[so + 1]; z = smv[so + 2]; vx = smv[so + 3]; vy = smv[so + 4]
            if hit is not None:
                t = (n1 - 1) * .064 + (hit + 1) * .016 + max(0., hypot(vx, vy) - ARR_V) / ARR_A
                if (sol is None or t < sol[0]) and brake_ok(sidx, mc, pm, py, n1):
                    q = len(n_n); POOL[q] = SC[sidx]; n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(0.); n_key.append(None)
                    sol = (t, q, hypot(vx, vy))
                    if first is None: first = nexp
                continue
            hv = h(x, y, z, vx, vy)
            if not math.isfinite(hv): continue
            if sol is not None and n1 * .064 + hv >= sol[0]: continue
            ky = fine_key(x, y, z, vx, vy)
            if best.get(ky, 1 << 30) <= n1: continue
            best[ky] = n1; q = len(n_n); POOL[q] = SC[sidx]
            n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(hv); n_key.append(ky)
            heapq.heappush(heap, (n1 * .064 + WGT * hv, q))
    if sol is None or sol[1] < 0: return None, nexp
    chain = []; j = sol[1]; LAST_SPEED[0] = sol[2]
    while j > 0: chain.append(j); j = n_par[j]
    chain.reverse(); acts = []; where = [tuple(x0[0:3])]
    for j in chain:
        k, jump, n = n_seg[j]; acts += [(k, jump)] + [(k, 0)] * (n - 1); where += n_pos[j]
    return acts, sol[0], nexp, where


class TripProposal:
    """An explicit reply list; past its end: full braking."""
    def __init__(self, acts, steps):
        self.acts = list(acts); self.steps = int(steps)
    def __call__(self, state, index):
        if index < len(self.acts): return list(ACT[self.acts[index]][0])
        v = state['velocity']
        return reply(action_to_joystick(0., 0., 1., 0, 1, float(v[0]), float(v[1])), 0, None)


class TrackProposal:
    """Rejoin a plan the marble is near: the plan's replies keyed by POSITION (the reply the plan gave at its nearest point, looked up
    in a short window ahead), with the heading turned toward the plan's line when the marble is off it and the plan is rolling forward
    there. Past the plan's end: full braking. Judged by the planner's forecast like any candidate."""
    def __init__(self, acts, where, j, steps):
        self.acts = acts; self.where = where; self.j0 = int(j); self.j = int(j); self.steps = int(steps)
    def __call__(self, state, index):
        if index == 0: self.j = self.j0
        p = state['position']; w = self.where; n = min(len(self.acts), len(w)); j = self.j
        if j >= n:
            v = state['velocity']; return reply(action_to_joystick(0., 0., 1., 0, 1, float(v[0]), float(v[1])), 0, None)
        best = j; bd = 1e9
        for q in range(j, min(j + 5, n)):
            d = (p[0] - w[q][0]) ** 2 + (p[1] - w[q][1]) ** 2 + (p[2] - w[q][2]) ** 2
            if d < bd: bd = d; best = q
        self.j = best + 1; k, jump = self.acts[best]
        if bd > .09 and best + 4 < n:
            v = state['velocity']; sp = math.hypot(v[0], v[1])
            if sp > 3.:
                kv = int(round(math.atan2(v[1], v[0]) / (2 * math.pi / NH))) % NH
                if min((k - kv) % NH, (kv - k) % NH) <= 2:          # the plan rolls forward here: aim at its line a little ahead
                    t = w[best + 4]; k = int(round(math.atan2(t[1] - p[1], t[0] - p[0]) / (2 * math.pi / NH))) % NH
        return list(ACT[(k, jump)][0])
