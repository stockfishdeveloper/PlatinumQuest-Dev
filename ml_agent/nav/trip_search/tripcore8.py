"""nav/trip_search/tripcore8.py   The trip search with openings (tripcore4) and the Blast, a held Super Speed and a held Super Jump as search
actions at any point of a trip; plans may pass through the air (a segment in flight ends after 8 replies as a search node). Work is counted
in replies. trip_search8 runs it compiled (nav/native/trip_sim.cpp); trip_search8a is the Python form, used when trip_sim.dll is not built."""
import os, math, heapq, ctypes
import numpy as np
from nav.trip_search.tripcore import *
from nav.trip_search.tripcore import LAST_SPEED, RPC, E
from nav.trip_search.tripcore3 import LAST_KIND, corridor, table_h
from nav.marble_dynamics.blast import event as blast_event, available as blast_available
BK = 200; BMIN = float(E('T_BMIN', .2)); BPEN = float(E('T_BPEN', .2)); LAST_BLASTS = [0]; LAST_USES = [0]
for _k in range(NH):
    _rp = list(ACT[(_k, 0)][0]); _rp[8] = 1
    ACT[(BK + _k, 0)] = (_rp, ACT[(_k, 0)][1], ACT[(_k, 0)][2])


UHELD = tuple(int(v) for v in E('T_UHELD', '1,2').split(',') if v.strip()); UWIN = int(E('T_UWIN', 8)); BWIDE = E('T_BWIDE', '0') == '1'; LAST_WORK = [0]; UK = 1000; HOLD = 12; UPEN = float(E('T_UPEN', .3)); USEJ = (-1, 2); USEM = np.zeros((NH * len(USEJ) * HOLD, 6)); USEQ = {}
for _k in range(NH):
    _th = 2 * math.pi * _k / NH; _aim = math.atan2(math.cos(_th), math.sin(_th))      # the planner's aim convention (lead_aim): yaw of the direction (dx, dy) = atan2(dx, dy)
    for _v, _jr in enumerate(USEJ):
        _hold = 0; _pw = 0.; _seq = []
        for _j in range(HOLD):
            _rp = [1., 0., 0., 0., 1 if _j == _jr else 0, _aim, 1 if _j == 0 else 0, _aim, 0.]
            _mv, _cam, _hold, _pw = translated(list(_rp), _hold, _pw); _i = (_k * len(USEJ) + _v) * HOLD + _j
            USEM[_i] = [_mv['x'], _mv['y'], _mv.get('yaw', 0.), 1. if _mv.get('jump') else 0., 1. if _mv.get('use') else 0., 0.]
            _key = (UK + _i, 1 if _j == _jr else 0); ACT[_key] = (_rp, USEM.ctypes.data + _i * 48, float(_cam[0]['value'])); _seq.append(_key)
        USEQ[(_k, _v)] = _seq


def blast_dv(ctx, value):
    """Upward speed the Blast adds at this meter value (the planner's own impulse), or None when it cannot fire."""
    b = dict(ctx); b['value'] = float(value)
    try: ev = blast_event(b, dict(gravity_direction=ctx.get('gravity', [0., 0., -1.]), parameters=dict(mass=ctx.get('mass', 1.))), True)
    except ValueError: return None
    return None if ev is None else [float(v) for v in ev['delta_velocity']]


UANY = [999]; HFAST = [1]; VF = 18.; UONE = [1]; UMIN = [6.]; AIRN = [int(E('T_AIRN', 8))]; AIRPEN = float(E('T_AIRPEN', 2.)); LAST_AIR = [0, 0]


def trip_search8a(c, M, g, gem, start, zfloor, t_end, maxexp, bound=None, hfun=None, wgt=None, stop_first=False, approach_s=0., approach_f=1.3, approach_v=15., partial=None, first_x=3., blast=None, held=0, maxwork=1 << 60):
    """start = (state row, move in effect (6), pending move (6), pending camera yaw, clock ms). Returns (replies as (heading, jump),
    seconds, expansions, positions at the start of every reply) or (None, expansions). bound: only plans faster than this count.
    hfun(x, y, z, vx, vy): another time-to-go estimate (the corridor of an earlier plan); wgt: its weight; stop_first: return the first plan.
    The positions come with the velocity: (x, y, z, vx, vy) at the start of every reply.
    approach_s > 0: a plan may also END NEAR the gem: on the ground, the table's time-to-go at most approach_s, slower than approach_v, braking
    stays on the map; it is timed as its own time + approach_f x the table's rest (the planner's own pickup moves finish the trip).
    LAST_KIND[0] tells which: 'pickup' or 'approach'.
    partial (a dict, or None): filled with the best OPENING of the search tree: the path to the most promising node (lowest time so far +
    weight x time-to-go) cut at its deepest node within kmax replies (at least kmin), where full braking stays on the map. Keys: acts, where
    (as a plan), n replies, row / m0 / p0 / py (the exact state, move in effect, reply in flight and camera yaw at its end = the start of a
    continuation search, clock = this start's + 64 n), h (time-to-go at its end), est (time so far + time-to-go of the promising node), speed."""
    row0, m0, p0, p0yaw, clock0 = start
    lib = c.lib; ms_reply = lib.ms_reply; ms_contacts = lib.ms_contacts; H = c.handle; smv = c.smv; sA = c.sA; cA = c.cA; cmv = c.cmv; dA = c.dA; amb = c.amb
    POOL = c.POOL; pA = c.pA; pmv = c.pmv; SC = c.SC
    c.M0[0] = m0; c.M0[1] = p0; POOL[0] = row0; rad = float(row0[9]) + .03
    gx, gy, gz = gem; lx, ly, hx, hy = c.lx, c.ly, c.hx, c.hy; mtime = M.time; hypot = math.hypot
    if blast is not None and not (blast.get('enabled') and not blast.get('frozen') and not blast.get('special') and not any(blast.get(k_) for k_ in ('triple', 'fireball', 'cannon'))): blast = None      # the meter may still be low now: it charges on the way
    bm0 = float(blast['value']) if blast is not None else 0.; bstep = (16. / float(blast['charge_ms'])) if blast is not None and blast.get('charging', True) else 0.; XB = BPEN / .064; dv = c.dv

    def h_table(x, y, z, vx, vy):
        T = mtime((x, y, z), (vx, vy, 0.), g)
        if T is None: return math.dist((x, y, z), gem) / 18.
        if HFAST[0] and T < 1e9:
            sp_ = hypot(vx, vy)
            if sp_ > VF:
                for dt in (.25, .5, .75, 1.):
                    if dt >= T: break
                    T_ = mtime((x + vx * dt * .95, y + vy * dt * .95, z), (vx, vy, 0.), g)
                    if T_ is None: break
                    if T_ + dt < T: T = T_ + dt
        return T
    h = hfun if hfun is not None else h_table; W_ = WGT if wgt is None else float(wgt); airn = int(AIRN[0]); cell_of = M.cell_of; TT = M.T; n_air = 0; n_airx = 0

    def h_air(x, y, z, vx, vy, vz):
        for q_ in range(1, 40):
            t_ = q_ * .064; c_ = cell_of((x + vx * t_, y + vy * t_, z + vz * t_ - 10. * t_ * t_), (vx, vy))
            if c_ is not None:
                T_ = int(TT[g, c_])
                return math.inf if T_ == 65535 else t_ + T_ * .016
        return math.dist((x, y, z), gem) / 18. + AIRPEN

    def grounded(addr):
        n = ms_contacts(H, addr, rad, cA, 64)
        for i in range(min(n, 64)):
            if cmv[i * 9 + 4] > .6: return True
        return False

    def segment(src, m_cur, pm, py, k, jump, n0, bdv=None, useq=None):
        """One action from a node: SEG replies toward heading k (a jump on the first), then on until the marble is on the ground.
        Returns (replies, move in effect, pending move, pending yaw, hit tick or None, positions after every reply); the last state
        is scratch row 4 x replies - 1. None when the marble leaves the map."""
        a1 = ACT[(k, 1 if jump else 0)] if useq is None else ACT[useq[0]]; a0 = ACT[(k, 0)]; nu = 0 if useq is None else len(useq); ab = ACT[(BK + k, 0)] if bdv is not None else a0; j = 0; pos = []
        while True:
            out = sA + j * 4 * ROWB; wk[0] += 1
            if bdv is not None and j == 2: dv[0] = bdv[0]; dv[1] = bdv[1]; dv[2] = bdv[2]; res = ms_reply(H, src, m_cur, pm, clock0 + (n0 + j) * 64, 1, py, 1, dA, 0, out, amb)
            else: res = ms_reply(H, src, m_cur, pm, clock0 + (n0 + j) * 64, 1, py, 0, dA, 0, out, amb)
            if (res >> 8) or (res & 0xff) != 4: return None
            b = j * 4 * S_SIZE; hit = None
            for q in range(4):
                o = b + q * S_SIZE; x = smv[o]; y = smv[o + 1]; z = smv[o + 2]
                if z < zfloor or x < lx or x > hx or y < ly or y > hy: return None
                if hit is None and abs(x - gx) <= .64 and abs(y - gy) <= .64 and -.44 <= z - gz <= .84: hit = q
            pos.append((x, y, z, smv[o + 3], smv[o + 4])); a = a1 if j == 0 else (ACT[useq[j]] if j < nu else (ab if j == 1 else a0))
            m_cur = pm; pm = a[1]; py = a[2]; src = out + 3 * ROWB; j += 1
            if hit is not None: return (j, m_cur, pm, py, hit, pos) if ((bdv is None or j >= 3) and j >= nu) else None      # a Blast plan ends only after the impulse, a use plan after the camera hold
            if j >= SEG and (bdv is None or j >= 3) and j >= nu:
                if j >= MAXR: return None
                if grounded(src): return j, m_cur, pm, py, None, pos
                if airn and j >= airn: return j, m_cur, pm, py, -1, pos      # an air node

    def brake_ok(sidx, m_cur, pm, py, n0, row=None):
        BI = c.BI; BO = c.BO; BR = c.BR; iA = c.biA; oA = c.boA; bmv = c.bomv; BI[:] = SC[sidx] if row is None else row; o = 3 * S_SIZE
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
    n_mc = [c.mA]; n_pm = [c.mA + 48]; n_py = [p0yaw]; n_par = [-1]; n_seg = [None]; n_pos = [()]; n_n = [0]; n_h = [h0]; n_key = [fine_key(*x0)]; n_bm = [bm0]; n_x = [0.]; n_hd = [int(held) in UHELD]; wk = [0]; XU = UPEN / .064
    heap = [(W_ * h0, 0)]; best = {n_key[0]: 0}; sol = None if bound is None else (float(bound), -1); nexp = 0; first = None
    while heap and nexp < maxexp and len(n_n) < POOLN - 40 and wk[0] < maxwork:
        if RPC() >= t_end: break
        f, i = heapq.heappop(heap); n0 = n_n[i]; x0_ = n_x[i]
        if sol is not None and (n0 + x0_) * .064 + n_h[i] >= sol[0]: continue
        if best.get(n_key[i], 1 << 30) < n0 + x0_: continue
        if first is not None and nexp >= max(first_x * first, 120): break      # first_x: how long the search goes on improving after its first plan
        nexp += 1; ra = pA + i * ROWB; o = i * S_SIZE; sp = hypot(pmv[o + 3], pmv[o + 4]); on_ground = grounded(ra)
        if sp > 6.:
            k0 = int(round(math.atan2(pmv[o + 4], pmv[o + 3]) / (2 * math.pi / NH))) % NH
            acts = [((k0 + d) % NH, 0) for d in REL] + ([((k0 + d) % NH, 1) for d in RELJ] if on_ground else [])
        else: acts = [(k, 0) for k in range(NH)] + ([(k, 1) for k in range(0, NH, 2)] if on_ground else [])
        mc_i = n_mc[i]; pm_i = n_pm[i]; py_i = n_py[i]; bm_i = n_bm[i]; bdv_i = None
        if blast is not None and on_ground and bm_i >= BMIN:
            bdv_i = blast_dv(blast, min(1., bm_i + 8 * bstep))      # the meter two replies on, when the impulse comes
            if bdv_i is not None: acts = acts + ([(k, 2) for k, jp in acts if jp == 1] if BWIDE else ([(k0, 2)] if sp > 6. else [(k, 2) for k in range(0, NH, 4)]))
        if n_hd[i] and n0 <= UANY[0] and (n0 <= UWIN or sp > UMIN[0]):      # a Super Speed in hand: use it along the heading (and one step either side), with a jump at the kick when on the ground
            ku = ([(k0 + d) % NH for d in ((0, 1, -1) if (not UONE[0] or n0 <= UWIN) else (0,))] if sp > 6. else list(range(NH)))
            acts = acts + ([(k, 3) for k in ku] if (n0 <= UWIN or not on_ground) else []) + ([(k, 4) for k in ku] if on_ground else [])
        for k, jump in acts:
            sg = segment(ra, mc_i, pm_i, py_i, k, jump, n0, bdv_i if jump == 2 else None, USEQ[(k, jump - 3)] if jump >= 3 else None)
            if sg is None: continue
            j, mc, pm, py, hit, pos = sg; n1 = n0 + j; sidx = 4 * j - 1; so = sidx * S_SIZE; air = hit == -1
            if air: hit = None
            if jump == 2: x1 = x0_ + XB; bm1 = min(1., (3 + 4 * (j - 3)) * bstep)
            else: x1 = x0_ + (XU if jump >= 3 else 0.); bm1 = min(1., bm_i + 4 * j * bstep)
            hd1 = n_hd[i] and jump < 3
            x = smv[so]; y = smv[so + 1]; z = smv[so + 2]; vx = smv[so + 3]; vy = smv[so + 4]
            if hit is not None:
                t = (n1 - 1 + x1) * .064 + (hit + 1) * .016 + max(0., hypot(vx, vy) - ARR_V) / ARR_A
                if (sol is None or t < sol[0]) and brake_ok(sidx, mc, pm, py, n1):
                    q = len(n_n); POOL[q] = SC[sidx]; n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(0.); n_key.append(None); n_bm.append(bm1); n_x.append(x1); n_hd.append(hd1)
                    sol = (t, q, hypot(vx, vy))
                    if first is None: first = nexp
                    if stop_first: heap = []; break
                continue
            hv = h_air(x, y, z, vx, vy, smv[so + 5]) if (air and hfun is None) else h(x, y, z, vx, vy)
            if not math.isfinite(hv): continue
            if approach_s and n1 > n0 and not air and hypot(vx, vy) <= approach_v:
                ht_ = hv if hfun is None else h_table(x, y, z, vx, vy)
                if ht_ <= approach_s:
                    t = (n1 + x1) * .064 + approach_f * ht_
                    if (sol is None or t < sol[0]) and brake_ok(sidx, mc, pm, py, n1):
                        q = len(n_n); POOL[q] = SC[sidx]; n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(0.); n_key.append(None); n_bm.append(bm1); n_x.append(x1); n_hd.append(hd1)
                        sol = (t, q, hypot(vx, vy), 'approach')
                        if first is None: first = nexp
                        if stop_first: heap = []; break
                    continue
            if sol is not None and (n1 + x1) * .064 + hv >= sol[0]: continue
            ky = (fine_key(x, y, z, vx, vy), int(round(smv[so + 5] / 2.))) if air else fine_key(x, y, z, vx, vy)
            if best.get(ky, 1 << 30) <= n1 + x1: continue
            if air: n_air += 1
            best[ky] = n1 + x1; q = len(n_n); POOL[q] = SC[sidx]
            n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(hv); n_key.append(ky); n_bm.append(bm1); n_x.append(x1); n_hd.append(hd1)
            heapq.heappush(heap, ((n1 + x1) * .064 + W_ * hv, q))
    LAST_WORK[0] = wk[0]; LAST_AIR[0] = n_air
    if partial is not None:
        kmin = int(partial.get('kmin', 8)); kmax = int(partial.get('kmax', 24)); tries = int(partial.get('tries', 6))
        cand = sorted(((n_n[q] + n_x[q]) * .064 + W_ * n_h[q], q) for q in range(1, len(n_n)) if n_key[q] is not None and n_n[q] >= kmin)
        tried = set(); partial['leaves'] = len(cand)
        for f_, q in cand[:tries * 6]:
            cut = q
            while n_n[cut] > kmax: cut = n_par[cut]
            if cut in tried or n_n[cut] < kmin: continue
            if len(tried) >= tries: break
            tried.add(cut)
            if not brake_ok(0, n_mc[cut], n_pm[cut], n_py[cut], n_n[cut], row=POOL[cut]): continue
            chain = []; j = cut
            while j > 0: chain.append(j); j = n_par[j]
            chain.reverse(); acts = []; where = [tuple(x0[0:5])]
            for j in chain:
                k, jump, n = n_seg[j]; acts += ([(k, 1), (BK + k, 0)] + [(k, 0)] * (n - 2)) if jump == 2 else ((USEQ[(k, jump - 3)] + [(k, 0)] * (n - HOLD)) if jump >= 3 else ([(k, jump)] + [(k, 0)] * (n - 1))); where += n_pos[j]
            o = cut * S_SIZE
            partial.update(acts=acts, where=where, n=int(n_n[cut]), row=POOL[cut].copy(), m0=np.array((ctypes.c_double * 6).from_address(int(n_mc[cut]))), p0=np.array((ctypes.c_double * 6).from_address(int(n_pm[cut]))),
                           py=float(n_py[cut]), h=float(n_h[cut]), est=float((n_n[q] + n_x[q]) * .064 + n_h[q]), meter=float(n_bm[cut]), held=bool(n_hd[cut]), speed=float(hypot(pmv[o + 3], pmv[o + 4])))
            break
    if sol is None or sol[1] < 0: return None, nexp
    chain = []; j = sol[1]; LAST_SPEED[0] = sol[2]; LAST_KIND[0] = sol[3] if len(sol) > 3 else 'pickup'
    while j > 0: chain.append(j); j = n_par[j]
    chain.reverse(); acts = []; where = [tuple(x0[0:5])]
    for j in chain:
        k, jump, n = n_seg[j]; acts += ([(k, 1), (BK + k, 0)] + [(k, 0)] * (n - 2)) if jump == 2 else ((USEQ[(k, jump - 3)] + [(k, 0)] * (n - HOLD)) if jump >= 3 else ([(k, jump)] + [(k, 0)] * (n - 1))); where += n_pos[j]
    LAST_BLASTS[0] = sum(1 for a_ in acts if BK <= a_[0] < UK); LAST_USES[0] = sum(1 for a_ in acts if a_[0] >= UK and ACT[a_][0][6])
    return acts, sol[0], nexp, where


# ---------------------------------------------------------------- the compiled search
import sys as _sys
import nav.trip_search.trip_native as TN
import nav.trip_search.tripcore as _TC
_SELF = _sys.modules[__name__]; NAIR = [int(v) for v in E('T_NAIR', '8,8,8,8').split(',')]; POOLN = int(E('T_NPOOL', 150000)); NATIVE = os.path.exists(TN.DLL)
_SEGV = {3: 0, 6: 1, 8: 2, 10: 3}      # the search variant by its segment length (hook.VARIANTS)
if not NATIVE: print('trip search: %s is not built (nav/native/build.ps1), the slower Python form is used' % TN.DLL, flush=True)


def trip_search8(c, M, g, gem, start, zfloor, t_end, maxexp, bound=None, hfun=None, wgt=None, stop_first=False, approach_s=0., approach_f=1.3, approach_v=15., partial=None, first_x=3., blast=None, held=0, maxwork=1 << 60):
    """With a time box the search improves its plan until the box ends; without one (the sim) it stops by maxexp / maxwork / first_x."""
    seg = int(SEG); air = NAIR[_SEGV.get(seg, 0) % len(NAIR)]
    if not NATIVE:
        AIRN[0] = air
        return trip_search8a(c, M, g, gem, start, zfloor, t_end, maxexp, bound, hfun, wgt, stop_first, approach_s, approach_f, approach_v, partial, first_x, blast=blast, held=held, maxwork=maxwork)
    nt = getattr(c, '_nat', None)
    if nt is None or nt.M is not M: nt = c._nat = TN.Native(c.engine, M, _SELF)
    box = 0. if t_end >= 1e17 else max(1e-6, t_end - RPC())
    return TN.trip_search_n(nt, M, g, gem, start, zfloor, box, maxexp if box == 0. else 1 << 60, bound, wgt=wgt, approach_s=approach_s, approach_f=approach_f, approach_v=approach_v, partial=partial, first_x=1e9 if box else first_x, blast=blast, held=held, maxwork=maxwork, seg=seg, airn=air)
