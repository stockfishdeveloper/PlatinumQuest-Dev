"""tripcore4.py   trip_search4 = tripcore3.trip_search3 plus the best OPENING of the search tree (2026-12-28, generated from tripcore3.py):
when a search has no plan within its time, the marble can follow the opening while a longer search continues from the opening's exact end."""
import os, math, heapq, ctypes
import numpy as np
from nav.trip_search.tripcore import *
from nav.trip_search.tripcore import LAST_SPEED, RPC, E
from nav.trip_search.tripcore3 import LAST_KIND, corridor, table_h


def trip_search4(c, M, g, gem, start, zfloor, t_end, maxexp, bound=None, hfun=None, wgt=None, stop_first=False, approach_s=0., approach_f=1.3, approach_v=15., partial=None, first_x=3.):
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

    def h_table(x, y, z, vx, vy):
        T = mtime((x, y, z), (vx, vy, 0.), g)
        if T is None: return math.dist((x, y, z), gem) / 18.
        return T
    h = hfun if hfun is not None else h_table; W_ = WGT if wgt is None else float(wgt)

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
            pos.append((x, y, z, smv[o + 3], smv[o + 4])); a = a1 if j == 0 else a0
            m_cur = pm; pm = a[1]; py = a[2]; src = out + 3 * ROWB; j += 1
            if hit is not None: return j, m_cur, pm, py, hit, pos
            if j >= SEG:
                if j >= MAXR: return None
                if grounded(src): return j, m_cur, pm, py, None, pos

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
    n_mc = [c.mA]; n_pm = [c.mA + 48]; n_py = [p0yaw]; n_par = [-1]; n_seg = [None]; n_pos = [()]; n_n = [0]; n_h = [h0]; n_key = [fine_key(*x0)]
    heap = [(W_ * h0, 0)]; best = {n_key[0]: 0}; sol = None if bound is None else (float(bound), -1); nexp = 0; first = None
    while heap and nexp < maxexp and len(n_n) < POOLN - 40:
        if RPC() >= t_end: break
        f, i = heapq.heappop(heap); n0 = n_n[i]
        if sol is not None and n0 * .064 + n_h[i] >= sol[0]: continue
        if best.get(n_key[i], 1 << 30) < n0: continue
        if first is not None and nexp >= max(first_x * first, 120): break      # first_x: how long the search goes on improving after its first plan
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
                    if stop_first: heap = []; break
                continue
            hv = h(x, y, z, vx, vy)
            if not math.isfinite(hv): continue
            if approach_s and n1 > n0 and hypot(vx, vy) <= approach_v:
                ht_ = hv if hfun is None else h_table(x, y, z, vx, vy)
                if ht_ <= approach_s:
                    t = n1 * .064 + approach_f * ht_
                    if (sol is None or t < sol[0]) and brake_ok(sidx, mc, pm, py, n1):
                        q = len(n_n); POOL[q] = SC[sidx]; n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(0.); n_key.append(None)
                        sol = (t, q, hypot(vx, vy), 'approach')
                        if first is None: first = nexp
                        if stop_first: heap = []; break
                    continue
            if sol is not None and n1 * .064 + hv >= sol[0]: continue
            ky = fine_key(x, y, z, vx, vy)
            if best.get(ky, 1 << 30) <= n1: continue
            best[ky] = n1; q = len(n_n); POOL[q] = SC[sidx]
            n_mc.append(mc); n_pm.append(pm); n_py.append(py); n_par.append(i); n_seg.append((k, jump, j)); n_pos.append(pos); n_n.append(n1); n_h.append(hv); n_key.append(ky)
            heapq.heappush(heap, (n1 * .064 + W_ * hv, q))
    if partial is not None:
        kmin = int(partial.get('kmin', 8)); kmax = int(partial.get('kmax', 24)); tries = int(partial.get('tries', 6))
        cand = sorted((n_n[q] * .064 + W_ * n_h[q], q) for q in range(1, len(n_n)) if n_key[q] is not None and n_n[q] >= kmin)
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
                k, jump, n = n_seg[j]; acts += [(k, jump)] + [(k, 0)] * (n - 1); where += n_pos[j]
            o = cut * S_SIZE
            partial.update(acts=acts, where=where, n=int(n_n[cut]), row=POOL[cut].copy(), m0=np.array((ctypes.c_double * 6).from_address(int(n_mc[cut]))), p0=np.array((ctypes.c_double * 6).from_address(int(n_pm[cut]))),
                           py=float(n_py[cut]), h=float(n_h[cut]), est=float(n_n[q] * .064 + n_h[q]), speed=float(hypot(pmv[o + 3], pmv[o + 4])))
            break
    if sol is None or sol[1] < 0: return None, nexp
    chain = []; j = sol[1]; LAST_SPEED[0] = sol[2]; LAST_KIND[0] = sol[3] if len(sol) > 3 else 'pickup'
    while j > 0: chain.append(j); j = n_par[j]
    chain.reverse(); acts = []; where = [tuple(x0[0:5])]
    for j in chain:
        k, jump, n = n_seg[j]; acts += [(k, jump)] + [(k, 0)] * (n - 1); where += n_pos[j]
    return acts, sol[0], nexp, where
