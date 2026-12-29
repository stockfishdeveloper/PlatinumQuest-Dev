"""nav/trip_search/group_opt.py   The in-group leg optimizer (2026-12-28). No tree search: base driving = steer at the next gem (cancel the sideways speed, a
wanted speed per gem); a steering offset + a jump bit per 2-reply segment and the wanted speeds are tuned with the exact compiled
physics by sampling around the best ones so far. A leg's plan is scored on the time to the gem AFTER its own as well (two targets), so
the marble leaves a gem the right way. Offline (group/gcem.py, real in-group cases of six maps, the planner's own gem order): where it
clears the group it needs 0.91-0.94 of the real seconds.
Importing this module adds 64 fine headings to tripcore.ACT under the keys (FK + k, jump): a TripProposal can hold them."""
import os, sys, math, time, ctypes
import numpy as np
import nav.trip_search.tripcore as TC
from nav.trip_search.tripcore import ACT, S_SIZE, ROWB, RPC, BRAKE_REPLIES, reply, translated, action_to_joystick
E = os.environ.get
SEGL = int(E('G_SEGL', 2)); NSEG = int(E('G_NSEG', 20)); MAXREP = int(E('G_MAXREP', 64)); VP = float(E('G_VP', 15.)); SIG = float(E('G_SIG', .5)); ELITE = int(E('G_ELITE', 8))
MPOP = int(E('G_MPOP', 16)); PJ = float(E('G_PJ', .06)); SIGV = float(E('G_SIGV', .4)); POP = int(E('G_POP', 32))
BOX_XY = float(E('G_BOX', .5)); BOX_LO = float(E('G_BOX_LO', -.35)); BOX_HI = float(E('G_BOX_HI', .7))      # a little inside the game's pickup box (.64, -.44 .. .84): room for a start a few cm off
NF = 64; FK = 100
ACTF = np.zeros((NF * 2, 6)); CAMF = [0.] * (NF * 2); AF = ACTF.ctypes.data
for _k in range(NF):
    _th = 2 * math.pi * _k / NF
    for _j in (0, 1):
        _rp = reply(action_to_joystick(math.cos(_th), math.sin(_th), 1., _j), 0, None); _mv, _cam, _, _ = translated(_rp, 0, 0.)
        ACTF[_k * 2 + _j] = [_mv['x'], _mv['y'], _mv.get('yaw', 0.), 1. if _mv.get('jump') else 0., 0., 0.]; CAMF[_k * 2 + _j] = float(_cam[0]['value'])
        ACT[(FK + _k, _j)] = (_rp, AF + (_k * 2 + _j) * 48, CAMF[_k * 2 + _j])
TWO = 2 * math.pi / NF
arr6 = lambda ad: np.array((ctypes.c_double * 6).from_address(ad))


class LegJob:
    """A leg for a search process: the exact start, the targets (the leg's gem, then the one after it or nothing), the floor height,
    last leg's offsets as the first guess, a random seed; exp = a rollout budget in place of the wall-clock deadline (the sim)."""
    role = 'leg'
    def __init__(self, st, targets, zfloor, seed=None, rs=0, exp=None):
        self.st = st; self.targets = [tuple(float(v) for v in t[:3]) for t in targets]; self.zfloor = float(zfloor); self.seed = seed; self.rs = int(rs); self.exp = exp


def advance(c, st, acts, zf):
    """The exact state after the replies `acts` (keys of ACT) from the start st = (state row, move in effect, reply in flight, its camera
    yaw, clock ms): the same tuple at their end, or None when the marble leaves the map on the way."""
    row0, m0, p0, p0yaw, clock0 = st
    if not acts: return st
    ms_reply = c.lib.ms_reply; H = c.handle; smv = c.smv; sA = c.sA; dA = c.dA; amb = c.amb
    c.BI[:] = row0; c.M0[0] = m0; c.M0[1] = p0; src = c.biA; m_cur = c.mA; pm = c.mA + 48; py = p0yaw
    for j, a in enumerate(acts):
        out = sA + (j & 1) * 4 * ROWB
        res = ms_reply(H, src, m_cur, pm, clock0 + j * 64, 1, py, 0, dA, 0, out, amb)
        if (res >> 8) or (res & 0xff) != 4: return None
        o = ((j & 1) * 4 + 3) * S_SIZE
        if smv[o + 2] < zf or smv[o] < c.lx or smv[o] > c.hx or smv[o + 1] < c.ly or smv[o + 1] > c.hy: return None
        A = ACT[tuple(a)]; m_cur = pm; pm = A[1]; py = A[2]; src = out + 3 * ROWB
    j = len(acts) - 1
    return (c.SC[(j & 1) * 4 + 3].copy(), arr6(m_cur), arr6(pm), float(py), int(clock0) + len(acts) * 64)


def rollout(c, st, offs, jumps, vdes, targets, zf, stop_first=False, phase=0, stop_n=1, nmax=None):
    """Returns (pickup seconds per target reached, fell, end position, the exact state at the end of the first pickup's reply (stop_first),
    actions, positions + velocity at the start of every reply and at the end). nmax: the rollout is cut after this many replies (a plan
    that has not collected everything by then cannot beat the best ones so far)."""
    row0, m0, p0, p0yaw, clock0 = st
    ms_reply = c.lib.ms_reply; H = c.handle; smv = c.smv; sA = c.sA; dA = c.dA; amb = c.amb; lx, ly, hx, hy = c.lx, c.ly, c.hx, c.hy
    c.BI[:] = row0; c.M0[0] = m0; c.M0[1] = p0; src = c.biA; m_cur = c.mA; pm = c.mA + 48; py = p0yaw
    x = float(row0[0]); y = float(row0[1]); z = float(row0[2]); vx = float(row0[3]); vy = float(row0[4]); ti = 0; nt = len(targets); picks = []; tg = targets[0]; acts = []; no = len(offs); vd = vdes[0]
    where = [(x, y, z, vx, vy)] if stop_first else None
    for j in range(MAXREP if nmax is None else min(MAXREP, nmax)):
        seg = (j + phase) // SEGL; dx = tg[0] - x; dy = tg[1] - y; d = math.hypot(dx, dy) or 1e-9
        th = math.atan2(dy / d * vd - vy, dx / d * vd - vx); jp = 0
        if seg < no:
            th += offs[seg]
            if jumps[seg] and (j + phase) % SEGL == 0: jp = 1
        k = int(round(th / TWO)) % NF; out = sA + (j & 1) * 4 * ROWB
        res = ms_reply(H, src, m_cur, pm, clock0 + j * 64, 1, py, 0, dA, 0, out, amb)
        if (res >> 8) or (res & 0xff) != 4: return picks, True, (x, y, z), None, acts, where
        b = (j & 1) * 4 * S_SIZE
        if d > 3.2:
            o = b + 3 * S_SIZE; x = smv[o]; y = smv[o + 1]; z = smv[o + 2]
            if z < zf or x < lx or x > hx or y < ly or y > hy: return picks, True, (x, y, z), None, acts, where
        else:
            for q in range(4):
                o = b + q * S_SIZE; x = smv[o]; y = smv[o + 1]; z = smv[o + 2]
                if z < zf or x < lx or x > hx or y < ly or y > hy: return picks, True, (x, y, z), None, acts, where
                while ti < nt and abs(x - tg[0]) <= BOX_XY and abs(y - tg[1]) <= BOX_XY and BOX_LO <= z - tg[2] <= BOX_HI:
                    picks.append((j * 4 + q + 1) * .016); ti += 1
                    if ti < nt: tg = targets[ti]; vd = vdes[ti]
                if ti == nt and not stop_first: return picks, False, (x, y, z), None, acts, where
        vx = smv[o + 3]; vy = smv[o + 4]; acts.append((FK + k, jp)); m_cur = pm; pm = AF + (k * 2 + jp) * 48; py = CAMF[k * 2 + jp]; src = out + 3 * ROWB
        if stop_first:
            where.append((x, y, z, vx, vy))
            if ti >= stop_n: return picks, False, (x, y, z), (c.SC[(j & 1) * 4 + 3].copy(), arr6(m_cur), arr6(pm), float(py), int(clock0) + (j + 1) * 64), acts, where
    return picks, False, (x, y, z), None, acts, where


def cost(picks, fell, end, targets):
    nt = len(targets); n = len(picks)
    if fell and n < nt: return 1000. - 100. * n
    if n == nt: return picks[-1]
    return MAXREP * .064 + 3. * (nt - n) + math.dist(end, targets[n]) / 4. + (picks[0] if n else 0.) * .01


def brake_ok(c, st, zf):
    """Full braking from the state st stays on the map (the planner forecasts a plan's end the same way)."""
    row, m0, p0, py, clock0 = st
    ms_reply = c.lib.ms_reply; ms_contacts = c.lib.ms_contacts; H = c.handle; dA = c.dA; amb = c.amb; lx, ly, hx, hy = c.lx, c.ly, c.hx, c.hy; rad = float(row[9]) + .03
    BI = c.BI; BO = c.BO; BR = c.BR; iA = c.biA; oA = c.boA; bmv = c.bomv; BI[:] = row; c.M0[0] = m0; c.M0[1] = p0; m_cur = c.mA; pm = c.mA + 48; o = 3 * S_SIZE; cA = c.cA; cmv = c.cmv

    def grounded():
        k = ms_contacts(H, iA, rad, cA, 64)
        for i in range(min(k, 64)):
            if cmv[i * 9 + 4] > .6: return True
        return False
    for j in range(BRAKE_REPLIES):
        res = ms_reply(H, iA, m_cur, pm, clock0 + j * 64, 1, py, 0, dA, 0, oA, amb)
        if (res >> 8) or (res & 0xff) != 4: return False
        x = bmv[o]; y = bmv[o + 1]; z = bmv[o + 2]
        if z < zf or x < lx or x > hx or y < ly or y > hy: return False
        BI[:] = BO[3]; m_cur = pm; vx = bmv[o + 3]; vy = bmv[o + 4]
        if math.hypot(vx, vy) < 1.5 and grounded(): return True
        mv_, cam_, _, _ = translated(reply(action_to_joystick(0., 0., 1., 0, 1, vx, vy), 0, None), 0, 0.)
        BR[j, 0] = mv_['x']; BR[j, 1] = mv_['y']; BR[j, 2] = mv_.get('yaw', 0.); BR[j, 3] = 0.; pm = c.brA + j * 48; py = float(cam_[0]['value']) if cam_ else 0.
    return grounded()


def optimize(c, st, targets, zf, t_end=None, rollouts=None, seed=None, rs=0, pop=None, sig0=None, phase=0, vseed=None):
    """The best samples [(cost, offsets, jumps, wanted speeds)] (lowest cost first) and the rollouts used."""
    pop = pop or POP; rng = np.random.default_rng(rs); nt = len(targets)
    mean = np.zeros(NSEG)
    if seed is not None:
        sd = list(seed)[:NSEG]; mean[:len(sd)] = sd
    sig = np.full(NSEG, SIG if sig0 is None else sig0); pj = np.full(NSEG, PJ); mlv = np.full(nt, math.log(VP)); slv = np.full(nt, SIGV); top = []; nr = 0; first = True; stop = False; nmax = None
    if vseed is not None and len(vseed) == nt: mlv = np.log(np.clip(np.array(vseed, dtype=float), 3., VP))
    while not stop:
        cand = []
        for s in range(pop):
            if (t_end is not None and RPC() >= t_end) or (rollouts is not None and nr >= rollouts): stop = True; break
            if first and s == 0: o = np.zeros(NSEG); jb = np.zeros(NSEG, dtype=bool); vv = np.full(nt, VP)
            elif first and s == 1 and seed is not None: o = mean.copy(); jb = np.zeros(NSEG, dtype=bool); vv = np.exp(mlv)
            else: o = mean + sig * rng.standard_normal(NSEG); jb = rng.random(NSEG) < pj; vv = np.clip(np.exp(mlv + slv * rng.standard_normal(nt)), 3., VP)
            p, fell, end, _, _, _ = rollout(c, st, o.tolist(), jb.tolist(), vv.tolist(), targets, zf, phase=phase, nmax=nmax); nr += 1
            cand.append((cost(p, fell, end, targets), nr, o, jb, vv))
        first = False
        if cand:
            top = sorted(top + cand, key=lambda t: (t[0], t[1]))[:ELITE]
            if len(top) >= ELITE and top[-1][0] < MAXREP * .064: nmax = int(top[-1][0] / .064) + 2      # the worst of the best collects everything: later samples are cut there
            if len(top) >= 3:
                mean = np.mean([e[2] for e in top], axis=0); sig = np.maximum(.04, np.std([e[2] for e in top], axis=0)); pj = np.clip(np.mean([e[3] for e in top], axis=0), .02, .9)
                mlv = np.mean([np.log(e[4]) for e in top], axis=0); slv = np.maximum(.05, np.std([np.log(e[4]) for e in top], axis=0))
        if t_end is None and rollouts is None: break
    return [(t[0], t[2], t[3], t[4]) for t in top], nr


def solve(c, st, targets, zf, t_end=None, rollouts=None, seed=None, rs=0):
    """A leg job's record: status 'found' with the replies up to the end of the first target's pickup reply (keys of ACT), the positions
    at every reply start + the end, the pickup second, the cost (seconds to the LAST target reached), the end speed and the offsets left
    over as the next leg's first guess; else status 'none' (no sample reached the gem) / 'nobrake' (none of the best could stop after it)."""
    w = RPC(); top, nr = optimize(c, st, targets, zf, t_end=(t_end - .004) if t_end is not None else None, rollouts=rollouts, seed=seed, rs=rs)
    status = 'none'
    for cst, o, jb, vv in top[:4]:
        p, fell, end, nxt, acts, where = rollout(c, st, o.tolist(), jb.tolist(), vv.tolist(), targets, zf, stop_first=True)
        if not p or nxt is None: continue
        status = 'nobrake'
        if not brake_ok(c, nxt, zf): continue
        n = len(acts); k = n // SEGL; sd = (list(o[k:]) + [0.] * NSEG)[:NSEG]
        return dict(status='found', kind='leg', acts=[tuple(a) for a in acts], where=[tuple(float(v) for v in q) for q in where], t=float(p[0]), cost=float(cst), n=n, speed=float(math.hypot(where[-1][3], where[-1][4])),
                    seed=[float(v) for v in sd], rollouts=nr, wall=RPC() - w, exp=nr, both=len(targets) > 1 and cst < MAXREP * .064)
    return dict(status=status, kind='leg', rollouts=nr, wall=RPC() - w, exp=nr)


class MpcJob:
    """Fields of an every-decision job (the hook's search candidate carries them): the exact start NOW, the targets (the planner's gem,
    then the one after), last decision's best offsets + wanted speeds as the first guess, the sampling width, the decision's phase
    (segments are tied to the decision count so the guess carries over), cut = the plan ends at the first gem's pickup."""


def solve_mpc(c, st, targets, zf, t_end=None, rollouts=None, seed=None, vseed=None, rs=0, sig=None, phase=0, cut=False, hmax=44):
    """Record of an every-decision job: status 'found' with the replies (through the LAST target reached, at most hmax; cut: through the
    first), the first pickup's second, the cost, the end speed and the guess for the next decision; else 'none' / 'nobrake'."""
    w = RPC(); top, nr = optimize(c, st, targets, zf, t_end=(t_end - .003) if t_end is not None else None, rollouts=rollouts, seed=seed, rs=rs, sig0=sig, phase=phase, vseed=vseed, pop=MPOP)
    status = 'none'
    for cst, o, jb, vv in top[:3]:
        p, fell, end, _, _, _ = rollout(c, st, o.tolist(), jb.tolist(), vv.tolist(), targets, zf, phase=phase)
        if not p: break
        sn = 1 if cut else len(p)
        p2, fell, end, nxt, acts, where = rollout(c, st, o.tolist(), jb.tolist(), vv.tolist(), targets, zf, stop_first=True, phase=phase, stop_n=sn)
        if nxt is None or len(acts) > hmax: sn = 1; p2, fell, end, nxt, acts, where = rollout(c, st, o.tolist(), jb.tolist(), vv.tolist(), targets, zf, stop_first=True, phase=phase, stop_n=1)
        if nxt is None or not p2: continue
        status = 'nobrake'
        if not brake_ok(c, nxt, zf): continue
        sd = list(o)      # as tuned at THIS decision; the hook shifts it by the segments that have passed when it is used as the next guess
        return dict(status='found', kind='mpc', acts=[tuple(a) for a in acts], t=float(p2[0]), cost=float(cst), n=len(acts), picks=len(p2), speed=float(math.hypot(where[-1][3], where[-1][4])),
                    seed=[float(v) for v in sd], vseed=[float(v) for v in vv], rollouts=nr, wall=RPC() - w, exp=nr, win=0.)
    return dict(status=status, kind='mpc', rollouts=nr, wall=RPC() - w, exp=nr, win=0.)
