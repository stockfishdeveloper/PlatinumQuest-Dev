"""nav/trip_search/lift.py   A moving platform as a way to travel (2027-01-01).

When no gem in play can be reached from where the marble is (the motion model has no way to any of them) and a platform's stop
connects to a floor from which one can, the marble goes to that stop, waits, boards, rides and gets off:
  go      the planner itself drives to the stop: the stop's approach point (an extra target of the motion model,
          tools/trip_models/build_model.py) is shown to it as the only gem in play
  stage   hold the staging point beside the platform; board when a forecast says the marble will be standing on the platform
          without ever touching its side or underside
  ride    hold a place on the platform near the side it will be left over; leave when a forecast says the marble will be
          standing on the other stop's floor
  leave   roll to the leave point; then the planner plays on
Every forecast is the compiled step with the game's platform report (state['platforms']), with the bridge's own reply timing.
Needs: platforms in the map's collision data (`movers`), the report (mlAgent.cs), a motion model built with the stops as targets.
A map without any of these plays as before. The rule is the same on every map. Switch for a baseline: PQ_LIFT=0."""
import copy, dataclasses, math, multiprocessing, os, traceback
import numpy as np

from nav.protocol import RAW_GEMS, RAW_GEMS_REMAINING

import nav.trip_search.tripcore as TC
from nav.trip_search.tripcore import ACT, NH, S_SIZE
from nav.marble_dynamics.bridge import reply, translated
from nav.joystick import action_to_joystick
from nav.marble_dynamics import lift_stops as LS
from nav.marble_dynamics import movers as MV

ENABLED = os.environ.get('PQ_LIFT', '1') != '0'
LOG_FILE = os.environ.get('PQ_LIFT_LOG', '')
TICK_S, REPLY_S = .016, .064
NO_WAY = 65535
KP, KD, PUSH_MIN = 6.0, 5.0, 1.5     # wanted horizontal acceleration = KP * offset + KD * velocity offset; no key under PUSH_MIN
R_STAND = 0.25            # "standing on" a surface: the centre within this of one radius above it
BOARD_REPLIES = 41        # forecast of the boarding gate (2.6 s)
LEAVE_REPLIES = 31        # forecast of the leaving gate (2.0 s)
STAGE_REPLIES = 31        # the drive to the stop ends when a forecast of this length (2.0 s) has the marble at rest at the staging point
HANDOVER_NEAR_U = 8.      # ... tried only this near to it
EDGE_IN_U = 0.05          # until the platform stands at the stop, a leaving marble keeps its whole body this far inside the edge
FAKE_ID = 900000          # item id of a stop shown to the planner as its target
GO_LIMIT_S, LEAVE_LIMIT_S = 25., 5.
LOOPS_LIMIT = 2.5         # staging or riding longer than this many loops of the platform: given up
COOL_S = 8.               # after a ride was given up
NEED_REPLIES = 12         # a ride starts when no gem in play had a way from the marble's cell for this many decisions in a row
AFTER_S = 3.              # no new ride this long after one ended
MIN_LEFT_S = 4.           # no ride is started with less of the round left than its estimate plus this

HOOK = None               # nav.trip_search.hook, set by attach()
NULL_REPLY = reply(action_to_joystick(1., 0., 0., 0), 0, None)
_m, _cam, _, _ = translated(list(NULL_REPLY), 0, 0.)
if _m['x'] or _m['y']: NULL_REPLY = [0., 0., 0., 0., 0, 0., 0, 0., 0.]; _m, _cam, _, _ = translated(list(NULL_REPLY), 0, 0.)
NULL_MOVE = np.array([_m['x'], _m['y'], _m.get('yaw', 0.), 0., 0., 0.]); NULL_YAW = float(_cam[0]['value']) if _cam else 0.
NULL = (NULL_REPLY, NULL_MOVE.ctypes.data, NULL_YAW)


def note(message):
    if LOG_FILE:
        try:
            with open(LOG_FILE, 'a') as f: f.write(message + '\n')
        except OSError: pass
    print('LIFT ' + message, flush=True)


def report_error():
    HOOK.N['lift_err'] = HOOK.N.get('lift_err', 0) + 1
    if HOOK.N['lift_err'] < 4: print('LIFT error', traceback.format_exc()[-900:], flush=True)


def cell_near(model, p):
    for dz in (0., .3, -.3, .6, -.6, -1.):
        cell = model.cell_of([p[0], p[1], p[2] + dz], [0., 0., 0.])
        if cell is not None: return cell
    return None


def push(px, py, vx, vy, tx, ty, tvx, tvy):
    """The action (reply, move address, camera yaw) that takes the marble to a horizontal place moving at (tvx, tvy) and holds it there."""
    ax = KP * (tx - px) + KD * (tvx - vx); ay = KP * (ty - py) + KD * (tvy - vy)
    if math.hypot(ax, ay) < PUSH_MIN: return NULL
    return ACT[(int(round(math.atan2(ay, ax) / (2 * math.pi / NH))) % NH, 0)]


class LiftTravel:
    def __init__(self):
        self.engine = self.model = self.ctx = None; self.links = []
        self.buf = np.zeros((2, 4, S_SIZE)); self.src = np.zeros(S_SIZE)
        self.new_round()

    def new_round(self):
        self.ride = None; self.cool_until = 0; self.rides = 0; self.need = 0

    # ------------------------------------------------------------ the map
    def load(self, engine, state):
        """True when this map has platform stops the motion model knows, and the state carries the game's platform report."""
        movers = getattr(engine, 'movers', None); model = HOOK.MODEL[0]
        if not movers or state.get('platforms') is None or model is None or isinstance(model, HOOK.NoModel): return False
        if self.engine is not engine or self.model is not model:
            self.engine = engine; self.model = model; self.links = []; self.ride = None
            if HOOK.CTX.get(id(engine)) is None: HOOK.CTX[id(engine)] = TC.Ctx(engine)
            self.ctx = HOOK.CTX[id(engine)]; radius = float(state['radius'])
            for m, stops in zip(movers, LS.all_stops(engine)):
                lo, hi, z0 = LS.top_box(m); zb = float(m.mesh.triangles.reshape(-1, 3)[:, 2].min())
                for A in stops:
                    for B in stops:
                        if A is B: continue
                        for a in A['sides']:
                            for b in B['sides']:
                                ga = model.gem_index(a['approach']); cb = cell_near(model, [b['leave'][0], b['leave'][1], b['leave'][2] + radius])
                                if ga is None or cb is None: continue
                                ride_s = ((B['path0'] - A['path0'] - A['dwell_ms']) % m.total) / 1000. + 2.
                                self.links.append(dict(m=m, A=A, a=a, B=B, b=b, ga=ga, cb=cb, ride_s=ride_s, lo=lo, hi=hi, z0=z0, zb=zb, loop_s=m.total / 1000.))
            note('map has %d platform(s), %d stop-to-stop links the motion model knows' % (len(movers), len(self.links)))
        MV.sync(movers, state['platforms'])
        return bool(self.links)

    # ------------------------------------------------------------ the platform and the marble
    def plat(self, L, clock):
        d = LS.shift(L['m'], clock); v = (LS.shift(L['m'], clock + 16) - d) / .016
        return d, v

    def on_platform(self, L, row, clock, margin):
        d = LS.shift(L['m'], clock); qx = row[0] - d[0]; qy = row[1] - d[1]
        return bool(L['lo'][0] + margin < qx < L['hi'][0] - margin and L['lo'][1] + margin < qy < L['hi'][1] - margin and abs(row[2] - (L['z0'] + d[2] + row[9])) < R_STAND)

    def inside(self, L, row, clock, margin):
        """Over the platform's top face, at least `margin` inside every edge (any height)."""
        d = LS.shift(L['m'], clock); qx = row[0] - d[0]; qy = row[1] - d[1]
        return bool(L['lo'][0] + margin < qx < L['hi'][0] - margin and L['lo'][1] + margin < qy < L['hi'][1] - margin)

    def over_edge(self, L, row, clock):
        """Part of the marble over an edge of the platform's top face, at about the height of that face."""
        m = row[9] + EDGE_IN_U; d = LS.shift(L['m'], clock)
        return bool(self.inside(L, row, clock, -m) and not self.inside(L, row, clock, m) and abs(row[2] - (L['z0'] + d[2] + row[9])) < 1.)

    def at_stop(self, L, clock):
        """The platform stands at the stop the ride ends at."""
        return bool(np.linalg.norm(LS.shift(L['m'], clock) - L['B']['shift']) < .03)

    def beside(self, L, row, clock):
        """At the platform's side or underside: in reach of it but not on its top."""
        d = LS.shift(L['m'], clock); qx = row[0] - d[0]; qy = row[1] - d[1]; r = row[9] + .02
        return bool(L['lo'][0] - r < qx < L['hi'][0] + r and L['lo'][1] - r < qy < L['hi'][1] + r and L['zb'] + d[2] - r < row[2] < L['z0'] + d[2] + row[9] - .06)

    def policy(self, L, phase, row, clock):
        if phase == 'stage': t = L['a']['stage']; return push(row[0], row[1], row[3], row[4], t[0], t[1], 0., 0.)
        if phase == 'ride':
            d, v = self.plat(L, clock); h = L['b']['hold']
            return push(row[0], row[1], row[3], row[4], h[0] + d[0], h[1] + d[1], v[0], v[1])
        t = L['b']['leave']; return push(row[0], row[1], row[3], row[4], t[0], t[1], 0., 0.)

    def roll(self, L, start, phase, replies):
        """The phase's driving forecast ahead from the marble's exact state, with the bridge's reply timing. Returns (last state
        row, its clock, the first action) or None: a fall, or the marble ever at the platform's side or underside."""
        row0, m0, p0, p0yaw, clock = start; c = self.ctx; lib = c.lib; H = c.handle; buf = self.buf
        self.src[:] = row0; src = self.src.ctypes.data; m_cur = m0.ctypes.data; pm = p0.ctypes.data; py = p0yaw; first = None
        floor = min(L['A']['z'], L['B']['z']) - 2.
        for j in range(replies):
            out = buf[j & 1]
            res = lib.ms_reply(H, src, m_cur, pm, int(clock + 64 * j), 1, py, 0, c.dA, 0, out.ctypes.data, c.amb)
            if (res >> 8) or (res & 255) != 4: return None
            for q in range(4):
                t = clock + 64 * j + 16 * (q + 1)
                if out[q][2] < floor or self.beside(L, out[q], t): return None
                # a marble half over the edge of a platform still arriving is struck by the stop's floor and thrown
                if phase == 'leave' and not self.at_stop(L, t) and self.over_edge(L, out[q], t): return None
            a = self.policy(L, phase, out[3], clock + 64 * (j + 1))
            if first is None: first = a
            m_cur = pm; pm = a[1]; py = a[2]; src = out[3].ctypes.data
        return buf[(replies - 1) & 1][3], clock + 64 * replies, first

    # ------------------------------------------------------------ the drive to the stop
    def go_message(self, controller, message, state):
        """Phase go: the message with the stop's approach point as the only gem in play (the planner drives there), or None when
        the drive is over: the marble is at the stop (phase stage from here on) or the ride was given up."""
        ride = self.ride; L = ride['L']; now = HOOK.tick_of(state); p = state['position']; v = state['velocity']
        if state.get('oob') or state.get('mode', 0) != 0: return message
        if (now - ride['phase_since']) * REPLY_S > GO_LIMIT_S: self.give_up(controller, now, 'took too long'); return None
        s = L['a']['stage']; g = self.model.gems[L['ga']]
        if math.hypot(s[0] - p[0], s[1] - p[1]) < HANDOVER_NEAR_U and abs(p[2] - (s[2] + state['radius'])) < R_STAND:
            # the hand-over: from this very state the staging drive brings the marble to rest at the staging point (never a fall,
            # never the platform's side). A marble flying or racing at the shaft fails this and stays with the planner.
            found = HOOK.start_of(self.ctx, message.dynamics, state, tuple(float(x) for x in g[:3]))
            got = self.roll(L, found[0], 'stage', STAGE_REPLIES) if found is not None else None
            if got is not None:
                row = got[0]
                if math.hypot(row[0] - s[0], row[1] - s[1]) < .5 and abs(row[2] - (s[2] + row[9])) < R_STAND and math.hypot(row[3], row[4]) < 1.:
                    self.to('stage', now); controller.invalidate('lift_stage'); return None
        obs = np.array(message.obs, copy=True); slots = obs[RAW_GEMS].reshape(5, 5)
        slots[:] = -999.; slots[0] = [g[0] - p[0], g[1] - p[1], g[2] - p[2], 1., math.dist(g[:3], p[:3])]; obs[RAW_GEMS] = slots.reshape(-1); obs[RAW_GEMS_REMAINING] = 1.
        item = dict(id=FAKE_ID + L['ga'], gem=True, powerup=0, position=[float(g[0]), float(g[1]), float(g[2])], value=1,
                    bounds=[float(g[0]) - .3, float(g[1]) - .3, float(g[2]), float(g[0]) + .3, float(g[1]) + .3, float(g[2]) + .6])
        dynamics = dict(message.dynamics, items=[i for i in message.dynamics.get('items', []) if not i.get('gem')] + [item])
        if dataclasses.is_dataclass(message): return dataclasses.replace(message, obs=obs, dynamics=dynamics)
        shown = copy.copy(message); shown.obs = obs; shown.dynamics = dynamics      # real-time play: realtime.Msg
        return shown

    # ------------------------------------------------------------ the decision
    def consider(self, controller, dynamics, state, left_s):
        """After the planner's own decision: the first reply of a ride when no gem in play has a way from here, or None."""
        model = self.model; now = HOOK.tick_of(state)
        if now < self.cool_until or state.get('oob') or state.get('mode', 0) != 0: return None
        gems = [g for g in (model.gem_index(i['position']) for i in dynamics.get('items', []) if i.get('gem')) if g is not None]
        cell = model.cell_of(state['position'], state['velocity']) if gems else None
        if cell is None: return None
        T = model.T
        if any(int(T[g, cell]) != NO_WAY for g in gems): self.need = 0; return None
        self.need += 1      # one cell without a way can be a cell at an edge: the reading must hold for a while
        if self.need < NEED_REPLIES: return None
        best = None
        for L in self.links:
            if not L['m'].active or L['m'].target not in (-1, -2): continue      # only a platform the game reports as looping
            ta = int(T[L['ga'], cell]); tg = min(int(T[g, L['cb']]) for g in gems)
            if ta == NO_WAY or tg == NO_WAY: continue
            s = (ta + tg) * TICK_S + .5 * L['loop_s'] + L['ride_s']
            if best is None or s < best[0]: best = (s, L)
        if best is None or best[0] + MIN_LEFT_S > left_s: return None
        s, L = best; self.rides += 1; HOOK.N['lift_start'] = HOOK.N.get('lift_start', 0) + 1
        self.ride = dict(L=L, phase='go', since=now, phase_since=now)
        note('%.2f RIDE from the stop at z %.1f to the stop at z %.1f, about %.1f s to a gem; from %s' % (now * REPLY_S, L['A']['z'], L['B']['z'], s, [round(float(v), 1) for v in state['position'][:3]]))
        controller.invalidate('lift')
        return None

    def give_up(self, controller, now, why):
        note('%.2f ride given up in phase %s: %s' % (now * REPLY_S, self.ride['phase'], why))
        self.ride = None; self.need = 0; self.cool_until = now + int(COOL_S / REPLY_S); HOOK.N['lift_left'] = HOOK.N.get('lift_left', 0) + 1
        controller.invalidate('lift_left')
        return None

    def to(self, phase, now):
        note('%.2f %s -> %s' % (now * REPLY_S, self.ride['phase'], phase)); self.ride['phase'] = phase; self.ride['phase_since'] = now

    def step(self, controller, dynamics, state):
        """The reply of the ride in progress; None hands the decision back to the planner (ride over, given up, or not a rolling state)."""
        ride = self.ride; L = ride['L']; now = HOOK.tick_of(state); p = state['position']; model = self.model
        if ride['phase'] == 'go': return None
        if state.get('oob') or state.get('mode', 0) != 0: return self.give_up(controller, now, 'off the map')
        since = (now - ride['phase_since']) * REPLY_S; phase = ride['phase']
        if p[2] < (L['A']['z'] if phase == 'stage' else min(L['A']['z'], L['B']['z'])) - 3.: return self.give_up(controller, now, 'fell')
        if (phase in ('stage', 'ride') and since > LOOPS_LIMIT * L['loop_s']) or (phase == 'leave' and since > LEAVE_LIMIT_S):
            return self.give_up(controller, now, 'took too long')
        target = tuple(float(v) for v in model.gems[L['ga']][:3])
        found = HOOK.start_of(self.ctx, dynamics, state, target)
        if found is None: return None
        start, _ = found; row0 = start[0]; clock = start[4]
        if phase == 'stage':
            got = self.roll(L, start, 'ride', BOARD_REPLIES)
            if got is not None:
                row, c1, first = got; d, v = self.plat(L, c1)
                if self.on_platform(L, row, c1, .3) and math.dist(row[3:6], v) < 1.5: self.to('ride', now); return list(first[0])
            got = self.roll(L, start, 'stage', 1)
            return list(got[2][0]) if got is not None else list(NULL_REPLY)
        if phase == 'ride':
            if self.on_platform(L, row0, clock, 0.):
                got = self.roll(L, start, 'leave', LEAVE_REPLIES); t = L['b']['leave']
                if got is not None and math.hypot(got[0][0] - t[0], got[0][1] - t[1]) < .9 and abs(got[0][2] - (t[2] + got[0][9])) < R_STAND:
                    self.to('leave', now); return list(got[2][0])
            got = self.roll(L, start, 'ride', 1)
            return list(got[2][0]) if got is not None else list(NULL_REPLY)
        t = L['b']['leave']
        if math.hypot(p[0] - t[0], p[1] - t[1]) < .7 and abs(p[2] - (t[2] + row0[9])) < R_STAND and math.hypot(state['velocity'][0], state['velocity'][1]) < 2.:
            note('%.2f ride done in %.1f s, at %s' % (now * REPLY_S, (now - ride['since']) * REPLY_S, [round(float(v), 1) for v in p[:3]]))
            self.ride = None; self.need = 0; self.cool_until = now + int(AFTER_S / REPLY_S); HOOK.N['lift_done'] = HOOK.N.get('lift_done', 0) + 1; controller.invalidate('lift_done')
            return None
        got = self.roll(L, start, 'leave', 1)
        return list(got[2][0]) if got is not None else list(NULL_REPLY)


# ---------------------------------------------------------------- attaching to the planner
TRAVEL = LiftTravel()


def attach(hook):
    """Called once at the end of nav/trip_search/hook.py, after the respawn option. Only the game's own planner process decides."""
    global HOOK
    HOOK = hook
    if not ENABLED or os.environ.get('T_ROLE', '') == 'searcher' or multiprocessing.current_process().name != 'MainProcess': return
    controller_class = hook.RE.ContinuousController; init, action = controller_class.__init__, controller_class.action

    def new_round(self, *args, **kwargs):
        init(self, *args, **kwargs); TRAVEL.new_round()

    def decide(self, message, remaining):
        result = decide_ride(self, message, remaining)
        # for the benches' stuck-marble rule (8 s without progress -> respawn): waiting for a platform and riding it is the plan
        self.planned_wait = TRAVEL.ride is not None and TRAVEL.ride['phase'] != 'go'
        return result

    def decide_ride(self, message, remaining):
        if HOOK.MODEL[0] is None: return action(self, message, remaining)
        dynamics = message.dynamics; state = dynamics['native']['state']; ready = False; way = dict(label='lift_ride', cost=0., rejected=None, possible_pickup_interval=None)
        try:
            ready = TRAVEL.load(self.engine, state)
            if ready and TRAVEL.ride is not None and TRAVEL.ride['phase'] == 'go':
                shown = TRAVEL.go_message(self, message, state)
                if shown is not None: return action(self, shown, remaining)
            if ready and TRAVEL.ride is not None:
                r = TRAVEL.step(self, dynamics, state)
                if r is not None: self.last_rollout = None; self.decision_index += 1; return r, way
        except Exception: ready = False; TRAVEL.ride = None; report_error()
        result = action(self, message, remaining)
        if ready and TRAVEL.ride is None:
            try:
                r = TRAVEL.consider(self, dynamics, state, remaining * REPLY_S)
                if r is not None: return r, way
            except Exception: TRAVEL.ride = None; report_error()
        return result

    controller_class.__init__ = new_round; controller_class.action = decide
