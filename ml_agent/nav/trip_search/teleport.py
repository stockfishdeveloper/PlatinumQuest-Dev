"""nav/trip_search/teleport.py   A teleport pad as a way to travel (2027-01-01).

A pad's destination is on a floor from which a gem in play can be reached (directly, or through further pads). The marble goes
to the pad and stands on it when, by the motion model's own times and for a while in a row,
  - no gem in play can be reached from where the marble is, or
  - the way by the pad is clearly quicker than the direct way (FASTER_BY_S), or
  - the direct way has gone a long time without a gem (STALL_S, twice its own estimate, and longer than the way by the pad
    takes): its time is not to be trusted
    (TripleTrail 05:24: the model gave 5 to 13 s for leaps between the islands that failed for 27 to 62 s).
  go      the planner itself drives to the pad: the floor point under the pad (an extra target of the motion model,
          tools/trip_models/build_model.py) is shown to it as the only gem in play. Many pads are a raised block; getting onto
          it is the planner's trip like any other raised gem
  hold    stand still in the middle of the pad until the game has moved the marble (leaving the pad's box cancels the
          teleport). The hold takes over from the planner at the first decision where a forecast of it (the compiled step, the
          bridge's own reply timing) ends with the marble at rest on the pad: holding from this very state, or a jump now and
          then holding. (05:35, planner's own arrival: it touched the pad's middle at speed and rolled off 24 times in 6 trips.)
          A marble that still rolls off goes back to phase go
Then the planner plays on from the destination. The pads and their destinations come from the mission file
(nav/marble_dynamics/teleports.py). Needs a motion model built with the pads as targets; a map without pads, or with an older
model, plays as before. The rule is the same on every map. Switch for a baseline: PQ_TELEPORT=0."""
import copy, dataclasses, math, multiprocessing, os, traceback
import numpy as np

from nav.protocol import RAW_GEMS, RAW_GEMS_REMAINING
from nav.marble_dynamics import teleports as TP
import nav.trip_search.tripcore as TC
from nav.trip_search.tripcore import ACT, NH, S_SIZE
import nav.trip_search.lift as LIFT

ENABLED = os.environ.get('PQ_TELEPORT', '1') != '0'
LOG_FILE = os.environ.get('PQ_TELEPORT_LOG', '')
TICK_S, REPLY_S = .016, .064
NO_WAY = 65535
FAKE_ID = 910000          # item id of a pad shown to the planner as its target
ON_IN_U = 0.1             # "on the pad": the centre this far inside the pad's box (horizontal) ...
ON_BELOW_U, ON_ABOVE_U = 0.12, 0.8     # ... and no more than this under / over its standing height there
MOUNT_NEAR_U = 5.         # the take-over forecasts are tried this near to the pad's middle (horizontal)
MOUNT_REPLIES = 24        # their length (1.5 s)
REST_IN_U, REST_U_S = 0.3, 1.0         # "at rest on the pad" at the end of one: this far inside its edges, slower than this
DROP_S = 1.0              # coming down at the destination
TRIP_LIMIT_S = 30.        # the whole trip: given up after this
HOLD_EXTRA_S = 4.         # the hold: given up this long after the pad's delay
ARRIVE_U = 3.0            # "at the destination": this near to it (horizontal)
COOL_S = 8.               # after a trip was given up
NEED_REPLIES = 12         # a trip starts when one of the three reasons held for this many decisions in a row
FASTER_BY_S = 2.          # "clearly quicker": the way by the pad is this much shorter than the direct way
STALL_S = 12.             # "a long time without a gem": this long, twice the direct way's own estimate, and the pad way's time
AFTER_S = 1.              # no new trip this long after one ended
MIN_LEFT_S = 4.           # no trip is started with less of the round left than its estimate plus this
WAY = dict(label='teleport_hold', cost=0., rejected=None, possible_pickup_interval=None)

HOOK = None               # nav.trip_search.hook, set by attach()


def note(message):
    if LOG_FILE:
        try:
            with open(LOG_FILE, 'a') as f: f.write(message + '\n')
        except OSError: pass
    print('TELEPORT ' + message, flush=True)


def report_error():
    HOOK.N['teleport_err'] = HOOK.N.get('teleport_err', 0) + 1
    if HOOK.N['teleport_err'] < 4: print('TELEPORT error', traceback.format_exc()[-900:], flush=True)


class TeleportTravel:
    def __init__(self):
        self.engine = self.model = self.ctx = None; self.links = []
        self.buf = np.zeros((2, 4, S_SIZE)); self.src = np.zeros(S_SIZE)
        self.new_round()

    def new_round(self):
        self.trip = None; self.cool_until = 0; self.need = 0; self.seen = None; self.last_change = 0

    # ------------------------------------------------------------ the map
    def load(self, engine, state):
        """True when this map has pads the motion model knows."""
        model = HOOK.MODEL[0]
        if model is None or isinstance(model, HOOK.NoModel): return False
        if self.engine is not engine or self.model is not model:
            self.engine = engine; self.model = model; self.links = []; self.trip = None; radius = float(state['radius']); pads = TP.links(engine)
            if HOOK.CTX.get(id(engine)) is None: HOOK.CTX[id(engine)] = TC.Ctx(engine)
            self.ctx = HOOK.CTX[id(engine)]
            for r in pads:
                ga = model.gem_index(r['pad']); cb = LIFT.cell_near(model, [r['land'][0], r['land'][1], r['land'][2] + radius])
                if ga is None or cb is None or math.dist(model.gems[ga][:3], r['pad']) > .05: continue
                self.links.append(dict(r, ga=ga, cb=cb))
            if pads: note('map has %d teleport pad(s), %d the motion model knows' % (len(pads), len(self.links)))
        return bool(self.links)

    def values(self, gems):
        """Per pad: seconds from standing on it to the nearest gem in play (through further pads when that is the way), or None."""
        T = self.model.T; links = self.links; val = []
        for L in links:
            ts = [t for t in (int(T[g, L['cb']]) for g in gems) if t != NO_WAY]
            val.append(L['delay_s'] + DROP_S + min(ts) * TICK_S if ts else None)
        for _ in range(len(links)):
            changed = False
            for i, L in enumerate(links):
                for j, L2 in enumerate(links):
                    if i == j or val[j] is None: continue
                    t = int(T[L2['ga'], L['cb']])
                    if t == NO_WAY: continue
                    s = L['delay_s'] + DROP_S + t * TICK_S + val[j]
                    if val[i] is None or s < val[i] - 1e-9: val[i] = s; changed = True
            if not changed: break
        return val

    def on_pad(self, L, p, radius):
        h = p[2] - (L['pad'][2] + radius)
        return bool(L['lo'][0] + ON_IN_U <= p[0] <= L['hi'][0] - ON_IN_U and L['lo'][1] + ON_IN_U <= p[1] <= L['hi'][1] - ON_IN_U and -ON_BELOW_U < h < ON_ABOVE_U)

    def mount(self, L, start, jump, replies=MOUNT_REPLIES):
        """Forecast of the hold from this state on (jump: its first reply also jumps). Returns its first action when the forecast
        ends with the marble at rest on the pad (replies=1: whatever the end), else None. As in lift.py, a reply is decided on the
        forecast of the state it will meet: the one at the end of the reply interval already in flight."""
        row0, m0, p0, p0yaw, clock = start; c = self.ctx; lib = c.lib; H = c.handle; buf = self.buf
        self.src[:] = row0; src = self.src.ctypes.data; m_cur = m0.ctypes.data; pm = p0.ctypes.data; py = p0yaw; first = None
        cx = .5 * (L['lo'][0] + L['hi'][0]); cy = .5 * (L['lo'][1] + L['hi'][1]); floor = L['pad'][2] - 3.
        for j in range(replies):
            out = buf[j & 1]
            res = lib.ms_reply(H, src, m_cur, pm, int(clock + 64 * j), 1, py, 0, c.dA, 0, out.ctypes.data, c.amb)
            if (res >> 8) or (res & 255) != 4 or out[3][2] < floor: return None
            r = out[3]; a = LIFT.push(r[0], r[1], r[3], r[4], cx, cy, 0., 0.)
            if first is None:
                if jump:
                    dx = LIFT.KP * (cx - r[0]) - LIFT.KD * r[3]; dy = LIFT.KP * (cy - r[1]) - LIFT.KD * r[4]
                    if math.hypot(dx, dy) < 1e-6: dx = cx - r[0]; dy = cy - r[1]
                    if math.hypot(dx, dy) < 1e-6: return None
                    a = ACT[(int(round(math.atan2(dy, dx) / (2 * math.pi / NH))) % NH, 1)]
                first = a
            m_cur = pm; pm = a[1]; py = a[2]; src = out[3].ctypes.data
        if replies == 1: return first
        r = buf[(replies - 1) & 1][3]
        rest = (L['lo'][0] + REST_IN_U <= r[0] <= L['hi'][0] - REST_IN_U and L['lo'][1] + REST_IN_U <= r[1] <= L['hi'][1] - REST_IN_U
                and abs(r[2] - (L['pad'][2] + r[9])) < .05 and math.hypot(r[3], r[4]) < REST_U_S)
        return first if rest else None

    # ------------------------------------------------------------ the drive to the pad
    def go_message(self, controller, message, state):
        """Phase go: the message with the pad's floor point as the only gem in play (the planner drives there), or None when the
        drive is over: the marble is at the pad (phase hold from here on) or the trip was given up."""
        trip = self.trip; L = trip['L']; now = HOOK.tick_of(state); p = state['position']
        if state.get('oob') or state.get('mode', 0) != 0: return message
        if (now - trip['since']) * REPLY_S > TRIP_LIMIT_S: self.give_up(controller, now, 'took too long'); return None
        if self.on_pad(L, p, float(state['radius'])): self.to('hold', now); controller.invalidate('teleport_hold'); return None
        g = self.model.gems[L['ga']]
        if math.hypot(p[0] - .5 * (L['lo'][0] + L['hi'][0]), p[1] - .5 * (L['lo'][1] + L['hi'][1])) < MOUNT_NEAR_U and p[2] > L['pad'][2] - 1.5:
            found = HOOK.start_of(self.ctx, message.dynamics, state, tuple(float(x) for x in g[:3]))
            for jump in ((0, 1) if found is not None else ()):
                a = self.mount(L, found[0], jump)
                if a is not None:
                    self.to('hold', now); trip['first'] = list(a[0]); trip['mount_until'] = now + MOUNT_REPLIES; HOOK.N['teleport_mount'] = HOOK.N.get('teleport_mount', 0) + 1
                    note('%.2f the hold takes over %s' % (now * REPLY_S, 'with a jump' if jump else 'as it is')); controller.invalidate('teleport_hold'); return None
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
        """After the planner's own decision: starts a trip by a pad for one of the three reasons at the top of this file."""
        model = self.model; now = HOOK.tick_of(state)
        in_play = [i['position'] for i in dynamics.get('items', []) if i.get('gem')]
        seen = tuple(sorted((round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 1)) for p in in_play))
        if seen != self.seen: self.seen = seen; self.last_change = now      # a pickup or a new group
        if now < self.cool_until or state.get('oob') or state.get('mode', 0) != 0: return
        gems = [g for g in (model.gem_index(p) for p in in_play) if g is not None]
        cell = model.cell_of(state['position'], state['velocity']) if gems else None
        if cell is None: return
        T = model.T; direct = min(int(T[g, cell]) for g in gems); best = None
        for L, v in zip(self.links, self.values(gems)):
            ta = int(T[L['ga'], cell])
            if v is None or ta == NO_WAY: continue
            s = ta * TICK_S + v
            if best is None or s < best[0]: best = (s, L)
        stalled = (now - self.last_change) * REPLY_S; why = None
        if best is None: pass
        elif direct == NO_WAY: why = 'no direct way'
        elif best[0] + FASTER_BY_S < direct * TICK_S: why = 'direct way %.1f s' % (direct * TICK_S)
        elif stalled > max(STALL_S, 2. * direct * TICK_S, best[0]): why = 'no gem for %.0f s on a direct way of %.1f s' % (stalled, direct * TICK_S)
        if why is None: self.need = 0; return
        self.need += 1      # one cell's reading can be a cell at an edge: the reason must hold for a while
        if self.need < NEED_REPLIES or best[0] + MIN_LEFT_S > left_s: return
        s, L = best; HOOK.N['teleport_start'] = HOOK.N.get('teleport_start', 0) + 1
        self.trip = dict(L=L, phase='go', since=now, phase_since=now)
        note('%.2f TRIP by the pad at %s to %s, about %.1f s to a gem (%s); from %s' % (now * REPLY_S, [round(float(v), 1) for v in L['pad']], [round(float(v), 1) for v in L['land']], s, why,
                                                                                        [round(float(v), 1) for v in state['position'][:3]]))
        controller.invalidate('teleport')

    def give_up(self, controller, now, why):
        note('%.2f trip given up in phase %s: %s' % (now * REPLY_S, self.trip['phase'], why))
        self.trip = None; self.need = 0; self.cool_until = now + int(COOL_S / REPLY_S); HOOK.N['teleport_left'] = HOOK.N.get('teleport_left', 0) + 1
        self.last_change = now
        controller.invalidate('teleport_left')
        return None

    def to(self, phase, now):
        note('%.2f %s -> %s' % (now * REPLY_S, self.trip['phase'], phase)); self.trip['phase'] = phase; self.trip['phase_since'] = now

    def step(self, controller, dynamics, state):
        """Phase hold: the reply that keeps the marble in the middle of the pad; None hands the decision back to the planner
        (the marble was moved, the trip was given up, or the drive is still on)."""
        trip = self.trip; L = trip['L']; now = HOOK.tick_of(state); p = state['position']; v = state['velocity']
        if state.get('oob') or state.get('mode', 0) != 0: return self.give_up(controller, now, 'off the map')
        c = .5 * (L['lo'] + L['hi'])
        if trip.get('first') is not None: first = trip['first']; trip['first'] = None; return first
        mounting = now < trip.get('mount_until', 0) and p[2] > L['pad'][2] - 1.      # the take-over forecast is still running its course
        if not self.on_pad(L, p, float(state['radius'])) and not (mounting and math.hypot(p[0] - c[0], p[1] - c[1]) < MOUNT_NEAR_U + 2.):
            if math.hypot(p[0] - L['dest'][0], p[1] - L['dest'][1]) < ARRIVE_U:
                note('%.2f trip done in %.1f s, at %s' % (now * REPLY_S, (now - trip['since']) * REPLY_S, [round(float(x), 1) for x in p[:3]]))
                self.trip = None; self.need = 0; self.cool_until = now + int(AFTER_S / REPLY_S); HOOK.N['teleport_done'] = HOOK.N.get('teleport_done', 0) + 1
                self.last_change = now      # the way from the destination gets its own time
                controller.invalidate('teleport_done')
                return None
            self.to('go', now); controller.invalidate('teleport_off_pad')      # rolled off: the planner drives back on
            return None
        if (now - trip['phase_since']) * REPLY_S > L['delay_s'] + HOLD_EXTRA_S: return self.give_up(controller, now, 'the pad did not move the marble')
        found = HOOK.start_of(self.ctx, dynamics, state, tuple(float(x) for x in L['pad']))
        a = self.mount(L, found[0], 0, 1) if found is not None else None
        return list((a if a is not None else LIFT.push(p[0], p[1], v[0], v[1], c[0], c[1], 0., 0.))[0])


# ---------------------------------------------------------------- attaching to the planner
TRAVEL = TeleportTravel()


def attach(hook):
    """Called once at the end of nav/trip_search/hook.py, after the lift option. Only the game's own planner process decides."""
    global HOOK
    HOOK = hook
    if not ENABLED or os.environ.get('T_ROLE', '') == 'searcher' or multiprocessing.current_process().name != 'MainProcess': return
    controller_class = hook.RE.ContinuousController; init, action = controller_class.__init__, controller_class.action

    def new_round(self, *args, **kwargs):
        init(self, *args, **kwargs); TRAVEL.new_round()

    def decide(self, message, remaining):
        if HOOK.MODEL[0] is None or LIFT.TRAVEL.ride is not None: return action(self, message, remaining)
        dynamics = message.dynamics; state = dynamics['native']['state']; ready = False
        try:
            ready = TRAVEL.load(self.engine, state)
            for _ in range(2):      # hold -> go (rolled off) and go -> hold (arrived) are both settled within this decision
                if not ready or TRAVEL.trip is None: break
                if TRAVEL.trip['phase'] == 'hold':
                    r = TRAVEL.step(self, dynamics, state)
                    if r is not None:
                        # planned_wait: the benches' stuck-marble rule (8 s without progress -> respawn) does not count the hold
                        self.last_rollout = None; self.decision_index += 1; self.planned_wait = True; return r, dict(WAY)
                else:
                    shown = TRAVEL.go_message(self, message, state)
                    if shown is not None: return action(self, shown, remaining)
        except Exception: ready = False; TRAVEL.trip = None; report_error()
        result = action(self, message, remaining)
        if ready and TRAVEL.trip is None and LIFT.TRAVEL.ride is None:
            try: TRAVEL.consider(self, dynamics, state, remaining * REPLY_S)
            except Exception: TRAVEL.trip = None; report_error()
        return result

    controller_class.__init__ = new_round; controller_class.action = decide
