"""nav/trip_search/respawn.py   Falling off the map as a way to travel.

Leaving the map puts the marble back at the spawn trigger nearest to its last touch, the trigger of the previous spawn skipped, and a
click makes that happen at once. When "go to an edge, fall, come back, go on from there" collects the whole gem group clearly faster
than what the planner has now, the way out is searched exactly (rs_search in nav/native/respawn.inc) and followed to the fall. With a
Super Speed in hand, shots off the map are tried too: any structure hit on the way counts as the last touch, so a shot into a tower can
bring the marble back on its far side.

Each map needs a table of its ways out, <model folder>/respawn.npz (tools/trip_models/build_respawn_table.py):
  pairs   (P, 2)      the two spawn triggers nearest to a last touch (-1: none)
  F       (cells, P)  16 ms ticks from a cell of the motion model until off the map with that pair (65535: no way)
  spawns  (S, 3)      the spawn triggers
  box     (6)         the in-bounds box, lo xyz and hi xyz
A map without the table plays as before. The rule is the same on every map. Switch for the baseline of a paired check: PQ_RESPAWN=0."""
import ctypes, math, multiprocessing, os, time, traceback
import numpy as np

import nav.trip_search.kmodel as KM
import nav.trip_search.trip_native as TN
import nav.trip_search.tripcore as TC
from nav.trip_search.tripcore import ACT, S_SIZE

ENABLED = os.environ.get('PQ_RESPAWN', '1') != '0'
LOG_FILE = os.environ.get('PQ_RESPAWN_LOG', '')

TICK_S, REPLY_S = .016, .064
NO_WAY = 65535                # in the time tables
SUPER_SPEED = 2               # state['held']
# When is a respawn worth it?
MIN_GAIN_S = .5               # it must promise at least this much ...
MIN_GAIN_SHARE = .12          # ... and at least this share of the time the planner needs without it
REPEAT_GAIN_S = 1.5           # and this much more for every respawn since the last pickup
SHOT_EXTRA_S = .3             # a Super Speed is used up
WAIT_REPLIES = 5              # after new gems appear the planner's own search answers first
# Seconds
TRAVEL_FACTOR = 1.25          # real travel time / the motion model's time
TRAVEL_FACTOR_SUPER_SPEED = 1.2
CLICK_S = .2                  # from leaving the map to standing at the spawn point
PLAN_EXTRA_S = .35            # a trip plan's real time over its search time
OPENING_FACTOR = 1.1          # the same for a plan that is only an opening
PICKUP_EXTRA_S = .15
SEARCH_BOX_S = .008           # time box of the search; without searcher processes (the sim): SIM_EXPANSIONS
SIM_EXPANSIONS = 400
# Super Speed shots
SHOT_AIMS = 64
SHOT_JUMPS = (-1, 2)          # the reply with the jump (-1: none)
SHOT_REPLIES = 14             # replies written out; the last one is repeated
SHOT_MAX_REPLIES = 100
SPAWN_CERTAIN_U = 1.          # the predicted trigger must be nearer than every other one by this much
FOLLOW_U = 1.5                # a plan is dropped when the marble is further than this from it

HOOK = None                   # nav.trip_search.hook, set by attach()


class _SearchArgs(ctypes.Structure):
    _fields_ = [('box', ctypes.c_double * 6), ('weight', ctypes.c_double), ('time_box_s', ctypes.c_double), ('bound', ctypes.c_double), ('yaw0', ctypes.c_double),
                ('clock0', ctypes.c_longlong), ('max_expansions', ctypes.c_longlong),
                ('npairs', ctypes.c_int), ('nspawns', ctypes.c_int), ('previous', ctypes.c_int), ('segment', ctypes.c_int)]


class _SearchOut(ctypes.Structure):
    _fields_ = [('t', ctypes.c_double), ('t_out', ctypes.c_double), ('expansions', ctypes.c_longlong),
                ('spawn', ctypes.c_int), ('nsegments', ctypes.c_int), ('npositions', ctypes.c_int)]


def note(message):
    if not LOG_FILE: return
    try:
        with open(LOG_FILE, 'a') as f: f.write(message + '\n')
    except OSError:
        pass


def report_error():
    counts = HOOK.N
    counts['err'] += 1
    if counts['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-900:], flush=True)


class Compiled:
    """The compiled searches of nav/native/respawn.inc on one map's engine and motion model."""

    def __init__(self, engine, model):
        from nav.native.marble_sim import NativeSim
        self.sim = NativeSim(engine, dll=TN.DLL); lib = self.sim.lib; P = ctypes.c_void_p
        lib.ts_model.restype = P; lib.ts_model.argtypes = [P, ctypes.c_int, ctypes.c_double]
        lib.rs_search.restype = ctypes.c_int; lib.rs_search.argtypes = [P] * 14
        lib.rs_shots.restype = None
        lib.rs_shots.argtypes = [P, P, P, P, ctypes.c_double, ctypes.c_longlong, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P, P, P, P]
        keys = np.load(os.path.join(model.path, 'keys.npy')).astype(np.int64)
        self.packed = np.ascontiguousarray(KM.pack_key(*(keys[:, i] for i in range(5))).astype(np.int64))
        self.model = lib.ts_model(self.packed.ctypes.data, len(self.packed), float(model.cx))
        self.actions = np.zeros((32, 7))      # per heading, without and with a jump: the move (6 numbers) and the camera yaw
        for heading in range(16):
            for jump in (0, 1):
                _, address, yaw = ACT[(heading, jump)][:3]; row = self.actions[heading * 2 + jump]
                row[:6] = np.array((ctypes.c_double * 6).from_address(address)); row[6] = yaw
        self.args = _SearchArgs(); self.out = _SearchOut(); self.segments = np.zeros((4096, 3), np.int32); self.positions = np.zeros((4096, 5))

    def search(self, start, table, after_pair, after_spawn, previous, bound):
        """The fastest way off the map in less than `bound` seconds (to the whole group collected), or None: (actions, positions)."""
        row, move, pending, yaw, clock = start; a = self.args
        a.box[:] = table['box']; a.weight = 1.2; a.bound = bound; a.yaw0 = yaw; a.clock0 = clock; a.previous = previous; a.segment = 3
        a.time_box_s = SEARCH_BOX_S if HOOK.NSEARCH else 0.; a.max_expansions = 1 << 40 if HOOK.NSEARCH else SIM_EXPANSIONS
        a.npairs = len(table['pairs']); a.nspawns = len(table['spawns'])
        after_pair = np.ascontiguousarray(after_pair, float); after_spawn = np.ascontiguousarray(after_spawn, float)
        found = self.sim.lib.rs_search(
            self.sim.handle, self.model, table['F'].ctypes.data, after_pair.ctypes.data, after_spawn.ctypes.data, table['spawns'].ctypes.data,
            row.ctypes.data, move.ctypes.data, pending.ctypes.data, self.actions.ctypes.data, ctypes.addressof(a), ctypes.addressof(self.out),
            self.segments.ctypes.data, self.positions.ctypes.data)
        if not found: return None
        actions = []
        for heading, jump, replies in self.segments[:self.out.nsegments].tolist(): actions += [(heading, jump)] + [(heading, 0)] * (replies - 1)
        return actions, [tuple(p) for p in self.positions[:self.out.npositions].tolist()]

    def shots(self, start, table, sequences, touch=None, positions=None):
        """Plays the reply sequences: (seconds until off the map, -1 when it stays on; replies used)."""
        row, move, pending, yaw, clock = start; n = len(sequences); t = np.zeros(n); replies = np.zeros(n, np.int32); box = np.ascontiguousarray(table['box'], float)
        self.sim.lib.rs_shots(
            self.sim.handle, row.ctypes.data, move.ctypes.data, pending.ctypes.data, yaw, clock, sequences.ctypes.data, n, SHOT_REPLIES, SHOT_MAX_REPLIES,
            box.ctypes.data, t.ctypes.data, replies.ctypes.data, None if positions is None else positions.ctypes.data, None if touch is None else touch.ctypes.data)
        return t, replies


class RespawnTravel:
    """The respawn option of the planner in one process. Per map: the table and the landings; per round: the last spawn and the plan."""

    def __init__(self):
        self.map_name = self.table = self.compiled = self.engine = None
        self.landings = {}            # spawn point -> (cell of the landing, seconds of the drop)
        self.shot_replies = None
        self.group = None; self.group_rest = None
        self.new_round()

    def new_round(self):
        self.previous = -1            # trigger of the last spawn
        self.last_seen = None         # (position, reply number, velocity) of the last decision
        self.plan = None
        self.search_from = 0          # no search before this reply number
        self.shot_from = 0
        self.respawns = 0             # since the last pickup
        self.gems = None; self.gems_since = None

    # ------------------------------------------------------------ the map
    def load(self, engine, state):
        """The way-out table of the map being played, or None. The landings need a state of the round (state may be None before it)."""
        name = os.environ.get('K_MAP'); model = HOOK.MODEL[0]
        if self.map_name != name:
            self.map_name = name; self.table = None; self.landings = {}; self.previous = -1; self.last_seen = None; self.plan = None
            path = None if model is None or isinstance(model, HOOK.NoModel) else os.path.join(model.path, 'respawn.npz')
            if path and os.path.exists(path):
                z = np.load(path)
                self.table = dict(pairs=z['pairs'].astype(int), F=np.ascontiguousarray(z['F']), spawns=np.ascontiguousarray(z['spawns'].astype(float)), box=[float(v) for v in z['box']])
        if self.table is None or model is None: return None
        if self.engine is not engine:
            try: self.compiled = Compiled(engine, model)
            except AttributeError:      # an older trip_sim.dll
                print('respawn travel is off: %s has no respawn searches, rebuild it with nav/native/build.ps1' % TN.DLL, flush=True); self.table = None; return None
            self.engine = engine; self.landings = {}
        if not self.landings and state is not None: self.find_landings(engine, state, model)
        return self.table

    def find_landings(self, engine, state, model):
        """Drops the marble from every spawn point (3 u above its trigger) to the floor, played in the compiled sim."""
        ctx = context(engine); row = np.empty(S_SIZE); still = [0.] * 3
        ctx.sim.pack(dict(state, velocity=still, spin=list(still), effects=[[False, 0] for _ in range(6)], held=0), row)
        for i, trigger in enumerate(self.table['spawns']):
            start = np.array(row); start[0:3] = trigger + [0., 0., 3.]; moves = np.zeros((2, 6)); fall_speed = 0.; self.landings[i] = (None, 0.)
            for reply in range(40):
                out = np.zeros((4, S_SIZE))
                r = ctx.lib.ms_reply(ctx.handle, start.ctypes.data, moves.ctypes.data, moves.ctypes.data + 48, reply * 64, 1, 0., 0, ctx.dA, 0, out.ctypes.data, ctx.amb)
                if (r >> 8) or (r & 255) != 4: break
                for tick in range(4):
                    if out[tick][5] > fall_speed + .5:      # the floor has stopped the fall
                        self.landings[i] = (model.cell_of([float(v) for v in out[tick][:3]], still), reply * REPLY_S + (tick + 1) * TICK_S); break
                    fall_speed = float(out[tick][5])
                if self.landings[i][1]: break
                start = np.array(out[3])

    # ------------------------------------------------------------ the round
    def track_spawn(self, state):
        """Keeps the trigger of the marble's last spawn: at the start of the round, then after every jump of its position to a spawn point."""
        p = [float(v) for v in state['position'][:3]]; now = HOOK.tick_of(state); last = self.last_seen
        self.last_seen = (p, now, [float(v) for v in state['velocity'][:3]])
        if last is None and self.previous >= 0: return      # known already (a check that starts in the middle of a round)
        jumped = last is None or now < last[1] - 200
        if not jumped and now >= last[1]:
            dt = (now - last[1]) * REPLY_S
            jumped = math.dist(p, last[0]) > 2.5 + 1.6 * dt * (math.hypot(*last[2]) + 6. * min(dt, 1.))
        if not jumped: return
        d = np.linalg.norm(self.table['spawns'][:, :2] - np.array(p[:2]), axis=1); k = int(d.argmin())
        if d[k] < 4.: self.previous = k; self.plan = None; note('%.2f spawn at trigger %d' % (now * REPLY_S, k))

    def follow(self, controller, dynamics, state):
        """The reply of the way out being followed. None: there is none, or the marble or its gem is not where the plan has it (dropped)."""
        plan = self.plan
        if plan is None: return None
        j = HOOK.tick_of(state) - plan['tick']; n = len(plan['where']) - 1
        if 0 < j <= n + 6:
            off = math.dist(state['position'], plan['where'][j][:3]) if j <= n else 0.
            gem_gone = not any(math.dist(plan['gem'], g) < .3 for g in gem_positions(dynamics))
            if off < FOLLOW_U and not (gem_gone and j < plan['last_floor']):
                HOOK.N['rs_follow'] += 1
                return plan_reply(plan, j)
            note('%.2f way out dropped at reply %d of %d: %.2f u off, gem gone %s' % (HOOK.tick_of(state) * REPLY_S, j, n, off, gem_gone))
        HOOK.N['rs_left'] += 1; self.plan = None; controller.invalidate('respawn_plan_left')
        return None

    # ------------------------------------------------------------ seconds
    def rest_of_group(self, gems):
        """Per gem of the group: seconds to collect the others after it, by the shortest order. A way is judged by the whole group, not by its first gem."""
        key = tuple(sorted(gems))
        if self.group == key: return self.group_rest
        model = HOOK.MODEL[0]; n = len(key); leg = np.zeros((n, n))
        for a, gem in enumerate(key):
            p = [float(v) for v in model.gems[gem][:3]]; cell = cell_near(model, p)
            for b, other in enumerate(key):
                if a == b: continue
                t = NO_WAY if cell is None else int(model.T[other, cell])
                leg[a, b] = TRAVEL_FACTOR * t * TICK_S if t != NO_WAY else 1. + math.dist(p, model.gems[other]) / 8.
        self.group = key; self.group_rest = dict(zip(key, nearest_next(leg) if n > 8 else shortest_orders(leg)))
        return self.group_rest

    def after_leaving(self, gems):
        """Per spawn point: seconds from leaving the map to the whole group collected, and the gem that comes first."""
        rest = self.rest_of_group(gems); model = HOOK.MODEL[0]; n = len(self.table['spawns']); seconds = np.full(n, np.inf); first = [None] * n
        for spawn, (cell, drop) in self.landings.items():
            if cell is None: continue
            for g in gems:
                t = int(model.T[g, cell]); s = CLICK_S + drop + TRAVEL_FACTOR * t * TICK_S + rest[g]
                if t != NO_WAY and s < seconds[spawn]: seconds[spawn] = s; first[spawn] = g
        return seconds, first

    def table_seconds(self, state, gems, cell):
        """Seconds to the whole group from here without a respawn, by the motion model."""
        model = HOOK.MODEL[0]; rest = self.rest_of_group(gems); factor = TRAVEL_FACTOR_SUPER_SPEED if held(state) == SUPER_SPEED else TRAVEL_FACTOR
        known = [factor * int(model.T[g, cell]) * TICK_S + rest[g] for g in gems if model.T[g, cell] != NO_WAY]
        # a spot without a time in the table: the distance at the planner's fast travel speed
        return min(known) if known else min(1. + math.dist(state['position'], model.gems[g]) / 15. + rest[g] for g in gems)

    def planner_seconds(self, controller, dynamics, state, info, gems, table_s, pickup):
        """The same with what the planner has now: a trip plan in hand, or the pickup its forecast holds."""
        rest = self.rest_of_group(gems); best = table_s; now = HOOK.tick_of(state); pending = list(dynamics['bridge_action'])
        for g, plan in HOOK.PLAN.items():
            if g not in gems or not plan.get('acts') or plan.get('where') is None: continue
            done = HOOK.on_plan(plan, state['position'], pending, now)
            if done is None and plan.get('tick') == int(getattr(controller.engine, 'decision_index', 0)): done = 0      # found just now
            if done is not None: best = min(best, (plan['t'] - done * REPLY_S) * (1. if plan.get('pre') is None else OPENING_FACTOR) + PLAN_EXTRA_S + rest[g])
        if pickup is not None: best = min(best, float(pickup) * REPLY_S + PICKUP_EXTRA_S + min(rest.values()))
        return best

    # ------------------------------------------------------------ the decision
    def consider(self, controller, dynamics, state, info, left_s):
        """After the planner's own decision: the first reply of a way out that is clearly faster than what the planner has now, or None."""
        model = HOOK.MODEL[0]; now = HOOK.tick_of(state)
        if now < self.search_from or state.get('oob') or state.get('mode', 0) != 0: return None
        gems = [g for g in (model.gem_index(p) for p in gem_positions(dynamics)) if g is not None]
        cell = model.cell_of(state['position'], state['velocity']) if gems else None
        if cell is None: return None
        HOOK.N['rs_asked'] += 1
        pickup = info.get('possible_pickup_interval'); pickup = pickup[0] if isinstance(pickup, (list, tuple)) and pickup else pickup
        table_s = self.table_seconds(state, gems, cell)
        planner_s = self.planner_seconds(controller, dynamics, state, info, gems, table_s, pickup)

        current = frozenset(gems)
        if self.gems is not None and self.gems - current: self.respawns = 0
        if self.gems is None or current - self.gems: self.gems_since = now
        self.gems = current
        if 0 <= now - self.gems_since < WAIT_REPLIES: return None

        after_spawn, first_gem = self.after_leaving(gems); pairs = self.table['pairs']
        target = np.where(pairs[:, 0] == self.previous, pairs[:, 1], pairs[:, 0]); after_pair = np.where(target >= 0, after_spawn[target], np.inf)
        ticks = self.table['F'][cell]; way_out = ticks.astype(float) * TICK_S; way_out[ticks == NO_WAY] = np.inf
        respawn_s = float((way_out + after_pair).min())
        gain = max(MIN_GAIN_S, MIN_GAIN_SHARE * min(planner_s, 60.)) + REPEAT_GAIN_S * self.respawns
        worth_it = respawn_s + gain < min(planner_s, left_s)

        if held(state) == SUPER_SPEED and now >= self.shot_from:
            self.shot_from = now + 2
            limit = min(planner_s, left_s, respawn_s + (gain if respawn_s + gain < planner_s else 99.)) - gain - SHOT_EXTRA_S
            plan = self.find_shot(controller, dynamics, state, gems, after_spawn, first_gem, limit) if float(after_spawn.min()) + .5 < limit else None
            if plan is not None:
                HOOK.N['rs_shot_start'] += 1
                note('%.2f SHOT OUT %.2f s off the map, trigger %d (previous %d), last touch near %s, the whole group after %.2f s in all; the planner now %.2f (%s), table %.2f, respawn without it %.2f; from %s'
                     % (now * REPLY_S, plan['t_out'], plan['spawn'], self.previous, rounded(plan['where'][-1]), plan['t'], planner_s, info.get('label'), table_s, respawn_s, rounded(state['position'])))
                return self.start(controller, plan, planner_s)
        if not worth_it:
            if LOG_FILE and respawn_s + gain < min(table_s, left_s) and now % 8 < 3:
                note('%.2f turned down: respawn %.2f, table way %.2f, the planner has %.2f (%s, pickup %s)' % (now * REPLY_S, respawn_s, table_s, planner_s, info.get('label'), pickup))
            return None

        start = start_state(controller.engine, dynamics, state, model.gems[gems[0]])
        if start is None: return None
        HOOK.N['rs_searched'] += 1; found = self.compiled.search(start, self.table, after_pair, after_spawn, self.previous, min(planner_s, left_s) - gain); out = self.compiled.out
        if found is None:
            HOOK.N['rs_none'] += 1; self.search_from = now + 3
            note('%.2f no way out in time: table %.2f, now %.2f, %d expansions' % (now * REPLY_S, respawn_s, planner_s, out.expansions))
            return None
        actions, positions = found; gem = first_gem[out.spawn]
        note('%.2f WAY OUT %.2f s off the map, trigger %d (previous %d), gem %d after %.2f s in all; the planner now %.2f (%s), table %.2f; %d expansions, from %s'
             % (now * REPLY_S, out.t_out, out.spawn, self.previous, gem, out.t, planner_s, info.get('label'), respawn_s, out.expansions, rounded(state['position'])))
        return self.start(controller, make_plan(start, positions, now, model.gems[gem], out.t, actions=actions), planner_s)

    def start(self, controller, plan, planner_s):
        self.plan = plan; self.respawns += 1; HOOK.N['rs_start'] += 1; HOOK.N['rs_saved'] += min(planner_s, 60.) - plan['t']
        controller.invalidate('respawn_plan')
        return plan_reply(plan, 0)

    def find_shot(self, controller, dynamics, state, gems, after_spawn, first_gem, limit):
        """The Super Speed shot off the map with the group collected soonest, when that is sooner than `limit` seconds, or None."""
        model = HOOK.MODEL[0]; start = start_state(controller.engine, dynamics, state, model.gems[gems[0]])
        if start is None: return None
        HOOK.N['rs_shots'] += 1; sequences, replies = self.shot_table(); n = len(sequences); touch = np.zeros((n, 3, 3))
        t, _ = self.compiled.shots(start, self.table, sequences, touch=touch)
        # the spawn point is certain only when every phase of the game's 50 ms look gives the same one, by a margin
        d = np.linalg.norm(touch[:, :, None] - self.table['spawns'][None, None], axis=3)
        if self.previous >= 0: d[:, :, self.previous] = 1e9
        nearest = d.argmin(2); two = np.partition(d, 1, axis=2); spawn = nearest[:, 0]
        certain = (nearest == nearest[:, :1]).all(1) & (two[:, :, 1] - two[:, :, 0] > SPAWN_CERTAIN_U).all(1)
        total = np.where((t > 0) & certain, t + after_spawn[spawn], np.inf); q = int(total.argmin())
        if not total[q] < limit: return None
        positions = np.zeros((1, SHOT_MAX_REPLIES, 5)); _, used = self.compiled.shots(start, self.table, np.ascontiguousarray(sequences[q:q + 1]), positions=positions)
        n = int(used[0]); s = int(spawn[q])
        return make_plan(start, [tuple(p) for p in positions[0, :n].tolist()], HOOK.tick_of(state), model.gems[first_gem[s]], float(total[q]),
                         replies=[replies[q][min(j, SHOT_REPLIES - 1)] for j in range(n)], t_out=float(t[q]), spawn=s)

    def shot_table(self):
        """The replies of every shot (aims x jumps), as sent and as moves for the compiled step."""
        if self.shot_replies is None:
            from nav.marble_dynamics.bridge import translated
            moves = np.zeros((SHOT_AIMS * len(SHOT_JUMPS), SHOT_REPLIES, 7)); sent = []
            for q in range(len(moves)):
                aim = math.pi - 2 * math.pi * (q // len(SHOT_JUMPS)) / SHOT_AIMS; jump_at = SHOT_JUMPS[q % len(SHOT_JUMPS)]; hold = 0; power = 0.; sent.append([])
                for j in range(SHOT_REPLIES):
                    reply = [1., 0., 0., 0., 1 if j == jump_at else 0, aim, 1 if j == 0 else 0, aim, 0.]; sent[-1].append(reply)
                    move, camera, hold, power = translated(list(reply), hold, power)
                    moves[q, j] = [move['x'], move['y'], move.get('yaw', 0.), 1. if move.get('jump') else 0., 1. if move.get('use') else 0., 0., float(camera[0]['value'])]
            self.shot_replies = (np.ascontiguousarray(moves), sent)
        return self.shot_replies


# ---------------------------------------------------------------- helpers
def held(state): return int(state.get('held', 0) or 0)


def rounded(p): return [round(float(v), 1) for v in p[:3]]


def gem_positions(dynamics): return [[float(v) for v in i['position'][:3]] for i in dynamics.get('items', []) if i.get('gem')]


def context(engine):
    if HOOK.CTX.get(id(engine)) is None: HOOK.CTX[id(engine)] = TC.Ctx(engine)
    return HOOK.CTX[id(engine)]


def start_state(engine, dynamics, state, gem):
    """The marble's exact state for the compiled searches: (row, current move, pending move, camera yaw, clock), or None."""
    found = HOOK.start_of(context(engine), dynamics, state, tuple(float(v) for v in gem))
    if found is None: return None
    (row, move, pending, yaw, clock), _ = found
    return np.ascontiguousarray(row), np.ascontiguousarray(move), np.ascontiguousarray(pending), yaw, clock


def make_plan(start, positions, tick, gem, t, actions=None, replies=None, **more):
    """where[j] = the marble after j replies. last_floor: until that reply the plan can still be given up when its gem is gone."""
    model = HOOK.MODEL[0]; where = [tuple(float(v) for v in start[0][:5])] + positions; last_floor = len(positions)
    for j in range(len(where) - 1, 0, -1):
        if model.cell_of(where[j][:3], (where[j][3], where[j][4], 0.)) is not None: last_floor = j + 1; break
    return dict(more, actions=actions, replies=replies, where=where, tick=tick, gem=[float(v) for v in gem[:3]], last_floor=last_floor, t=float(t))


def plan_reply(plan, j):
    """The reply number j of a plan; after its end the last heading is held until the marble is back."""
    n = len(plan['where']) - 1
    if plan['replies'] is not None: return list(plan['replies'][min(j, n - 1)])
    heading, jump = plan['actions'][min(j, n - 1)]
    return list(ACT[(heading, jump if j < n else 0)][0])


def cell_near(model, p):
    """The model's cell at rest at a gem: at its height, or the nearest known one a little above or below."""
    for dz in (0., .3, -.3, .6, -.6, -1., -1.5, -2., -2.5, -3.):
        cell = model.cell_of([p[0], p[1], p[2] + dz], [0., 0., 0.])
        if cell is not None: return cell
    return None


def nearest_next(leg):
    """For large groups: per start, the seconds of always going to the nearest gem left."""
    totals = []
    for a in range(len(leg)):
        left = set(range(len(leg))) - {a}; at = a; total = 0.
        while left: b = min(left, key=lambda x: leg[at, x]); total += leg[at, b]; left.discard(b); at = b
        totals.append(total)
    return totals


def shortest_orders(leg):
    """Per start, the seconds of the shortest order through all the others: best[set collected, at] over the sets, from the full one down."""
    n = len(leg); full = (1 << n) - 1; best = np.full((1 << n, n), np.inf); best[full, :] = 0.
    for done in range(full - 1, 0, -1):
        nxt = np.array([x for x in range(n) if not done >> x & 1]); after = best[[done | 1 << x for x in nxt], nxt]
        for at in range(n):
            if done >> at & 1: best[done, at] = float((leg[at, nxt] + after).min())
    return [float(best[1 << a, a]) for a in range(n)]


# ---------------------------------------------------------------- attaching to the planner
TRAVEL = RespawnTravel()


def attach(hook):
    """Called once at the end of nav/trip_search/hook.py. Only the game's own planner process decides about respawns, not its workers."""
    global HOOK
    HOOK = hook
    if not ENABLED or os.environ.get('T_ROLE', '') == 'searcher' or multiprocessing.current_process().name != 'MainProcess': return
    if not os.path.exists(TN.DLL): return      # the respawn searches have no Python form
    hook.N.update(rs_asked=0, rs_searched=0, rs_none=0, rs_start=0, rs_follow=0, rs_left=0, rs_saved=0., rs_shots=0, rs_shot_start=0)
    controller_class = hook.RE.ContinuousController; init, action = controller_class.__init__, controller_class.action

    def new_round(self, *args, **kwargs):
        init(self, *args, **kwargs)
        try: TRAVEL.load(self.engine, None); TRAVEL.shot_table(); TRAVEL.new_round()      # now, not at the first decision
        except Exception: report_error()

    def decide(self, message, remaining):
        if HOOK.MODEL[0] is None: return action(self, message, remaining)
        dynamics = message.dynamics; state = dynamics['native']['state']; ready = False; way = dict(label='respawn_way', cost=0., rejected=None, possible_pickup_interval=None)
        try:
            if TRAVEL.load(self.engine, state) is not None:
                ready = True; TRAVEL.track_spawn(state); reply = TRAVEL.follow(self, dynamics, state)
                if reply is not None: self.last_rollout = None; self.decision_index += 1; return reply, way
        except Exception: ready = False; report_error()
        result = action(self, message, remaining)
        if ready:
            try:
                reply = TRAVEL.consider(self, dynamics, state, result[1] or {}, remaining * REPLY_S)
                if reply is not None: return reply, way
            except Exception: TRAVEL.plan = None; report_error()
        return result

    controller_class.__init__ = new_round; controller_class.action = decide
