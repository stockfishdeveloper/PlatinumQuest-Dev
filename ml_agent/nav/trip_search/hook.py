"""nav/trip_search/hook.py   The trip search and the in-group optimizer (2026-12-28). Attached to the planner by
nav.trip_search.attach(); see that module for what it is, what was measured and how to switch it off.

Importing this module wraps the planner's entry points (search.search / assess / apply_two_level, the controller's _search,
parallel_search.evaluate_candidate / ParallelEvaluator.evaluate / worker_init, pad_hops.hop_specs):
  * On a longer trip the planner gets one more candidate, 'trip': a plan found by an exact forward search (tripcore) from the marble's
    TRUE state at this decision to the pickup of the target gem, guided by the map's offline motion model (kmodel.py). The planner's
    forecast, gates, braking backups and cost judge it like any other candidate.
  * The search runs in SEARCHERS dedicated processes a game (worker.py; engine + model each): at the START of a decision's search every
    one of them gets the same search with its own variant (weight:segment, SWGT) and works until EVAL_MS before the decision's deadline;
    the parent keeps the fastest plan and has the candidate workers forecast and score it.
  * OPENINGS: when no search of a decision gives a full plan, the best opening of the search trees (8-24 replies, braking from its end
    stays on the map) is followed while the search processes continue from its exact end; a continuation plan is spliced on.
  * While the marble is on the plan the rest is offered again at no cost; every IMP decisions a new search may replace it when faster.
  * In-group optimizer (group_opt.py): inside a gem group, the remaining gems' pickup order and moves are searched exactly.
  * A plan is offered only when its time is within RATIO x the model table's time (CRATIO for a continuation).
Without a model of the map (NoModel) no trip search starts and the planner drives as before.
In the sim (tools/sim_bench/full_round.py: no worker processes) the searches run inline with expansion budgets that stand for the time.
The defaults below are the settings of the real-game campaigns of 2026-12-28 (env T_* = test knobs)."""
import os, sys, math, time, atexit, json, traceback
import multiprocessing as mp
from multiprocessing.connection import wait as mp_wait
from collections import Counter
import numpy as np
import nav.trip_search as TS
import nav.trip_search.kmodel as KM
import nav.trip_search.tripcore as TC
import nav.trip_search.tripcore3 as T3
import nav.trip_search.tripcore4 as T4
import nav.trip_search.tripcore8 as T7
import nav.trip_search.group_opt as GO
from nav.trip_search.tripcore import ACT, TripProposal, TrackProposal, trip_search, move_row, S_SIZE, RPC
import nav.marble_dynamics.pad_hops as PH
import nav.marble_dynamics.search as S
import nav.marble_dynamics.reliability_eval as RE
KDIR = TS.MODEL_DIR
E = os.environ.get
BUDGET = int(E('T_BUDGET', 150)); BOX_S = float(E('T_BOX_MS', 60)) / 1000.; RATIO = float(E('T_RATIO', 1.5))
MIN_U = float(E('T_MIN_U', 12.)); MIN_T = float(E('T_MIN_T', 2.0)); GAP = int(E('T_GAP', 6)); IMP = int(E('T_IMP', 6)); IMP_S = float(E('T_IMP_S', .25))
TRACK = E('T_TRACK', '0') == '1'; TRACK_U = float(E('T_TRACK_U', 1.5)); LOG = E('T_LOG', ''); DBG = E('T_DBG', '')
if DBG: DBG = '%s.%d' % (DBG, os.getpid())
TAIL = E('T_TAIL', '1') == '1'      # a plan that reaches the gem fast is forecast with more braking replies after it (an end at 18 u/s or more is rejected)
ON_U = float(E('T_ON_U', .15))      # 'on the plan' = within this of the plan's position at a reply start (sim: exact; real game: a little looser)
APP = float(E('T_APP', 0.))        # > 0: a plan may also end NEAR the gem (the table's rest at most this many seconds); the planner's own pickup moves finish
WORKER = E('T_WORKER', '1') == '1'; WBUDGET = int(E('T_WBUDGET', 2000)); WBOX_S = float(E('T_WBOX_MS', 150)) / 1000.; MARGIN_S = float(E('T_MARGIN_MS', 30)) / 1000.
NSEARCH = int(E('T_SEARCHERS', 4)) if E('T_ROLE', '') != 'searcher' else 0; EVAL_S = float(E('T_EVAL_MS', 40)) / 1000.
# a search variant = weight or weight:segment (replies an action is held at least; 12-28: mixed segment lengths plan 49-59 percent of the
# Duplex test trips at once in 85 ms where four weights at segment 3 plan 35 percent)
VARIANTS = '2:3,3:6,3:8,2:10,3:4,1.5:6'      # the first four = the best four of the offline test (four search processes)
def _wl(s):
    out = []
    for x in s.split(','):
        x = x.strip()
        if not x: continue
        w, _, sg = x.partition(':'); out.append((None if w == 'd' else float(w), int(sg) if sg else 3))
    return out
SWGT = _wl(E('T_SWGT', '2:3,3:6,3:8,2:10'))
SELFTEST = E('T_SELFTEST', '0') == '1'      # sim only: the worker path run in this process (pickle round trip, solve, absorb), box T_WBOX_MS on the real clock
GAPF = int(E('T_GAPF', 2)); VARS = [None] + [float(v) for v in E('T_VAR', '').split(',') if v.strip()]      # search weights of the search candidates (None = T_WGT)
FAIR = float(E('T_FAIR', 0.)); FAIR_H = int(E('T_FAIR_H', 48))     # the pickup credit taken back from a trip plan whose pickup lies beyond the standard horizon
PRE = E('T_PRE', '1') == '1'; KMIN = int(E('T_KMIN', 8)); KMAX = int(E('T_KMAX', 24)); CHAIN = int(E('T_CHAIN', 1)); FORCE = E('T_FORCE', '1') == '1'; CLEAD = int(E('T_CLEAD', 2))
SEQ = E('T_SEQ', '1') == '1'; SEQ_U = float(E('T_SEQ_U', 1.5)); KEEP = E('T_KEEP', '1') == '1'; STAGE = E('T_STAGE', '1') == '1'; KEEP_M = int(E('T_KEEP_M', 2)); KEEP_END = int(E('T_KEEP_END', 16)); TASK = [None]; KEEPP = [None]
PRE_RATIO = float(E('T_PRE_RATIO', 1.5)); CRATIO = float(E('T_CRATIO', 1.8)); EXP_RATE = float(E('T_EXP_RATE', 1300.)); SIMB = int(E('T_SIMB', 110)); CONT_X = float(E('T_CONT_X', 1e9))      # a continuation search improves its plan until its time is up
SIMW = _wl(E('T_SIMW', VARIANTS))[:int(E('T_SIMN', 4))]; CWGT = _wl(E('T_CWGT', VARIANTS))
MPC = E('T_MPC', '1') == '1'; GBOX = float(E('T_GBOX_MS', 60)) / 1000.; GCUT = E('T_GCUT', '0') == '1'; GWARM = int(E('T_GWARM', 6)); MPCW = {}
GRP = E('T_GRP', '0') == '1'; GLEAD = int(E('T_GLEAD', 24)); GLMIN = int(E('T_GLMIN', 2)); GRATE = float(E('T_GRATE', 1200.)); GPROC = int(E('T_GPROC', 4)); GEMS = [None]; NEXTG = [None]
POW = E('T_POW', '1') == '1'; POWQ = [int(v) for v in E('T_POWQ', '0,1,2,3').replace(':', ',').split(',') if v.strip()]      # the search variants (by index) that may use a held Super Speed and the Blast
WPE = {}      # the sim: replies stepped and expansions of the plain searches, by segment length
MODEL = [None]; CTX = {}; PLAN = {}; CACHE = {}; PENDING = {}; BUSY = {}; ENG = [None]; BLOCKED = [0.]; PRE_DI = [-1]
POOL = dict(procs=[], conns=[], ready=[], init=None); INIT = [None]; JOB = [0]


def stop_searchers():
    for c in POOL['conns']:
        try: c.send(('stop',))
        except Exception: pass
    for p in POOL['procs']:
        try:
            p.join(timeout=.3)
            if p.is_alive(): p.terminate()
        except Exception: pass
    for c in POOL['conns']:
        try: c.close()
        except Exception: pass
    POOL.update(procs=[], conns=[], ready=[], init=None, map=None)


def searchers_ready():
    """Starts the search processes of this round's worker pool when needed; True when at least one is ready for a job."""
    if not NSEARCH or INIT[0] is None: return False
    if POOL['init'] is not INIT[0]:
        stop_searchers(); from nav.trip_search import worker as tripworker
        ctx = mp.get_context('spawn')
        # 2026-12-29: the parent's __main__ script is hidden while the processes start, as parallel_search.ParallelEvaluator does. A
        # spawned child otherwise re-runs it, and p.start() waits for that: with tools/realtime_bench.py as __main__ the four starts
        # took over 4 s on the planner thread at the first decision of a real-time round (the round failed: no reply after 4 s).
        main = sys.modules.get('__main__'); saved = (getattr(main, '__spec__', None), getattr(main, '__file__', None))
        try:
            if main is not None:
                main.__spec__ = None
                if hasattr(main, '__file__'): del main.__file__
            for i in range(NSEARCH):
                a, b = ctx.Pipe(); p = ctx.Process(target=tripworker.main, args=(b, INIT[0]), daemon=True); p.start(); b.close()
                POOL['procs'].append(p); POOL['conns'].append(a); POOL['ready'].append(False)
        finally:
            if main is not None:
                main.__spec__ = saved[0]
                if saved[1] is not None: main.__file__ = saved[1]
        POOL['init'] = INIT[0]; POOL['map'] = E('K_MAP')
        print('TRIPHOOK10 %d search processes started' % NSEARCH, flush=True)
    for i, c in enumerate(POOL['conns']):
        if POOL['ready'][i] is False:
            try:
                while c.poll():
                    m = c.recv()
                    if m[0] == 'ready': POOL['ready'][i] = True
                    elif m[0] == 'fatal': POOL['ready'][i] = None; N['dead'] += 1; print('TRIPHOOK10 search process died:', m[1], flush=True)
            except Exception: POOL['ready'][i] = None; N['dead'] += 1
    return any(r is True for r in POOL['ready'])


def dispatch(props, engine, g, di):
    """The search jobs of this decision: one per ready search process (each prop carries its weight)."""
    dl = getattr(engine, 'planning_deadline', None)
    wall = time.time() + (min(WBOX_S, float(dl) - time.perf_counter() - EVAL_S) if dl is not None else WBOX_S)
    jobs = {}; now_ = time.time(); live = [i for i, r in enumerate(POOL['ready']) if r is True and BUSY.get(i, 0.) <= now_]
    for i, prop in zip(live, props):
        c = POOL['conns'][i]
        try:
            while c.poll(): c.recv()      # a result that came after its decision
            JOB[0] += 1; c.send(('job', JOB[0], prop, wall)); jobs[JOB[0]] = (i, prop); N['jobs'] += 1
        except Exception: POOL['ready'][i] = None; N['dead'] += 1
    PENDING.clear(); PENDING.update(di=di, g=g, jobs=jobs, wall=wall)


def collect():
    """[(prop, record or None)] of the pending jobs, waiting until just after their deadline."""
    jobs = PENDING.get('jobs') or {}; wall = PENDING.get('wall', 0.); out = {}
    while len(out) < len(jobs):
        conns = {id(POOL['conns'][i]): (jid, i) for jid, (i, _) in jobs.items() if jid not in out and POOL['ready'][i] is True}
        if not conns: break
        ready = mp_wait([POOL['conns'][i] for _, i in conns.values()], max(0., wall + .008 - time.time()))
        if not ready: break
        for c in ready:
            jid, i = conns[id(c)]
            try: m = c.recv()
            except Exception: POOL['ready'][i] = None; N['dead'] += 1; out[jid] = None; continue
            if m[0] == 'res' and m[1] == jid: out[jid] = m[2]
            elif m[0] == 'fatal': POOL['ready'][i] = None; N['dead'] += 1; out[jid] = None; print('TRIPHOOK10 search process died:', m[1], flush=True)
    return [(prop, out.get(jid)) for jid, (i, prop) in jobs.items()]

atexit.register(stop_searchers)
N = dict(pow_sent=0, pow_blast_ok=0, pow_held=0, pow_plans=0, pow_blasts=0, pow_uses=0, pow_gain_s=0., pow_cont=0, mpc_warm=0, mpc_next=0, mpc_jobs=0, mpc_job_found=0, mpc_found=0, mpc_chosen=0, mpc_calls=0, mpc_roll=0, leg_start=0, leg_found=0, leg_none=0, leg_late=0, leg_jobs=0, leg_notime=0, leg_end=0, leg_busy=0, leg_s=0., leg_roll=0, leg_offer=0, seq=0, reanchor=0, keep_nopick=0, keep_yield_end=0, keep_target=0, keep_forced=0, keep_start=0, keep_yield_sooner=0, keep_yield_item=0, keep_same=0, staged=0, pre_start=0, pre_used=0, pre_cleared=0, pre_follow=0, pre_found=0, pre_fail=0, pre_chain=0, pre_off=0, pre_rejected=0, pre_forced=0, pre_yield=0, pre_late=0, pre_short=0, pre_replies=0, pre_plan_s=0., pre_table_s=0., cont_jobs=0, blocked_ms=0., approach=0, calls=0, searched=0, found=0, none=0, guard=0, late=0, notime=0, werr=0, sent=0, alt=0, jobs=0, job_late=0, eval2=0, eval_skipped=0, left_ms=0., win_ms=0., decisions_found=0, dead=0, offtable=0, exact=0, track=0, improved=0, imp_tried=0, exp=0, wall=0., plan_s=0., table_s=0., err=0)
GATES = Counter()


class NoModel:
    """Stand-in for a map without a motion model: gems are indexed as they appear, no table time (so no trip search starts)."""
    def __init__(self): self.gems = []; self.n = 0; self._ix = {}
    def gem_index(self, pos):
        k = (round(float(pos[0]), 1), round(float(pos[1]), 1), round(float(pos[2]), 1)); i = self._ix.get(k)
        if i is None: i = self._ix[k] = len(self.gems); self.gems.append(np.array([float(v) for v in pos[:3]]))
        return i
    def time(self, p, v, g): return None


def load_model(name, keep=False):
    """keep (2026-12-29, real-time play): search processes already running for this map stay (a search process keeps nothing between
    jobs; restarting them costs ~10 s, the first seconds of the round). A new worker pool still restarts them (searchers_ready)."""
    MODEL[0] = KM.load(os.path.join(KDIR, name))
    if MODEL[0] is None and E('T_NOMODEL', '1') == '1': MODEL[0] = NoModel()
    CTX.clear(); CTX.clear(); PLAN.clear(); CACHE.clear(); PENDING.clear(); BUSY.clear()
    if not (keep and POOL.get('map') == name): stop_searchers()
    if DBG:
        try: open(DBG, 'a').write('0.00 MAP %s hook %s pid %d role %s\n' % (name, os.path.basename(__file__), os.getpid(), E('T_ROLE', '') or mp.current_process().name))
        except Exception: pass
    print('TRIPHOOK10 model %s: %s (budget %d, box %.0f ms, ratio %.2f, improve every %d, approach %.1f s; worker form %s, box %.0f ms, margin %.0f ms, weights %s; searchers %d weights %s)' % (name, 'none' if MODEL[0] is None else '%s, %d cells' % (type(MODEL[0]).__name__, MODEL[0].n), BUDGET, BOX_S * 1000, RATIO, IMP, APP, WORKER, WBOX_S * 1000, MARGIN_S * 1000, VARS, NSEARCH, SWGT[:NSEARCH]), flush=True)

if E('K_MAP'): load_model(E('K_MAP'))      # a candidate worker or a search process: the parent set K_MAP before the round (nav.trip_search.start_round)


DBGL = int(E('T_DBGL', 1))      # 1 = the search pipeline lines only, 2 = everything
def dbg(di, msg):
    if DBG:
        if DBGL < 2 and msg.startswith(('   assess', 'LINEG', 'RANK', 'UNDER', 'chosen')): return
        try: open(DBG, 'a').write('%.2f %s\n' % (di * .064, msg))
        except Exception: pass


KIND = ['pickup']
def tail_of(speed):
    if KIND[0] == 'approach': N['approach'] += 1; return 0      # an approach plan ends rolling near the gem: no braking replies after it
    return 2 + (min(12, max(0, int(math.ceil((speed - 15.5) / .6)))) if TAIL else 0)


def start_of(c, dyn, state, gemt):
    """The search start (state row, move in effect, reply in flight, clock) and the floor height, or None when the state is not a
    rolling start (a use / Blast on its way, the powerup camera hold)."""
    native = dyn['native']
    if state.get('oob') or state.get('mode', 0) != 0 or int(dyn.get('pow_yaw_hold', 0) or 0): return None
    pend = list(dyn['bridge_action'])
    if len(pend) > 6 and (pend[6] or (len(pend) > 8 and pend[8])): return None
    row0 = np.empty(S_SIZE); c.sim.pack(state, row0); pm = native['pending_move']
    m0 = np.array([pm['x'], pm['y'], pm.get('yaw', 0.), 1. if pm.get('jump') else 0., 1. if pm.get('use') else 0., 1. if pm.get('trigger1') else 0.]); p0 = np.zeros(6)
    p0yaw = move_row(pend, p0); p0[4] = p0[5] = 0.
    zfloor = min(float(state['position'][2]), gemt[2]) - 25.
    return (row0, m0, p0, p0yaw, int(native['frame_clock_ms'])), zfloor


def run_search(c, M, g, gemt, dyn, state, bound=None):
    """A search from the marble's true state now, in this process. Returns (acts, seconds, expansions, where, wall) or
    (None, expansions, wall); None when the state is not a rolling start."""
    so = start_of(c, dyn, state, gemt)
    if so is None: return None
    st_, zfloor = so; w = RPC(); te_ = (w + BOX_S) if BOX_S else 1e18
    if APP: res = T3.trip_search3(c, M, g, gemt, st_, zfloor, te_, BUDGET, bound, approach_s=APP); KIND[0] = T3.LAST_KIND[0]
    else: res = trip_search(c, M, g, gemt, st_, zfloor, te_, BUDGET, bound); KIND[0] = 'pickup'
    wall = RPC() - w
    N['wall'] += wall; N['exp'] += res[1] if res[0] is None else res[2]
    return tuple(res) + (wall,)


class SearchProposal(TripProposal):
    """The search as a candidate (worker form). Until solved it is an empty plan; solve() fills the replies in."""
    def __init__(self, g, gemt, st, zfloor, bound, table_s, role, wgt, di, fails, on=0):
        TripProposal.__init__(self, [], 2)
        self.g = int(g); self.gemt = gemt; self.st = st; self.zfloor = zfloor; self.bound = bound; self.table_s = table_s
        self.role = role; self.wgt = wgt; self.di = int(di); self.fails = int(fails); self.on = int(on); self.status = None
        self.want_pre = False; self.exp = None; self.pre_s = 0.      # opening wanted when no plan; the sim's expansion budget; seconds of opening before a continuation's start
        self.seg = 3; self.blast = None; self.held = 0; self.pw = (None, 0)      # the powers this search may use; the powers there are
        if isinstance(wgt, tuple): self.wgt, self.seg = wgt[0], int(wgt[1])


def powers(engine, dyn, state):
    """(Blast context or None, held powerup the search may use: 2 = Super Speed, 1 = Super Jump, else 0) a trip search may use now. The Blast only when the planner itself
    may fire it (not reserved, no pad gate); the context carries the meter value, the mass and the gravity direction."""
    if not POW: return (None, 0)
    bl = None
    try:
        b = dyn.get('blast')
        if b is not None and b.get('enabled') and not getattr(engine, 'blast_reserved', False) and not getattr(engine, '_pad_gate_now', False):
            bl = dict(b); bl['mass'] = float(state['parameters']['mass']); bl['gravity'] = [float(v) for v in state['gravity_direction']]
    except Exception: bl = None
    held = int(state.get('held', 0) or 0)
    return (bl, held if held in T7.UHELD else 0)


def give_powers(props, engine, dyn, state, q0=0):
    pw = powers(engine, dyn, state)
    if pw[0] is not None: N['pow_blast_ok'] += 1
    if pw[1]: N['pow_held'] += 1
    for q, p in enumerate(props):
        p.pw = pw
        if (q + q0) in POWQ and (pw[0] is not None or pw[1]): p.blast, p.held = pw; N['pow_sent'] += 1
    return props


def pre_powers(pw, acts):
    """The powers left at the end of an opening: the meter charged along it (emptied by a Blast), the Super Speed unless used."""
    bl, held = pw
    if bl is not None:
        step = (64. / float(bl['charge_ms'])) if bl.get('charging', True) else 0.; v = float(bl['value'])
        for a in acts: v = 0. if T7.BK <= a[0] < T7.UK else min(1., v + step)
        bl = dict(bl); bl['value'] = v
    if held and any(a[0] >= T7.UK for a in acts): held = 0
    return (bl, held)


class MpcProposal(SearchProposal):
    '''An every-decision group plan as a search candidate: empty until solved (solve -> gopt.solve_mpc).'''
    def __init__(self, g, gemt, st, zfloor, di, targets, Bt, seed, vseed, sig, rs, phase):
        TripProposal.__init__(self, [], 2)
        self.g = int(g); self.gemt = gemt; self.st = st; self.zfloor = float(zfloor); self.di = int(di); self.targets = [tuple(float(v) for v in t[:3]) for t in targets]; self.Bt = Bt
        self.seed = seed; self.vseed = vseed; self.sig = sig; self.rs = int(rs); self.phase = int(phase); self.role = 'mpc'; self.status = None; self.exp = None; self.want_pre = False
        self.bound = None; self.table_s = 0.; self.wgt = None; self.fails = 0; self.on = 0; self.pre_s = 0.; self.seg = 3; self.meta = None


def mpc_specs(engine, M, g, gemt, c, dyn, state, di, pool):
    '''The every-decision group plan of this decision as search candidates (the real game: one per free search process, unsolved; the
    sim: solved inline with a rollout budget, the best one).'''
    if not MPC: return []
    gems = GEMS[0] or []; A = tuple(float(v) for v in gemt[:3])
    if not any(math.dist(q, A) < .1 for q in gems): return []
    so = start_of(c, dyn, state, gemt)
    if so is None: return []
    N['mpc_calls'] += 1; others = [q for q in gems if math.dist(q, A) > .1]; B = min(others, key=lambda q: math.dist(q, A)) if others else None; nx = NEXTG[0]
    try: nf = (getattr(engine, 'next_for', None) or {}).get(S.goal_key(np.asarray(A)))      # the planner's own next gem: its two-gem ranking times the plan to THAT gem
    except Exception: nf = None
    Bn = None
    if nf is not None: Bn = next((q for q in others if math.dist(q, [float(v) for v in nf[:3]]) < .5), None)
    if Bn is None and nx is not None and B is not None and math.dist(nx[0], A) < .5: Bn = next((q for q in others if math.dist(q, nx[1]) < .5), None)
    if Bn is not None: B = Bn; N['mpc_next'] += 1
    Bt = None if B is None else tuple(round(float(v), 2) for v in B[:3]); targets = [A] + ([B] if B is not None else [])
    zf = min([float(state['position'][2])] + [float(t[2]) for t in targets]) - 25.; phase = di % GO.SEGL
    w = MPCW.get(g); warm = None
    if w is not None and 0 < di - w.get('di', -99) <= GWARM and w.get('B') == Bt and w.get('seed') is not None:      # the planner searches every 2-3 decisions: the guess is shifted by the segments passed
        k = di // GO.SEGL - w['di'] // GO.SEGL; warm = dict(seed=(list(w['seed'][k:]) + [0.] * GO.NSEG)[:GO.NSEG], vseed=w.get('vseed')); N['mpc_warm'] += 1
    var = [(True, .25), (True, .5), (False, .5), (True, .12)] if warm is not None else [(False, .5), (False, .7), (False, .35), (False, .5)]
    mk = lambda q: MpcProposal(g, gemt, so[0], zf, di, targets, Bt, warm['seed'] if (warm is not None and var[q % 4][0]) else None, warm['vseed'] if (warm is not None and var[q % 4][0]) else None, var[q % 4][1], di * 11 + q, phase)
    if pool is not None:
        return [('lineg', mk(q)) for q in range(len(weights()))]
    best = None
    for q in range(GPROC):
        p = mk(q); p.exp = max(16, int(GRATE * GBOX))
        try: meta = solve(p, engine)
        except Exception: meta = dict(status='error', err=traceback.format_exc()[-600:])
        absorb(p, dict(trip=meta))
        if p.status == 'found' and (best is None or p.t < best.t): best = p
    if best is None: return []
    N['mpc_found'] += 1; MPCW[g] = dict(di=di, seed=best.meta.get('seed'), vseed=best.meta.get('vseed'), B=Bt)
    return [('lineg', TripProposal(best.acts, best.steps))]


def solve(prop, engine, wall_deadline=None):
    """Worker side: the search, boxed by the decision's deadline (a search process: by the wall-clock deadline of its job; the sim: by
    the proposal's expansion budget). Returns the record the parent absorbs; 'pre' = the best opening when one was asked for."""
    M = MODEL[0]
    if M is None: return dict(status='nomodel')
    c = CTX.get(id(engine))
    if c is None: c = CTX[id(engine)] = TC.Ctx(engine)
    if getattr(prop, 'role', None) == 'mpc':
        te = (RPC() + (float(wall_deadline) - time.time())) if wall_deadline is not None else None
        if te is None and not getattr(prop, 'exp', None):
            dl = getattr(engine, 'planning_deadline', None); te = RPC() + WBOX_S
            if dl is not None: te = min(te, float(dl) - MARGIN_S)
        meta = GO.solve_mpc(c, prop.st, prop.targets, prop.zfloor, t_end=te, rollouts=getattr(prop, 'exp', None) if te is None else None, seed=prop.seed, vseed=prop.vseed, rs=prop.rs, sig=prop.sig, phase=prop.phase, cut=GCUT)
        if meta.get('status') == 'found': meta['tail'] = 2 + (min(12, max(0, int(math.ceil((meta['speed'] - 15.5) / .6)))) if TAIL else 0)
        return meta
    if getattr(prop, 'role', None) == 'leg':
        te = (RPC() + (float(wall_deadline) - time.time())) if wall_deadline is not None else None
        return GO.solve(c, prop.st, prop.targets, prop.zfloor, t_end=te, rollouts=getattr(prop, 'exp', None) if te is None else None, seed=prop.seed, rs=prop.rs)
    w = RPC(); dl = None if SELFTEST else getattr(engine, 'planning_deadline', None); te = w + WBOX_S; budget = WBUDGET
    if dl is not None: te = min(te, float(dl) - MARGIN_S)
    if wall_deadline is not None: te = w + (float(wall_deadline) - time.time()); budget = 1 << 30
    if getattr(prop, 'exp', None): te = 1e18; budget = int(prop.exp)
    if te - w < .008: return dict(status='notime', exp=0, wall=0., win=max(0., te - w))
    part = dict(kmin=KMIN, kmax=KMAX) if getattr(prop, 'want_pre', False) else None; T7.SEG = int(getattr(prop, 'seg', 3) or 3)
    mw = 1 << 60; pwr = getattr(prop, 'blast', None) is not None or bool(getattr(prop, 'held', 0)); sim_ = bool(getattr(prop, 'exp', None))
    if sim_ and pwr:      # the sim: a search with powers gets the WORK (replies stepped) a plain search does in its expansions
        a_ = WPE.get(T7.SEG); mw = int(prop.exp * (a_[0] / a_[1] if a_ and a_[1] >= 200 else 7. * T7.SEG + 8.))
    res = T7.trip_search8(c, M, prop.g, prop.gemt, prop.st, prop.zfloor, te, budget, prop.bound, wgt=prop.wgt, approach_s=APP, partial=part, first_x=CONT_X if prop.role == 'cont' else 3.,
                          blast=getattr(prop, 'blast', None), held=getattr(prop, 'held', 0), maxwork=mw); kind = T3.LAST_KIND[0]
    if sim_ and not pwr: a_ = WPE.setdefault(T7.SEG, [0., 0.]); a_[0] += T7.LAST_WORK[0]; a_[1] += (res[1] if res[0] is None else res[2])
    wall = RPC() - w; win = min(te - w, 99.); pre = None
    if part is not None and part.get('acts'):
        pre = dict(acts=list(part['acts']), where=[tuple(float(x) for x in p) for p in part['where']], n=int(part['n']), row=part['row'], m0=part['m0'], p0=part['p0'], py=float(part['py']),
                   h=float(part['h']), est=float(part['est']), speed=float(part['speed']), pw=pre_powers(getattr(prop, 'pw', None) or (None, 0), part['acts']))
    if res[0] is None: return dict(status='none', exp=int(res[1]), wall=wall, win=win, pre=pre)
    acts, tsec, nexp, where = res
    if prop.role in ('new', 'cont') and tsec > (CRATIO if prop.role == 'cont' else RATIO) * prop.table_s - getattr(prop, 'pre_s', 0.): return dict(status='guard', exp=int(nexp), wall=wall, t=float(tsec), win=win, pre=pre)
    KIND[0] = kind; tail = tail_of(TC.LAST_SPEED[0])
    return dict(status='found', acts=list(acts), where=[tuple(float(x) for x in p) for p in where], t=float(tsec), exp=int(nexp), wall=wall, tail=int(tail), kind=kind, win=win,
                blasts=int(T7.LAST_BLASTS[0]), uses=int(T7.LAST_USES[0]))


# ---------------------------------------------------------------- openings (parent side)
def pre_pick(metas, T0, done_s=0.):
    """The opening to follow when no search gave a plan: the one whose most promising node promises the least total time."""
    best = None
    for m in metas:
        p = (m or {}).get('pre')
        if p and p['n'] >= KMIN and done_s + p['est'] <= PRE_RATIO * T0 and (best is None or p['est'] < best['est']): best = p
    return best


def pre_start(g, gemt, zfloor, clock0, pre, T0, di, tick, chain, base=None, on=0):
    """PLAN[g] becomes the opening (after `base`, the replies already planned before it) and the continuation searches start from its
    exact end. False when the opening is too short to give a continuation search any time."""
    acts = (list(base['acts']) if base else []) + list(pre['acts']); where = (list(base['where'][:len(base['acts'])]) if base else []) + list(pre['where']); n = len(acts)
    budget_s = (n - CLEAD - on - 1) * .064 - .01
    if budget_s < .12: N['pre_short'] += 1; return False
    st = (np.asarray(pre['row'], dtype=float), np.asarray(pre['m0'], dtype=float), np.asarray(pre['p0'], dtype=float), float(pre['py']), int(clock0) + n * 64)
    info = dict(n=n, T0=float(T0), chain=int(chain), clock0=int(clock0), zfloor=zfloor, gemt=gemt, jobs=None, res=None, wall=None, di=int(di))
    props = []
    pw = pre.get('pw') or (None, 0)
    for q_, wv in enumerate(CWGT):
        p = SearchProposal(g, gemt, st, zfloor, None, float(T0), 'cont', wv, di, 0); p.pre_s = n * .064; p.want_pre = chain < CHAIN; p.pw = pw; props.append(p)
        if POW and q_ in POWQ and (pw[0] is not None or pw[1]): p.blast, p.held = pw; N['pow_cont'] += 1
    if NSEARCH:                                                 # the real game: the search processes, each until the wall-clock deadline
        live = [i for i, r in enumerate(POOL['ready']) if r is True] if POOL['init'] is not None else []
        wall = time.time() + budget_s; jobs = {}
        for i, p in zip(live, props):
            cn = POOL['conns'][i]
            try:
                while cn.poll(): cn.recv()
                JOB[0] += 1; cn.send(('job', JOB[0], p, wall)); jobs[JOB[0]] = (i, p); BUSY[i] = wall; N['cont_jobs'] += 1
            except Exception: POOL['ready'][i] = None; N['dead'] += 1
        if not jobs: return False
        info.update(jobs=jobs, wall=wall, got={})
    else:                                                       # the sim: inline now, shown when the marble is CLEAD replies from the opening's end
        res = []
        for p in props:
            p.exp = max(60, int(EXP_RATE * budget_s * 5. / (p.seg + 2)))
            try: meta = solve(p, ENG[0])
            except Exception: meta = dict(status='error', err=traceback.format_exc()[-600:])
            res.append((p, meta)); N['cont_jobs'] += 1
        info['res'] = res
    PLAN[g] = dict(acts=acts, where=where, t=n * .064 + float(pre['h']), tick=tick, fails=0, tail=min(20, int(float(pre['speed']) / 1.6) + 3), pre=info)      # an opening is forecast with the braking that stops it
    N['pre_start' if chain == 1 else 'pre_chain'] += 1; N['pre_replies'] += len(pre['acts'])
    dbg(di, 'opening gem %d: %d replies (chain %d), end speed %.1f, promises %.2f s (table %.2f); continuation budget %.2f s' % (g, n, chain, pre['speed'], (n - len(pre['acts'])) * .064 + pre['est'], T0, budget_s))
    return True


def pre_poll(pl, on):
    """The continuation results [(prop, record or None)] once they are in (all of them, or the marble is CLEAD replies from the opening's
    end: then the real game waits for the jobs' deadline, as real time would have passed), else None."""
    info = pl['pre']; due = on >= info['n'] - CLEAD
    if info.get('res') is not None: return info['res'] if due else None
    jobs = info.get('jobs') or {}; got = info['got']
    def read(timeout):
        conns = {id(POOL['conns'][i]): (jid, i) for jid, (i, _) in jobs.items() if jid not in got and POOL['ready'][i] is True}
        if not conns: return False
        ready = mp_wait([POOL['conns'][i] for _, i in conns.values()], timeout)
        for cn in ready:
            jid, i = conns[id(cn)]
            try: m = cn.recv()
            except Exception: POOL['ready'][i] = None; N['dead'] += 1; got[jid] = None; continue
            if m[0] == 'res' and m[1] == jid: got[jid] = m[2]; BUSY[i] = 0.
            elif m[0] == 'fatal': POOL['ready'][i] = None; N['dead'] += 1; got[jid] = None
        return bool(ready)
    while read(0.): pass
    if len(got) < len(jobs) and due:
        t0 = time.time()
        while len(got) < len(jobs) and time.time() < info['wall'] + .012:
            if not read(max(0., info['wall'] + .012 - time.time())): break
        BLOCKED[0] += time.time() - t0; N['blocked_ms'] += 1000. * (time.time() - t0)
    if len(got) < len(jobs) and not due: return None
    return [(p, got.get(jid)) for jid, (i, p) in jobs.items()]


def pre_finish(g, pl, got, di, on):
    """The continuation searches are in: the fastest plan is spliced onto the opening; else one more opening (chain), else the opening is dropped."""
    info = pl['pre']; n = info['n']; best = None
    for p, meta in got:
        if meta is None: N['pre_late'] += 1; continue
        N['exp'] += int(meta.get('exp', 0)); N['wall'] += float(meta.get('wall', 0.))
        if meta.get('status') == 'error':
            N['werr'] += 1
            if N['werr'] < 4: print('TRIPHOOK10 worker error', meta.get('err'), flush=True)
        if meta.get('status') == 'found' and (best is None or meta['t'] < best['t']): best = meta
    if best is not None:
        note_pow(best, [m for _, m in got])
        N['pre_found'] += 1; N['pre_plan_s'] += n * .064 + best['t']; N['pre_table_s'] += info['T0']
        PLAN[g] = dict(acts=list(pl['acts']) + list(best['acts']), where=list(pl['where'][:n]) + list(best['where']), t=n * .064 + best['t'], tick=pl['tick'], fails=0, tail=best['tail'])
        dbg(di, 'continuation gem %d: %.2f s after %d opening replies = %.2f s (table %.2f)' % (g, best['t'], n, n * .064 + best['t'], info['T0']))
        return
    if info['chain'] < CHAIN:
        pre = pre_pick([m for _, m in got], info['T0'], n * .064)
        if pre is not None and pre_start(g, info['gemt'], info['zfloor'], info['clock0'], pre, info['T0'], di, pl['tick'], info['chain'] + 1, base=pl, on=on): return
    N['pre_fail'] += 1; PLAN[g] = dict(acts=[], where=None, tick=di, fails=1)
    dbg(di, 'continuation gem %d: nothing (%s)' % (g, [None if m is None else m.get('status') for _, m in got]))


def note_pow(best, metas):
    """Counters: an adopted plan that uses a power, and how much faster it is than the best plain plan of the same searches."""
    if not (best.get('blasts') or best.get('uses')): return
    N['pow_plans'] += 1; N['pow_blasts'] += int(best.get('blasts', 0)); N['pow_uses'] += int(best.get('uses', 0))
    plain = [m['t'] for m in metas if m is not None and m.get('status') == 'found' and not (m.get('blasts') or m.get('uses'))]
    if plain: N['pow_gain_s'] += min(plain) - best['t']


def after_new(g, got, T0, di):
    """The searches of this decision from the marble's true state are in (role 'new', already absorbed). No plan: the best opening starts.
    Returns the candidate to forecast: ('trip', plan) / ('trip_pre', opening) / None."""
    pl = PLAN.get(g)
    fm_ = [m for _, m in (got or []) if m is not None and m.get('status') == 'found']
    if fm_: note_pow(min(fm_, key=lambda m: m['t']), fm_)
    if pl is not None and pl.get('acts') and pl.get('tick') == di and pl.get('pre') is None: return ('trip', TripProposal(pl['acts'], len(pl['acts']) + pl.get('tail', 2)))
    if not PRE or not got or PRE_DI[0] == di: return None      # one opening a decision (the planner may search several target gems)
    pre = pre_pick([m for _, m in got], T0); p0 = got[0][0]
    if pre is None or not pre_start(g, p0.gemt, p0.zfloor, p0.st[4], pre, T0, di, di, 1):
        dbg(di, 'no opening gem %d: %s' % (g, 'none offered (%s)' % [((m or {}).get('pre') or {}).get('n') for _, m in got] if pre is None else 'too short')); return None
    PRE_DI[0] = di; pl = PLAN[g]; return ('trip_pre', TripProposal(pl['acts'], len(pl['acts']) + pl.get('tail', 2)))


# ---------------------------------------------------------------- group legs (2026-12-28)
def _leg_live(pl):
    nx = pl.get('nxt')
    return isinstance(nx, dict) and (not nx.get('done') or (PLAN.get(nx['gB']) or {}).get('from') == id(nx))


def _near_plan(q, where, lim=1.2):
    for w in where:
        if abs(w[0] - q[0]) < lim and abs(w[1] - q[1]) < lim and abs(w[2] - q[2]) < lim + .3: return True
    return False


def leg_step(g, pl, on, c, dyn, state, di, depth=0):
    """Every decision the marble is on the plan `pl` (reply index `on`): the next leg's jobs start once the plan's end is within T_GLEAD
    replies; their result becomes the plan of the next gem (this plan's replies + the leg's); then the same for that plan."""
    info = pl.get('nxt'); n_ = len(pl['acts'])
    if info is None:
        R = n_ - on
        if R > GLEAD: return
        if R - CLEAD - 1 < GLMIN: pl['nxt'] = False; N['leg_notime'] += 1; return
        leg_start(g, pl, on, c, dyn, state, di); return
    if info is False: return
    if info.get('done'):
        pl2 = PLAN.get(info['gB'])
        if pl2 is not None and pl2.get('from') == id(info) and on <= info['n'] and depth < 3:
            pl2['last_tick'] = tick_of(state); pl2['last_on'] = on
            leg_step(info['gB'], pl2, on, c, dyn, state, di, depth + 1)
        return
    got = leg_poll(info, on)
    if got is not None: leg_finish(g, pl, info, got, di, on, c, dyn, state, depth)


def leg_start(g, pl, on, c, dyn, state, di):
    M = MODEL[0]; gems = GEMS[0] or []; gemt = [float(v) for v in M.gems[g][:3]]; n_ = len(pl['acts']); wh = pl['where']
    if min(math.dist(w[:3], gemt) for w in wh[-2:]) > 1.3: pl['nxt'] = False; return      # the plan does not end at its gem's pickup
    rest = [q for q in gems if M.gem_index(q) is not None and math.dist(q, gemt) > .1 and not _near_plan(q, wh)]
    if not rest: pl['nxt'] = False; N['leg_end'] += 1; return
    B = None; nx = NEXTG[0]
    if nx is not None and math.dist(nx[0], gemt) < .5: B = next((q for q in rest if math.dist(q, nx[1]) < .5), None)
    if B is None: B = min(rest, key=lambda q: math.dist(q, gemt))
    others = [q for q in rest if q is not B]; C = min(others, key=lambda q: math.dist(q, B)) if others else None
    so = start_of(c, dyn, state, tuple(gemt))
    if so is None: return
    targets = [B] + ([C] if C is not None else []); zf = min([float(state['position'][2]), gemt[2]] + [t[2] for t in targets]) - 25.
    end = GO.advance(c, so[0], pl['acts'][on:], zf)
    if end is None: pl['nxt'] = False; N['leg_end'] += 1; return
    R = n_ - on; budget_s = (R - CLEAD - 1) * .064 - .01
    info = dict(n=n_, gB=int(M.gem_index(B)), B=B, C=C, di=di, jobs=None, res=None, wall=None, got={}, zf=zf); seed = pl.get('seed')
    if NSEARCH:                                                 # the real game: the free search processes, each until the wall-clock deadline
        now_ = time.time(); live = [i for i, r in enumerate(POOL['ready']) if r is True and BUSY.get(i, 0.) <= now_] if POOL['init'] is not None else []
        wall = now_ + budget_s; jobs = {}
        for q, i in enumerate(live):
            cn = POOL['conns'][i]
            try:
                while cn.poll(): cn.recv()
                JOB[0] += 1; p = GO.LegJob(end, targets, zf, seed if q % 2 == 0 else None, rs=di * 7 + q); cn.send(('job', JOB[0], p, wall)); jobs[JOB[0]] = (i, p); BUSY[i] = wall; N['leg_jobs'] += 1
            except Exception: POOL['ready'][i] = None; N['dead'] += 1
        if not jobs: N['leg_busy'] += 1; return               # every process is busy: the next decision tries again
        info.update(jobs=jobs, wall=wall)
    else:                                                       # the sim: inline now with a rollout budget, shown when the marble is CLEAD replies from the plan's end
        res = []
        for q in range(GPROC):
            p = GO.LegJob(end, targets, zf, seed if q % 2 == 0 else None, rs=di * 7 + q, exp=max(40, int(GRATE * budget_s)))
            try: meta = solve(p, ENG[0])
            except Exception: meta = dict(status='error', err=traceback.format_exc()[-600:])
            res.append((p, meta)); N['leg_jobs'] += 1
        info['res'] = res
    pl['nxt'] = info; N['leg_start'] += 1
    dbg(di, 'leg after gem %d: %d replies ahead, gem %d then %s, %.2f s for the jobs' % (g, R, info['gB'], None if C is None else M.gem_index(C), budget_s))


def leg_poll(info, on):
    """The leg jobs' results [(job, record or None)] once they are in (all of them, or the marble is CLEAD replies from the plan's end:
    then the real game waits for the jobs' deadline), else None."""
    due = on >= info['n'] - CLEAD
    if info.get('res') is not None: return info['res'] if due else None
    jobs = info.get('jobs') or {}; got = info['got']
    def read(timeout):
        conns = {id(POOL['conns'][i]): (jid, i) for jid, (i, _) in jobs.items() if jid not in got and POOL['ready'][i] is True}
        if not conns: return False
        ready = mp_wait([POOL['conns'][i] for _, i in conns.values()], timeout)
        for cn in ready:
            jid, i = conns[id(cn)]
            try: m = cn.recv()
            except Exception: POOL['ready'][i] = None; N['dead'] += 1; got[jid] = None; continue
            if m[0] == 'res' and m[1] == jid: got[jid] = m[2]; BUSY[i] = 0.
            elif m[0] == 'fatal': POOL['ready'][i] = None; N['dead'] += 1; got[jid] = None
        return bool(ready)
    while read(0.): pass
    if len(got) < len(jobs) and due:
        t0 = time.time()
        while len(got) < len(jobs) and time.time() < info['wall'] + .012:
            if not read(max(0., info['wall'] + .012 - time.time())): break
        BLOCKED[0] += time.time() - t0; N['blocked_ms'] += 1000. * (time.time() - t0)
    if len(got) < len(jobs) and not due: return None
    return [(p, got.get(jid)) for jid, (i, p) in jobs.items()]


def leg_finish(g, pl, info, got, di, on, c, dyn, state, depth):
    n = info['n']; best = None
    for p, meta in got:
        if meta is None: N['leg_late'] += 1; continue
        N['leg_roll'] += int(meta.get('rollouts', 0))
        if meta.get('status') == 'error':
            N['werr'] += 1
            if N['werr'] < 4: print('TRIPHOOK10 worker error', meta.get('err'), flush=True)
        if meta.get('status') == 'found' and (best is None or meta['cost'] < best['cost']): best = meta
    info['done'] = True; info['jobs'] = None; info['res'] = None
    if best is None:
        N['leg_none'] += 1; dbg(di, 'leg after gem %d: nothing (%s)' % (g, [None if m is None else m.get('status') for _, m in got])); return
    gB = info['gB']; acts = list(pl['acts'][:n]) + [tuple(a) for a in best['acts']]; where = [tuple(w) for w in pl['where'][:n]] + [tuple(w) for w in best['where']]
    PLAN.pop(gB, None)
    pl2 = PLAN[gB] = dict(acts=acts, where=where, t=n * .064 + best['t'], tick=di, fails=0, tail=2 + (min(12, max(0, int(math.ceil((best['speed'] - 15.5) / .6)))) if TAIL else 0), lead=n, leg=True, seed=best.get('seed'))
    pl2['from'] = id(info); pl2['last_tick'] = tick_of(state); pl2['last_on'] = on
    N['leg_found'] += 1; N['leg_s'] += best['t']
    dbg(di, 'leg after gem %d: gem %d in %.2f s (%d replies, both gems %.2f s, end speed %.1f, %d rollouts)' % (g, gB, best['t'], best['n'], best['cost'], best['speed'], sum(int((m or {}).get('rollouts', 0)) for _, m in got)))
    if depth < 3: leg_step(gB, pl2, on, c, dyn, state, di, depth + 1)


def tgem(engine, gem):
    """The gem the hook works for: the search's own target, or, while the planner pursues a staged crossing goal (approach or charge),
    the controller's task gem."""
    M = MODEL[0]
    if M is None or gem is None or not STAGE: return gem
    if M.gem_index(gem) is not None: return gem
    t = TASK[0]
    if t is not None and getattr(engine, 'last_crossing_phase', None) in ('approach', 'charge') and M.gem_index(t) is not None: return t
    return gem


def running_trip(snapshot):
    """(gem index, plan, reply index) of the trip plan or opening the marble is exactly on, else None."""
    st = snapshot['native']['state']; pos = st['position']; pend = list(snapshot['bridge_action'])
    for g, pl in PLAN.items():
        if pl and pl.get('acts') and pl.get('where') is not None:
            on = on_plan(pl, pos, pend, tick_of(st))
            if on is not None and on >= pl.get('lead', 0): return g, pl, on
    return None


def note_keep(engine, gem, r):
    """This decision's forecast of the trip plan (running, or found now) is noted for cc_search."""
    if not KEEP or not isinstance(r, tuple) or len(r) != 2: return
    M = MODEL[0]
    if M is None: return
    gm = tgem(engine, gem); g = M.gem_index(gm)
    if g is None: return
    pl = PLAN.get(g)
    if pl is None or not pl.get('acts') or pl.get('pre') is not None: return
    ok = [(i, ro) for i, ro in r[1] if i.get('label') == 'trip' and i.get('rejected') is None and ro is not None and math.isfinite(float(i.get('cost', math.inf)))]
    if not ok: return
    ok.sort(key=lambda p: float(p[0]['cost']))
    dyn = CUR[0]
    if SEQ and dyn is not None:                                  # re-anchor: the plan's positions from here on = this decision's forecast of its remainder
        st = dyn['native']['state']; on = on_plan(pl, st['position'], list(dyn['bridge_action']), tick_of(st))
        if on is not None:
            w = pl['where']
            if not isinstance(w, list): w = pl['where'] = list(w)
            for info, ro in ok:
                if _pk(info) is not None and len(ro['proposed']) == len(pl['acts']) - on + pl.get('tail', 2):
                    S_ = ro['states']
                    for q in range(1, min(len(S_), len(w) - on)): w[on + q] = tuple(float(v) for v in S_[q]['position']) + tuple(w[on + q][3:])
                    N['reanchor'] += 1; break
    if KEEPP[0] is None or gm is gem: KEEPP[0] = (ok[0], [float(v) for v in gm[:3]], g, int(getattr(engine, 'decision_index', 0)))


def force_pre(engine, gem, r):
    """While an opening is being followed it is noted for this decision (the pick wrapper below puts it in place of the planner's choice),
    unless the planner's gates reject it: then it is dropped."""
    gem = tgem(engine, gem); M = MODEL[0]; g = M.gem_index(gem) if M is not None else None; pl = PLAN.get(g) if g is not None else None
    if pl is None or pl.get('pre') is None or not isinstance(r, tuple) or len(r) != 2: return r
    best, pairs = r; di = int(getattr(engine, 'decision_index', 0)); mine = [(i, ro) for i, ro in pairs if i.get('label') == 'trip_pre']
    if not mine: return r
    ok = [(i, ro) for i, ro in mine if i.get('rejected') is None and ro is not None and math.isfinite(float(i.get('cost', math.inf)))]
    if not ok:
        N['pre_rejected'] += 1; PLAN[g] = dict(acts=[], where=None, tick=di, fails=1); dbg(di, 'opening gem %d rejected by the planner: %s' % (g, mine[0][0].get('rejected'))); return r
    if FORCE and FORCED[0] is None: FORCED[0] = (ok[0], [float(v) for v in gem[:3]], g, di)
    return r


FORCED = [None]
_ccs = RE.ContinuousController._search
def _pk(info):
    pk = info.get('possible_pickup_interval')
    if isinstance(pk, (list, tuple)): pk = pk[0] if pk else None
    return None if pk is None else int(pk)


FIRST = E('T_FIRST', '1') == '1'; N.update(first_due=0, first_stage_off=0)


def direct_first(self, snapshot, M, t3, undo):
    """2026-12-30: the target gem is due a trip search: crossing staging is off for this call, so the search plans to the gem itself and the
    planner stages for a crossing only when no plan is found (while it aims at a staging point no trip search runs)."""
    eng = self.engine
    if NSEARCH and not searchers_ready(): return
    di = int(getattr(eng, 'decision_index', 0)); g = M.gem_index(t3)
    if g is None: return
    pl = PLAN.get(g); st = snapshot['native']['state']
    if not (pl is None or (not pl.get('acts') and di - pl['tick'] >= GAP * GAPF ** min(pl.get('fails', 1), 2) and getattr(eng, 'last_crossing_phase', None) != 'cross')): return
    N['first_due'] += 1
    if math.dist(st['position'][:2], t3[:2]) < MIN_U: return
    T = M.time(st['position'], st['velocity'], g)
    if T is None or not math.isfinite(T) or T < MIN_T: return
    cr = getattr(eng, 'crossings', None)
    if cr is not None and getattr(cr, 'available', False): cr.available = False; undo.append((cr, 'available', True)); N['first_stage_off'] += 1


def cc_search(self, snapshot, raw, target, gems, *a, **kw):
    """The controller's choice of the decision.
    Before it: a running trip plan keeps its gem as the target; crossing staging and opportunistic powerup detours are off for the call.
    After it: an opening noted by force_pre replaces the choice unless the choice holds a pickup; a trip plan noted by note_keep replaces
    it unless the choice collects the same gem sooner or another real item. An opening that was dropped is taken out of the plan memory."""
    FORCED[0] = None; KEEPP[0] = None; rt = None; undo = []
    try: GEMS[0] = [[float(v) for v in q[:3]] for q in gems]
    except Exception: GEMS[0] = None
    try:
        mem = self.memory; M = MODEL[0]
        if PRE and M is not None and str(getattr(mem, 'label', '') or '') == 'trip_pre' and getattr(mem, 'gem', None) is not None:
            g = M.gem_index(mem.gem); pl = PLAN.get(g) if g is not None else None
            if pl is None or pl.get('pre') is None: mem.clear(); N['pre_cleared'] += 1
        TASK[0] = None
        if M is not None and target is not None and not getattr(mem, 'landing_mode', False) and getattr(self, 'resource', None) is None:
            t3 = [float(v) for v in target[:3]]
            if M.gem_index(t3) is not None: TASK[0] = t3
            rt = running_trip(snapshot) if KEEP else None
            if rt is not None:
                gemt = [float(v) for v in M.gems[rt[0]][:3]]; entry = next((q for q in gems if math.dist([float(v) for v in q[:3]], gemt) < .1), None)
                if entry is None: rt = None
                else:
                    if math.dist(t3, gemt) > .1: N['keep_target'] += 1; target = entry
                    TASK[0] = gemt; eng = self.engine; cr = getattr(eng, 'crossings', None)
                    if cr is not None and getattr(cr, 'available', False): cr.available = False; undo.append((cr, 'available', True))
                    op = getattr(eng, 'opportunistic_powerups', 0.)
                    if op: eng.opportunistic_powerups = 0.; undo.append((eng, 'opportunistic_powerups', op))
            if rt is None and FIRST and TASK[0] is not None: direct_first(self, snapshot, M, t3, undo)
    except Exception:
        N['err'] += 1
        if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
    try: r = _ccs(self, snapshot, raw, target, gems, *a, **kw)
    finally:
        for o, k, v in undo: setattr(o, k, v)
    f = FORCED[0]; FORCED[0] = None; k = KEEPP[0]; KEEPP[0] = None
    if not isinstance(r, tuple) or len(r) != 2: return r
    if f is not None and PRE:
        try: r = _put_opening(self, snapshot, gems, r, f)
        except Exception:
            N['err'] += 1
            if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
    if k is not None and KEEP:
        try: r = _keep_trip(self, snapshot, gems, r, k, rt)
        except Exception:
            N['err'] += 1
            if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
    try:
        gc = (r[0][0].get('goal_context') or {}) if r[0] is not None else {}
        NEXTG[0] = ([float(v) for v in gc['destination'][:3]], [float(v) for v in gc['next_goal'][:3]]) if gc.get('destination') is not None and gc.get('next_goal') is not None else None
    except Exception: NEXTG[0] = None
    return r


def _put(self, snapshot, gems, pair, gem):
    entry = next((q for q in gems if math.dist([float(v) for v in q[:3]], gem) < .1), None)
    if entry is None: return None
    self.route.navigate(np.asarray(snapshot['native']['state']['position'], dtype=float), np.asarray(entry[:3], dtype=float))
    from nav.marble_dynamics import connected as _connected
    pair = _connected.finalize(self.engine, self.route, snapshot, entry, pair)
    info, forecast = pair; self.memory.accept(forecast, info['label'], entry[:3], info)
    return pair, entry


def _put_opening(self, snapshot, gems, r, f):
    pair, gem, g, di = f; chosen, tgt = r; pl = PLAN.get(g)
    if pl is None or pl.get('pre') is None: return r                                   # dropped during this search
    if chosen is not None and (chosen[0] is pair[0] or str(chosen[0].get('label', '')) == 'trip_pre' or (str(chosen[0].get('label', '')).startswith('remaining_previous_plan') and str(getattr(self.memory, 'label', '') or '') == 'trip_pre')):
        N['pre_used'] += 1; return r
    if chosen is not None and _pk(chosen[0]) is not None and tgt is not None and (not KEEP or RE.destination_context(snapshot, tgt)['candidate_item_ids']):
        N['pre_yield'] += 1; PLAN[g] = dict(acts=[], where=None, tick=di, fails=1); return r
    out = _put(self, snapshot, gems, pair, gem)
    if out is None: return r
    N['pre_forced'] += 1; N['pre_used'] += 1; dbg(di, 'opening gem %d put in place of %s' % (g, chosen[0].get('label') if chosen else None)); return out


def _keep_trip(self, snapshot, gems, r, k, rt):
    pair, gem, g, di = k; chosen, tgt = r; pl = PLAN.get(g)
    if pl is None or not pl.get('acts') or pl.get('pre') is not None: return r
    if rt is None and pl.get('tick') != di: return r                                   # neither running nor found in this decision
    if rt is not None and _pk(pair[0]) is None:
        N['keep_nopick'] += 1; dbg(di, 'trip gem %d: the forecast of the remainder holds no pickup, not kept' % g); return r
    lab = str(chosen[0].get('label', '')) if chosen is not None else ''
    if chosen is not None and (chosen[0] is pair[0] or lab in ('trip', 'trip_track') or (rt is not None and (lab.startswith('remaining_previous_plan') or lab == 'continue_plan'))):
        N['keep_same'] += 1; return r
    pk = _pk(chosen[0]) if chosen is not None else None; tpk = _pk(pair[0]); trem = tpk if tpk is not None else len(pair[1]['proposed'])
    real = pk is not None and tgt is not None and bool(RE.destination_context(snapshot, tgt)['candidate_item_ids'])
    same = tgt is not None and math.dist([float(v) for v in tgt[:3]], gem) < .1
    if real and same and trem <= KEEP_END and pk <= trem + KEEP_M and not _leg_live(pl):
        N['keep_yield_end'] += 1; return r
    if real and same and pk + KEEP_M < trem:
        N['keep_yield_sooner'] += 1; dbg(di, 'trip gem %d gives way to %s: pickup at reply %d, the trip at %d' % (g, lab, pk, trem)); return r
    if real and not same:
        N['keep_yield_item'] += 1; dbg(di, 'trip gem %d gives way to %s: another item at reply %d' % (g, lab, pk)); return r
    out = _put(self, snapshot, gems, pair, gem)
    if out is None: return r
    N['keep_forced' if rt is not None else 'keep_start'] += 1
    dbg(di, 'trip gem %d (%s, pickup at reply %s) put in place of %s (pickup %s, %s)' % (g, 'running' if rt is not None else 'new', trem, lab or None, pk, 'same gem' if same else 'other target')); return out


RE.ContinuousController._search = cc_search


import nav.marble_dynamics.parallel_search as PS
_wi = PS.worker_init
def worker_init(args, map_name, overrides=(), setup=None):
    r = _wi(args, map_name, overrides=overrides, setup=setup); INIT[0] = r; return r
if E('T_ROLE', '') != 'searcher': PS.worker_init = worker_init
_eval = PS.evaluate_candidate
def evaluate_candidate(engine, route, dynamics, gem, label, proposal, *a):
    if isinstance(proposal, SearchProposal) and proposal.status is None:
        try: meta = solve(proposal, engine)
        except Exception: meta = dict(status='error', err=traceback.format_exc()[-600:])
        if meta['status'] != 'found':
            return dict(kind='unsupported', pair=(dict(label=label, rejected='trip_search_' + meta['status'], failure=meta['status'], cost=math.inf), None), trip=meta)
        proposal.acts = list(meta['acts']); proposal.steps = len(proposal.acts) + meta['tail']; proposal.status = 'found'
        out = _eval(engine, route, dynamics, gem, label, proposal, *a)
        if isinstance(out, dict): out['trip'] = meta
        return out
    return _eval(engine, route, dynamics, gem, label, proposal, *a)
PS.evaluate_candidate = evaluate_candidate
if 'SearchProposal' not in PS.SLOW_PROPOSALS: PS.SLOW_PROPOSALS = tuple(PS.SLOW_PROPOSALS) + ('SearchProposal',)      # dispatched first: it uses the whole budget


def absorb(prop, r):
    """Parent side: one search candidate's result (None = it missed the deadline)."""
    g = prop.g; di = prop.di; pl = PLAN.get(g); meta = None if r is None else r.get('trip'); status = 'late' if meta is None else meta['status']
    prop.status = status
    if getattr(prop, 'role', None) == 'mpc':
        N['mpc_jobs'] += 1; prop.meta = meta
        if meta is not None: N['mpc_roll'] += int(meta.get('rollouts', 0))
        if status == 'error':
            N['werr'] += 1
            if N['werr'] < 4: print('TRIPHOOK10 worker error', meta.get('err'), flush=True)
        if status == 'found': N['mpc_job_found'] += 1; prop.acts = list(meta['acts']); prop.steps = len(prop.acts) + meta['tail']; prop.t = meta['cost']
        return
    if meta is not None: N['exp'] += int(meta.get('exp', 0)); N['wall'] += float(meta.get('wall', 0.)); N['win_ms'] += 1000. * float(meta.get('win', 0.))
    if status == 'error':
        N['werr'] += 1
        if N['werr'] < 4: print('TRIPHOOK10 worker error', meta.get('err'), flush=True)
    if status == 'found': prop.acts = list(meta['acts']); prop.steps = len(prop.acts) + meta['tail']; prop.t = meta['t']
    if prop.role == 'improve':
        if status == 'found' and pl is not None and pl.get('acts') and pl.get('imp_di') == di:      # another search of this decision improved it already: the faster stays
            if meta['t'] < pl['t']: pl.update(acts=meta['acts'], where=meta['where'], t=meta['t'], tail=meta['tail'])
            return
        if status == 'found' and pl is not None and pl.get('acts'):
            N['improved'] += 1; old = pl; n_ = len(old['acts'])
            dbg(di, 'improved gem %d: %.2f s for the remaining %.2f s (%d expansions, %.0f ms)' % (g, meta['t'], old['t'] - prop.on * .064, meta['exp'], meta['wall'] * 1000))
            # the planner may still pick the old plan's rest at this decision: it stays as the alternative
            alt = dict(acts=old['acts'][prop.on:], where=old['where'][prop.on:], t=old['t'] - prop.on * .064, tick=di, fails=0, tail=old.get('tail', 2))
            PLAN[g] = dict(acts=meta['acts'], where=meta['where'], t=meta['t'], tick=di, fails=0, tail=meta['tail'], alt=alt, imp_di=di)
        elif status in ('late', 'notime'): N[status] += 1
        return
    N['searched'] += 1
    if status == 'found':
        if pl is not None and pl.get('acts') and pl.get('tick') == di and pl['t'] <= meta['t']: return      # another search candidate of this decision was faster
        if not (pl is not None and pl.get('acts') and pl.get('tick') == di): N['found'] += 1; N['plan_s'] += meta['t']; N['table_s'] += prop.table_s
        PLAN[g] = dict(acts=meta['acts'], where=meta['where'], t=meta['t'], tick=di, fails=0, tail=meta['tail'])
        dbg(di, 'search gem %d: %.2f s (table %.2f), %d replies, %d expansions, %.0f ms' % (g, meta['t'], prop.table_s, len(meta['acts']), meta['exp'], meta['wall'] * 1000))
    else:
        N[status if status in ('none', 'guard', 'late', 'notime') else 'err'] += 1
        dbg(di, 'search gem %d: %s (%s expansions, %.0f ms, table %.2f)' % (g, status, meta.get('exp') if meta else '-', (meta.get('wall', 0.) if meta else 0.) * 1000, prop.table_s))


_pe = PS.ParallelEvaluator.evaluate
def pe_evaluate(self, engine, route, dynamics, gem, specs, *a, **kw):
    results = _pe(self, engine, route, dynamics, gem, specs, *a, **kw)
    try:
        for (label, prop), r in zip(specs, results):
            if isinstance(prop, SearchProposal) and prop.status is None: absorb(prop, r)
        if PENDING.get('jobs') and PENDING.get('di') == int(getattr(engine, 'decision_index', 0)):
            M = MODEL[0]; g = M.gem_index(tgem(engine, gem)) if M is not None else None
            if g is not None and g == PENDING.get('g'):
                dl = kw.get('deadline'); t_ret = time.perf_counter()
                if dl is not None: N['left_ms'] += 1000. * max(0., float(dl) - t_ret)
                got = collect(); PENDING.clear(); best = None
                for prop, meta in got:
                    if meta is None: N['job_late'] += 1
                    absorb(prop, None if meta is None else dict(trip=meta))
                    if prop.status == 'found' and (best is None or prop.t < best.t): best = prop
                if best is not None: N['decisions_found'] += 1
                if best is not None and getattr(best, 'role', None) != 'mpc':
                    bm_ = next((m for p_, m in got if p_ is best), None)
                    if bm_ is not None: note_pow(bm_, [m for _, m in got])
                ENG[0] = engine; di_ = int(getattr(engine, 'decision_index', 0)); cand = None
                if best is not None:
                    cand = ('trip', best)
                    if getattr(best, 'role', None) == 'mpc':
                        cand = ('lineg', best); N['mpc_found'] += 1; MPCW[best.g] = dict(di=di_, seed=best.meta.get('seed'), vseed=best.meta.get('vseed'), B=best.Bt)
                elif got and all(p.role == 'new' for p, _ in got): cand = after_new(g, got, got[0][0].table_s, di_)
                if cand is not None:
                    done = False
                    if dl is None or time.perf_counter() + .012 < float(dl):
                        extra = [cand]; r2 = _pe(self, engine, route, dynamics, gem, extra, *a, **kw); N['eval2'] += 1
                        if r2 and r2[0] is not None: specs.extend(extra); results.extend(r2); done = True      # a forecast that missed the deadline is left out (no 'search stopped' mark on the others)
                        else: N['eval_skipped'] += 1; dbg(di_, 'forecast of %s gem %d missed the deadline' % (cand[0], g))
                    else: N['eval_skipped'] += 1; dbg(di_, 'no time to forecast %s gem %d' % (cand[0], g))
                    if cand[0] == 'trip_pre' and not done:      # the opening was not forecast in time: dropped
                        PLAN[g] = dict(acts=[], where=None, tick=di_, fails=1); N['pre_rejected'] += 1
    except Exception:
        N['err'] += 1
        if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
    return results
PS.ParallelEvaluator.evaluate = pe_evaluate


def selftest(engine, mine):
    """Sim only: every search candidate goes through the pickle round trip and the worker-side solve here, the parent-side absorb reads
    the result; found plans stay in the list as solved proposals (the serial search forecasts them)."""
    import pickle
    out = []
    for label, prop in mine:
        if isinstance(prop, SearchProposal) and prop.status is None:
            p2 = pickle.loads(pickle.dumps(prop)); meta = solve(p2, engine); meta = pickle.loads(pickle.dumps(meta))
            absorb(prop, dict(trip=meta))
            if prop.status == 'found': out.append((label, prop))
        else: out.append((label, prop))
    return out


def tick_of(state): return int(round(float(state['clock_ms']) / 64.))


def on_plan(pl, pos, pend, tick=None):
    """Index j when the marble is where the plan has it at the start of reply j and the reply in flight is the plan's reply j-1; or (T_SEQ)
    the plan was followed at the decision before, the reply in flight is its next one and the marble is within T_SEQ_U of the plan's position."""
    if tick is not None and pl.get('last_tick') == tick: return pl.get('last_on')
    acts = pl['acts']; where = pl['where']; out = None
    for j in range(1, len(acts)):
        wj = where[j]
        if abs(pos[0] - wj[0]) < ON_U and abs(pos[1] - wj[1]) < ON_U and abs(pos[2] - wj[2]) < ON_U:
            ref = ACT[acts[j - 1]][0]
            if all(abs(float(pend[q]) - float(ref[q])) < 1e-5 for q in range(6)): out = j; break
            if ON_U <= .02: break
    if out is None and SEQ and tick is not None and pl.get('last_on') is not None and pl.get('last_tick') == tick - 1:
        j = pl['last_on'] + 1
        if j < len(acts):
            ref = ACT[acts[j - 1]][0]
            if all(abs(float(pend[q]) - float(ref[q])) < 1e-5 for q in range(6)) and math.dist(pos, where[j][:3]) < SEQ_U: out = j; N['seq'] += 1
    if tick is not None: pl['last_tick'] = tick; pl['last_on'] = out
    return out


_hop = PH.hop_specs
def hop_specs(engine, route, gem, steps, through, state):
    try: specs = list(_hop(engine, route, gem, steps, through, state))
    except Exception: specs = []
    M = MODEL[0]; N['calls'] += 1
    if M is None or getattr(engine, 'crossing_phase', False) or getattr(engine, '_light_search', False): return specs
    try:
        dyn = CUR[0]
        if dyn is None or dyn['native']['state'] is not state: return specs
        g = M.gem_index(tgem(engine, gem))
        if g is None: return specs
        di = int(getattr(engine, 'decision_index', 0)); ck = CACHE.get(g)
        if ck is not None and ck[0] == di and ck[1] is state: return specs + ck[2]       # the same decision asked again: no second search
        mine = trip_specs(engine, M, g, dyn, state, di)
        if SELFTEST: mine = selftest(engine, mine)
        CACHE[g] = (di, state, mine)
        return specs + mine
    except Exception:
        N['err'] += 1
        if N['err'] < 4:
            import traceback; print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
    return specs
PH.hop_specs = hop_specs


def weights():
    """Search weights of this decision's search candidates: one per ready search process, else T_VAR (pool workers)."""
    if NSEARCH and POOL['init'] is not None:
        now_ = time.time(); n = sum(1 for i, r in enumerate(POOL['ready']) if r is True and BUSY.get(i, 0.) <= now_)
        if n: return SWGT[:n] if len(SWGT) >= n else SWGT + [None] * (n - len(SWGT))
    return VARS


def prepare(engine, dyn, gem):
    """At the start of a decision's search (before the planner builds its own candidates): the hook's plan logic runs now and its
    search jobs go to the search processes; hop_specs later finds the rest in the cache."""
    M = MODEL[0]
    if M is None or getattr(engine, 'crossing_phase', False) or getattr(engine, '_light_search', False) or getattr(engine, 'parallel', None) is None:
        if DBG and M is not None and not getattr(engine, '_two_level_active', False): dbg(int(getattr(engine, 'decision_index', 0)), 'prep skip: crossing %s light %s parallel %s' % (getattr(engine, 'crossing_phase', False), getattr(engine, '_light_search', False), getattr(engine, 'parallel', None) is not None))
        return
    if not searchers_ready():
        dbg(int(getattr(engine, 'decision_index', 0)), 'prep skip: search processes not ready'); return
    state = dyn['native']['state']; g = M.gem_index(tgem(engine, gem))
    if g is None:
        dbg(int(getattr(engine, 'decision_index', 0)), 'prep skip: target is no model gem'); return
    di = int(getattr(engine, 'decision_index', 0)); ck = CACHE.get(g)
    if ck is not None and ck[0] == di and ck[1] is state: return
    ENG[0] = engine; mine = trip_specs(engine, M, g, dyn, state, di); props = [p for _, p in mine if isinstance(p, SearchProposal)]
    if props:
        for p in props: p.want_pre = PRE and p.role == 'new'
        dispatch(props, engine, g, di); mine = [(l, p) for l, p in mine if not isinstance(p, SearchProposal)]
    CACHE[g] = (di, state, mine)


def trip_specs(engine, M, g, dyn, state, di):
    pl = PLAN.get(g); pos = state['position']; pend = list(dyn['bridge_action']); gemt = tuple(float(v) for v in M.gems[g]); out = []
    c = CTX.get(id(engine))
    if c is None: c = CTX[id(engine)] = TC.Ctx(engine)
    pool = (getattr(engine, 'parallel', None) or (True if SELFTEST else None)) if WORKER else None
    if pl is not None and pl['acts']:
        tick = tick_of(state); on = on_plan(pl, pos, pend, tick)
        if on is None and pl.get('alt') is not None:
            j = on_plan(pl['alt'], pos, pend, tick)
            if j is not None: N['alt'] += 1; pl = PLAN[g] = pl['alt']; on = j      # the planner kept the old plan at the improvement's decision
        if pl.get('pre') is not None:
            if on is None:                                   # the marble left the opening: its searches are dropped
                N['pre_off'] += 1; PLAN[g] = dict(acts=[], where=None, tick=di, fails=1)
                dbg(di, 'opening gem %d left by the marble (nearest plan point %.2f u away)' % (g, min(math.dist(pos, w[:3]) for w in pl['where']))); return out
            got = pre_poll(pl, on)
            if got is not None:
                pre_finish(g, pl, got, di, on); pl = PLAN.get(g)
                if pl is not None and pl.get('acts'): pl['last_tick'] = tick; pl['last_on'] = on
                if pl is None or not pl['acts']: return out
            if pl.get('pre') is not None:
                N['pre_follow'] += 1; return [('trip_pre', TripProposal(pl['acts'][on:], len(pl['acts']) - on + pl.get('tail', 2)))]
        acts = pl['acts']; where = pl['where']; n_ = len(acts)
        if on is not None and on < pl.get('lead', 0): return out      # the marble is still on the leg before this plan's own
        if on is not None:
            if GRP:
                try: leg_step(g, pl, on, c, dyn, state, di)
                except Exception:
                    N['err'] += 1
                    if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
                if pl.get('leg'): N['leg_offer'] += 1
            N['exact'] += 1; rem = pl['t'] - on * .064; pl.pop('alt', None)
            if IMP and not pl.get('leg') and di - pl['tick'] >= IMP and rem > MIN_T:
                N['imp_tried'] += 1; pl['tick'] = di
                if pool is not None:
                    so = start_of(c, dyn, state, gemt); mine = [('trip', TripProposal(acts[on:], n_ - on + pl.get('tail', 2)))]
                    if so is not None: N['sent'] += 1; mine += [('trip', p_) for p_ in give_powers([SearchProposal(g, gemt, so[0], so[1], rem - IMP_S, rem, 'improve', wv, di, 0, on) for wv in weights()], engine, dyn, state)]
                    return mine
                res = run_search(c, M, g, gemt, dyn, state, bound=rem - IMP_S)
                if res is not None and res[0] is not None:
                    acts2, tsec, nexp, where2, wall = res; N['improved'] += 1; dbg(di, 'improved gem %d: %.2f s for the remaining %.2f s (%d expansions, %.0f ms)' % (g, tsec, rem, nexp, wall * 1000))
                    tl = pl.get('tail', 2); PLAN[g] = dict(acts=acts2, where=where2, t=tsec, tick=di, fails=0, tail=tail_of(TC.LAST_SPEED[0]))
                    return [('trip', TripProposal(acts2, len(acts2) + PLAN[g]['tail'])), ('trip', TripProposal(acts[on:], n_ - on + tl))]
            return [('trip', TripProposal(acts[on:], n_ - on + pl.get('tail', 2)))]
        if TRACK and n_ > 1:
            jb = min(range(1, n_), key=lambda q: (pos[0] - where[q][0]) ** 2 + (pos[1] - where[q][1]) ** 2 + (pos[2] - where[q][2]) ** 2)
            if jb + 3 < n_ and math.dist(pos, where[jb]) < TRACK_U: N['track'] += 1; out.append(('trip_track', TrackProposal(acts, where, jb, n_ - jb + 6)))
    if pl is not None and di - pl['tick'] < GAP * (1 if pl['acts'] else GAPF ** min(pl.get('fails', 1), 2)):
        if DBG and math.dist(pos[:2], gemt[:2]) >= MIN_U: dbg(di, 'wait gem %d: %d decisions since the last try (fails %s, plan %s)' % (g, di - pl['tick'], pl.get('fails'), bool(pl['acts'])))
        return out
    if math.dist(pos[:2], gemt[:2]) < MIN_U: return out + mpc_specs(engine, M, g, gemt, c, dyn, state, di, pool)
    T = M.time(pos, state['velocity'], g)
    if T is None or not math.isfinite(T): N['offtable'] += 1; dbg(di, 'offtable gem %d (%.1f u away, ground_ms %s)' % (g, math.dist(pos, gemt), state.get('ground_ms'))); return out                 # in the air or off the model: a later decision asks again
    if T < MIN_T: return out + mpc_specs(engine, M, g, gemt, c, dyn, state, di, pool)                                                             # close by the table: the standard families collect it
    fails = (pl.get('fails', 0) + 1) if pl is not None and not pl['acts'] else 1
    if pool is not None:
        so = start_of(c, dyn, state, gemt)
        if so is None: dbg(di, 'no start gem %d (use / Blast / camera hold / oob)' % g); return out
        PLAN[g] = dict(acts=[], where=None, tick=di, fails=fails)      # stands until a result says otherwise (absorb)
        ws = weights(); N['sent'] += len(ws); dbg(di, 'send gem %d: %d searches, table %.2f, %.1f u away, fails %d, busy %s' % (g, len(ws), T, math.dist(pos, gemt), fails, sum(1 for v_ in BUSY.values() if v_ > time.time()))); return out + [('trip', p) for p in give_powers([SearchProposal(g, gemt, so[0], so[1], None, T, 'new', wv, di, fails) for wv in ws], engine, dyn, state)]
    if PRE:                                                  # the sim: the live searches inline (one per weight, SIMB expansions each), then the opening
        so = start_of(c, dyn, state, gemt)
        if so is None: return out
        PLAN[g] = dict(acts=[], where=None, tick=di, fails=fails); got = []
        for q_, wv in enumerate(SIMW):
            p = SearchProposal(g, gemt, so[0], so[1], None, T, 'new', wv, di, fails); give_powers([p], engine, dyn, state, q_); p.want_pre = True; p.exp = max(30, int(SIMB * 5. / (p.seg + 2)))
            try: meta = solve(p, engine)
            except Exception: meta = dict(status='error', err=traceback.format_exc()[-600:])
            absorb(p, dict(trip=meta)); got.append((p, meta))
        cand = after_new(g, got, T, di)
        return out + ([cand] if cand is not None else [])
    res = run_search(c, M, g, gemt, dyn, state)
    if res is None: return out
    N['searched'] += 1
    if res[0] is None:
        N['none'] += 1; PLAN[g] = dict(acts=[], where=None, tick=di, fails=fails); dbg(di, 'search gem %d: nothing in %d expansions, %.0f ms (table %.2f)' % (g, res[1], res[2] * 1000, T))
        if LOG: open(LOG, 'a').write(json.dumps(dict(found=False, di=di, pos=[round(float(v), 2) for v in pos], gem=gemt, table_s=T, exp=res[1], wall=round(res[2], 4))) + '\n')
        return out
    acts, tsec, nexp, where, wall = res; ok = tsec <= RATIO * T
    if LOG: open(LOG, 'a').write(json.dumps(dict(found=True, ok=ok, di=di, pos=[round(float(v), 2) for v in pos], gem=gemt, table_s=T, plan_s=tsec, replies=len(acts), exp=nexp, wall=round(wall, 4))) + '\n')
    dbg(di, 'search gem %d: %.2f s (table %.2f), %d replies, %d expansions, %.0f ms%s' % (g, tsec, T, len(acts), nexp, wall * 1000, '' if ok else '  NOT offered (guard)'))
    if not ok:
        N['guard'] += 1; PLAN[g] = dict(acts=[], where=None, tick=di, fails=fails); return out
    N['found'] += 1; N['plan_s'] += tsec; N['table_s'] += T
    PLAN[g] = dict(acts=acts, where=where, t=tsec, tick=di, fails=0, tail=tail_of(TC.LAST_SPEED[0]))
    return out + [('trip', TripProposal(acts, len(acts) + PLAN[g]['tail']))]


# hop_specs only gets the native state: keep the dynamics record of the search in progress (reply in flight, clock)
CUR = [None]
_search = S.search
def search(engine, route, dynamics, raw, gem, navigator, *args, **kw):
    CUR[0] = dynamics
    try:
        ENG[0] = engine; BLOCKED[0] = 0.; saved_dl = getattr(engine, 'planning_deadline', None)
        if NSEARCH:
            try: prepare(engine, dynamics, gem)
            except Exception:
                N['err'] += 1
                if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
        # waiting for a continuation job's deadline stands for real time that has passed already: it is not taken from this decision
        if BLOCKED[0] and saved_dl is not None: engine.planning_deadline = saved_dl + BLOCKED[0]
        try: r = _search(engine, route, dynamics, raw, gem, navigator, *args, **kw)
        finally:
            if BLOCKED[0] and saved_dl is not None: engine.planning_deadline = saved_dl
        try:
            if isinstance(r, tuple) and len(r) == 2 and r[0] is not None and r[0][0].get('label') == 'lineg': N['mpc_chosen'] += 1
            if DBG and isinstance(r, tuple) and len(r) == 2:
                gl = [i for i, _ in r[1] if i.get('label') == 'lineg']
                if gl:
                    f = lambda i: '%s cost %.2f pk %s rej %s sv %s cont %s clus %s' % (i.get('label'), float(i.get('cost', 0.)), i.get('possible_pickup_interval'), i.get('rejected'), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in (i.get('spawn_value') or {}).items()} , i.get('continuation_s'), i.get('cluster_penalty'))
                    dbg(int(getattr(engine, 'decision_index', 0)), 'LINEG ' + f(gl[0]) + ' || CHOSEN ' + (f(r[0][0]) if r[0] is not None else 'None'))
        except Exception: pass
        if PRE:
            try: r = force_pre(engine, gem, r); note_keep(engine, gem, r)
            except Exception:
                N['err'] += 1
                if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
        if DBG:
            try:
                best, pairs = r; mine = [i for i, _ in pairs if str(i.get('label', '')).startswith('trip')]
                if mine:
                    others = sorted([i for i, _ in pairs if not str(i.get('label', '')).startswith('trip') and i.get('rejected') is None], key=lambda i: i['cost'])[:3]
                    dbg(int(getattr(engine, 'decision_index', 0)), '   chosen %s %.1f | trip %s | next best %s' % (best[0]['label'] if best else None, float(best[0]['cost']) if best else 0.,
                        ['%.1f%s' % (float(i['cost']), '' if i.get('rejected') is None else ' REJ') for i in mine], ['%s %.1f pk %s' % (i['label'], float(i['cost']), i.get('possible_pickup_interval')) for i in others]))
            except Exception: pass
        return r
    finally: CUR[0] = None
S.search = search
if getattr(RE, 'search', None) is _search: RE.search = search

# Stale cluster penalties of a group plan (2026-12-28). The planner charges 2 u per u/s of speed AWAY from the tour's next gem 8 replies
# after the first pickup, and 16 u for dropping below the next gem's level after it. A plan that has COLLECTED the next gem by then rolls
# on past it and is charged for it (sim round Duplex: 25-27 u on the group plan at 13 u/s, more than 3 s of cost): the reference gem is
# gone. For the group plan those two charges are taken back when its forecast collects the next gem (the away charge only when that
# pickup comes before the sample). T_GUNSTALE (1; 2 = for every plan).
GUNSTALE = int(E('T_GUNSTALE', 0))      # 1 = the group plan only, 2 = every plan (the planner's own fast double pickups carry the same charge)
N.update(g_unstale=0, g_unstale_u=0.)
def unstale(engine, route, dynamics, gem, rollout, info, target_item):
    cp = info.get('cluster_penalty')
    if not cp or not ('away_u_s' in cp or 'ledge_drop' in cp) or info.get('possible_pickup_interval') is None: return
    if not getattr(engine, 'cluster_penalties', S.CLUSTER_PENALTIES) or not math.isfinite(float(info.get('cost', math.inf))): return
    g3 = np.asarray(gem[:3], dtype=float)
    item = target_item or next((i for i in dynamics.get('items', []) if i['gem'] and np.linalg.norm(np.asarray(i['position']) - g3) < .1), None)
    after = S.through_context(engine, route, g3, item)
    if after is None: return
    ngem = np.asarray(after[1], dtype=float)
    nitem = next((i for i in dynamics.get('items', []) if i['gem'] and np.linalg.norm(np.asarray(i['position']) - ngem) < .1), None)
    if nitem is None: return
    kb = S._gem_demo.possible_pickup(rollout['states'], nitem, rollout.get('native_states'))
    if kb is None: return
    k = info['possible_pickup_interval']; k = k[0] if isinstance(k, (list, tuple)) else k; d = 0.
    if 'away_u_s' in cp and int(kb) <= int(k) + S.AWAY_AFTER_REPLIES: d += S.AWAY_U_PER_U_S * float(cp['away_u_s'])
    if 'ledge_drop' in cp: d += S.LEDGE_DROP_U
    if d: info['cost'] = float(info['cost']) - d; info['stale_penalty_u'] = d; N['g_unstale'] += 1; N['g_unstale_u'] += d


_assess = S.assess
def assess(engine, route, dynamics, gem, rollout, label, target_item=None, *args, **kw):
    info = _assess(engine, route, dynamics, gem, rollout, label, target_item, *args, **kw)
    if GUNSTALE >= 2 and label != 'lineg':
        try: unstale(engine, route, dynamics, gem, rollout, info, target_item)
        except Exception: N['err'] += 1
    if label == 'trip' or label == 'trip_track' or label == 'trip_pre' or label == 'lineg':
        try:
            pk = info.get('possible_pickup_interval')
            if FAIR and label != 'trip_pre' and pk is not None and info.get('spawn_value') is not None and math.isfinite(float(info.get('cost', math.inf))):
                # a forecast long enough to hold the pickup earns the planner's pickup credit (100 u = 12.5 s) however slow it is: beyond
                # the horizon every other candidate is forecast over, the trip plan competes on time alone (its exact time vs their model time)
                first = pk[0] if isinstance(pk, (list, tuple)) else pk
                if float(first) > FAIR_H: info['cost'] = float(info['cost']) + FAIR; info['trip_fair_u'] = FAIR; GATES['fair'] += 1
            if GUNSTALE and label == 'lineg': unstale(engine, route, dynamics, gem, rollout, info, target_item)
            GATES['%s %s' % (label, info.get('rejected'))] += 1
            if info.get('rejected') is None: GATES['%s %s' % (label, 'pickup' if info.get('possible_pickup_interval') is not None else 'no_pickup')] += 1
            if DBG:
                e = rollout['states'][-1]; dbg(int(getattr(engine, 'decision_index', 0)), '   assess %s: rejected %s pickup %s cost %.1f replies %s end speed %.1f%s' % (label, info.get('rejected'), info.get('possible_pickup_interval'),
                    float(info.get('cost', 0.)), len(rollout['proposed']), float(np.linalg.norm(e['velocity'][:2])), ' FAILURE ' + str(rollout.get('failure')) if rollout.get('failure') else ''))
        except Exception: N['err'] += 1
    return info
S.assess = assess
if getattr(RE, 'assess', None) is _assess: RE.assess = assess

# The planner's two-gem ranking prices the plans it ranks at -150 + 0.256 u a reply, "below every unchecked plan (about -100)". Since the
# spawn-value cost (-100 a gem the forecast collects + 8 u a second to clear the spawn) an unranked plan that collects two gems costs
# about -160 to -180, so it beats every ranked plan, and the group plan (always ranked: a line label) loses with the better whole-spawn
# cost (12-28 sim round, Duplex: 60 of 122 lost rankings of the group plan were this).
# T_TLFIX 1: the group plan also wins when its own whole-spawn cost is the lowest of all plans (costs before the ranking).
# T_TLFIX 2: the ranked plans are moved below every unranked plan (the ranking's stated design), for all plans.
# T_TLFIX 3: the ranking is undone: every plan competes on its whole-spawn cost.
# T_TLFIX 0: counters only.
TLFIX = int(E('T_TLFIX', 0))
if TLFIX == 4: S.CLUSTER_TWO_LEVEL = 0      # T_TLFIX 4: the two-gem ranking is not run at all (as 3, and its follow-up forecasts are saved)
TLTIE = float(E('T_TLTIE', 0.))      # u of ranked cost per u of whole-spawn cost: a tie-break only (one reply = 0.256 u)
N.update(tl_calls=0, tl_ranked=0, tl_under=0, tl_g_nat_win=0, tl_shift=0, tl_changed=0)
def tl_fix(pairs, nat):
    ok = [i for i, _ in pairs if i.get('rejected') is None and i.get('cost') is not None and math.isfinite(float(i['cost'])) and id(i) in nat]
    rr = [i for i in ok if i.get('two_level_replies') is not None and abs(float(i['cost']) - nat[id(i)]) > 1e-9]
    if not rr: return
    N['tl_calls'] += 1; N['tl_ranked'] += len(rr); un = [i for i in ok if not any(i is j for j in rr)]
    before = min(ok, key=lambda i: float(i['cost']))
    if TLTIE:      # ranked plans with the same replies to both gems: the lower whole-spawn cost first (the ranking's cost is whole replies; list order decided ties)
        lo_n = min(nat[id(i)] for i in rr)
        for i in rr: i['cost'] = float(i['cost']) + TLTIE * (nat[id(i)] - lo_n)
    m_un = min(float(i['cost']) for i in un) if un else None; hi = max(float(i['cost']) for i in rr)
    if m_un is not None and m_un < min(float(i['cost']) for i in rr):      # an unranked plan beats every ranked one
        N['tl_under'] += 1; w = min(un, key=lambda i: float(i['cost'])); bn = min(rr, key=lambda i: nat[id(i)]); bt = min(rr, key=lambda i: float(i['cost']))
        N['tl_under_u'] = N.get('tl_under_u', 0.) + (float(w['cost']) - nat[id(bn)])      # how much worse the unranked winner is than the best ranked plan, by the whole-spawn cost
        if DBG:
            sv = lambda i: ' '.join('%s %s' % (k_, i.get('spawn_value', {}).get(k_)) for k_ in ('picks', 't_end', 'rest_s')) + ' clus %s' % (i.get('cluster_penalty'),)
            dbg(0, 'UNDER winner %s %.2f [%s] | best ranked by spawn cost %s %.2f (two-gem %s) [%s] | best ranked by two-gem %s %s replies (spawn cost %.2f) | ranked %d unranked %d' % (
                w.get('label'), float(w['cost']), sv(w), bn.get('label'), nat[id(bn)], bn.get('two_level_replies'), sv(bn), bt.get('label'), bt.get('two_level_replies'), nat[id(bt)], len(rr), len(un)))
    if TLFIX == 1:
        g = [i for i in rr if str(i.get('label', '')).startswith('lineg')]
        if g:
            gb = min(g, key=lambda i: nat[id(i)])
            if all(nat[id(gb)] <= nat[id(i)] for i in ok if i is not gb):
                lo = min(float(i['cost']) for i in ok)
                if float(gb['cost']) > lo: gb['two_level_cost'] = float(gb['cost']); gb['cost'] = lo - .01; N['tl_g_nat_win'] += 1
    elif TLFIX == 2:
        if m_un is not None and hi >= m_un - 1.:
            d = (m_un - 1.) - hi; N['tl_shift'] += 1
            for i in rr: i['two_level_cost'] = float(i['cost']); i['cost'] = float(i['cost']) + d
    elif TLFIX == 3:
        for i in rr: i['two_level_cost'] = float(i['cost']); i['cost'] = nat[id(i)]
    if min(ok, key=lambda i: float(i['cost'])) is not before: N['tl_changed'] += 1


GBONUS = float(E('T_GBONUS', 0.))
N.update(mpc_rank=0, mpc_top=0, mpc_tl=0, mpc_lost_2=0, mpc_lost_5=0, mpc_lost_10=0, mpc_lost_big=0, mpc_lost_u=0., mpc_flip=0, mpc_lose_line=0, mpc_lose_direct=0, mpc_lose_trip=0, mpc_lose_other=0)
_atl = S.apply_two_level
def apply_two_level(engine, route, dynamics, gem, pairs, target_item):
    nat = {id(i): float(i['cost']) for i, _ in pairs if i.get('cost') is not None} if not getattr(engine, '_two_level_active', False) else None
    r = _atl(engine, route, dynamics, gem, pairs, target_item)
    try:
        if getattr(engine, '_two_level_active', False): return r
        if nat: tl_fix(pairs, nat)
        ok = [i for i, _ in pairs if i.get('rejected') is None and i.get('cost') is not None and math.isfinite(float(i['cost']))]
        mine = [i for i in ok if str(i.get('label', '')).startswith('lineg')]
        if mine:
            N['g_unstale_seen'] = N.get('g_unstale_seen', 0) + sum(1 for i in mine if i.get('stale_penalty_u'))
            oth = [i for i in ok if not str(i.get('label', '')).startswith('lineg')]; m = min(mine, key=lambda i: float(i['cost'])); N['mpc_rank'] += 1
            if m.get('two_level_replies') is not None: N['mpc_tl'] += 1
            o = min(oth, key=lambda i: float(i['cost'])) if oth else None; d = (float(m['cost']) - float(o['cost'])) if o is not None else -1.
            if d <= 0: N['mpc_top'] += 1
            else:
                lb = str(o.get('label', '')); N['mpc_lost_u'] += d; N['mpc_lost_2' if d < 2 else 'mpc_lost_5' if d < 5 else 'mpc_lost_10' if d < 10 else 'mpc_lost_big'] += 1
                N['mpc_lose_' + ('line' if lb.startswith('line') else 'direct' if lb.startswith('direct') else 'trip' if lb.startswith('trip') else 'other')] += 1
                if GBONUS and d < GBONUS: N['mpc_flip'] += 1
                if DBG: dbg(int(getattr(engine, 'decision_index', 0)), 'RANK lineg cost %.2f both %s pk %s | best %s cost %.2f both %s pk %s' % (float(m['cost']), m.get('two_level_replies'), m.get('possible_pickup_interval'), lb, float(o['cost']), o.get('two_level_replies'), o.get('possible_pickup_interval')))
            if GBONUS:
                for i in mine:      # only a plan whose forecast holds the pickup
                    if i.get('possible_pickup_interval') is not None: i['cost'] = float(i['cost']) - GBONUS; i['lineg_credit_u'] = GBONUS; N['g_bonus'] = N.get('g_bonus', 0) + 1
    except Exception:
        N['err'] += 1
        if N['err'] < 4: print('TRIPHOOK10 error', traceback.format_exc()[-700:], flush=True)
    return r
S.apply_two_level = apply_two_level

if E('T_ROLE', '') != 'searcher' and mp.current_process().name == 'MainProcess': print('TRIPHOOK10 settings: powers %s variants %s | ranking fix %s tie %s | stale charges %s | group plan credit %s | group plan %s' % (POW, POWQ, TLFIX, TLTIE, GUNSTALE, GBONUS, MPC), flush=True)
atexit.register(lambda: print('TRIPHOOK10 counts', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in N.items()}, 'gates', dict(GATES), flush=True))

import nav.trip_search.respawn as RESPAWN      # falling off the map as a way to travel, after everything above is in place
RESPAWN.attach(sys.modules[__name__])

import nav.trip_search.lift as LIFT            # a moving platform as a way to travel (2027-01-01), outermost
LIFT.attach(sys.modules[__name__])

import nav.trip_search.teleport as TELEPORT    # a teleport pad as a way to travel (2027-01-01), outermost
TELEPORT.attach(sys.modules[__name__])
