"""tools/trip_models/build_respawn_table.py <Map> [model.npz]   (after build_all.sh; run from ml_agent with PYTHONPATH=.)
The ways off a map, for nav/trip_search/respawn.py: from every cell of the motion model the seconds until the marble is off the map, per
pair of spawn triggers nearest to its last touch (the game skips the trigger of the previous spawn, so the second nearest counts too).
Reads the full model of build_model.py (default <models>/<Map>.npz; those of 2026-12-28 are in pq_archive/day_2026-12-27/kmodel), writes <models>/<Map>.kpack/respawn.npz. One process at idle priority, 1 - 5 minutes a map.
1. The model has no transition for an action that left the map: each of those is played in the compiled sim until the marble is out of the
   in-bounds box (nav/native/respawn.inc, rs_exits).
2. For every pair, the shortest time from each cell to one of its exits, over the model's transitions (Dijkstra backwards)."""
import copy, ctypes, json, math, os, sys, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

MODELS = os.environ.get('PQ_TRIP_MODELS') or os.path.join(os.path.expanduser('~'), 'pq_trip_models')
HEADINGS = 16; TICK_S = .016; NO_WAY = 65535; BATCH = 20000
FAST = 6.; TURN_ROLL = (0, 1, -1, 2, -2, 4, -4, 8); TURN_JUMP = (0, 2, -2)      # the actions build_model.py tries at speed


def map_engine(name):
    """The map's engine and a state template at rest."""
    sys.path.insert(0, os.path.join(os.getcwd(), 'tools', 'sim_bench'))
    import sim_world as W, full_round as FR
    _, engine = W.setup(W.planner_args(name), name)
    rows = W.load_journal(W.journal_path('overnight_20261026/spawn1_explore_candidate', name, 5150321))
    state = copy.deepcopy(FR.go_row(rows, 1e12)['before']['native']['state'])
    state.update(held=0, effects=[[False, 0] for _ in range(6)], velocity=[0.] * 3, spin=[0.] * 3)
    return engine, state


def actions_off_the_map(cells, src, act):
    """(cell, action) rows the model tried without a transition. A jump only where no plain roll leaves the map."""
    n = len(cells); known = np.zeros((n, 2 * HEADINGS), bool); known[src, act] = True; tried = np.zeros_like(known)
    fast = np.hypot(cells[:, 3], cells[:, 4]) > FAST; at = np.nonzero(fast)[0]
    heading = np.round(np.arctan2(cells[:, 4], cells[:, 3]) / (2 * math.pi / HEADINGS)).astype(int) % HEADINGS
    for d in TURN_ROLL: tried[at, ((heading[at] + d) % HEADINGS) * 2] = True
    for d in TURN_JUMP: tried[at, ((heading[at] + d) % HEADINGS) * 2 + 1] = True
    at = np.nonzero(~fast)[0]
    for k in range(HEADINGS): tried[at, k * 2] = True
    for k in range(0, HEADINGS, 2): tried[at, k * 2 + 1] = True
    off = tried & ~known; off[:, 1::2] &= ~off[:, 0::2].any(1)[:, None]
    return np.ascontiguousarray(np.argwhere(off), np.int32)


def play_exits(engine, state, cells, jobs, box, spawns):
    """Per job the seconds until off the map (-1: not within 6 s) and the two spawn triggers nearest to the last touch."""
    import nav.trip_search.trip_native as TN
    from nav.native.marble_sim import NativeSim
    from nav.trip_search.tripcore import S_SIZE
    sim = NativeSim(engine, dll=TN.DLL); P = ctypes.c_void_p; sim.lib.rs_exits.restype = None
    sim.lib.rs_exits.argtypes = [P, P, P, P, ctypes.c_int, P, P, P, ctypes.c_int, P, P]
    row = np.empty(S_SIZE); sim.pack(state, row); yaws = np.array([math.pi / 4 - 2 * math.pi * k / HEADINGS for k in range(HEADINGS)])
    seconds = np.full(len(jobs), -1, np.float32); nearest = np.full((len(jobs), 2), -1, np.int16)
    for a in range(0, len(jobs), BATCH):
        part = np.ascontiguousarray(jobs[a:a + BATCH]); t = np.zeros(len(part), np.float32); s = np.zeros((len(part), 2), np.int16)
        sim.lib.rs_exits(sim.handle, row.ctypes.data, cells.ctypes.data, part.ctypes.data, len(part), yaws.ctypes.data, box.ctypes.data, spawns.ctypes.data, len(spawns), t.ctypes.data, s.ctypes.data)
        seconds[a:a + BATCH] = t; nearest[a:a + BATCH] = s
    return seconds, nearest


def reversed_graph(n, src, dst, seconds):
    """The model's transitions backwards, the fastest one of every (from, to), with room for one more node (the exit)."""
    row, col = dst.astype(np.int64), src; order = np.lexsort((seconds, col, row)); r, c = row[order], col[order]
    first = np.ones(len(order), bool); first[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1]); order = order[first]
    return coo_matrix((seconds[order], (row[order], col[order])), shape=(n + 1, n + 1)).tocsr()


def main(name, model_path=None):
    started = time.time()
    try: ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
    except AttributeError: pass
    engine, state = map_engine(name); model = np.load(model_path or os.path.join(MODELS, name + '.npz'))
    cells = np.ascontiguousarray(model['reps'], np.float32); n = len(cells); src = model['e_src'].astype(np.int64)
    lo, hi = engine.mission_bounds; box = np.array(list(lo) + list(hi), float)
    with open('collision_maps/%s.json' % name) as f: marks = json.load(f)['mission_annotations']
    spawns = np.ascontiguousarray([m['position'] for m in marks if m.get('datablock') == 'SpawnTrigger'], float)
    jobs = actions_off_the_map(cells, src, model['e_act'].astype(np.int64)); seconds, nearest = play_exits(engine, state, cells, jobs, box, spawns)
    out = seconds > 0; jobs, seconds, nearest = jobs[out], seconds[out], nearest[out]
    code = nearest[:, 0].astype(int) * 100 + nearest[:, 1]; pairs = np.unique(code)
    graph = reversed_graph(n, src, model['e_dst'], model['e_dur'].astype(np.float64)); F = np.full((n, len(pairs)), NO_WAY, np.uint16)
    for q, pair in enumerate(pairs):
        mine = code == pair; best = np.full(n, np.inf); np.minimum.at(best, jobs[mine, 0], seconds[mine]); exits = np.nonzero(np.isfinite(best))[0]
        links = coo_matrix((best[exits], (np.full(len(exits), n), exits)), shape=(n + 1, n + 1)).tocsr(); t = dijkstra(graph + links, indices=n)[:n]
        F[:, q] = np.where(np.isfinite(t), np.minimum(t / TICK_S, NO_WAY - 1), NO_WAY).astype(np.uint16)
    path = os.environ.get('RESPAWN_OUT') or os.path.join(MODELS, name + '.kpack', 'respawn.npz')
    np.savez(path, pairs=np.column_stack((pairs // 100, pairs % 100)).astype(np.int32), F=F, spawns=spawns, box=box); reach = F.min(1)
    print('DONE %s: %d cells, %d exits, %d spawn pairs, cells with a way out %.2f, median %.2f s; %.0f s' % (name, n, len(jobs), len(pairs), (reach != NO_WAY).mean(), np.median(reach[reach != NO_WAY]) * TICK_S, time.time() - started), flush=True)


if __name__ == '__main__': main(*sys.argv[1:3])
