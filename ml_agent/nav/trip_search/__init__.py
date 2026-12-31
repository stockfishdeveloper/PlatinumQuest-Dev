"""nav/trip_search   The trip search and the in-group optimizer (2026-12-28).

What it is. On a longer trip between gems the planner gets one more candidate plan: an exact forward search with the compiled sim from
the marble's true state to the pickup of the target gem, guided by an offline motion model of the map (time-to-go per cell and gem
spawn point). Inside a gem group a small optimizer searches the pickup order and moves of the remaining gems the same exact way. The
planner's own forecast, gates and cost still judge every plan; without a model of the map nothing changes.

Measured in the real game (lockstep native bench, paired rounds, both arms on candidate stack v2, 2026-12-28):
  trip search with openings        about +10 points a round (23 pairs: 19 pairs +10.2 +- 1.8, Sprawl 4 pairs +9.5)
  in-group optimizer on top        +4.0 +- 1.7 (40 pairs; 7.5 +- 1.7 s a round less time inside groups)
Real-time play (tools/realtime_bench.py, hidden game at 1x, 2026-12-28/29): +15.3 +- 2.8 on 20 pairs (18 better, 2 worse).

Cost. SEARCHERS (4) extra processes a game, each with the map's engine and model, beside the candidate workers; and one model per map.

Models. One folder per map, <Map>.kpack (memory-mapped tables, 8 MB - 1.6 GB a map, 5.3 GB for the ten hunt maps): too big for the
repo, so they live in MODEL_DIR (env PQ_TRIP_MODELS, default <home>/pq_trip_models). Build: tools/trip_models/build_all.sh.
A map without a model plays with the planner alone.

Respawn travel (respawn.py, 2026-12-31). Falling off the map on purpose when coming back at another spawn point is clearly faster; needs
<Map>.kpack/respawn.npz (tools/trip_models/build_respawn_table.py). Off: env PQ_RESPAWN=0.

Use. An entry point calls attach() once before it builds worker pools and start_round(map) before each round (tools/native_worker_bench.py,
tools/sim_bench/full_round.py, nav/marble_dynamics/realtime.py World). Candidate workers follow their parent
(parallel_search._worker_main -> attach_worker()). Real-time play also calls warm_up() so the search processes are ready at GO.
Switch for the baseline arm of a paired check: env PQ_TRIP_SEARCH=0 (tools/native_worker_bench.py --no-trip-search)."""
import os

MODEL_DIR = os.environ.get('PQ_TRIP_MODELS') or os.path.join(os.path.expanduser('~'), 'pq_trip_models')
# The sim has no worker processes and no real clock: searches run inline with expansion budgets that stand for the time, and 'on the plan'
# is exact. These are the settings the sim screens of 2026-12-28 ran with (full_round.py passes sim=True).
SIM_SETTINGS = dict(T_SEARCHERS='0', T_BUDGET='600', T_BOX_MS='0', T_ON_U='.02', T_GAPF='4', T_GRATE='10000',
                    PQ_RESPAWN='0')      # tools/sim_bench/hunt_world.py puts a fallen marble at the far spawn point, the game at the near one: no respawn travel in the sim until that is fixed
_HOOK = [None]


def enabled():
    return os.environ.get('PQ_TRIP_SEARCH', '1') != '0'


def attach(sim=False):
    """Attaches the trip search to the planner modules of this process (once). Returns the hook module, None when switched off."""
    if not enabled(): return None
    if _HOOK[0] is None:
        os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')      # numpy + scipy otherwise commit ~1.5 GB a process that is never used (10 processes a game)
        if sim:
            for k, v in SIM_SETTINGS.items(): os.environ.setdefault(k, v)
        os.environ['PQ_TRIP_SEARCH_ATTACHED'] = '1'             # the worker processes this process starts attach too
        from nav.trip_search import hook
        _HOOK[0] = hook
    return _HOOK[0]


def attach_worker():
    """A candidate worker process: attach when the parent did (the environment is inherited)."""
    if os.environ.get('PQ_TRIP_SEARCH_ATTACHED') == '1' and enabled():
        from nav.trip_search import hook
        _HOOK[0] = hook


def start_round(map_name, keep_processes=False):
    """Before a round on map_name (and before its worker pool is built): loads the map's model, clears the plans of the last round.
    keep_processes (real-time play, where a map's worker pool lives across rounds): search processes running for this map stay."""
    hook = _HOOK[0]
    if hook is None: return
    os.environ['K_MAP'] = map_name      # worker and search processes load the same model when they start
    hook.load_model(map_name, keep=keep_processes)


def pool_token():
    """Right after a worker pool is built: the token of that pool (None when switched off), for warm_up()."""
    hook = _HOOK[0]
    return None if hook is None else hook.INIT[0]


def warm_up(token=None):
    """Starts the trip-search processes of the pool `token` now (they need ~10 s to build the map's engine) instead of at the
    first decision of the round. Real-time play calls it when a map's planner is built and again before every round, so the
    processes are ready at GO and belong to the map being played (several maps' planners can be alive in one server)."""
    hook = _HOOK[0]
    if hook is None: return
    if token is not None: hook.INIT[0] = token
    hook.searchers_ready()
