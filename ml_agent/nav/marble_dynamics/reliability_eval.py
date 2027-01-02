"""Bounded matched fresh-seed validation with a protected frozen navigator.

    python -m nav.marble_dynamics.reliability_eval --maps KingOfTheMarble_Hunt Sprawl_Hunt Bowl_Hunt

No training, checkpoint writes, rescue, artificial gem placement or maneuver rules.
Both branches stop at first fall or fixed decision budget. Validation seeds/maps
are familiar geometry; they are not a claim of unseen-map generalization.
"""
import argparse
import copy
import hashlib
import json
import math
from nav.marble_dynamics import gem_demo as _gem_demo_mod
import os
import sys
from pathlib import Path
import time
from collections import Counter,deque

import numpy as np

from nav.collision.mesh import CollisionMap,atomic_json
from nav.gems import visible_gems,plan_tour
from nav.routing import RoutePlanner,goal_key,snap_to_walkable
from nav.terrain import TerrainMap,TerrainGrid
from nav.protocol import NOOP_ACTION,RAW_SCORE,RAW_POW_ITEMS,RAW_POW_HELD
from nav.recovery import ProgressMonitor,simulation_time
from nav.marble_dynamics.record import ML,RUNTIME,game,command,archive,sha
from nav.marble_dynamics.commit_demo import restore
from nav.marble_dynamics.physics import GeneralPhysics
from nav.marble_dynamics.bridge import predict_replies,reply
from nav.marble_dynamics.evaluate import errors
from nav.marble_dynamics.events import external_changes
from nav.marble_dynamics.navigator import FrozenNavigator
from nav.marble_dynamics.search import search,assess,PlanMemory,retained_candidate,useful_candidate,safe_hold_choice,actor_forecast_unsafe,backup_risk,recheck_retained_backup
import nav.marble_dynamics.gem_demo as _gem_demo
from nav.marble_dynamics.resources import choose_resource,item_goal
from nav.marble_dynamics.geometry_route import walking_terrain
from nav.marble_dynamics.recharge import choose_recharge
from nav.marble_dynamics.blast import context_changes as blast_context_changes
from nav.marble_dynamics.landing import choose_landing,retained_landing,landing_complete
from nav.marble_dynamics.query_cache import CachedCollisionMap
from nav.marble_dynamics.ground_cache import MemoGroundClearance
from nav.marble_dynamics.inventory import context_changes as inventory_context_changes
from nav.marble_dynamics.global_goals import observed_gems
from nav.collision.experimental_sweep import CompiledSweepMap,CachedCompiledSweepMap
from nav.marble_dynamics.planning_budget import PlanningBudgetExceeded
from nav.marble_dynamics.viability import ordinary_recovery
from nav.source_archive import snapshot_sources


from nav.marble_dynamics.search import edge_ahead   # 2026-10-20: moved to search.py (the --pickup-stop gate uses it)


PLANNER_TOUR_TURN_U=6.   # u charged per full reversal at a gem in the planner's tour (= nav.gems default). v28 tried 12 on
                         # 2026-10-15: 109.0 / 98.4 vs 109.5 / 101.2 (Treasure +15, KOTM +5; Cragmire -16, Duplex -14), not kept.
RESEARCH_PROGRESS_PLANS=True  # 2026-10-16 v47 (operator: "it drives until it hits the wall, only then jumps and blasts"): a kept plan
                          # that collects nothing no longer skips the search. Every decision searches; a plan that collects a gem
                          # replaces it, otherwise the kept plan stays. Before, a 'get closer' plan was reused without searching
                          # for as long as it stayed valid (v45 Treasure s1 decisions ~620-663: 2 s of an A2 hop approach into the
                          # wall while a fresh search would have found a jump + Blast pickup 1.4 s out).
BUDGET_KEEP=True          # ON 2026-11-29 (operator; with terrain.ROUTE_LEVEL_TOL_U 1.5: +2.1 +- 0.9 points a round on 160 fresh-seed sim
                          # pairs, falls 0.97 -> 0.35 a round; alone +0.9 +- 1.6). 2026-10-27: a search that runs out of its wall-time
                          # budget falls back to the
                          # remainder of the plan running at the start of the decision (forecast again, same gates) instead of the
                          # A2 actor, without the search cooldown (40 native rounds at .172 s: 34 of 37 falls ended an A2 streak
                          # that a budget overrun started; Vortex 56 overruns and 3.75 falls a round, Cube 36 / 2.5, Duplex 23 / 1.5)
HOLD_RESEARCH=False       # OFF again 2026-10-29 05:5x (hold1b +3.05 without QUERY_ROUTE_COPY, but hold3 on the current production with QUERY_ROUTE_COPY -5.7 over 20 pairs, se 1.9; --hold-research turns it on): a safe hold (the v22 fall-back after a search overrun when the
                          # actor's own forecast is unsafe) is searched again every decision like a kept plan without a pickup, and
                          # ANY useful plan that search returns replaces it; a re-search that overruns keeps the hold. Before, the hold
                          # ran its whole forecast unsearched (41 replies, 2.62 s): 60 production native rounds held 16 s a round on
                          # Cragmire and 10 s on Vortex while the marble braked to ~1 u/s, and the first search after a Vortex hold
                          # found a plan in most cases.
ORDER_ROUTE_COPY=False    # 2026-10-29 (under test, --order-route-copy): order_choice searches the alternative first targets on a private
                          # route copy (the QUERY_ROUTE_COPY fix for the cluster order choice)
QUERY_ROUTE_COPY=False    # OFF again 2026-10-29 (native qr3 20 pairs -4.35 a round, se 2.4, seeds -3.8 / -4.9, fresh seeds against query_route6 +3.0: 40 pairs about -0.7; --query-route-copy turns it on): powerup detour queries on a private
                          # route copy (the other agent's query_route prototype as code)
STALL_GROUND_MS=0.        # 2026-10-29 (under test, --stall-ground: 50): the stall rule's progress counts only on the ground (ground_ms >=
                          # this); hops toward a gem far above gained > 1 u at every apex and restarted the 5 s timer (Cragmire pit, 15 s)
HOLD_WIDE=False           # 2026-10-29 (under test, --hold-wide): after a search overrun the best gate-checked plan of that search (the
                          # safe hold) is taken even when the actor's own forecast is safe, when it collects or makes > .3 u of route
                          # progress (else the actor explores as before); with HOLD_RESEARCH it is searched again next decision
PICKUP_RESEARCH_U=8.      # 8 = ON 2026-11-04 (spawn collection: with BUMP_COST_U 10 + LEDGE_DROP_U 16, 40 sim pairs +2.9 a round, spawn clear
                          # 4.1 -> 3.7 s; a kept circling plan ran 45 decisions 3 u from a gem while a fresh search had a 0.8 s pickup).
                          # 2026-10-28 (under test, --pickup-research U): a kept plan that collects a gem is searched again every
                          # decision (before, it ran unsearched to its pickup unless its forecast showed a smack or a ledge drop); a
                          # plan for the same gem that collects it and costs U or more less replaces it; an overrun keeps the plan
PICKUP_RESEARCH_NEAR=8    # 2026-11-04 20:30 (latency): a kept pickup plan whose forecast pickup is within this many decisions (8 = .5 s)
                          # is NOT searched again (native spawn1: re-searching every kept pickup plan cost 300 s vs 15 s of planner
                          # time a KOTM round, 2-4x the decisions over the .172 s allowance; the harness held the game, a lobby would not)
PICKUP_RESEARCH_EVERY=2   # 2026-11-04 20:30 (latency): a kept pickup plan farther from its pickup is searched again every N-th decision
FAST_FALLBACK_BRAKE_U_S=12.  # 2026-11-04 (operator: the Sprawl overshoots): a failed or overrun search while the marble moves faster than
                          # this with its target gem BEHIND the heading brakes instead of handing the marble to the A2 actor (Sprawl 108 s:
                          # 9 fallback decisions at 17 u/s rolled 12 u past the spawn before any plan braked; 0 = off)
RESEARCH_EVERY=1          # 2026-10-16 v50: with a kept no-pickup plan, search every N-th decision (1 = every decision, v47); v50 tried 3: 114.8 vs 120.0, NOT adopted
LAUNCH_SWITCH_U=5.        # 2026-10-26 night: the v47 rule's exception for take-off launches: before its lock a kept launch is replaced by a
LIP_SWITCH_U=5.   # 2026-11-03 lip skill: a kept non-pickup plan gives way to a lip-skill climb this much cheaper (route units)
                          # launch this much cheaper (u of cost) without a pickup (None = off)
LEARNED_OTHER_GEMS=False  # 2026-10-16 v43: pick() gives the learned (A2) proposal only to the target gem. When the target has
                          # no useful plan, pick() searches every visible gem; the A2 rollout (Python, 3.7 ms per reply) was
                          # 60 % of those searches (Cragmire 7 gems: 0.6-0.8 of 1.0-1.2 s) and it won for a non-target gem
                          # in 1.0 % of fresh searches (v41/v42), while 683 v42 decisions still ran into the 2 s deadline.
NATIVE_FORECAST=True     # 2026-10-16: forecasts run in nav/native (compiled physics, routing and controllers; bit-identical to
                         # the Python port on 1,620 recorded search candidates, ~10x faster). The DLL is part of the inputs.


STALL_PLATFORM_U=25.       # 2026-10-17 v66 tests 25 (v63 adopted 15): a stalled raised gem also drops the gems on its platform (within this many u
                            # horizontally, within 1 u of its height; the stalled gem >= 1.5 u above the marble); 0 = off


STALL_RAISED_S=0.          # 2026-10-17 v64: stall time for a gem >= --stall-rise-u above the marble (0 = --stall-rule-s)


STALL_FETCH=True           # 2026-10-17 v65 tests False: a stall asks the inventory hypotheses for a powerup to fetch (Super Jump /
                            # Helicopter) before the gem is skipped; tonight's fetch rounds scored below the stall-only rounds


STALL_STILL_S=1.5          # ON 2026-10-27 (native still2b 20 pairs +6.15 a round but only 1 activation (noise); sim 84 starts -0.46 s each, 6 better / 3 worse, the Cragmire detour pins end; control --no-stall-still): v2: the marble still (STALL_STILL_U horizontally,
                            # STALL_STILL_DZ vertically) this long with no route progress while heading for an opportunistic detour
                            # item -> the item leaves the detour list for --stall-skip-s and the kept plan goes; any ordinary stall
                            # during a detour bans the item the same way and keeps the gem (Cragmire: a Super Jump 17 u below
                            # re-searched every decision with its jump 9 replies ahead, 7-10 s at a time). v1 also ran the stall
                            # response (skip / fetch) for every still stretch: sim screen of 58 recorded stalls, holds near gems
                            # -16 s over 7 (the skipped platform, A2 after the skip), detour pins +22 s over 2 (0 = off)
STALL_STILL_U=.75
STALL_STILL_DZ=2.          # (an elevator ride is not a stall; a hop in place rises ~1.4 u)


def same_platform(g,ref,marble_z):
    """v63: gem g sits on the same raised platform as the stalled gem ref (unreachable for the same reason)."""
    if not STALL_PLATFORM_U:return False
    g=np.asarray(g[:3],dtype=float);r=np.asarray(ref[:3],dtype=float)
    return bool(np.linalg.norm(g[:2]-r[:2])<=STALL_PLATFORM_U and abs(g[2]-r[2])<=1. and r[2]-float(marble_z)>=1.5)


def walk_distance(terrain,fields,a,g):
    """Walk-grid distance from point a to gem g (the tour's measure); inf off the walking grid (a crossing or a climb)."""
    key=goal_key(g)
    if key not in fields:fields[key]=terrain.goal_field(g[0],g[1],jumps=False,z=g[2])
    return float(terrain.dist_at(fields[key],a[0],a[1],g[:2],z=a[2]))


def endgame_order(dist,position,gems,time_left_s,current):
    """v75: (first gem, next gem) of an order of up to ENDGAME_DEPTH gems that reaches a HIGHER-VALUE gem (value g[3])
    than any order from `current` can, judged robustly: the orders from `current` are timed optimistically
    (ENDGAME_FAST), the switched order pessimistically (ENDGAME_SLOW), and the switched order must also collect at least
    ENDGAME_MIN_GAIN more points; else None (the planner's target stands)."""
    budget=float(time_left_s)-ENDGAME_MARGIN_S;n=len(gems)
    if not n or budget<=0:return None
    ci=next((i for i,g in enumerate(gems) if current is not None and np.linalg.norm(np.asarray(g[:3])-np.asarray(current[:3]))<.1),None)
    if ci is None:return None
    dcache={}
    def d(i,j):   # walk distance from gem i (the marble for i = -1) to gem j; inf off the walking grid
        if (i,j) not in dcache:dcache[(i,j)]=dist(position if i<0 else gems[i][:3],gems[j])
        return dcache[(i,j)]
    # only where walking reaches the planner's target: crossings and climbs stay the planner's (a Cube sim episode fell
    # when the target changed mid-crossing)
    if not math.isfinite(d(-1,ci)):return None
    def orders(firsts,speed,pick_s):
        best={}
        def dfs(order,t,pts,top):
            r=best.get(order[0])
            if r is None or (pts,-t)>(r[0],r[1]):best[order[0]]=(pts,-t,list(order),max(top,r[3] if r else 0.))
            else:best[order[0]]=(r[0],r[1],r[2],max(top,r[3]))
            if len(order)>=ENDGAME_DEPTH:return
            for j in range(n):
                if j in order:continue
                tt=t+d(order[-1],j)/speed+pick_s
                if tt<=budget:
                    order.append(j);dfs(order,tt,pts+float(gems[j][3]),max(top,float(gems[j][3])));order.pop()
        for i in firsts:
            t0=d(-1,i)/speed+pick_s
            if t0<=budget:dfs([i],t0,float(gems[i][3]),float(gems[i][3]))
        return best
    mine=orders([ci],*ENDGAME_FAST).get(ci)
    mine_pts,mine_top=(mine[0],mine[3]) if mine else (0.,0.)
    ok=[r for r in orders([i for i in range(n) if i!=ci],*ENDGAME_SLOW).values()
        if r[3]>mine_top and r[0]>=mine_pts+ENDGAME_MIN_GAIN]
    if not ok:return None
    order=max(ok,key=lambda r:(r[0],r[1]))[2]
    return gems[order[0]],(gems[order[1]] if len(order)>1 else None)


PRESPIN=True       # 2026-10-19 (operator): spin the marble up on its pad during Ready/Set toward the first gem (prespin)
WALL_TOUR=False    # (rolled back 2026-10-19 21:47 with search.WALL_BOUNCE, operator; see ml_agent/TODO.md)
                   # 2026-10-19 (operator: "using walls to maintain your momentum through the gems"): the tour charges a
                   # reversal at a gem with a wall close behind it only for the turn left after the rebound (wall_turn_cost)
WALL_TURN_U=3.5    # u: walls this close behind the gem along the arrival direction
WALL_TURN_E=.5     # MarbleData bounceRestitution: the part of the velocity into the wall that comes back
WALL_TURN_K=0.     # u of tour cost per u of wall distance (the trip in and out at speed; a full reversal costs
                   # PLANNER_TOUR_TURN_U = 6 u, braking from 6 u/s alone takes ~0.9 s). Sim 10-19: 0 -0.07 s a group,
                   # 0.5 -0.06 s, the plain wall trip (2 x distance) never changed an order


def wall_turn_cost(mesh,cache,a,dx,dy,ex,ey,tu):
    """Tour cost of the turn at gem `a` (arrival direction (dx, dy), leaving toward (ex, ey)) when a wall within
    WALL_TURN_U behind the gem turns the marble: the turn left between the rebound direction (the normal part of the
    velocity reversed at WALL_TURN_E) and the way out, plus WALL_TURN_K x the wall's distance (the trip in and out);
    None when no wall is there."""
    na=math.hypot(dx,dy);nb=math.hypot(ex,ey)
    if na<1e-6 or nb<1e-6:return None
    d=(dx/na,dy/na);key=(goal_key(a),round(math.degrees(math.atan2(d[1],d[0]))/5.))
    if key not in cache:
        z=float(a[2])-.25
        hit=mesh.raycast(np.array([a[0],a[1],z]),np.array([a[0]+WALL_TURN_U*d[0],a[1]+WALL_TURN_U*d[1],z]),cull_backfaces=True)
        if hit is None or abs(float(hit['normal'][2]))>.35:cache[key]=None
        else:
            n=np.asarray(hit['normal'][:2],dtype=float);n=n/max(float(np.linalg.norm(n)),1e-9)
            vn=d[0]*n[0]+d[1]*n[1]
            if vn>-.5:cache[key]=None                      # a glancing hit slides along the wall (maxDotSlide 0.5)
            else:
                r=np.array(d)-(1.+WALL_TURN_E)*vn*n;cache[key]=(r/max(float(np.linalg.norm(r)),1e-9),float(hit['t'])*WALL_TURN_U)
    w=cache[key]
    if w is None:return None
    r,L=w;c=max(-1.,min(1.,(r[0]*ex+r[1]*ey)/nb))
    return tu*math.sin(math.acos(c)/2.)+WALL_TURN_K*L


def tour(terrain,fields,raw,current,mesh=None,gaps=None):
    gems=visible_gems(raw)
    memo={}
    def distance(a,g):
        mk=(round(float(a[0]),2),round(float(a[1]),2),goal_key(g))
        if mk in memo:return memo[mk]
        key=goal_key(g)
        if key not in fields:fields[key]=terrain.goal_field(g[0],g[1],jumps=False,z=g[2])
        d=terrain.dist_at(fields[key],a[0],a[1],g[:2],z=a[2])
        if gaps is not None and a[2] is not None:
            # 2026-10-25 (crossings.GAP_ROUTES): a gem behind a gap is as far as the jump over it (plain jumps; a Blast gap's
            # meter and wait are crossings' business), not the walk around to a bridge
            n=gaps.node_near(a)
            if n is not None:
                fg=float(gaps.field(g[:3],blast=False)[n])
                if math.isfinite(fg) and fg<d:d=fg
        memo[mk]=d
        return d
    turn_fn=None
    if WALL_TOUR and mesh is not None:
        cache=fields.setdefault('_wall_turns',{})
        turn_fn=lambda a,dx,dy,ex,ey,tu:wall_turn_cost(mesh,cache,a,dx,dy,ex,ey,tu)
    gem,nxt=plan_tour(gems,current,raw[:3],raw[3:5],dist=distance,turn_u=PLANNER_TOUR_TURN_U,turn_fn=turn_fn)
    return gem,nxt,gems


def runtime_stem(args,name,seed,kind,round_index=None):
    """Runtime native/decision file stem, unique per pool.

    Parallel children run in <pool>/_jobs/<map>.<seed>.<kind>; two pools with the same
    seeds shared that name, so on 2026-10-15 concurrent start_0/start_1 pools wrote into
    ONE runtime journal (their archived journals mixed both rounds). Prefix the pool.
    """
    out=Path(args.output);pool=out.parent.parent.name+'__' if out.parent.name=='_jobs' else ''
    return pool+out.name+'_'+name+'_'+str(seed)+'_'+kind+('' if round_index is None else '_'+str(round_index))


def pending_reply_matches(observed,sent):
    # Script serialization uses six significant digits. Jump/use/Blast are
    # discrete; powerup aim is only meaningful on a use command.
    for i in (0,1,2,3,5):
        if abs(float(observed[i])-float(sent[i]))>2e-5:return False
    return all(bool(observed[i])==bool(sent[i]) for i in (4,6,8))


def blast_meter(dynamics):
    blast=dynamics.get('blast') if isinstance(dynamics,dict) else None
    return float(blast['value']) if blast and blast.get('enabled',True) else None


CORNER_DEFAULT=True       # v70: corner-speed through plans on (search.CORNER_PROPOSALS; with the cluster re-ranking)
ENDGAME_S=15.             # 2026-10-17 v75 (operator: "prioritize getting the highest value gem in the final seconds of the
                          # round"): in the last ENDGAME_S s the target switches to an order that reaches a higher-value gem
                          # than any order from the planner's own target can (endgame_order)
ENDGAME_FAST=(12.,.3)     # (u/s of walk distance, s per gem): the optimistic timing of the orders from the planner's target
ENDGAME_SLOW=(7.5,.7)     # the pessimistic timing of a switched order (v70 travel: 9.4 u/s along the path; the estimate is
                          # rough: on Cragmire rocks it gave the planner's own path 2 points where that path took 8)
ENDGAME_DEPTH=4           # gems per order
ENDGAME_MARGIN_S=.5       # an order's gem counts only when reached this long before the end
ENDGAME_MIN_GAIN=1.       # points the switched order must add (timed pessimistically) over the planner's (optimistically)
DETOUR_MAX_RISE_U=3.      # 2026-10-17 v74: no opportunistic powerup detour to an item this far above the marble (v70: 4 of
                          # 19 such detours got it; Vortex ~10 s a round climbing to a raised powerup, Cragmire ~5 s, 0 of 8)
DETOUR_BY_TIME=False      # 2026-10-26 night (under test): the opportunistic detour credits a Super Speed with the time a take-off
                          # launch could save on the rest of the leg (item -> gem; 80 pool rounds: ~4 detours a round took a Super
                          # Jump or type 5 while a Super Speed lay within 25 u); the item with the least extra walk minus credit wins
DETOUR_WALK_U_S=10.       # ... the saving: rest / walk speed against min(rest, launch range) / flight speed + the remainder walked
DETOUR_FLY_U_S=27.        # (the human TreasureBox launch: 31.5 u/s at the kick, 47 u in 1.65 s)
DETOUR_LAUNCH_U=40.
DETOUR_SS_SHARE=.5        # ... counted at this share (a launch is not always open) ...
DETOUR_SS_MAX_U=12.       # ... and at most this many u of walk
DETOUR_SS_MAX_RISE_U=1.5  # no credit when the gem stands this much above the item (a raised gem: the Super Jump's case)
ORDER_CANDIDATES=3        # cluster order choice: first-target candidates (tour target + nearest others; 1 = off)
SPAWN_ORDER=False         # 2026-10-24 (operator: "disgustingly slow at picking up clusters"): the target and next gem come from
                          # spawn_order.best_order over EVERY gem of the spawn (straight legs, turn and climb charges fitted to the
                          # operator's demos) instead of the 5-gem walking-grid tour; ORDER_CANDIDATES is then off (--spawn-order)
SO_SWITCH_S=.3            # after a pickup the previous order's remainder stays unless a new order is this much faster (model s)
SO_WALK=False             # v2 legs on the walking grid (pad detours counted straight): sim_so1 x1.011 vs straight legs x0.994
SO_EASY_ONLY=False        # v5: the spawn order only for a CONNECTED spawn: every gem reaches the others through legs that walk
                          # (walking grid within 2 x straight + 1 u) or hop a pad (rise <= SO_HOP_DZ, straight <= SO_HOP_U); gaps
                          # between islands or high climbs keep the tour (sim_so1 v3: Vortex 12 percent slower, crossings)
SO_HOP_U=4.5
SO_HOP_DZ=1.
SO_PAD_SHARE=0.            # v8 OFF (pair pf1: the pad gate kept a quarter of TreasureBox spawns on the tour; TreasureBox 166 / 158 vs so3 203 / 175) v6 (pair so3, 00:57: TreasureBox +20 / +29, Fractured +12 / 0, but Cragmire -40 / -25, Vortex -16 / -12,
                          # KOTM -9 / -11; -4.1 a round): the spawn order only for a TIGHT PAD FIELD, at least this share of the
                          # spawn's gems on raised pads (pad_hops.pad_under; TreasureBox 19 of 25 spawns, Cube 15, Fractured 11,
                          # Cragmire / Duplex / Concentric / KOTM 0) ...
SO_GRID_SHARE=.8          # v9: ... and a lattice: this share of the gems' nearest-neighbour distances within SO_GRID_TOL of the median
SO_GRID_TOL=.12           # (relative; pair pf2: Cragmire's tight spawns, median share 0.71, lost 13 / 3)
SO_TIGHT_U=2.6            # v8: 2.6 (was 4.5): the 2 u pad grids (TreasureBox, Fractured, Sprawl medians 2.0); Cragmire 3.2, Cube 3.8 keep the tour ... and the gems' median nearest-neighbour spacing at most this (Bowl 15 u, Vortex 5.2 u keep the tour)
SO_KEEP_ORDER_CHOICE=True   # (ON with --spawn-order since 00:05: sim_so1 v3 x0.988, the best variant) v3: the physics first-target choice (ORDER_CANDIDATES, its forecasts) may still override the spawn
                            # order's first gem, and its commit is honoured (sim_so1 v1/v2: KOTM / Vortex 12-16 percent slower without it)
ORDER_RADIUS_U=12.
ORDER_REST_SPEED=6.        # u/s for the run from the next gem to the nearest gem left
ORDER_COMMIT_S=3.          # a chosen first target other than the tour's stays the target this long
CHAIN_ORDER_S=5.           # v5 spawn plans (2026-10-21): a chosen chain's gem order stays the target order this long
RESOURCE_FETCH_MAX_U=25.      # 2026-10-22: a powerup fetched from the nothing-found path lies within this walking distance (and no farther than the gem)
TOUR_GAPS=True               # 2026-10-25 with crossings.GAP_ROUTES: the gem order's distances may go over jump gaps (gap_links)
BUDGET_SAFE_HOLD=False       # 2026-10-25 (under test): a budget overrun in the nothing-found fall-backs (resource, recharge, landing) still
                             # reaches the safe hold instead of handing the marble to the unchecked actor
RESOURCE_STALL_FETCH_MAX_U=None  # 2026-10-22: the stall path (a raised gem needs a Super Jump / Helicopter) is NOT capped (pair rescap1 12:30: capped at 40 u Cragmire lost 10 on both seeds; the path has a 6 s budget and a raised-gem reason)

ORDER_MIN_LEFT_S=.35
ORDER_EXTRA_S=.8            # v69: the alternatives may run this far past the search deadline (pools: the game waits)
ORDER_MARGIN=2.             # replies an alternative first target must save over the tour's       # skip the alternatives when less than this much of the search budget is left


def order_choice(engine,route,dynamics,raw,gems,current,nav,horizon,memory,brake_replies,preserve_resources):
    """(chosen, pairs, first target, next gem) for the best first target in a cluster, or None."""
    import time as _t
    from nav.marble_dynamics.search import useful_candidate as _useful
    position=np.asarray(dynamics['native']['state']['position'],dtype=float)
    near=[g for g in gems if np.linalg.norm(np.asarray(g[:2])-position[:2])<=ORDER_RADIUS_U]
    if current is None or len(near)<2:return None
    others=sorted([g for g in near if np.linalg.norm(np.asarray(g[:3])-np.asarray(current[:3]))>.1],
                  key=lambda g:float(np.linalg.norm(np.asarray(g[:2])-position[:2])))
    cands=[current]+others[:max(0,ORDER_CANDIDATES-1)]
    best=None;results=[];extended=False;dl0=getattr(engine,'planning_deadline',None)
    for X in cands:
        if X is not current and not extended and dl0 is not None:
            engine.planning_deadline=dl0+ORDER_EXTRA_S;extended=True
        dl=getattr(engine,'planning_deadline',None)
        if X is not current and dl is not None and dl-_t.perf_counter()<ORDER_MIN_LEFT_S:break
        rest=[g for g in gems if np.linalg.norm(np.asarray(g[:3])-np.asarray(X[:3]))>.1]
        if not rest:continue
        Y=min(rest,key=lambda g:float(np.linalg.norm(np.asarray(g[:2])-np.asarray(X[:2]))))
        rest2=[g for g in rest if np.linalg.norm(np.asarray(g[:3])-np.asarray(Y[:3]))>.1]
        tail=min((float(np.linalg.norm(np.asarray(g[:2])-np.asarray(Y[:2]))) for g in rest2),default=0.)/(ORDER_REST_SPEED*.064)
        engine.next_for={goal_key(X):Y}
        # ORDER_ROUTE_COPY: an alternative first target is searched on a private copy (the shared route keeps the current gem)
        xroute=copy.copy(route) if (ORDER_ROUTE_COPY and X is not current) else route
        xroute.navigate(position,X[:3]);start=xroute.distance(position)
        warm=memory.remaining if memory.gem and np.linalg.norm(np.asarray(memory.gem)-np.asarray(X[:3]))<.1 else None
        engine._light_search=X is not current
        try:chosen,pairs=search(engine,xroute,dynamics,raw,np.asarray(X[:3]),nav,horizon,warm=warm,brake_replies=brake_replies,learned=X is current)
        except PlanningBudgetExceeded:
            engine._light_search=False
            if X is current:raise
            break
        finally:engine._light_search=False
        c=_useful(pairs,xroute,start,preserve_resources)
        if not c or c[0].get('possible_pickup_interval') is None:
            results.append((X,Y,None,None,pairs));continue
        tl=c[0].get('two_level_replies')
        if tl is None:tl=c[0]['possible_pickup_interval']+float(np.linalg.norm(np.asarray(Y[:2])-np.asarray(X[:2])))/(ORDER_REST_SPEED*.064)
        total=float(tl)+tail
        margin=0. if X is current else ORDER_MARGIN
        from nav.marble_dynamics.connected import order_value
        total,margin=order_value(c[0],total,margin)
        results.append((X,Y,total,c,pairs))
        if best is None or total+margin<best[2]:best=(X,Y,total,c,pairs)
    if extended:engine.planning_deadline=dl0
    engine.next_for={goal_key(current):getattr(engine,'_tour_next',None)} if getattr(engine,'_tour_next',None) is not None else {}
    if best is None:return None
    X,Y,total,c,pairs=best
    engine.next_for={goal_key(X):Y}
    engine.order_stats=getattr(engine,'order_stats',None) or Counter()
    engine.order_stats['evaluated']+=1;engine.order_stats['switched']+=int(X is not current)
    route.navigate(position,np.asarray(X[:3]))
    return c,[p for r_ in results for p in [{**q[0],'gem':list(r_[0][:3]),'search_horizon':horizon} for q in r_[4]]],X,Y


def detour_credit(item,rest,gem):
    """DETOUR_BY_TIME: u of walk a Super Speed is worth on the rest of the leg (0 for other types, short legs, raised gems)."""
    from nav.marble_dynamics.search import POW_LAUNCH,POW_LAUNCH_MIN_LEG_U
    if not POW_LAUNCH or int(item['powerup'])!=2 or not math.isfinite(rest) or rest<POW_LAUNCH_MIN_LEG_U:return 0.
    if float(gem[2])-float(item['position'][2])>DETOUR_SS_MAX_RISE_U:return 0.
    saved=rest/DETOUR_WALK_U_S-(min(rest,DETOUR_LAUNCH_U)/DETOUR_FLY_U_S+max(0.,rest-DETOUR_LAUNCH_U)/DETOUR_WALK_U_S)
    return min(DETOUR_SS_MAX_U,DETOUR_SS_SHARE*saved*DETOUR_WALK_U_S)


DETOUR_REAL_PATH=True    # 2026-12-04: an opportunistic powerup detour needs a real way from the marble's floor to the item and from
                         # the item's floor to the gem: a path in the route graph, or a chain of jumpable gaps between the two walking
                         # components (crossings.first_hop). A leg with no path used to count as the straight line + 5 u
                         # (terrain.dist_at's fallback), so an item on a level with no way to it or back passed the extra-walk test
                         # (Cragmire real rounds: 7 such goals a round, picked up 21 percent of the time, the next gem a median
                         # 12 s later against 6 s; sim: handoff log entries of 2026-12-04)


def detour_leg_way(engine,route,a,b):
    """A real way from point a to the route's goal b (the route is already navigated to b): the goal field is finite on a's own
    floor, or the crossing table joins the two walking components. A point off the map is unknown and passes."""
    t=getattr(route,'terrain',None);field=getattr(route,'field',None)
    if field is None or not hasattr(t,'_route_node'):return True
    j,i=t.cell_of(a[0],a[1]);c=t._route_node(j,i,a[2])
    if c is None or bool(np.isfinite(field[c])):return True
    cr=getattr(engine,'crossings',None)
    if cr is None or not getattr(cr,'available',False):return False
    try:
        s=cr.component_at(a);g=cr.component_at(b)
        return s is not None and g is not None and s!=g and cr.first_hop(s,g) is not None
    except Exception:return False


def detour_route_proven(route,item,dynamics):
    """A graph path to the item's actual pickup floor, without distance fallback.

    Unknown or disconnected routes may still be used when physics proves the
    pickup; a straight-line fallback alone cannot justify an optional detour.
    """
    t=getattr(route,'terrain',None);field=getattr(route,'field',None)
    if field is None or not hasattr(t,'_route_node') or not item.get('bounds'):return False
    p=dynamics['native']['state']['position'];j,i=t.cell_of(p[0],p[1])
    origin=t._route_node(j,i,p[2])
    if origin is None or not np.isfinite(field[origin]):return False
    q=item['position'];gj,gi=t.cell_of(q[0],q[1])
    goal=t._nearest_walkable(gj,gi,radius=3,z=q[2])
    if goal is None:return False
    z=float(t.walk_z[goal]);radius=float(dynamics['native']['state']['radius'])
    return z+2*radius+.2>=item['bounds'][2] and z-.2<=item['bounds'][5]


def pick(engine,route,dynamics,raw,gems,current,nav,horizon,memory,brake_replies=0,recovery_horizon=0,target_item=None,preserve_resources=False):
    position=dynamics['native']['state']['position'];all_pairs=[];options=[]
    # 2026-10-22: a wall climb staged for the current gem reserves the Blast for the WHOLE decision (the cluster-order
    # pass below searched the gem directly and its Blast plans beat the climb every time), and the order pass is
    # skipped: the staged climb is the order.
    wall_staged=False
    if getattr(engine,'crossings',None) is not None and target_item is None and current is not None:
        try:
            _g,_ph,_cr=engine.crossings.stage(position,current,velocity=dynamics['native']['state']['velocity'],meter=blast_meter(dynamics),route=route)
            wall_staged=bool(_cr and _cr.get('wall') and _ph in ('approach','cross'))
        except Exception:wall_staged=False
    engine.wall_staged=wall_staged
    if (ORDER_CANDIDATES>1 and target_item is None and not getattr(engine,'crossing_phase',False) and not wall_staged
            and not (getattr(engine,'spawn_order_on',False) and not SO_KEEP_ORDER_CHOICE)
            and getattr(engine,'crossings',None) is not None and not getattr(engine,'endgame',False)):
        oc=order_choice(engine,route,dynamics,raw,gems,current,nav,horizon,memory,brake_replies,preserve_resources)
        if oc is not None:
            chosen,pp,X,Y=oc;engine.order_pick=(list(X),list(Y));engine.safe_hold=None
            return chosen,pp,X
    crossings=getattr(engine,'crossings',None);engine.last_crossing_phase=None
    engine.safe_hold=None
    detour=float(getattr(engine,'opportunistic_powerups',0.) or 0.)
    if detour>0 and target_item is None and int(dynamics['native']['state']['held'])==0 and not getattr(engine,'endgame',False):
        # Holding nothing: a visible powerup that costs little extra walking on the
        # way to the current gem becomes the goal (pickup credited by the item bounds).
        from nav.marble_dynamics.resources import item_goal
        items=[i for i in dynamics.get('items',[]) if not i['gem'] and 1<=i['powerup']<=5]
        banned=getattr(engine,'detour_banned',None)
        if banned:
            # STALL_STILL: a detour item that ended in a still stall waits out its ban (empty unless STALL_STILL_S)
            clock=float(dynamics['native']['state']['clock_ms']);items=[i for i in items if banned.get(i['id'],-1.)<=clock]
        # QUERY_ROUTE_COPY: the queries and speculative searches below run on a private copy; only a selected detour commits the
        # shared route (before, they left its held waypoint computed from the powerup and its field on the last item)
        qroute=copy.copy(route) if QUERY_ROUTE_COPY else route
        qroute.navigate(position,current[:3]);direct=qroute.distance(position);detours=[]
        for item in items:
            q=item['position']
            if np.linalg.norm(np.asarray(q)-position)>25.:continue
            if float(q[2])-float(position[2])>=DETOUR_MAX_RISE_U:continue
            qroute.navigate(q,current[:3]);rest=qroute.distance(q)
            if DETOUR_REAL_PATH and not detour_leg_way(engine,qroute,q,current[:3]):continue
            qroute.navigate(position,q);to=qroute.distance(position)
            if DETOUR_REAL_PATH and not detour_leg_way(engine,qroute,position,q):continue
            extra=to+rest-direct
            credit=detour_credit(item,rest,current) if DETOUR_BY_TIME else 0.
            if math.isfinite(extra) and extra<=detour+credit:detours.append((extra,item,extra-credit))
        detours.sort(key=lambda row:row[2])
        for extra,item,_ in detours[:3 if getattr(engine,'checked_powerup_detours',False) else 1]:
            goal=item_goal(item,np.asarray(position,dtype=float))
            qroute.navigate(position,goal[:3]);start=qroute.distance(position)
            needs_pickup_proof=(getattr(engine,'checked_powerup_detours',False) and not detour_route_proven(qroute,item,dynamics))
            from nav.marble_dynamics import search as _S_pt
            saved_next=getattr(engine,'next_for',None)
            if _S_pt.POWERUP_THROUGH:
                # 2026-10-26: the gem this detour serves is the powerup's next target (through proposals keep the speed)
                engine.next_for=dict(saved_next or {});engine.next_for[goal_key(goal[:3])]=current
            try:chosen,pairs=search(engine,qroute,dynamics,raw,goal[:3],nav,horizon,brake_replies=brake_replies,target_item=item)
            finally:engine.next_for=saved_next
            # The distance fallback cannot prove an optional detour is reachable.
            # Disconnected goals require a checked pickup; if that fails, try
            # another eligible item before returning to the gem.
            eligible=([p for p in pairs if p[0].get('possible_pickup_interval') is not None]
                      if needs_pickup_proof else pairs)
            chosen=useful_candidate(eligible,qroute,start,preserve_resources)
            all_pairs.extend([{**p[0],'gem':list(goal[:3]),'search_horizon':horizon,'opportunistic_powerup':item['powerup'],'detour_u':extra} for p in pairs])
            if chosen:
                info,rollout=chosen;progress=start-qroute.distance(rollout['states'][-1]['position'])
                if info.get('possible_pickup_interval') is not None or progress>.3:
                    info.update(goal_kind='opportunistic_powerup',item_id=item['id'],powerup=item['powerup'],detour_u=extra)
                    route.navigate(position,goal[:3]);return chosen,all_pairs,goal
    ordered=[current]+[g for g in gems if np.linalg.norm(np.asarray(g[:3])-current[:3])>.1]
    for index,gem in enumerate(ordered):
        phase=None;crossing=None;preset=None
        if crossings is not None and target_item is None:
            # A gem on another walking component: pursue the narrowest crossing
            # (launch cell, then landing cell) instead of aiming over the edge.
            gem,phase,crossing=crossings.stage(position,gem,velocity=dynamics['native']['state']['velocity'],meter=blast_meter(dynamics),route=route)
            if index==0:engine.last_crossing_phase=phase;engine.last_crossing=crossing
            if phase=='cross' and crossing.get('climb2'):
                from nav.marble_dynamics import climbs as _climbs
                if _climbs.CLIMB_MIX:
                    # 2026-10-25 a staged climb's run phase searches for the gem itself (search.search adds the climb plans)
                    g=crossing['goal'];gem=(g[0],g[1],g[2],gem[3] if len(gem)>3 else 1.,gem[4] if len(gem)>4 else 0.)
            if phase=='approach' and crossing is not None and crossing.get('climb2'):
                from nav.marble_dynamics import climbs as _climbs
                if _climbs.CLIMB_MIX_APPROACH:
                    # 2026-11-03 (operator's TreasureBox demonstration): on the way to a climb's run start the gem itself is searched
                    # too; a plan that collects it (an edge hit, a hop) beats walking to the climb (search.search: ordinary families)
                    g=crossing['goal'];real=(g[0],g[1],g[2],gem[3] if len(gem)>3 else 1.,gem[4] if len(gem)>4 else 0.)
                    engine.blast_reserved=True
                    try:
                        route.navigate(position,real[:3]);start_r=route.distance(position)
                        chosen_r,pairs_r=search(engine,route,dynamics,raw,real[:3],nav,horizon,warm=None,brake_replies=brake_replies,target_item=target_item,learned=False)
                    except Exception:chosen_r,pairs_r=None,[]
                    finally:engine.blast_reserved=False
                    from nav.marble_dynamics.search import keep_blast_for as _kbf
                    chosen_r=useful_candidate(pairs_r,route,start_r,preserve_resources,keep_blast=_kbf(position,real)) if pairs_r else None
                    _up=False
                    if chosen_r is not None and chosen_r[0].get('possible_pickup_interval') is None and chosen_r[0].get('end_position') is not None:
                        # 2026-11-04 edge pops: a plan that ends ON the target's level near it (the pop landed the marble up there, the
                        # gem a short roll away) has done the climb: it beats walking to the climb's run start as a pickup plan would
                        _ep=np.asarray(chosen_r[0]['end_position'],dtype=float)
                        _up=(float(_ep[2])>=float(real[2])-_climbs.CLIMB_LEVEL_SLACK_U and float(np.linalg.norm(_ep[:2]-np.asarray(real[:2],dtype=float)))<=_climbs.CLIMB_LEVEL_NEAR_U)
                    if chosen_r is not None and (chosen_r[0].get('possible_pickup_interval') is not None or _up or '_pop_approach' in str(chosen_r[0].get('label'))):
                        engine.climb_approach_direct=getattr(engine,'climb_approach_direct',0)+1   # (pick is a function: no self)
                        gem=real;phase=None;crossing=None;preset=(chosen_r,pairs_r)
                        if index==0:engine.last_crossing_phase=None;engine.last_crossing=None
                    else:
                        all_pairs.extend([{**p[0],'gem':list(real[:3]),'search_horizon':horizon,'crossing_phase':'approach_direct','crossing':crossing} for p in pairs_r])
            if phase=='charge' and index<len(ordered)-1:
                # The climb needs more Blast than we hold: collect other gems while
                # the meter charges instead of waiting under the ledge.
                all_pairs.append(dict(label='charge_skipped',gem=list(gem[:3]),crossing_phase=phase,crossing=crossing,rejected='blast_charging'))
                continue
        for attempt in (0,1):
            engine.crossing_phase=(phase=='cross');engine.crossing=crossing if phase=='cross' else None
            # A climb needs its Blast meter: while approaching or charging, candidates
            # that would spend it are not forecast (a pickup on the way is still won
            # by the ordinary candidates).
            engine.blast_reserved=wall_staged or bool(crossing and (((crossing.get('climb') or crossing.get('blast') or crossing.get('climb2')) and phase in ('approach','charge')) or (crossing.get('wall') and phase in ('approach','cross'))))   # 2026-10-22: a staged wall climb keeps the Blast (the human saves it); 2026-10-25: so does a staged Blast gap and a staged climb (climbs.py)
            try:
                route.navigate(position,gem[:3]);start=route.distance(position)
                if index==0:
                    # v62: each target's starting distance (route length when it first became the target); plans for a
                    # target that started >= search.ARRIVAL_FAR_U away keep search.ARRIVAL_MIN_SPEED at the pickup
                    from nav.marble_dynamics import search as _S
                    key=goal_key(gem[:3]) if phase is None else None;leg=getattr(engine,'leg_start',None)
                    if key is not None and (leg is None or leg[0]!=key):engine.leg_start=leg=(key,float(start))
                    engine.arrival_fast=key if key is not None and math.isfinite(leg[1]) and leg[1]>=_S.ARRIVAL_FAR_U else None
                warm=memory.remaining if memory.gem and np.linalg.norm(np.asarray(memory.gem)-gem[:3])<.1 else None
                if preset is not None:chosen,pairs=preset;preset=None   # 2026-11-03: the climb approach's direct search already found a pickup plan
                else:chosen,pairs=search(engine,route,dynamics,raw,gem[:3],nav,horizon,warm=warm,brake_replies=brake_replies,target_item=target_item,
                                    learned=index==0 or LEARNED_OTHER_GEMS)
                if chosen is not None:
                    from nav.marble_dynamics.edge_pop import note_pop_choice
                    note_pop_choice(engine,chosen[0].get('label'),gem,chosen[0])
            finally:engine.crossing_phase=False;engine.blast_reserved=False;engine.crossing=None
            from nav.marble_dynamics import search as _S
            if attempt==0 and phase=='cross' and crossing is not None and crossing.get('gap_route') and chosen is not None:crossings.staging_ok(crossing)
            if attempt==0 and chosen is None and phase=='cross' and crossing is not None and ((crossing.get('gap_route') and _S.GAP_RUN) or crossing.get('climb2')):
                # 2026-10-25 gap routes: no run-and-jump plan lands from here: go to the run-up point this decision (never
                # brake at the lip; sim Fractured: crossing brakes at 10 u/s ran off the edge); a staged climb likewise goes
                # back to its run start
                all_pairs.extend([{**p[0],'gem':list(gem[:3]),'search_horizon':horizon,'crossing_phase':phase,'crossing':crossing} for p in pairs])
                if crossing.get('gap_route') and crossings.staging_failed(crossing,position):
                    # GAP_STAGING_GIVE_UP: ~1.5 s at the run-up point and still no landing plan: the gap is dropped for a while and
                    # (v2, 10-27) the gem is staged again without it: another gap, a walking route or no crossing; v1 chased the
                    # gem directly here (pair giveup1: Vortex falls at the edge)
                    gem,phase,crossing=crossings.stage(position,ordered[index],velocity=dynamics['native']['state']['velocity'],meter=blast_meter(dynamics),route=route)
                    if phase=='cross' and crossing is not None and crossing.get('climb2'):
                        from nav.marble_dynamics import climbs as _climbs
                        if _climbs.CLIMB_MIX:
                            g=crossing['goal'];gem=(g[0],g[1],g[2],gem[3] if len(gem)>3 else 1.,gem[4] if len(gem)>4 else 0.)
                    if index==0:engine.last_crossing_phase=phase;engine.last_crossing=crossing
                    continue
                s=crossing['staging'];gem=(s[0],s[1],s[2],gem[3] if len(gem)>3 else 1.,gem[4] if len(gem)>4 else 0.);phase='approach'
                if index==0:engine.last_crossing_phase=phase
                continue
            break
        if index==0:
            # v22 safe hold: the gate-checked plans for the current target, used
            # (best one with a braking backup) only when nothing useful is found
            engine.safe_hold=(pairs,list(gem),dynamics)
        from nav.marble_dynamics.search import keep_blast_for
        chosen=useful_candidate(pairs,route,start,preserve_resources,keep_blast=target_item is None and keep_blast_for(position,gem))
        all_pairs.extend([{**p[0],'gem':list(gem[:3]),'search_horizon':horizon,'crossing_phase':phase,'crossing':crossing} for p in pairs])
        if chosen:
            info,rollout=chosen;progress=start-route.distance(rollout['states'][-1]['position'])
            pickup=info.get('possible_pickup_interval')
            if pickup is not None or progress>.3:
                # v25: a plan with a braking backup outranks any penalised one across gems too (v24 Cube s0:
                # a backed-up stop for the target lost to a neighbour's pickup plan that then fell off the edge)
                backed=int(not info.get('no_braking_backup') and not info.get('braking_backup_unchecked'))
                rank=(backed,int(pickup is not None),float(gem[3])/max((pickup or horizon)*.064,.064),progress)
                from nav.marble_dynamics import connected
                if connected.MODE=='order' and info.get('spawn_value') is not None:
                    rank=(backed,int(pickup is not None),-float(info['cost']),progress)
                options.append((rank,chosen,gem))
                if index==0 and (backed or not getattr(engine,'recheck_risky_plans',False)):break
    if not options:
        if recovery_horizon>horizon:
            chosen,extra,current=pick(engine,route,dynamics,raw,gems,current,nav,recovery_horizon,memory,brake_replies,target_item=target_item,preserve_resources=preserve_resources)
            return chosen,all_pairs+extra,current
        return None,all_pairs,current
    _,chosen,current=max(options,key=lambda p:p[0]);route.navigate(position,current[:3])
    return chosen,all_pairs,current


def branch(env,proc,world,name,seed,kind,args,terrain,engine,checkpoint_hash):
    folder=args.output/name/str(seed)/kind;folder.mkdir(parents=True,exist_ok=False)
    match=restore(env,world)
    if match['position_error_u']>1e-4 or match['velocity_error_u_per_s']>1e-4 or not match['score_equal']:
        raise RuntimeError('Fixture mismatch '+str(match))
    reference=world.get('native_reference')
    if reference is not None:
        current_native=env.msg.dynamics['native']['state']
        changed=external_changes(reference,current_native)
        if changed or any(reference[k]!=current_native[k] for k in ('mode','oob','smooth_camera')) or [e[0] for e in reference['effects']]!=[e[0] for e in current_native['effects']]:
            raise RuntimeError('Restored physical parameters/effects differ: '+str(changed))
        match['physical_parameters_effects_inventory_match']=True
    nav=FrozenNavigator(terrain,args.checkpoint)
    proposal_terrain=args.geometry_terrain if kind=='physics_plan' and args.geometry_route else terrain
    route=RoutePlanner(proposal_terrain);fields={};memory=PlanMemory()
    raw_file=RUNTIME/(runtime_stem(args,name,seed,kind)+'.jsonl')
    command(env,'DYNAMICSRECORD '+raw_file.as_posix(),'dynamics_record')
    match.update(start_native_sim_clock_ms=env.msg.dynamics['native']['state']['clock_ms'],
        start_native_frame_clock_ms=env.msg.dynamics['native']['frame_clock_ms'],
        start_sim_clock_mod32=env.msg.dynamics['native']['state']['clock_ms']%32,
        start_frame_clock_mod32=env.msg.dynamics['native']['frame_clock_ms']%32,
        start_raw_observation_sha256=hashlib.sha256(np.asarray(env.msg.obs,dtype='<f4').tobytes()).hexdigest(),
        start_powerup_respawn_seconds=env.msg.obs[RAW_POW_ITEMS].reshape(3,5)[:,4].tolist())
    initial=float(env.msg.obs[RAW_SCORE]);logs=[];pickups=[];searches=[];current=None;stop='decision_budget'
    started=time.perf_counter();lock_steps=0;reuse_steps=0;full_search_steps=0;cancelled=[];budget_stop_elapsed=None
    resource=None;resource_decisions=[];acquisitions=[];recharge_decisions=[];landing_decisions=[];landing_events=[];global_goal_decisions=[];short_decisions=[]
    journal=(RUNTIME/(runtime_stem(args,name,seed,kind)+'.decisions.jsonl')).open('w',encoding='utf-8',buffering=1)
    while len(logs)<args.decisions:
        if (args.output/'STOP').exists():stop='operator_stop';break
        snapshot=copy.deepcopy(env.msg.dynamics);state=snapshot['native']['state'];raw=env.msg.obs.copy()
        if state['mode']!=0 or state['oob']:stop='unsupported_state';break
        if kind=='physics_plan' and landing_complete(engine,state,memory):
            landing_events.append(dict(decision=len(logs),event='supported_landing_complete',position=state['position']))
            memory.clear()
        target,nxt,gems=tour(terrain,fields,raw,current)
        if target is None:
            if memory.landing_mode:target=memory.landing_goal+[0.,-1.]
            else:stop='no_live_gem';break
        gem_target=target
        if kind=='physics_plan' and args.global_goals and resource is None and memory.gem is not None and not memory.landing_mode:
            held_goal=next((g for g in observed_gems(snapshot,raw) if np.linalg.norm(np.asarray(g[:3])-memory.gem)<.1),None)
            if held_goal is not None and not any(np.linalg.norm(np.asarray(g[:3])-memory.gem)<.1 for g in gems):
                target=held_goal;gems=gems+[held_goal];gem_target=target
        if kind=='physics_plan' and resource is not None:
            present=next((item for item in snapshot['items'] if item['id']==resource['id']),None)
            if state['held']==resource['powerup'] or present is None:
                acquisitions.append(dict(decision=len(logs),item_id=resource['id'],wanted=resource['powerup'],
                    actual_held=state['held'],inventory_confirmed=state['held']==resource['powerup']))
                resource=None;memory.clear()
            else:
                target=item_goal(present,np.asarray(state['position']));gems=[target];resource=present
        t0=time.perf_counter();pairs=[];reused=False
        budget=getattr(args,'search_budget_s',0)
        engine.planning_deadline=t0+budget if budget else None
        try:
            if kind=='physics_plan':
                if memory.landing_mode:
                    retained=retained_landing(engine,route,snapshot,memory)
                    if retained is None:
                        atomic_json(folder/'landing_revalidation_failure.json',dict(decision=len(logs),
                            dynamics=snapshot,raw_observation=raw.tolist(),landing_goal=memory.landing_goal,
                            remaining_actions=memory.remaining,stopping_verified=memory.stopping_verified,
                            rejected_assessment=getattr(memory,'last_landing_rejection',None)))
                        cancelled.append(dict(decision=len(logs),reason='landing_revalidation_failed'))
                        memory.clear();stop='landing_revalidation_failed';break
                    info,forecast=retained;current=memory.landing_goal+[0.,-1.];reused=True;reuse_steps+=1
                elif memory.locked and any(np.linalg.norm(np.asarray(g[:3])-memory.gem)<.1 for g in gems):
                    current=next(g for g in gems if np.linalg.norm(np.asarray(g[:3])-memory.gem)<.1)
                    route.navigate(state['position'],current[:3])
                    forecast=predict_replies(engine,snapshot,memory.remaining)
                    info=assess(engine,route,snapshot,np.asarray(current[:3]),forecast,memory.label,resource,
                                _stop_checked=memory.stopping_verified)
                    if info['rejected']:
                        cancelled.append(dict(decision=len(logs),reason=info['rejected']));memory.clear()
                    else:lock_steps+=1
                else:
                    if memory.landing_goal is not None:
                        cancelled.append(dict(decision=len(logs),reason='selected_goal_disappeared_without_confirmed_pickup'))
                        memory.clear()
                    else:memory.lock_until=0
                if not reused and not memory.locked and args.reuse_plan:
                    retained=retained_candidate(engine,route,snapshot,np.asarray(target[:3]),memory,target_item=resource)
                    if retained:
                        info,forecast=retained;current=target;reused=True;reuse_steps+=1
                if not memory.locked and not reused:
                    full_search_steps+=1
                    chosen,pairs,current=pick(engine,route,snapshot,raw,gems,target,nav,args.horizon,memory,args.brake_continuation,args.recovery_horizon,resource,args.preserve_resources)
                    if not chosen and args.global_goals and resource is None:
                        all_gems=observed_gems(snapshot,raw)
                        extra=[g for g in all_gems if not any(np.linalg.norm(np.asarray(g[:3])-np.asarray(n[:3]))<.1 for n in gems)]
                        if extra:
                            chosen,extra_pairs,current=pick(engine,route,snapshot,raw,extra,extra[0],nav,args.horizon,memory,
                                args.brake_continuation,args.recovery_horizon,preserve_resources=args.preserve_resources)
                            pairs.extend(extra_pairs)
                            global_goal_decisions.append(dict(decision=len(logs),observed_gems=len(all_gems),nearby_gems=len(gems),
                                extra_goals=[list(g) for g in extra],selected=chosen[0] if chosen else None,selected_goal=list(current) if chosen else None))
                            atomic_json(folder/'global_goal_decisions.json',global_goal_decisions)
                    if not chosen and args.resource_acquisition and resource is None:
                        chosen,resource,resource_target,hypotheses,resource_pairs=choose_resource(
                            engine,route,snapshot,raw,target,nav,max(args.horizon,args.recovery_horizon),args.brake_continuation,args.preserve_resources)
                        resource_decisions.append(dict(decision=len(logs),actual_state=state,gem_goal=list(target),
                            conditional_hypotheses=hypotheses,selected_item=resource,candidates=resource_pairs))
                        atomic_json(folder/'resource_decisions.json',resource_decisions)
                        pairs.extend(resource_pairs)
                        if chosen:current=resource_target
                    if not chosen and args.recharge_continuation and resource is None:
                        chosen,recharge_pairs=choose_recharge(engine,route,snapshot,target,
                            args.decisions-len(logs),float(raw[31]),max(args.horizon,args.recovery_horizon,80))
                        recharge_decisions.append(dict(decision=len(logs),goal=list(target),
                            candidates=[info for info,rollout in recharge_pairs],selected=chosen[0] if chosen else None))
                        atomic_json(folder/'recharge_decisions.json',recharge_decisions)
                        pairs.extend([{**info,'gem':list(target[:3])} for info,rollout in recharge_pairs])
                        if chosen:current=target
                    if not chosen and args.landing_search and resource is None:
                        chosen,landing_pairs=choose_landing(engine,route,snapshot,target,
                            min(args.decisions-len(logs),max(0,int(float(raw[31])/64.))),
                            max(args.horizon,args.recovery_horizon,80),args.proposal_samples,args.proposal_seed,args.preserve_resources)
                        landing_decisions.append(dict(decision=len(logs),goal=list(target),
                            candidates=[info for info,rollout in landing_pairs],selected=chosen[0] if chosen else None))
                        atomic_json(folder/'landing_decisions.json',landing_decisions)
                        pairs.extend([{**info,'gem':list(target[:3])} for info,rollout in landing_pairs])
                        if chosen:current=target
                    if not chosen and getattr(args,'short_horizons',[]):
                        attempts=[]
                        short_gems=observed_gems(snapshot,raw) if args.global_goals and resource is None else gems
                        for short_horizon in sorted(set(args.short_horizons),reverse=True):
                            chosen,short_pairs,current=pick(engine,route,snapshot,raw,short_gems,target,nav,short_horizon,memory,
                                args.brake_continuation,0,resource,args.preserve_resources)
                            pairs.extend(short_pairs)
                            attempts.append(dict(horizon=short_horizon,candidates=short_pairs,selected=chosen[0] if chosen else None))
                            if chosen:break
                        short_decisions.append(dict(decision=len(logs),attempts=attempts,selected=chosen[0] if chosen else None,
                            selected_goal=list(current) if chosen else None))
                        atomic_json(folder/'short_horizon_decisions.json',short_decisions)
                    if not chosen:
                        atomic_json(folder/'terminal_search.json',dict(decision=len(logs),dynamics=snapshot,
                            raw_observation=raw.tolist(),target=list(target),candidates=pairs,resource_goal=resource))
                        stop='no_candidate_passed_checks';break
                    info,forecast=chosen;memory.accept(forecast,info['label'],current[:3],info)
                action=forecast['proposed'][0]
                commit=min(args.commit,len(forecast['proposed']),args.decisions-len(logs))
            else:
                current=target;waypoint,_=route.navigate(state['position'],current[:3])
                ngoal=snap_to_walkable(terrain,*nxt[:3])[0] if nxt else None
                action=nav.act(raw,waypoint,current[:3],ngoal)
                info=dict(label='frozen_navigator',cost=None,rejected=None)
                # Unmodelled native Blast/Mega actions are still legal for the
                # comparator. Log them explicitly instead of altering the policy.
                try:forecast=predict_replies(engine,snapshot,[action])
                except ValueError as exc:forecast=dict(failure=str(exc),states=[],proposed=[action])
                commit=1
        except PlanningBudgetExceeded as exc:
            stop='planning_time_budget'
            budget_stop_elapsed=time.perf_counter()-t0
            atomic_json(folder/'planning_budget_stop.json',dict(decision=len(logs),reason=str(exc),
                budget_s=budget,elapsed_s=budget_stop_elapsed,dynamics=snapshot,
                raw_observation=raw.tolist(),target=list(target),training=False,
                contract='No partial forecast or fabricated action executed; played-interval outcome only, not a certified stopped marble.'))
            break
        elapsed=time.perf_counter()-t0;searches.append(elapsed)
        for i in range(commit):
            snapshot=copy.deepcopy(env.msg.dynamics);before=env.msg.obs.copy();tick=env.msg.tick
            if logs and not pending_reply_matches(snapshot['bridge_action'],logs[-1]['action']):
                atomic_json(folder/'timing_violation.json',dict(decision=len(logs),
                    observed_bridge_action=snapshot['bridge_action'],expected_reply=logs[-1]['action'],
                    dynamics=snapshot,planning_s=elapsed,valid_comparison=False))
                stop='bridge_timing_contract_violation';break
            action=forecast['proposed'][i]
            waypoint,_=route.navigate(before[:3],current[:3])
            if kind=='physics_plan':
                others=[g for g in visible_gems(before) if np.linalg.norm(np.asarray(g[:3])-current[:3])>.1]
                near=min(others,key=lambda g:np.linalg.norm(np.asarray(g[:3])-current[:3])) if others else None
                next_goal=snap_to_walkable(terrain,*near[:3])[0] if near else None
                nav.act(before,waypoint,current[:3],next_goal)
            nav.sent_action(action,before)
            msg,outcome=env.step(action[:6],repeat=1,use_pow=int(action[6]),pow_yaw=action[7] if action[6] else None,use_blast=int(action[8]))
            actual=msg.dynamics['native']['state'];nav.outcome(before,msg.obs)
            predicted=forecast['states'][i+1] if len(forecast['states'])>i+1 else None
            error=errors(predicted,actual) if predicted else None
            events=external_changes(predicted,actual) if predicted else ['unmodelled_prediction']
            if predicted:events+=blast_context_changes(predicted,msg.dynamics)
            if predicted:events+=inventory_context_changes(predicted,msg.dynamics)
            delta=float(msg.obs[RAW_SCORE])-float(before[RAW_SCORE])
            if delta>0:pickups.append(dict(decision=len(logs),points=delta,position=actual['position']))
            logs.append(dict(decision=len(logs),tick=tick,dynamics=snapshot,raw_observation=before.tolist(),action=action,chosen=info,candidates=pairs if i==0 else [],
                             planning_s=elapsed if i==0 else 0.,predicted_next=predicted,actual_next=actual,errors=error,
                             external_events=events,score_delta=delta,outcome=outcome,gem=list(current),waypoint=list(waypoint),
                             goal_kind='landing' if memory.landing_mode else ('resource' if resource else 'gem'),
                             goal_item_id=resource['id'] if resource else info.get('goal_item_id'),
                             landing_triangle_id=memory.landing_triangle_id,
                             primary_gem_goal=list(gem_target),
                             lock_remaining=max(0,memory.lock_until-memory.executed)))
            journal.write(json.dumps(logs[-1])+'\n')
            memory.advance(actual)
            if outcome['fell'] or outcome['round_ended'] or outcome['reconnected']:stop='game_or_fall_event';break
            if kind=='physics_plan' and error and error[0]>.05 and not events:stop='prediction_error_gate';break
            if delta>0 and not events and memory.observe_pickup(delta,msg.dynamics['items']):
                landing_events.append(dict(decision=len(logs)-1,event='native_pickup_landing_commit',
                    item_id=memory.goal_item_id,points=delta,landing_goal=memory.landing_goal))
                break
            if delta>0 and not events and memory.landing_mode:break
            if delta>0 or events:
                if memory.locked:cancelled.append(dict(decision=len(logs)-1,reason='pickup_or_external_event'))
                memory.clear();break
        atomic_json(folder/'progress.json',dict(decisions=len(logs),points=float(env.msg.obs[RAW_SCORE])-initial,stop=stop))
        if len(searches)%6==0:print(json.dumps(dict(map=name,seed=seed,branch=kind,decisions=len(logs),points=float(env.msg.obs[RAW_SCORE])-initial,choice=info['label'])),flush=True)
        if stop!='decision_budget':break
    journal.close()
    # Archive the actual final reply boundary before closing recording. Budget
    # completion is not a landing guarantee; downstream native replay needs the
    # complete observed pending-input/resource context, not a reconstructed one.
    atomic_json(folder/'final_context.json',dict(dynamics=env.msg.dynamics,
        raw_observation=env.msg.obs.tolist(),target=list(current) if current is not None else None,
        played_decisions=len(logs),stop_reason=stop,source='actual_native_observation'))
    last_scored=float(env.msg.obs[RAW_SCORE]);command(env,'DYNAMICSRECORD off','dynamics_record');archive(raw_file,folder/'native.jsonl.gz')
    final=float(env.msg.obs[RAW_SCORE]);closing=final-last_scored
    if closing:pickups.append(dict(decision=len(logs),points=closing,phase='recording_close'))
    report=dict(map=name,seed=seed,branch=kind,actual_points=last_scored-initial,initial_score=initial,final_score=last_scored,
                status='invalid' if stop=='bridge_timing_contract_violation' else 'valid',
                valid_comparison=stop!='bridge_timing_contract_violation',
                recording_close_score_delta=closing,actual_pickup_events=pickups,decisions=len(logs),simulated_s=len(logs)*.064,
                falls=sum(int(l['outcome']['fell']) for l in logs),stop_reason=stop,initial_match=match,checkpoint_sha256=checkpoint_hash,
                checkpoint_update=nav.update if hasattr(nav,'update') else None,geometry_sha256=engine.mesh.info['mesh_sha256'],
                median_planning_s=float(np.median(searches)) if searches else None,planning_s=searches,elapsed_wall_s=time.perf_counter()-started,
                future_event_lock_revalidations=lock_steps,commitment_cancellations=cancelled,
                reuse_remaining_plan=args.reuse_plan,remaining_plan_revalidations=reuse_steps,full_searches=full_search_steps,
                braking_continuation_replies=args.brake_continuation,
                recovery_search_horizon=args.recovery_horizon,
                geometry_routing=proposal_terrain.geometry_route_report if args.geometry_route and kind=='physics_plan' else None,
                resource_acquisition_enabled=args.resource_acquisition,resource_goal_attempts=len(resource_decisions),
                preserve_resources=args.preserve_resources,
                recharge_continuation_enabled=args.recharge_continuation,recharge_goal_attempts=len(recharge_decisions),
                recharge_continuations_selected=sum(int(r['selected'] is not None) for r in recharge_decisions),
                landing_search_enabled=args.landing_search,landing_search_attempts=len(landing_decisions),
                landing_continuations_selected=sum(int(r['selected'] is not None) for r in landing_decisions),
                landing_events=landing_events,
                query_cache_enabled=args.query_cache,clearance_cache_enabled=args.clearance_cache,
                compiled_sweep_enabled=hasattr(engine.mesh,'kernel'),
                query_cache_hits=getattr(engine.mesh,'cache_hits',None),query_cache_misses=getattr(engine.mesh,'cache_misses',None),
                global_goals_enabled=args.global_goals,global_goal_attempts=len(global_goal_decisions),
                global_goals_selected=sum(int(d['selected'] is not None) for d in global_goal_decisions),
                short_horizons=getattr(args,'short_horizons',[]),short_horizon_attempts=len(short_decisions),
                short_continuations_selected=sum(int(d['selected'] is not None) for d in short_decisions),
                terminal_stop_replies=getattr(args,'terminal_stop_replies',0),
                terminal_stop_scope=getattr(args,'terminal_stop_scope','all'),
                physics_frame_ms=args.physics_frame_ms,decision_ms=64,
                search_budget_s=getattr(args,'search_budget_s',0),
                stopping_search_elapsed_s=budget_stop_elapsed,
                resource_acquisition_events=acquisitions,
                max_live_errors=np.max([l['errors'] for l in logs if l['errors']],axis=0).tolist() if any(l['errors'] for l in logs) else None,
                native_raw_sha256=sha(raw_file),owned_game_pid=proc.pid,policy_training_started=False,
                protocol='Local '+str(args.physics_frame_ms)+'ms physics/64ms decisions, DELAY 0, SSYAWFIX off; competitive off, no rescue; first fall or decision budget ends both branches',
                limitations='Familiar maps; deterministic A2 neural controller with walk-tour/routing, no rescue/stuck detour. Regular/item-charged Blast predicted with observed rules/context; triple Blast, Fireball, cannons and Mega actuation remain unsupported. Future item pickup/respawn changes require observed revalidation. Archived starts are development regressions. No full-round benchmark or calibrated landing guarantee.')
    atomic_json(folder/'decisions.json',logs);atomic_json(folder/'report.json',report)
    print(json.dumps({k:report[k] for k in ('map','seed','branch','actual_points','decisions','falls','stop_reason','median_planning_s','future_event_lock_revalidations')}),flush=True)
    return report


class ContinuousController:
    """Use the existing checked search throughout a native round, with counted fallback.

    The actor's recurrent state advances once per real observation. Hypothetical
    proposals use clones. Every reset cancels queued plans and inventory goals.
    No fixture restoration, grants or teleports occur during scored play.
    """
    def __init__(self,terrain,engine,checkpoint,args,kind):
        from nav.marble_dynamics import connected
        connected.configure(args)
        self.terrain=terrain;self.engine=engine;self.args=args;self.kind=kind
        if kind=='fast_navigator':
            from nav.marble_dynamics.fast_nav import FastNavigator
            self.nav=FastNavigator(engine.mesh,args.fast_checkpoint,terrain=terrain,base_checkpoint=checkpoint,cache_dir=getattr(args,'cache_dir',None))
        else:self.nav=FrozenNavigator(terrain,checkpoint)
        self.route=RoutePlanner(args.geometry_terrain if kind in ('physics_plan','physics_plan_reference','geometry_navigator','fast_navigator') and args.geometry_route else terrain)
        import nav.marble_dynamics.search as _room_search;_room_search.ROOM_TERRAIN=self.route.terrain   # 2026-11-30 room rule: the grid for terminal_support callers without a route
        self.memory=PlanMemory();self.fields={};self.current=None;self.resource=None;self.order_commit=None
        self.chain_order=None
        self.task_goal=None
        # Progress queries must not change the route used to produce actions.
        self.progress_route=RoutePlanner(self.route.terrain)
        self.actor_task_route=(RoutePlanner(self.route.terrain) if kind=='physics_plan'
            and getattr(args,'actor_task_during_recovery',False) else None)
        self.commit_left=0;self.cooldown=0;self.last_prediction=None;self.last_action=None;self.last_rollout=None
        self.counts=Counter();self.fallback_reasons=Counter();self.planning_times=[]
        self.observed_respawns=None
        # v20 (2026-10-15) stall rule: route progress toward the current gem is
        # tracked per goal; no progress for --stall-rule-s seconds means the gem
        # is not reachable from here with what we hold (a ledge above, a wall):
        # ask the inventory hypotheses for a powerup that would make it
        # reachable and go fetch it, else drop the gem for --stall-skip-s.
        self.stall=None;self.stall_pending=False;self.skipped={};self.decision_index=0
        self.fall_log={};self.last_fall_decision=-999
        engine.use_completed_candidates_on_timeout=True
        engine.navigator_first=getattr(args,'navigator_first',False)

    @property
    def uses_physics(self):
        return self.kind in ('physics_plan','physics_plan_reference')

    def useful_hold(self,picked,gem,state):
        """HOLD_WIDE: the hold must collect or make route progress (> .3 u), else the actor explores."""
        info,roll=picked
        if info.get('possible_pickup_interval') is not None:return True
        self.route.navigate(state['position'],np.asarray(gem[:3],dtype=float));d0=float(self.route.distance(state['position']))
        d1=float(self.route.distance(roll['states'][-1]['position']))
        return math.isfinite(d0) and math.isfinite(d1) and d0-d1>.3

    def still(self,seconds):
        """STALL_STILL: the marble stayed within STALL_STILL_U (horizontal) / STALL_STILL_DZ of where it is now for `seconds`."""
        trail=getattr(self,'still_trail',None);n=int(round(seconds/.064))
        if trail is None or len(trail)<n+1:return False
        x,y,z=trail[-1]
        return all(math.hypot(px-x,py-y)<=STALL_STILL_U and abs(pz-z)<=STALL_STILL_DZ for px,py,pz in list(trail)[-(n+1):])

    def ban_detour_goal(self,dynamics):
        """STALL_STILL: the current goal is an opportunistic detour item: it leaves the detour list for --stall-skip-s and the
        kept plan goes (True); else False."""
        if self.current is None:return False
        ctx=destination_context(dynamics,self.current)
        if ctx['kind']!='powerup' or not ctx['candidate_item_ids']:return False
        ban=dict(getattr(self.engine,'detour_banned',None) or {})
        until=float(dynamics['native']['state']['clock_ms'])+1000.*float(getattr(self.args,'stall_skip_s',20.) or 20.)
        for i in ctx['candidate_item_ids']:ban[i]=until
        self.engine.detour_banned=ban;self.memory.clear();self.commit_left=0
        return True

    def meter_wait(self,dynamics):
        """STALL_STILL: a staged crossing waiting for the Blast meter (the 'charge' phase, or a climb / Blast gap in its approach
        phase short of the meter it needs: crossings._climb_stage parks the marble at the run start) is a planned wait."""
        ph=getattr(self.engine,'last_crossing_phase',None);cr=getattr(self.engine,'last_crossing',None)
        if ph=='charge':return True
        need=float((cr or {}).get('needed_meter',0.) or 0.)
        return bool(ph=='approach' and need>0. and float(blast_meter(dynamics) or 0.)<need)

    def prespin(self,msg):
        """The Ready/Set countdown (2026-10-19, operator: "impart spin to the marble during ready set go to pre load some
        spin so the marble gets a little headstart"). The marble sits on its pad in Start mode: the engine holds it in
        place but applies the stick's torque (marble.cc, mMode 2), so a held stick spins it up and GO turns the spin into
        speed. Full stick toward the first gem of the tour along its route, so the marble leaves the pad already rolling
        that way; the planner takes over at GO with the spin in its state. (action, choice); neutral without a live state."""
        neutral=(reply(NOOP_ACTION),dict(label='countdown_neutral'))
        state=((msg.dynamics if isinstance(msg.dynamics,dict) else {}).get('native') or {}).get('state')
        if not PRESPIN or not isinstance(state,dict):return neutral
        target,_,_=tour(self.terrain,self.fields,msg.obs,None,mesh=self.engine.mesh,gaps=self._gap_links())
        if SPAWN_ORDER and isinstance(msg.dynamics,dict):
            so=self._spawn_order(msg.dynamics,msg.obs,state)
            if so is not None:target=so[0]
        if target is None:return neutral
        pos=np.asarray(state['position'],dtype=float)
        goal=np.asarray(copy.copy(self.route).navigate(pos,np.asarray(target[:3],dtype=float))[0],dtype=float)
        if float(np.linalg.norm(goal[:2]-pos[:2]))<.05:return neutral
        top=_gem_demo.TARGET_SPEED_CAP
        action=_gem_demo.Proposal(goal,0.,speed_distance=1e3,min_speed=top,top=top)(state,0)
        action[8]=0
        return action,dict(label='countdown_prespin',goal=[float(v) for v in goal[:3]])

    def invalidate(self,reason,reset_actor=False,preserve_task=False):
        self.memory.clear();self.commit_left=0
        if reset_actor:self.chain_order=None   # v5: a fall or respawn ends the chain order; a pickup does not
        if not preserve_task:
            self.current=None;self.resource=None;self.task_goal=None
            self.stall=None;self.stall_pending=False;self.cooldown=0;self.observed_respawns=None
        # A checked real-time continuation rebases the action forecast. It is
        # not a respawn: retain goal/progress history so stalled tasks can still
        # trigger normal resource searches, goal skipping and legal recovery.
        self.last_prediction=None;self.last_action=None;self.last_rollout=None;self.route.reset()
        if getattr(self,'actor_task_route',None) is not None:self.actor_task_route.reset()
        self.counts['cancel:'+reason]+=1
        if reset_actor:
            if getattr(self,'kind',None)=='fast_navigator':
                # Stateless policy; keep the static map cache across respawns.
                self.nav.reset()
            else:self.nav=FrozenNavigator(self.terrain,model=self.nav.model)

    def observe(self,before,msg,outcome):
        if outcome['fell'] and not outcome['round_ended'] and self.uses_physics and self.current is not None:
            # v22b: a fall resets the stall timer (invalidate), so a gem whose every
            # approach ends off an edge was chased forever (v22 Cube s0: 11 falls in
            # 60 s on one edge gem). Two falls pursuing the same gem within 60 s
            # skip it (and its cluster) like a stalled gem.
            now=self.decision_index
            if now-self.last_fall_decision>30:
                key=goal_key(self.current)
                hist=[t for t in self.fall_log.get(key,[]) if now-t<=int(60/.064)]+[now];self.fall_log[key]=hist
                if len(hist)>=2:
                    until=now+int(float(getattr(self.args,'stall_skip_s',20.) or 20.)/.064)
                    cluster_u=float(getattr(self.args,'stall_cluster_u',6.) or 0.)
                    self.skipped[key]=until;self.counts['fall_goal_skipped']+=1
                    for g in observed_gems(msg.dynamics,msg.obs):
                        if cluster_u and np.linalg.norm(np.asarray(g[:3])-np.asarray(self.current[:3]))<=cluster_u:self.skipped[goal_key(g)]=until
            self.last_fall_decision=now
        if outcome['round_ended'] or outcome['reconnected'] or outcome['fell']:
            self.invalidate('round_or_fall',reset_actor=True);return
        game_context=msg.dynamics.get('game_context',{})
        if (game_context.get('available') and self.observed_respawns is not None
                and game_context['respawns']!=self.observed_respawns):
            self.invalidate('observed_native_respawn',reset_actor=True);return
        actual=msg.dynamics['native']['state'];self.nav.outcome(before,msg.obs)
        predicted=self.last_prediction
        events=external_changes(predicted,actual) if predicted else []
        if predicted:
            events+=blast_context_changes(predicted,msg.dynamics)
            events+=inventory_context_changes(predicted,msg.dynamics)
            if errors(predicted,actual)[0]>.05 and not events:events.append('position_prediction_gate')
        self.memory.advance(actual);self.commit_left=max(0,self.commit_left-1)
        picked=max(0.,float(outcome['gem_delta']))
        from nav.marble_dynamics import connected as _connected
        # Gem disappearance with a real pickup can retain a checked landing.
        if picked and not events and _connected.pickup(self.memory,picked,msg.dynamics['items']):
            self.current=list(self.memory.gem)+[1.,-1.];self.task_goal=list(self.current);self.commit_left=0
            self.counts['connected_pickup_handoff']+=1
        elif picked and not events and self.memory.observe_pickup(picked,msg.dynamics['items']):
            self.counts['post_pickup_landing']+=1;self.commit_left=0
        elif events or (picked and not self.memory.landing_mode):
            # keep-plan: the remainder of the checked plan that was running at the pickup becomes the fallback for
            # the next decisions whose searches find nothing useful (instead of the A2 actor)
            keep=list(self.memory.remaining) if (picked and not events and getattr(self.args,'keep_plan',False)) else None
            self.invalidate('observed_context_or_pickup')
            if keep and len(keep)>=4:self.continue_plan=keep

    def _search(self,snapshot,raw,target,gems,remaining,skip_new_search=False):
        a=self.args;engine=self.engine;route=self.route;memory=self.memory
        state=snapshot['native']['state']
        from nav.marble_dynamics import connected as _connected
        _retained=_connected.retained(self,snapshot)
        if _retained is not None:
            if not _connected.RESEARCH_HANDOFF:return _retained
            target=_retained[1]
        if landing_complete(engine,state,memory):
            self.counts['landings_completed']+=1
            if memory.physical_recovery:
                self.counts['recoveries_completed']+=1
                next_target,_,_=tour(self.terrain,self.fields,raw,None)
                if next_target is not None:target=next_target
                elif gems:target=gems[0]
            memory.clear()
        if memory.landing_mode:
            retained=retained_landing(engine,route,snapshot,memory)
            if retained:
                if memory.physical_recovery:self.counts['recovery_revalidations']+=1
                return retained,memory.landing_goal+[0.,-1.]
            task=getattr(self,'task_goal',None)
            self.invalidate('landing_revalidation_failed');return None,task if task is not None else target
        # A gem on another walking component is pursued through a staged crossing
        # goal; stage it here too so remembered plans toward the launch/landing
        # cell can be revalidated cheaply instead of forcing a full search.
        staged=target
        if getattr(engine,'crossings',None) is not None and self.resource is None and target is not None:
            staged,_,_=engine.crossings.stage(state['position'],target,velocity=state['velocity'],meter=blast_meter(snapshot),route=self.route)
        if memory.locked:
            held=next((g for g in gems if np.linalg.norm(np.asarray(g[:3])-memory.gem)<.1),None)
            if held is None and staged is not None and np.linalg.norm(np.asarray(staged[:3])-memory.gem)<.1:held=staged
            if held is not None:
                target=held;route.navigate(state['position'],target[:3])
                forecast=predict_replies(engine,snapshot,memory.remaining,stop_on_ambiguity=True)
                info=assess(engine,route,snapshot,np.asarray(target[:3]),forecast,memory.label,self.resource,
                            _stop_checked=memory.stopping_verified)
                if not info['rejected']:
                    recheck_retained_backup(engine,snapshot,target,memory,info,forecast)
                    self.counts['locked_revalidations']+=1;return (info,forecast),target
            memory.clear();self.commit_left=0
        if self.resource is not None:
            present=next((i for i in snapshot['items'] if i['id']==self.resource['id']),None)
            if present is None or state['held']==self.resource['powerup']:
                self.counts['resource_goal_observed_end']+=1;self.resource=None;memory.clear()
            else:
                self.resource=present;target=item_goal(present,np.asarray(state['position']));gems=[target]
        if (self.stall_pending and self.resource is None and not memory.landing_mode and STALL_STILL_S
                and self.ban_detour_goal(snapshot)):
            # STALL_STILL: the stall came from an opportunistic detour: the item is banned (above) and the gem stays the target
            self.stall_pending=False;self.stall=None;self.counts['stall_detour_banned']+=1
        if self.stall_pending and self.resource is None and not memory.landing_mode:
            self.stall_pending=False
            # v22: every gem has a stall timer; only a gem above the marble can be
            # made reachable by a fetched Super Jump/Helicopter, the others are skipped.
            rise=float(getattr(a,'stall_rise_u',1.5) or 0.)
            raised=target is not None and (not rise or float(target[2])-float(state['position'][2])>=rise)
            if a.resource_acquisition and raised:
                # The inventory hypotheses are several full searches (9-18 s
                # unbudgeted on Treasure): inside the ordinary 2 s deadline they
                # never finish. A stall is rare and has already cost 5 s, so give
                # this one search its own budget (--stall-budget-s).
                budget=float(getattr(a,'stall_budget_s',6.) or 0.)
                saved=engine.planning_deadline
                if budget:engine.planning_deadline=time.perf_counter()+budget
                try:
                    # Only the powerups that add height (Super Jump, Helicopter) can
                    # make a gem above the marble reachable; a plain pickup that the
                    # ordinary search already predicts needs no fetch at all.
                    plain,_=search(engine,route,snapshot,raw,np.asarray(target[:3]),self.nav,48,brake_replies=0)
                    plain_pickup=plain is not None and plain[0].get('possible_pickup_interval') is not None
                    narrowed=copy.deepcopy(snapshot)
                    narrowed['items']=[i for i in snapshot.get('items',[]) if i.get('gem') or i.get('powerup') in (1,5)]
                    chosen=None
                    if STALL_FETCH and not plain_pickup and any(not i.get('gem') for i in narrowed['items']):
                        chosen,item,resource_target,_,_=choose_resource(engine,route,narrowed,raw,target,self.nav,
                            48,a.brake_continuation,a.preserve_resources,
                            max_distance=RESOURCE_STALL_FETCH_MAX_U if getattr(engine,'resource_cap',True) else None)
                except PlanningBudgetExceeded:chosen=None
                finally:engine.planning_deadline=saved
                self.counts['stall_resource_searches']+=1
                if chosen:
                    self.resource=item;memory.clear();self.commit_left=0;self.counts['stall_resource_goals']+=1
                    info,forecast=chosen;memory.accept(forecast,info['label'],resource_target[:3],info)
                    return chosen,resource_target
            skip_s=float(getattr(a,'stall_skip_s',20.) or 20.);cluster_u=float(getattr(a,'stall_cluster_u',6.) or 0.)
            until=self.decision_index+int(skip_s/.064);self.skipped[goal_key(target)]=until
            for g in gems:
                # the neighbours on the same platform are unreachable for the same reason
                if ((cluster_u and np.linalg.norm(np.asarray(g[:3])-np.asarray(target[:3]))<=cluster_u)
                        or same_platform(g,target,state['position'][2])):self.skipped[goal_key(g)]=until
            self.counts['stall_goal_skipped']+=1
            memory.clear();self.commit_left=0;self.stall=None
            alive=[g for g in gems if goal_key(g) not in self.skipped]
            if alive:
                target=alive[0];staged=target;route.navigate(state['position'],target[:3])
                if getattr(engine,'crossings',None) is not None:
                    staged,_,_=engine.crossings.stage(state['position'],target,velocity=state['velocity'],meter=blast_meter(snapshot),route=self.route)
        held=None;self._held_hold=False;self._held_pickup=False
        if a.reuse_plan:
            reuse_goal=np.asarray((staged if staged is not None else target)[:3])
            # The checked handoff competes under the ordinary research policy.
            # Reuse its actual-state check once; retain the absolute schedule if
            # it wins, and allow ordinary invalidation/staging to discard it.
            retained=(_retained[0] if _retained is not None and memory.connected_handoff
                      and memory.gem is not None and np.linalg.norm(np.asarray(memory.gem)-reuse_goal)<.1
                      else retained_candidate(engine,route,snapshot,reuse_goal,memory,target_item=self.resource))
            from nav.marble_dynamics.search import PICKUP_STOP_EDGE_S,PICKUP_STOP_EDGE_DEPTH_U
            if (retained and memory.label in ('stop_now','stop_short') and getattr(engine,'pickup_stop',False)
                    and not edge_ahead(engine.mesh,snapshot['native']['state'],horizon_s=PICKUP_STOP_EDGE_S,depth=PICKUP_STOP_EDGE_DEPTH_U)):
                # v5 (2026-10-20): a held stop plan outlives its reason when the following searches fail (v4 Cragmire:
                # 295 stop decisions, only 163 with an edge ahead). No edge ahead now: drop it, the ordinary flow decides.
                retained=None;memory.clear();self.counts['pickup_stop_released']+=1
            if retained:
                # 2026-10-20 12:20: only a PICKUP plan with a failed/unchecked backup is 'risky' here. The ten-map screen of
                # the first version (any risky plan re-searched and replaceable by safe progress) lost 129.50 -> 128.05:
                # Cragmire 7347019 dropped a slow steering plan the control rode to a pickup and fell in the A2 run after.
                risky=(getattr(engine,'recheck_risky_plans',False) and backup_risk(retained[0])
                    and retained[0].get('possible_pickup_interval') is not None)
                if risky:self.counts['risky_plan_researches']+=1
                # 2026-10-23: a kept plan whose revalidated forecast now shows a side impact or a ledge drop is searched
                # again (its remainder is a candidate of that search): before, a kept pickup plan ran into the pad side
                # with its 50 u penalty on record because kept pickup plans were never compared again
                from nav.marble_dynamics import search as _S_cp
                repenal=bool(getattr(engine,'cluster_penalties',_S_cp.CLUSTER_PENALTIES) and any(k in (retained[0].get('cluster_penalty') or {})
                                                                             for k in ('side_impacts','ledge_drop')))
                if repenal:self.counts['penalized_plan_researches']+=1
                if not risky and not repenal and (not RESEARCH_PROGRESS_PLANS or (retained[0].get('possible_pickup_interval') is not None
                        and not PICKUP_RESEARCH_U) or (memory.label=='safe_hold' and not HOLD_RESEARCH)):
                    self.counts['remaining_plan_revalidations']+=1;return retained,target
                held=retained;self._held_penalized=repenal;self._held_hold=bool(HOLD_RESEARCH and memory.label=='safe_hold')
                self._held_pickup=bool(PICKUP_RESEARCH_U and not risky and not repenal and retained[0].get('possible_pickup_interval') is not None)
                if self._held_pickup and int(retained[0]['possible_pickup_interval'])<=PICKUP_RESEARCH_NEAR:
                    # 2026-11-04 latency: the pickup is at hand, nothing quicker can replace the plan: no search
                    self.counts['remaining_plan_revalidations']+=1;self.counts['pickup_research_near']+=1
                    return retained,target
                # v50: between re-searches the kept plan simply runs (one search every RESEARCH_EVERY decisions; a kept pickup plan
                # every PICKUP_RESEARCH_EVERY, 2026-11-04)
                self.research_wait=getattr(self,'research_wait',0)+1
                if not risky and not repenal and self.research_wait<(PICKUP_RESEARCH_EVERY if self._held_pickup else RESEARCH_EVERY):
                    self.counts['remaining_plan_revalidations']+=1;self.counts['research_waited']+=1
                    return retained,target
        self.research_wait=0
        if skip_new_search:
            if held is not None:self.counts['remaining_plan_revalidations']+=1
            return held,target
        self.counts['full_searches']+=1
        kept_target=target
        engine.order_pick=None
        try:
            chosen,pairs,target=pick(engine,route,snapshot,raw,gems,target,self.nav,a.horizon,memory,
                a.brake_continuation,a.recovery_horizon,self.resource,a.preserve_resources)
        except PlanningBudgetExceeded:
            if held is not None and (self._held_hold or self._held_pickup):
                # HOLD_RESEARCH / PICKUP_RESEARCH_U: the re-search of a safe hold or of a kept pickup plan ran out of time: that plan
                # goes on (never the unchecked actor)
                self.counts['hold_research_deadline' if self._held_hold else 'pickup_research_deadline']+=1
                route.navigate(state['position'],np.asarray((staged if staged is not None else kept_target)[:3]))
                return held,kept_target
            if held is not None and getattr(self,'_held_penalized',False):
                # 2026-10-23: the re-search of a penalized kept plan ran out of time: keep that plan (not the actor)
                self.counts['penalized_research_deadline']+=1
                route.navigate(state['position'],np.asarray((staged if staged is not None else kept_target)[:3]))
                return held,kept_target
            if held is None or not getattr(engine,'recheck_risky_plans',False) or not backup_risk(held[0]):raise
            # A search for an alternative must not replace the freshly checked
            # nominal prefix with an unchecked actor solely because time ran out.
            self.counts['risky_plan_research_deadline']+=1
            route.navigate(state['position'],np.asarray((staged if staged is not None else kept_target)[:3]))
            return held,kept_target
        op=getattr(engine,'order_pick',None)
        if op is not None and np.linalg.norm(np.asarray(op[0][:3])-np.asarray(kept_target[:3]))>.1:
            self.order_commit=(op[0],op[1],self.decision_index+int(ORDER_COMMIT_S/.064));self.counts['order_switch']+=1
        safer_replacement=(held is not None and chosen is not None
            and getattr(engine,'recheck_risky_plans',False) and backup_risk(held[0])
            and not backup_risk(chosen[0]) and chosen[0].get('possible_pickup_interval') is not None)
        if safer_replacement:self.counts['risky_plan_replaced']+=1
        # 2026-10-26 night: a kept take-off launch not yet locked (memory.lock_from) gives way to a launch that is clearly cheaper
        # (human-start sim: the northward use_launch_12_13 accepted first kept an aimed launch landing 1 u from the gem out)
        launch_switch=bool(LAUNCH_SWITCH_U is not None and held is not None and chosen and '_launch' in str(memory.label or '')
            and memory.executed<memory.lock_from and '_launch' in str(chosen[0].get('label') or '')
            and float(chosen[0].get('cost',math.inf))<float(held[0].get('cost',math.inf))-LAUNCH_SWITCH_U)
        if launch_switch:self.counts['launch_switch']+=1
        # 2026-11-03 lip skill: a kept plan that collects nothing gives way to an admitted lip-skill climb that is clearly cheaper
        # (the v47 rule below otherwise keeps any running plan until a pickup plan appears; a climb is never a pickup plan)
        lip_switch=bool(held is not None and not self._held_pickup and chosen and str(chosen[0].get('label') or '').startswith('lip_skill')
            and float(chosen[0].get('cost',math.inf))<float(held[0].get('cost',math.inf))-LIP_SWITCH_U)
        if lip_switch:self.counts['lip_switch']+=1
        # HOLD_RESEARCH: a safe hold makes no progress by design: any useful plan of the re-search replaces it
        hold_replaced=bool(held is not None and self._held_hold and chosen)
        if hold_replaced:self.counts['hold_replaced']+=1
        # PICKUP_RESEARCH_U: a kept pickup plan gives way only to a plan that collects the same gem and costs clearly less
        pickup_switch=bool(held is not None and self._held_pickup and chosen and chosen[0].get('possible_pickup_interval') is not None
            and np.linalg.norm(np.asarray(target[:3],dtype=float)-np.asarray(kept_target[:3],dtype=float))<.1
            and float(chosen[0].get('cost',math.inf))<float(held[0].get('cost',math.inf))-PICKUP_RESEARCH_U)
        if pickup_switch:self.counts['pickup_research_switch']+=1
        if held is not None and ((self._held_pickup and not pickup_switch) or not (chosen and (chosen[0].get('possible_pickup_interval') is not None
                                                 or safer_replacement or launch_switch or hold_replaced or lip_switch))):
            # v47: nothing new collects a gem, so the running plan stays (no switching between plans that only get closer)
            self.counts['remaining_plan_revalidations']+=1;self.counts['research_kept_plan']+=1
            route.navigate(snapshot['native']['state']['position'],np.asarray((staged if staged is not None else kept_target)[:3]))
            return held,kept_target
        if held is not None and chosen and chosen[0].get('possible_pickup_interval') is not None:
            self.counts['research_found_pickup']+=1
        try:
            if not chosen and a.resource_acquisition and self.resource is None:
                # 2026-10-22 resource cap: a fetch from the nothing-found path only when the item is within
                # RESOURCE_FETCH_MAX_U AND no farther than the gem itself (the ledger: Bowl fetched a Helicopter 161 u away
                # right after a pickup while the next gem stood 32 u away, 20 s lost, in every Bowl round)
                cap=None
                if getattr(engine,'resource_cap',True) and target is not None:
                    route.navigate(state['position'],np.asarray(target[:3]));gd=float(route.distance(state['position']))
                    cap=min(RESOURCE_FETCH_MAX_U,gd) if math.isfinite(gd) else RESOURCE_FETCH_MAX_U
                chosen,item,resource_target,_,_=choose_resource(engine,route,snapshot,raw,target,self.nav,
                    max(a.horizon,a.recovery_horizon),a.brake_continuation,a.preserve_resources,max_distance=cap)
                if chosen:self.resource=item;target=resource_target;self.counts['resource_goals_selected']+=1
            if not chosen and a.recharge_continuation and self.resource is None:
                chosen,_=choose_recharge(engine,route,snapshot,target,remaining,float(raw[31]),
                                        max(a.horizon,a.recovery_horizon,80))
                if chosen:self.counts['recharge_plans_selected']+=1
            if not chosen and a.landing_search and self.resource is None:
                chosen,_=choose_landing(engine,route,snapshot,target,remaining,
                    max(a.horizon,a.recovery_horizon,80),a.proposal_samples,a.proposal_seed,a.preserve_resources)
                if chosen:self.counts['landing_plans_selected']+=1
        except PlanningBudgetExceeded:
            # 2026-10-25 BUDGET_SAFE_HOLD: pick() found nothing and used the budget; these fall-backs then raised at once and
            # the controller skipped its safe hold for the unchecked actor (sim Fractured 396: 9 such handoffs, then a fall)
            if not BUDGET_SAFE_HOLD:raise
            self.counts['budget_safe_hold']+=1
            if not chosen:chosen=None
        if chosen:
            # pick() can select a different candidate from search()'s local best.
            # Attach the continuation only to the final plan we will execute.
            chosen=_connected.finalize(engine,route,snapshot,target,chosen)
            info,forecast=chosen;memory.accept(forecast,info['label'],target[:3],info)
            if str(info.get('label','')).startswith('chain_') and info.get('chain_order'):
                # v5 spawn plans: follow the chain's gem order through its pickups (CHAIN_ORDER_S)
                self.chain_order=(list(info['chain_order']),self.decision_index+int(CHAIN_ORDER_S/.064));self.counts['chain_orders']+=1
        return chosen,target

    def _gap_links(self):
        """crossings.GAP_ROUTES: the terrain's gap edges for the gem order's distances, or None."""
        from nav.marble_dynamics import crossings as _crossings_mod
        cr=getattr(self.engine,'crossings',None)
        return cr.gap_links() if (cr is not None and _crossings_mod.GAP_ROUTES and TOUR_GAPS and self.uses_physics) else None

    def _spawn_order(self,dynamics,raw,state):
        """SPAWN_ORDER: (target, next gem) of the whole-spawn order; recomputed when the set of gems changes, the previous
        order's remainder kept after a pickup unless a new one is SO_SWITCH_S faster."""
        from nav.marble_dynamics.spawn_order import best_order,order_time
        gems=[g for g in observed_gems(dynamics,raw) if goal_key(g) not in self.skipped]
        if len(gems)<2:return None
        keys=frozenset(goal_key(g) for g in gems)
        # v7 (pair pf1): the gate is decided ONCE per spawn on its full gem set; re-deciding on the gems left flipped between
        # the tour and the spawn order mid-spawn (TreasureBox 7347019: 166 against 174, so3 without the gate 203)
        sp=getattr(self,'_so_spawn',None)
        if sp is None or not keys<=sp[0]:sp=self._so_spawn=(keys,self._spawn_gate(keys,gems))
        if not sp[1]:return None
        pos=np.asarray(state['position'],dtype=float);vel=np.asarray(state['velocity'],dtype=float)
        plan=getattr(self,'_so_plan',None)
        if plan is None or plan['keys']!=keys:
            dist=(lambda a,g:walk_distance(self.terrain,self.fields,a,g)) if SO_WALK else None
            order=best_order(pos,vel,gems,dist);self.counts['spawn_order_plans']+=1
            if plan is not None and keys<plan['keys']:
                old=[g for g in plan['order'] if goal_key(g) in keys]
                if len(old)==len(gems) and order_time(pos,vel,old,dist)<=order_time(pos,vel,order,dist)+SO_SWITCH_S:order=old
                else:self.counts['spawn_order_switches']+=1
            plan=self._so_plan=dict(keys=keys,order=order)
        order=plan['order']
        return order[0],(order[1] if len(order)>1 else None)

    def _spawn_gate(self,keys,gems):
        """SPAWN_ORDER gate on a spawn's full gem set: connected (SO_EASY_ONLY), tight (SO_TIGHT_U), a pad field (SO_PAD_SHARE)."""
        if SO_EASY_ONLY and not self._connected_spawn(keys,gems):return False
        n=len(gems)
        if SO_TIGHT_U and n>=2:
            nn=sorted(min((math.hypot(gems[i][0]-gems[j][0],gems[i][1]-gems[j][1]) for j in range(n) if j!=i),default=0.) for i in range(n))
            if nn[n//2]>SO_TIGHT_U:return False
            if SO_GRID_SHARE and sum(1 for x in nn if abs(x-nn[n//2])<=SO_GRID_TOL*nn[n//2])<SO_GRID_SHARE*n:return False
        if SO_PAD_SHARE:
            from nav.marble_dynamics.pad_hops import pad_under
            if sum(1 for g in gems if pad_under(self.engine,g) is not None)<SO_PAD_SHARE*n:return False
        self.counts['spawn_order_spawns']+=1
        return True

    def _connected_spawn(self,keys,gems):
        """SO_EASY_ONLY: all gems linked by walkable or pad-hop legs (cached per gem set)."""
        cache=self.__dict__.setdefault('_so_conn',{})
        if keys in cache:return cache[keys]
        n=len(gems);link=[[False]*n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i==j:continue
                a,b=gems[i],gems[j];st=math.hypot(b[0]-a[0],b[1]-a[1]);dz=float(b[2])-float(a[2])
                if abs(dz)<=SO_HOP_DZ and st<=SO_HOP_U:link[i][j]=True;continue
                w=walk_distance(self.terrain,self.fields,a,b)
                link[i][j]=bool(math.isfinite(w) and w<=2.*st+1.)
        seen={0};todo=[0]
        while todo:
            i=todo.pop()
            for j in range(n):
                if j not in seen and link[i][j] and link[j][i]:seen.add(j);todo.append(j)
        ok=len(seen)==n;cache[keys]=ok;self.counts['spawn_order_connected' if ok else 'spawn_order_disconnected']+=1
        if len(cache)>64:cache.pop(next(iter(cache)))
        return ok

    def action(self,msg,remaining):
        self.last_rollout=None
        raw=msg.obs;dynamics=msg.dynamics;state=dynamics['native']['state']
        self.engine.decision_index=self.decision_index   # v9: the search reads it for the edge-hit retry guard
        began_physical_recovery=self.memory.physical_recovery
        preserve_actor_task=(self.kind=='physics_plan' and getattr(self.args,'actor_task_during_recovery',False))
        context=dynamics.get('game_context',{})
        self.observed_respawns=context['respawns'] if context.get('available') else None
        target,nxt,gems=tour(self.terrain,self.fields,raw,self.current,mesh=self.engine.mesh,gaps=self._gap_links())
        oc=getattr(self,'order_commit',None)
        if oc is not None:
            alive=[g for g in visible_gems(raw) if np.linalg.norm(np.asarray(g[:3])-np.asarray(oc[0][:3]))<.1]
            if alive and self.decision_index<oc[2]:
                target=alive[0];nn=[g for g in visible_gems(raw) if np.linalg.norm(np.asarray(g[:3])-np.asarray(oc[1][:3]))<.1]
                nxt=nn[0] if nn else nxt
            else:self.order_commit=None
        co=getattr(self,'chain_order',None)
        if co is not None:
            if self.decision_index>=co[1]:self.chain_order=None
            else:
                vis=visible_gems(raw)
                alive=[next((g for g in vis if np.linalg.norm(np.asarray(g[:3])-np.asarray(q[:3]))<.1),None) for q in co[0]]
                alive=[g for g in alive if g is not None]
                if alive:
                    if np.linalg.norm(np.asarray(alive[0][:3])-np.asarray(target[:3]))>.1:self.counts['chain_order_targets']+=1
                    target=alive[0];nxt=alive[1] if len(alive)>1 else nxt
                else:self.chain_order=None
        self.engine.spawn_order_on=False
        committed=bool(SO_KEEP_ORDER_CHOICE and getattr(self,'order_commit',None) is not None)
        if SPAWN_ORDER and self.uses_physics and self.resource is None and not committed:
            so=self._spawn_order(dynamics,raw,state)
            if so is not None:
                if np.linalg.norm(np.asarray(so[0][:3])-np.asarray(target[:3] if target is not None else so[0][:3]))>.1:self.counts['spawn_order_retargets']+=1
                target,nxt=so;self.engine.spawn_order_on=True
                if not SO_KEEP_ORDER_CHOICE:self.order_commit=None
        from nav.marble_dynamics import spawn_value as _SV
        if _SV.SV_ON and self.uses_physics and self.resource is None and not self.memory.landing_mode:
            # 2026-11-04 spawn value: the whole-spawn order (walking legs, Blast-aware climbs) names the target; search.assess prices
            # every candidate by the time to clear the rest of it. A physics-verified order commit or a chain order is honoured.
            plan=_SV.update_plan(self.engine,self.route.terrain,dynamics,raw,state,skipped=self.skipped)
            if plan is not None and plan.order and _SV.SV_TARGET and not committed and getattr(self,'chain_order',None) is None:
                t0=plan.order[0]
                if target is not None and np.linalg.norm(np.asarray(t0[:3])-np.asarray(target[:3]))>.1:self.counts['spawn_value_retargets']+=1
                target,nxt=t0,(plan.order[1] if len(plan.order)>1 else None)
        else:self.engine.spawn_plan=None
        self.engine.endgame=False
        if (ENDGAME_S and self.uses_physics and self.resource is None and not self.memory.landing_mode
                and float(raw[31])<=ENDGAME_S*1000. and getattr(self.engine,'last_crossing_phase',None) is None):
            # v75: the last seconds of the round go to a higher-value gem when the planner's own order cannot reach one
            eg=endgame_order(lambda a,g:walk_distance(self.terrain,self.fields,a,g),state['position'],
                             observed_gems(dynamics,raw),float(raw[31])/1000.,target)
            if eg is not None:
                target,nxt=eg;self.order_commit=None;self.engine.endgame=True;self.counts['endgame_target']+=1
        self.engine._tour_next=nxt
        # v22 through-gem: the tour's next gem after this target scores the part of
        # a plan that follows the pickup (search.through_context).
        self.engine.next_for={goal_key(target):nxt} if target is not None and nxt is not None else {}
        if self.kind in ('physics_plan','physics_plan_reference','geometry_navigator','fast_navigator') and self.args.global_goals:
            gems=observed_gems(dynamics,raw)
            if target is None and gems:target=gems[0]
        self.decision_index+=1
        if STALL_STILL_S:
            trail=self.__dict__.setdefault('still_trail',deque(maxlen=int(round(STALL_STILL_S/.064))+2))
            pos=state.get('position')
            if state.get('mode')==0 and not state.get('oob') and pos is not None:trail.append(tuple(float(v) for v in pos[:3]))
            else:trail.clear()
        stall_s=float(getattr(self.args,'stall_rule_s',0.) or 0.)
        rise_min=float(getattr(self.args,'stall_rise_u',1.5) or 0.)
        raised_only=getattr(self.args,'stall_raised_only',False)
        if self.uses_physics and stall_s>0 and target is not None and self.resource is None and not self.memory.landing_mode and state['mode']==0 and not state['oob']                 and (not raised_only or not rise_min or float(target[2])-float(state['position'][2])>=rise_min):
            now=self.decision_index
            self.skipped={k:v for k,v in self.skipped.items() if v>now}
            if self.skipped:
                alive=[g for g in gems if goal_key(g) not in self.skipped]
                if alive:
                    if goal_key(target) in self.skipped:target=alive[0]
                    gems=alive
            key=goal_key(target);self.progress_route.navigate(state['position'],target[:3]);d=self.progress_route.distance(state['position'])
            if not math.isfinite(d):d=float(np.linalg.norm(np.asarray(target[:3])-np.asarray(state['position'])))
            cluster_u=float(getattr(self.args,'stall_cluster_u',6.) or 0.)
            if self.stall is None:self.stall=dict(key=key,goal=list(target[:3]),best=d,since=now)
            elif self.stall['key']!=key:
                # A switch to a neighbouring gem (same platform / cluster) is not
                # progress: keep the timer, re-base the distance on the new goal.
                if ((cluster_u and np.linalg.norm(np.asarray(target[:3])-np.asarray(self.stall['goal']))<=cluster_u)
                        or same_platform(target,self.stall['goal'],state['position'][2])):
                    self.stall.update(key=key,goal=list(target[:3]),best=d)
                else:self.stall=dict(key=key,goal=list(target[:3]),best=d,since=now)
            elif d<self.stall['best']-1. and (not STALL_GROUND_MS or float(state.get('ground_ms',250) or 0)>=STALL_GROUND_MS):
                self.stall['best']=d;self.stall['since']=now
            elif (now-self.stall['since'])*.064>=(STALL_RAISED_S if STALL_RAISED_S and rise_min
                                                   and float(target[2])-float(state['position'][2])>=rise_min else stall_s):
                self.counts['stall_detected']+=1;self.stall_pending=True;self.stall['since']=now
            elif (STALL_STILL_S and (now-self.stall['since'])*.064>=STALL_STILL_S and self.still(STALL_STILL_S)
                    and not self.meter_wait(dynamics)):
                # STALL_STILL v2: still with no route progress while heading for a detour item: the item is banned, the gem stays
                if self.ban_detour_goal(dynamics):
                    self.counts['stall_still_detour']+=1;self.stall['since']=now
        if target is not None and (not self.memory.landing_mode or
                not destination_context(dynamics,getattr(self,'task_goal',None))['candidate_item_ids']):
            self.task_goal=list(target)
        if self.memory.landing_mode:target=self.memory.landing_goal+[0.,-1.]
        playable=state['mode']==0 and not state['oob']
        if not playable or target is None:
            self.last_prediction=None;self.last_action=None
            self.counts['neutral_nonplayable_or_no_goal']+=1
            return reply(NOOP_ACTION),dict(label='neutral',reason='nonplayable_or_no_goal')
        chosen=None;reason=None;t0=time.perf_counter()
        preserve_cooldown=(self.kind=='physics_plan' and getattr(self.args,'checked_recovery',False)
            and getattr(self.args,'recovery_preserve_search_cooldown',False))
        cooldown_before=self.cooldown
        if self.uses_physics:
            if self.cooldown and not (preserve_cooldown and self.memory.landing_mode):
                self.cooldown-=1;reason='search_cooldown'
            else:
                if preserve_cooldown and cooldown_before:self.cooldown-=1
                self.engine.safe_hold=None   # set by this decision's pick() only (never a stale state)
                self.engine.planning_deadline=t0+self.args.search_budget_s if self.args.search_budget_s else None
                # BUDGET_KEEP: the running plan's remainder before the search (the search may clear the memory before it overruns)
                pre_kept=(list(self.memory.remaining) if BUDGET_KEEP and self.memory.actions and not self.memory.landing_mode
                          and self.resource is None else None)
                try:
                    if preserve_cooldown:
                        chosen,target=self._search(dynamics,raw,target,gems,remaining,
                            skip_new_search=bool(cooldown_before))
                    else:chosen,target=self._search(dynamics,raw,target,gems,remaining)
                except PlanningBudgetExceeded:reason='planning_time_budget'
                except ValueError as exc:reason='unsupported_context:'+str(exc)
                finally:self.engine.planning_deadline=None
                kept=(getattr(self,'continue_plan',None) or (list(self.memory.remaining) if self.memory.actions else None)) if getattr(self.args,'keep_plan',False) else None
                budget_kept=bool(kept is None and BUDGET_KEEP and reason=='planning_time_budget' and pre_kept)
                if budget_kept:kept=pre_kept
                if not chosen and kept and len(kept)>=2 and self.resource is None and not self.memory.landing_mode:
                    # keep-plan: revalidate the kept remainder from the current state (same gates as any plan)
                    try:
                        saved_deadline=self.engine.planning_deadline;self.engine.planning_deadline=None
                        try:kroll=predict_replies(self.engine,dynamics,kept,stop_on_ambiguity=True)
                        finally:self.engine.planning_deadline=saved_deadline
                        kinfo=assess(self.engine,self.route,dynamics,np.asarray(target[:3],dtype=float),kroll,'continue_plan',None)
                        if kinfo['rejected'] is None:
                            kinfo=dict(kinfo,label='continue_plan',primary_fallback_reason=reason)
                            chosen=(kinfo,kroll);reason=None;self.counts['continue_plan']+=1
                            if budget_kept:self.counts['budget_keep']+=1
                            self.memory.accept(kroll,'continue_plan',list(target[:3]),kinfo)
                        else:
                            self.counts['continue_plan_rejected']+=1
                            if budget_kept:self.counts['budget_keep_rejected']+=1
                    except ValueError:self.counts['continue_plan_error']+=1
                    self.continue_plan=None
                elif chosen:self.continue_plan=None
                hold=getattr(self.engine,'safe_hold',None)
                if (not chosen and hold is not None and not getattr(self.args,'no_safe_hold',False) and self.resource is None
                        and not self.memory.landing_mode and getattr(self.engine,'last_crossing_phase',None) not in ('cross','charge')):
                    # v22: no useful plan anywhere; the best plan that passed every physics
                    # gate for the current target and keeps a braking backup beats the
                    # unchecked actor (every fall in the clean v16/v21 start_2 journals
                    # followed an actor streak).
                    hpairs,hgem,hdyn=hold
                    # v22c: hold only when the actor's own forecast is unsafe; a parked
                    # marble trips the 8 s no-progress rescue (v22b Cube s0: respawned
                    # 100 u away twice, 65 s without a pickup) where the actor explores.
                    actor_unsafe=actor_forecast_unsafe(self.engine,hdyn,hpairs,np.asarray(hgem[:3],dtype=float))
                    wide=bool(HOLD_WIDE and not actor_unsafe and reason=='planning_time_budget')
                    picked=safe_hold_choice(self.engine,hdyn,hpairs,np.asarray(hgem[:3],dtype=float)) if (actor_unsafe or wide) else None
                    if wide and picked is not None and not self.useful_hold(picked,hgem,state):picked=None
                    if wide and picked is not None:self.counts['safe_hold_wide']+=1
                    if not actor_unsafe:self.counts['safe_hold_actor_safe']+=1
                    if picked is not None:
                        hinfo,hroll=picked;hinfo=dict(hinfo)
                        hinfo.update(safe_hold_from=hinfo.get('label'),label='safe_hold',primary_fallback_reason=reason)
                        chosen=(hinfo,hroll);reason=None;self.counts['safe_holds']+=1
                        self.memory.accept(hroll,'safe_hold',list(hgem[:3]),hinfo)
                    elif actor_unsafe:self.counts['safe_hold_none']+=1
                if not chosen and reason is None:
                    reason='search_cooldown' if preserve_cooldown and cooldown_before else 'no_checked_candidate'
                if not chosen and not (preserve_cooldown and cooldown_before):self.cooldown=self.args.fallback_cooldown
            if preserve_cooldown and cooldown_before:self.counts['recovery_search_cooldown_decisions']+=1
            self.planning_times.append(time.perf_counter()-t0)
        # A completed recovery can clear memory before search raises. Its local
        # gem target was never returned, so discard the stale outer endpoint.
        if preserve_actor_task and began_physical_recovery and not self.memory.landing_mode:
            task=getattr(self,'task_goal',None);task_context=destination_context(dynamics,task)
            if (task_context['kind'] in ('gem','powerup') and task_context['candidate_item_ids']
                    and not destination_context(dynamics,target)['candidate_item_ids']):
                target=list(task)
        if not self.memory.landing_mode and destination_context(dynamics,target)['candidate_item_ids']:
            self.task_goal=list(target)
        self.current=target;waypoint,_=self.route.navigate(state['position'],target[:3])
        next_goal=snap_to_walkable(self.terrain,*nxt[:3])[0] if nxt else None
        actor_target=target;actor_waypoint=waypoint;actor_task_preserved=False
        if preserve_actor_task and (self.memory.physical_recovery or began_physical_recovery):
            task=getattr(self,'task_goal',None);task_context=destination_context(dynamics,task)
            if task_context['kind'] in ('gem','powerup') and task_context['candidate_item_ids']:
                actor_target=task;actor_waypoint,_=self.actor_task_route.navigate(state['position'],task[:3])
                actor_task_preserved=True
        if self.kind=='fast_navigator':self.nav.set_observation(dynamics)
        actor_action=self.nav.act(raw,actor_waypoint,actor_target[:3],next_goal)
        actor_goal_context=dict(destination=list(map(float,actor_target[:3])),
            waypoint=list(map(float,actor_waypoint)),preserved_task_during_recovery=actor_task_preserved)
        landing_destination=self.memory.landing_mode
        recovery_audit=None
        if not chosen and self.kind=='physics_plan' and getattr(self.args,'checked_recovery',False):
            self.counts['recovery_attempts']+=1
            chosen,recovery_audit=ordinary_recovery(self.engine,dynamics,actor_action,
                replies=self.args.checked_recovery_replies,budget_s=self.args.checked_recovery_budget_s)
            if chosen:
                info,forecast=chosen
                self.memory.accept(forecast,info['label'],info['landing_goal'],info)
                self.memory.landing_mode=True;self.memory.physical_recovery=True
                self.memory.stopping_verified=True;self.resource=None
                if not preserve_cooldown:self.cooldown=0
                target=info['landing_goal']+[0.,-1.];self.current=target
                waypoint,_=self.route.navigate(state['position'],target[:3])
                landing_destination=True;self.counts['recoveries_selected']+=1
            else:self.counts['recovery_without_checked_backup']+=1
        if chosen:
            info,forecast=chosen;action=forecast['proposed'][0]
            if str(info.get('label','')).startswith('edge_hit') and info.get('edge_lip') is not None:
                # v9 edge-hit retry guard: remember the lip and when (search.EDGE_RETRY_DECISIONS)
                rec=[x for x in getattr(self.engine,'edge_recent',[]) if self.decision_index-x[0]<200]
                rec.append((self.decision_index,list(info['edge_lip'])));self.engine.edge_recent=rec
                self.counts['edge_hit_decisions']+=1
            if getattr(self.args,'pickup_stop',False):
                # 2026-10-20 --pickup-stop v2: a run of stop plans must not park the marble (v1 Cragmire: 64 s at rest)
                from nav.marble_dynamics.search import PICKUP_STOP_STREAK
                stopping=info.get('pickup_stop_from') is not None or info.get('label') in ('stop_now','stop_short')
                # count only decisions AT REST (the cap exists to stop parking, not braking: at 24 rolling decisions
                # the Cube leg was handed back to the actor at 4 u/s and fell again)
                at_rest=float(np.linalg.norm(np.asarray(state['velocity'][:2],dtype=float)))<1.
                self.stop_streak=(getattr(self,'stop_streak',0)+1) if (stopping and at_rest) else (getattr(self,'stop_streak',0) if stopping else 0)
                if stopping:self.counts['pickup_stop_decisions']+=1
                self.engine.pickup_stop_allowed=self.stop_streak<PICKUP_STOP_STREAK
                if not self.engine.pickup_stop_allowed:self.counts['pickup_stop_streak_exhausted']+=1
            if info.get('search_stopped_at_deadline'):self.counts['completed_candidate_after_deadline']+=1
            self.last_prediction=forecast['states'][1];self.last_rollout=forecast;self.counts['planner_decisions']+=1
        else:
            action=actor_action;self.last_prediction=None
            if self.uses_physics and getattr(self.engine,'last_crossing_phase',None) in ('cross','charge'):
                # At a gap with no checked crossing candidate, or waiting for the
                # Blast meter a climb needs, brake rather than let the local actor
                # drive over the edge or wander off.
                from nav.marble_dynamics.gem_demo import Proposal
                action=Proposal(np.asarray(target[:3],dtype=float),brake=True)(state,0)
                self.counts['crossing_brake_fallback']+=1
                if getattr(self.engine,'last_crossing_phase',None)=='cross':self.engine.crossings.braked()
                info=dict(label='crossing_brake',reason=reason)
            elif (self.uses_physics and FAST_FALLBACK_BRAKE_U_S and target is not None
                  and float(np.linalg.norm(np.asarray(state['velocity'][:2],dtype=float)))>FAST_FALLBACK_BRAKE_U_S
                  and float(np.dot(np.asarray(state['velocity'][:2],dtype=float),np.asarray(target[:2],dtype=float)-np.asarray(state['position'][:2],dtype=float)))<0.):
                # 2026-11-04: fast, the gem already behind, no plan: brake now (the actor kept rolling away at 17 u/s)
                from nav.marble_dynamics.gem_demo import Proposal
                action=Proposal(np.asarray(target[:3],dtype=float),brake=True)(state,0)
                self.counts['fast_brake_fallback']+=1
                info=dict(label='fast_brake',reason=reason)
            elif self.uses_physics and getattr(self.args,'safe_fallback',False) and edge_ahead(self.engine.mesh,state):
                # The free roll along the current velocity leaves the floor within
                # about a second: brake instead of handing the marble to the actor.
                from nav.marble_dynamics.gem_demo import Proposal
                action=Proposal(np.asarray(target[:3],dtype=float),brake=True)(state,0)
                self.counts['edge_brake_fallback']+=1
                info=dict(label='edge_brake',reason=reason)
            else:info=dict(label='A2_fallback' if self.uses_physics else self.kind,reason=reason)
            if self.uses_physics:
                self.memory.clear();self.resource=None;self.counts['fallback_decisions']+=1
                self.fallback_reasons[reason]+=1
        # Capture the real before-action destination and waypoint for all
        # branches, including fallback. Never infer these from later pickups.
        goal_context=destination_context(dynamics,target,
            ('physical_recovery' if self.memory.physical_recovery else 'geometric_landing') if landing_destination else None)
        info={**info,'goal_context':dict(**goal_context,
            waypoint=list(map(float,waypoint)),next_goal=list(map(float,next_goal)) if next_goal is not None else None,
            observed_gem_count=len(gems)),'actor_action':list(actor_action),'actor_goal_context':actor_goal_context,
            'task_goal_context':destination_context(dynamics,getattr(self,'task_goal',None))}
        if self.kind=='fast_navigator':
            info['base_actor_action']=self.nav.last_base_action
            info['unmasked_actor_action']=self.nav.last_unmasked_action
        if preserve_cooldown:
            info['primary_search_cooldown']=dict(before=cooldown_before,after=self.cooldown,
                retained_recovery_revalidation=bool(cooldown_before and chosen and info.get('revalidated_remainder')))
        if recovery_audit is not None:
            info['recovery_audit']=recovery_audit;info['primary_fallback_reason']=reason
        self.last_action=list(action);self.nav.sent_action(action,raw)
        return action,info


def destination_context(dynamics,target,kind=None):
    """Before-action item identity, preserving co-located gem ambiguity."""
    matching=[] if target is None else [item for item in dynamics.get('items',[])
        if np.linalg.norm(np.asarray(item['position'])-target[:3])<.1]
    inferred=('gem' if matching and all(i['gem'] for i in matching) else
        'powerup' if matching and all(not i['gem'] for i in matching) else 'unresolved_destination')
    return dict(destination=list(map(float,target[:3])) if target is not None else None,
        kind=kind or inferred,item_id=matching[0]['id'] if len(matching)==1 and kind is None else None,
        candidate_item_ids=[i['id'] for i in matching] if kind is None else [])


def continuous_branches(args,map_index,seed):
    if getattr(args,'fast_checkpoint',None):
        if getattr(args,'fast_only',False):return ('fast_navigator',)
        branches=('fast_navigator','geometry_navigator')
        return branches if (seed+map_index)%2==0 else branches[::-1]
    """Routing component comparison; balanced order declared before outcomes."""
    if getattr(args,'preflight_only',False):return ('physics_plan',)
    if getattr(args,'recovery_reference',False):
        branches=('physics_plan','physics_plan_reference')
        return branches if (seed+map_index)%2==0 else branches[::-1]
    if not getattr(args,'geometry_reference',False):return ('physics_plan','frozen_navigator')
    branches=('physics_plan','geometry_navigator','frozen_navigator')
    offset=(seed+map_index)%len(branches)
    return branches[offset:]+branches[:offset]


def await_full_round_context(env,max_wait=32):
    """Wait for requested live telemetry while the natural round is still fresh.

    A round restart can briefly emit observations before the new marble's native
    snapshot is available. Never use an older snapshot or silently start late.
    These neutral setup replies are counted separately from scored decisions.
    """
    duration=float(env.info.get('round_ms',0.))/1000.
    for waited in range(max_wait+1):
        if env.round_ended or env.reconnected:
            raise RuntimeError('Native round changed while awaiting live starting context')
        if (duration<=0 or float(env.msg.obs[RAW_SCORE])!=0.
                or not duration-.256<=env.time_left_s()<=duration+.01):
            raise RuntimeError('Natural full-round start is no longer fresh during telemetry setup')
        context=env.msg.dynamics
        world=getattr(env,'replay_world',None)
        if (isinstance(context,dict) and isinstance(context.get('native',{}).get('state'),dict)
                and context.get('game_context',{}).get('available')
                and isinstance(world,dict) and world.get('schema')==2
                and isinstance(world.get('header'),list) and 'random_opening' in world):
            return waited
        if waited<max_wait:
            _,outcome=env.step(NOOP_ACTION,repeat=1)
            if outcome['round_ended'] or outcome['reconnected']:
                raise RuntimeError('Native round changed while awaiting live starting context')
    raise RuntimeError('No audited live starting context after bounded neutral setup')


def attempt_stuck_rescue(env,controller,monitor,idle):
    """Avoid refused handshakes; only a real respawn resets actor history."""
    # Millisecond native clocks can lose a few ulps when converted to seconds.
    if idle<monitor.window_s-1e-9:return None
    game_context=env.msg.dynamics.get('game_context',{})
    if game_context.get('available') and game_context.get('can_quick_respawn') is False:
        controller.counts['rescue_blocked_by_game']+=1
        return None
    monitor.rescue_attempts+=1
    accepted=env.quick_rescue()
    controller.invalidate('legal_stuck_rescue' if accepted else 'legal_stuck_rescue_refused',
                          reset_actor=bool(accepted))
    if accepted:monitor.rescued(simulation_time(env),float('inf'))
    else:monitor.last_progress=simulation_time(env)
    return bool(accepted)


def start_layout(context,world):
    """Record actual visible gems and RNG; object IDs never define a layout."""
    gems=sorted([(item['position'],item['value']) for item in context['items'] if item['gem']])
    return dict(gems=gems,gem_sha256=hashlib.sha256(json.dumps(gems,separators=(',',':')).encode()).hexdigest(),
        position=context['native']['state']['position'],rng_state=world['header'][0] if world else None,
        applied_seed=world.get('eval_seed') if world else None,engine_seed=world.get('eval_engine_seed') if world else None,
        eval_round=world.get('eval_round') if world else None,
        random_opening=world.get('random_opening') if world else None)


def audit_start_layouts(reports,prior_pools=()):
    """Reject mismatched pairs or repeated confirmation openings, not outcomes."""
    groups={};failures=[];prior={}
    for folder in prior_pools:
        for report in json.loads((Path(folder)/'summary.json').read_text())['branches']:
            layout=report.get('start_layout')
            if layout:prior.setdefault(report['map'],set()).add(layout['gem_sha256'])
    for report in reports:
        layout=report.get('start_layout');key=(report['map'],report['seed'],report['round'])
        if not layout or not layout['gems'] or layout.get('random_opening') is not True:
            failures.append(dict(round=key,reason='Missing verified randomized opening'));continue
        expected=report.get('native_seed',report['seed'])+(layout.get('eval_round') or 0)-1
        if layout.get('applied_seed')!=expected or layout.get('engine_seed')!=expected:
            failures.append(dict(round=key,reason='Requested decimal seed did not reach native RNG exactly'))
        groups.setdefault(key,[]).append(layout)
    current={}
    for key,layouts in groups.items():
        signatures={r['gem_sha256'] for r in layouts}
        if len(signatures)!=1:failures.append(dict(round=key,reason='Controller opening layouts differ'))
        if len({(r.get('engine_seed'),r.get('rng_state')) for r in layouts})!=1:
            failures.append(dict(round=key,reason='Controller starting RNG states differ'))
        signature=layouts[0]['gem_sha256'];name=key[0]
        if signature in prior.get(name,set()) or signature in current.setdefault(name,set()):
            failures.append(dict(round=key,reason='Repeated confirmation opening'))
        current[name].add(signature)
    return dict(passed=not failures,failures=failures,round_groups=len(groups),
        contract='Actual visible gem layouts match across controllers and differ across declared confirmation starts. Full future RNG/world identity is not certified.')


def full_round_branch(env,proc,name,seed,kind,args,terrain,engine,checkpoint_hash,round_index,prepare_round=None):
    """Score original-duration native rounds; partial runs remain explicitly invalid."""
    folder=args.output/name/str(seed)/kind/str(round_index);folder.mkdir(parents=True,exist_ok=False)
    env.control('FIXEDSTEP '+str(args.physics_frame_ms)+' 64')
    watch=bool(getattr(args,'watch',False))
    if watch:
        # Operator viewing: draw every frame; replies are paced below. The free
        # camera (watch/freeCam.cs) only turns the view when the game speed is 1.
        env.speed=1;env.control('SPEED 1');env.control('RENDEREVERY 1')
    recorder=None
    if getattr(args,'record_video',None):
        # 2026-10-16 operator viewing: film the real round, one frame per 64 ms decision (round_video.py)
        from nav.marble_dynamics.round_video import WindowRecorder
        recorder=WindowRecorder(proc.pid,args.record_video)
    command(env,'DYNAMICSLIVE 1','dynamics_live')
    env.replay_world=None
    env.control('REPLAYCAPTURE 1')
    startup_neutral_decisions=await_full_round_context(env)
    env.last_round_score=None
    controller=ContinuousController(terrain,engine,args.checkpoint,args,kind)
    monitor=ProgressMonitor(8.)
    native=RUNTIME/(runtime_stem(args,name,seed,kind,round_index)+'.jsonl')
    journal=native.with_suffix('.decisions.jsonl');started=time.perf_counter();next_tick=started
    command(env,'DYNAMICSRECORD '+native.as_posix(),'dynamics_record')
    # Record the actual state after all setup controls. A benchmark may finish
    # its declared neutral countdown preparation here, before any scored input.
    preparation=prepare_round(env) if prepare_round is not None else None
    if preparation is not None:started=time.perf_counter();next_tick=started
    initial=float(env.msg.obs[RAW_SCORE]);duration=float(env.info['round_ms'])/1000.
    start_left=env.time_left_s();context=copy.deepcopy(env.msg.dynamics)
    opening=start_layout(context,env.replay_world)
    native_seed=args.start_seeds[name]['seed'] if args.start_seed_manifest else seed
    if args.start_seed_manifest and opening['gem_sha256']!=args.start_seeds[name]['gem_sha256']:
        raise ValueError('Actual opening differs from predeclared native start manifest')
    if not context.get('game_context',{}).get('available'):
        raise RuntimeError('Full-round input audit requires live game-context counters')
    atomic_json(folder/'initial_context.json',dict(dynamics=context,raw=env.msg.obs.tolist(),
        start_time_left_s=start_left,initial_score=initial,round_seconds=duration,
        startup_neutral_decisions=startup_neutral_decisions,round_preparation=preparation))
    decisions=falls=0;points=0.;played=0.;uses=Counter();controls=[];latencies=[]
    stop='unknown';completed=False;in_fall=False
    with journal.open('w',encoding='utf-8',buffering=1) as stream:
        while decisions<int((duration+15.)/.064):
            if (args.output/'STOP').exists():stop='operator_stop';break
            if time.perf_counter()-started>=args.round_wall_limit_s:stop='round_wall_limit';break
            before=env.msg.obs.copy();dynamics=copy.deepcopy(env.msg.dynamics)
            before_s=simulation_time(env);countdown=env.time_left_s()>=duration
            remaining=max(1,int(env.time_left_s()/.064))
            t0=time.perf_counter()
            if countdown:
                action,choice=controller.prespin(env.msg)   # 2026-10-19: spin up on the pad toward the first gem
                controller.last_prediction=None;controller.last_action=None
            else:action,choice=controller.action(env.msg,remaining)
            elapsed=time.perf_counter()-t0;latencies.append(elapsed)
            if controller.last_action is not None and decisions and controls and not pending_reply_matches(dynamics['bridge_action'],controls[-1]):
                stop='bridge_timing_contract_violation';break
            if action[6] or action[8]:uses[int(before[RAW_POW_HELD])]+=1
            msg,outcome=env.step(action[:6],repeat=1,use_pow=int(action[6]),
                pow_yaw=action[7] if action[6] else None,use_blast=int(action[8]))
            if recorder is not None:recorder.capture()
            if watch and recorder is None:
                # Real time for a human viewer: one 64 ms decision per 64 ms of wall clock.
                next_tick+=.064;slack=next_tick-time.perf_counter()
                if slack>0:time.sleep(slack)
                else:next_tick=time.perf_counter()
            points+=max(0.,float(outcome['gem_delta']));decisions+=1
            stream.write(json.dumps(dict(decision=decisions,tick=msg.tick,before=dynamics,
                raw_observation=before.tolist(),action=action,choice=choice,latency_s=elapsed,
                predicted=controller.last_prediction,outcome=outcome))+'\n')
            controller.observe(before,msg,outcome);controls.append(list(action))
            if outcome['round_ended'] or outcome['reconnected']:
                completed=bool(outcome['round_ended'] and not outcome['reconnected'])
                stop='native_round_end' if completed else 'reconnected';break
            now=simulation_time(env)
            if outcome['fell']:
                if not in_fall:falls+=1
                in_fall=True
                env.control('OOBCLICK');controller.invalidate('legal_oob_click',reset_actor=True);controls.clear()
                if recorder is not None:recorder.capture()
                points+=max(0.,float(env.control_info['gem_delta']))
                if env.control_info['round_ended'] or env.control_info['reconnected']:
                    completed=bool(env.control_info['round_ended'] and not env.control_info['reconnected'])
                    stop='native_round_end' if completed else 'reconnected';break
            else:in_fall=False
            raw=env.msg.obs;target=controller.task_goal;distance=float('inf')
            if target is not None:
                controller.progress_route.navigate(raw[:3],target[:3]);distance=controller.progress_route.distance(raw[:3])
            idle=monitor.observe(simulation_time(env),goal_key(target) if target is not None else None,distance,
                picked=outcome['gem_delta'],fell=outcome['fell'],gems=[goal_key(g) for g in visible_gems(raw)],
                groups_completed=(env.replay_world or {}).get('group_completions'))
            if getattr(controller,'planned_wait',False):monitor.last_progress=simulation_time(env);idle=0.   # 2027-01-01: waiting for a moving platform or riding it (nav/trip_search/lift.py) is the plan, not a stuck marble
            accepted=(attempt_stuck_rescue(env,controller,monitor,idle)
                      if not countdown and visible_gems(raw) and not outcome['fell'] else None)
            if accepted is not None:
                points+=max(0.,float(env.control_info['gem_delta']))
                controls.clear()
                if env.control_info['round_ended'] or env.control_info['reconnected']:
                    completed=bool(env.control_info['round_ended'] and not env.control_info['reconnected'])
                    stop='native_round_end' if completed else 'reconnected';break
            if not countdown:played+=max(0.,simulation_time(env)-before_s)
            if decisions%200==0:
                progress=dict(map=name,seed=seed,branch=kind,round=round_index,decisions=decisions,
                    points=points,time_left_s=env.time_left_s(),counts=dict(controller.counts),training=False)
                atomic_json(folder/'progress.json',progress);print(json.dumps(progress),flush=True)
        else:stop='decision_guard'
    score=env.last_round_score if completed else None
    atomic_json(folder/'final_context.json',dict(dynamics=env.msg.dynamics,raw=env.msg.obs.tolist(),completed=completed))
    command(env,'DYNAMICSRECORD off','dynamics_record')
    if recorder is not None:
        video=recorder.close();atomic_json(folder/'video.json',video)
        print(json.dumps(dict(video=video)),flush=True)
    archive(native,folder/'native.jsonl.gz');archive(journal,folder/'decisions.jsonl.gz')
    valid=bool(completed and initial==0 and duration>0 and duration-.256<=start_left<=duration+.01
               and score is not None and math.isfinite(score) and score>=0 and abs(points-score)<.01)
    final_game=env.msg.dynamics.get('game_context',{})
    implicit_keys=(final_game['automatic_oob_key_requests']-context['game_context']['automatic_oob_key_requests']) if final_game.get('available') else None
    inputs_valid=implicit_keys==0
    report=dict(map=name,seed=seed,branch=kind,round=round_index,completed=completed,score_valid=valid,
        actual_points=score,accumulated_points=points,initial_score=initial,round_seconds=duration,
        automatic_oob_key_requests=implicit_keys,declared_inputs_valid=inputs_valid,
        start_time_left_s=start_left,start_context=context,start_layout=opening,native_seed=native_seed,played_seconds=played,decisions=decisions,
        startup_neutral_decisions=startup_neutral_decisions,
        falls=falls,stop_reason=stop,counts=dict(controller.counts),fallback_reasons=dict(controller.fallback_reasons),
        pow_use_commands=dict(uses),recovery=monitor.stats(),physics_frame_ms=args.physics_frame_ms,decision_ms=64,
        checkpoint_sha256=checkpoint_hash,protected_checkpoint_unchanged=sha(args.checkpoint)==checkpoint_hash,
        fast_checkpoint_sha256=sha(args.fast_checkpoint) if kind=='fast_navigator' else None,
        fast_axis_mode=controller.nav.model.axis_mode if kind=='fast_navigator' else None,
        fast_decoder=controller.nav.decoder if kind=='fast_navigator' else None,
        compiled_sweep_enabled=hasattr(engine.mesh,'kernel'),query_cache_enabled=args.query_cache,
        clearance_cache_enabled=args.clearance_cache,
        geometry_routing=args.geometry_terrain.geometry_route_report if args.geometry_route else None,
        median_decision_s=float(np.median(latencies)) if latencies else None,
        p95_decision_s=float(np.percentile(latencies,95)) if latencies else None,
        max_decision_s=max(latencies,default=None),elapsed_wall_s=time.perf_counter()-started,
        native_raw_sha256=sha(native),owned_game_pid=proc.pid,policy_training=False,
        protocol='Complete original-duration Hunt; competitive off; legal OOB click and 8s no-progress rescue; no restores/grants/teleports during scored play.',
        comparison_contract='Experimental physics cadence with matching A2 branch/rules. Separate actual native starting worlds; supplied seeds do not certify exact pairing. This hybrid is not the legacy real_run controller or the archived first-fall benchmark.')
    atomic_json(folder/'report.json',report)
    if not valid:raise RuntimeError('Invalid full-round result: '+stop+' '+str(report['actual_points']))
    if not inputs_valid:raise RuntimeError('Implicit OOB key input outside declared controller: '+str(implicit_keys))
    print(json.dumps({k:report[k] for k in ('map','branch','actual_points','falls','counts','elapsed_wall_s')}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps',nargs='+',default=['KingOfTheMarble_Hunt','Sprawl_Hunt','Bowl_Hunt'])
    p.add_argument('--seeds',nargs='+',type=int,default=[15407,24462]);p.add_argument('--decisions',type=int,default=160)
    p.add_argument('--random-starts',action='store_true',help='Opt-in ordinary random Hunt opening instead of highest-value first spawn; audit actual layouts')
    p.add_argument('--distinct-from-pools',nargs='+',type=Path,default=[],help='Reject opening layouts repeated from these already completed randomized confirmation pools')
    p.add_argument('--start-seed-manifest',type=Path,help='Predeclared per-map native seeds and opening hashes selected by layout-only preflight')
    p.add_argument('--horizon',type=int,default=40);p.add_argument('--commit',type=int,default=4);p.add_argument('--port',type=int,default=9054)
    p.add_argument('--through-pickup-ticks',action='store_true',help='Experimental through-gem switch after actual native tick pickup sweeps')
    p.add_argument('--refine-candidates',type=int,default=0,help='Experimental bounded control perturbations only when ordinary search has no useful checked plan; 0 disables')
    p.add_argument('--physics-frame-ms',type=int,choices=[16,64],default=64,help='Native-verified physics cadence with unchanged64ms policy decisions;16ms experimental,64ms existing default')
    p.add_argument('--search-budget-s',type=float,default=0,help='Optional bound per planning iteration; stop before sending any partial candidate on expiry;0 leaves existing search unbounded')
    p.add_argument('--checked-recovery',action='store_true',help='Full rounds only: complete physical stopping backups before unchecked actor fallback')
    p.add_argument('--recheck-risky-plans',action='store_true',help='Recheck known failed/unchecked backups on retained plans and search for safer alternatives')
    p.add_argument('--edge-hits',dest='edge_hits',action='store_true',default=True,help='2026-10-20: aim at ledge lips to gain height toward a higher target (bounce physics); ON by default since 2026-10-21 05:30 (six positive ten-map pairs)')
    p.add_argument('--no-edge-hits',dest='edge_hits',action='store_false',help='matched control: the planner without the edge-hit family')
    p.add_argument('--no-edge-pops',dest='edge_pops',action='store_false',default=True,help='2026-11-04 matched control: the planner without the edge-pop family (search.EDGE_POPS)')
    p.add_argument('--no-spawn-value',dest='spawn_value',action='store_false',default=True,help='2026-11-04 matched control: the planner without the spawn value (spawn_value.SV_ON: the old end cost and tour target)')
    p.add_argument('--old-spawn-prices',dest='old_spawn_prices',action='store_true',default=False,help='2026-11-04 matched control: the prices before the spawn collection bake (PICKUP_RESEARCH_U 0, search.BUMP_COST_U 50, LEDGE_DROP_U 30)')
    p.add_argument('--lip-skill',dest='lip_skill',action='store_true',default=True,help='2026-11-03: the standalone edge-hit skill (tools/edge_skill, nav/marble_dynamics/lip_skill.py) offers checked lip-contact climbs; ON by default')
    p.add_argument('--no-lip-skill',dest='lip_skill',action='store_false',help='matched control: the planner without the lip skill')
    p.add_argument('--time-price',dest='time_price',action='store_true',default=False,help='2026-10-22 step 2a: plan time priced at gem_demo.TIME_PRICE_U_S (10 u/s): pickup delay, extended forecasts and ballistic projections (OFF by default since 19:15: tp1+tp2 equal-map 128.40 on vs 129.15 off)')
    p.add_argument('--no-time-price',dest='time_price',action='store_false',help='pickup delay at 4 u/s, ballistic time at 8 u/s, extensions free (the default)')
    p.add_argument('--cluster-penalties',dest='cluster_penalties',action='store_true',default=True,help='2026-10-23 (operator): plan cost for side impacts (pad sides, walls), a drop off the level of the next gem after a pickup, and a Super Speed spent on one gem in a cluster (search.BUMP_COST_U, LEDGE_DROP_U, SS_ONE_GEM_U; default ON)')
    p.add_argument('--no-cluster-penalties',dest='cluster_penalties',action='store_false',help='the matched control: no cluster penalties (the counts are still logged)')
    p.add_argument('--ss-ride',dest='ss_ride',action='store_true',default=False,help='search.SS_RIDE (2026-10-24, OFF by default since 22:58: slower in sim_ssA): riding Super Speed plans, no use margin and no 18 u/s end limit while a Super Speed is held')
    p.add_argument('--no-ss-ride',dest='ss_ride',action='store_false',help='the matched control (the default)')
    p.add_argument('--spawn-order',dest='spawn_order',action='store_true',default=False,help='2026-10-24: the whole-spawn gem order (reliability_eval.SPAWN_ORDER, nav/marble_dynamics/spawn_order.py)')
    p.add_argument('--no-spawn-order',dest='spawn_order',action='store_false',help='the matched control (the default)')
    p.add_argument('--gap-routes',dest='gap_routes',action='store_true',default=True,help='crossings.GAP_ROUTES (2026-10-25): routes may cross gaps with a running jump or a jump + Blast (nav/marble_dynamics/gap_links.py); the first gap on the quickest route is staged as a crossing')
    p.add_argument('--no-gap-routes',dest='gap_routes',action='store_false',help='the matched control: walking routes and the one narrowest gap per pair of walking components')
    p.add_argument('--climb-skill',dest='climb_skill',action='store_true',default=True,help='climbs.CLIMB_SKILL (2026-10-25, operator): a goal on a higher place is climbed to: jump + Blast from a spot with nothing overhead when the meter is high enough, else a wall hit + jump + Blast with the run timed to the meter')
    p.add_argument('--no-climb-skill',dest='climb_skill',action='store_false',help='the matched control')
    p.add_argument('--route-map',dest='route_map',action='store_true',default=True,help='2026-10-25 (operator): climb edges in the route graph (geometry_route.CLIMB_EDGES, crossings.ROUTE_CLIMBS) and route lookups on the marble\'s own floor (terrain.ROUTE_LEVEL_TOL_U)')
    p.add_argument('--no-route-map',dest='route_map',action='store_false',help='the matched control')
    p.add_argument('--pow-launch',dest='pow_launch',action='store_true',default=True,help='2026-10-25 night (operator approved): take-off powerup launches (search.POW_LAUNCH: the use with or just before the jump, aimed launches leading for the carried speed and steering the landing onto the gem)')
    p.add_argument('--no-pow-launch',dest='pow_launch',action='store_false',help='the matched control')
    p.add_argument('--powerup-through',action='store_true',default=True,help='Keep speed through an on-route powerup toward its gem (default ON)')
    p.add_argument('--no-powerup-through',dest='powerup_through',action='store_false',help='Matched control: treat the fetched powerup as the stopping target')
    p.add_argument('--land-short',action='store_true',help='Search additional compiled short-landing launch options')
    p.add_argument('--roll-launches',action='store_true',help='Search aimed Super Speed launches without a jump')
    p.add_argument('--launch-completion',action='store_true',help='Follow launch feedback through landing and roll-in (search.LAUNCH_COMPLETE, ON by default since 2026-10-27)')
    p.add_argument('--no-launch-completion',action='store_true',help='Planner: control arm without launch completion (search.LAUNCH_COMPLETE)')
    p.add_argument('--fast-supported',action='store_true',help='Judge fast supported motion using its braking continuation')
    p.add_argument('--roll-real',action='store_true',help='2026-10-26 night (under test, default off): gap run-ups and reachable speeds from the measured roll-up, 11 u/s^2 to 9 u/s then 5 (gap_links.ROLL_REAL), not ROLL_ACC 14')
    p.add_argument('--no-gap-staging-give-up',action='store_true',help='Planner: control arm without the run-up give-up (crossings.GAP_STAGING_GIVE_UP, ON since 2026-10-27)')
    p.add_argument('--gap-staging-give-up',action='store_true',help='2026-10-26 night (ON by default since 2026-10-27): a gap route whose cross-phase search finds no landing plan for crossings.GAP_STAGING_FAILS decisions with the marble at its run-up point is dropped for a while and the gem staged again without it (crossings.GAP_STAGING_GIVE_UP)')
    p.add_argument('--sj-use-gain',dest='sj_use_gain',action='store_true',default=None,help='Planner: the Super Jump completion-time guard on (search.SJ_USE_GAIN)')
    p.add_argument('--no-sj-use-gain',dest='sj_use_gain',action='store_false',help='Planner: the Super Jump completion-time guard off (search.SJ_USE_GAIN)')
    p.add_argument('--no-stall-still',action='store_true',help='Planner: control arm without the still-stall detour ban (STALL_STILL_S = 0)')
    p.add_argument('--stall-still',action='store_true',help='2026-10-27 (under test, default off): an opportunistic detour powerup leaves the detour list when the marble stays still 1.5 s heading for it, or any stall happens during the detour; the gem stays the target (STALL_STILL_S)')
    p.add_argument('--detour-by-time',action='store_true',help='2026-10-27 (under test, default off): the opportunistic powerup detour credits a Super Speed with the time a take-off launch could save on the rest of the leg (DETOUR_BY_TIME)')
    p.add_argument('--late-pad-jumps',dest='late_pad_jumps',action='store_true',default=True,help='search.LATE_PAD_JUMPS (2026-10-25): the late jump times (replies 6-24, no Blast variants) also toward a gem on a raised pad within 8 u when the marble is not on that pad')
    p.add_argument('--no-late-pad-jumps',dest='late_pad_jumps',action='store_false',help='the matched control')
    p.add_argument('--tl-jump-follow',dest='tl_jump_follow',action='store_true',default=True,help='search.TL_JUMP_FOLLOW (2026-10-25): the two-level follow-ups also jump (direct, replies 2 / 6 / 10 / 14) toward a raised or pad next gem')
    p.add_argument('--no-tl-jump-follow',dest='tl_jump_follow',action='store_false',help='the matched control')
    p.add_argument('--slow-corners',dest='slow_corners',action='store_true',default=True,help='search.CORNER_SLOW (2026-10-25): a second corner pair arriving at 0.6 x the corner speed (floor 1.5 u/s) before a sharp turn')
    p.add_argument('--no-slow-corners',dest='slow_corners',action='store_false',help='the matched control')
    p.add_argument('--time-cost',dest='time_cost',action='store_true',default=False,help='gem_demo.TIME_COST (2026-10-24, OFF by default since 22:58: slower in sim_ssA): every plan priced in seconds via time_to_go')
    p.add_argument('--no-time-cost',dest='time_cost',action='store_false',help='the matched control (the default)')
    p.add_argument('--resource-cap',dest='resource_cap',action='store_true',default=True,help='2026-10-22: powerup fetches only within RESOURCE_FETCH_MAX_U and no farther than the gem (default ON)')
    p.add_argument('--no-resource-cap',dest='resource_cap',action='store_false',help='the matched control: fetch any helpful powerup whatever the distance (the behaviour before 2026-10-22)')
    p.add_argument('--pad-hops',dest='pad_hops',action='store_true',default=False,help='2026-10-21: spawn plans (chain plans through 3-4 spawn gems, pad hops, Blast gate; nav/marble_dynamics/spawn_plans.py). OFF by default 18:20: three ten-map pairs -4.4 / -2.0 / -6.9 a round while the six-pickup replays were 13-17 percent faster; under work')
    p.add_argument('--no-pad-hops',dest='pad_hops',action='store_false',help='the matched control (the default since 18:20)')
    p.add_argument('--through-detour-credit',action='store_true',help='2026-10-21: the through credit on straight-line progress when the walk leg to the next gem detours around a pad (> 2 x straight + 1 u); OFF by default (credit1 pair: 127.7 vs 130.6 on)')
    p.add_argument('--legacy-through-credit',action='store_true',help='no-op (the legacy credit is the default since 23:10)')
    p.add_argument('--pad-arrival',dest='pad_arrival',action='store_true',default=True,help='(default ON since 2026-10-23 with the cluster penalties) 2026-10-21: through_hop arrival speed before a pad gem, hop candidates at a pad gem, second-gem credit before a pad; OFF by default (credit1 pair)')
    p.add_argument('--no-pad-arrival',dest='pad_arrival',action='store_false',help='2026-10-21: matched control without the pad-arrival rules (through_hop arrival speed, hop candidates at a pad gem, second-gem credit before a pad)')
    p.add_argument('--no-wall-rebounds',dest='wall_rebounds',action='store_false',default=True,help='2026-10-21: matched control without the wall-rebound candidates (edge_hits.wall_candidates)')
    p.add_argument('--pickup-stop',action='store_true',help='2026-10-20: re-forecast a rejected pickup plan as collect-then-brake (edge gems)')
    p.add_argument('--mega-proposals',action='store_true',help='2026-10-20: propose using a held Mega Marble; its forecasts use the measured script-event model')
    p.add_argument('--checked-recovery-replies',type=int,default=40)
    p.add_argument('--checked-recovery-budget-s',type=float,default=.2)
    p.add_argument('--actor-task-during-recovery',action='store_true',help='Opt-in: actor retains observed task and independent route during physical stopping backup')
    p.add_argument('--recovery-preserve-search-cooldown',action='store_true',help='Opt-in: retained recovery revalidates independently of the primary failed-search cooldown')
    p.add_argument('--recovery-reference',action='store_true',help='Full rounds: compare same combined controller with and without checked recovery')
    p.add_argument('--preflight-only',action='store_true',help='Engineering native preflight: full checked-recovery controller only, no comparison mean')
    p.add_argument('--reuse-plan',action='store_true',help='Revalidate safe useful remaining commands before a fresh full search')
    p.add_argument('--brake-continuation',type=int,default=0,help='Extend unambiguous unsupported futures by this many feedback braking replies')
    p.add_argument('--recovery-horizon',type=int,default=0,help='Only after no useful checked candidate, search once with this longer horizon')
    p.add_argument('--geometry-route',action='store_true',help='Planner only: wall/ceiling-filtered walking proposals; comparator retains original routing')
    p.add_argument('--resource-acquisition',action='store_true',help='After no useful gem plan, use explicit conditional inventory hypotheses to choose an actual visible powerup acquisition')
    p.add_argument('--preserve-resources',action='store_true',help='Among useful checked futures, prefer pickup then fewer modeled resource consumptions before route cost')
    p.add_argument('--recharge-continuation',action='store_true',help='After gem/resource search fails, predict a bounded brake/wait/recharge/Blast pickup and landing from real state')
    p.add_argument('--landing-search',action='store_true',help='After other checks fail, sample general controls and whole-map support points; preserve/revalidate a selected landing after actual gem collection')
    p.add_argument('--proposal-seed',type=int,default=997);p.add_argument('--proposal-samples',type=int,default=40)
    p.add_argument('--query-cache',action='store_true',help='Bounded exact static AABB cache; every result retains original six comparisons')
    p.add_argument('--clearance-cache',action='store_true',help='Memoize exact repeated static walking-clearance endpoints/direction/radius')
    p.add_argument('--global-goals',action='store_true',help='After nearest-five goals fail, check every other currently visible native gem with the same physical search')
    p.add_argument('--sweep-dll',type=Path,help='Explicit independently validated strict-math analytical sweep DLL; otherwise original Python geometry')
    p.add_argument('--short-horizons',nargs='+',type=int,default=[],help='After all longer continuations fail, check smaller useful supported plans with every original physics/ambiguity gate')
    p.add_argument('--terminal-stop-replies',type=int,default=0,help='Require and retain a verified ordinary braking backup after each nominally supported candidate; default disabled')
    p.add_argument('--terminal-stop-scope',choices=['pickup','all'],default='pickup',help='Check target-pickup futures and post-pickup landings, or every progress future (more conservative)')
    p.add_argument('--checkpoint',type=Path,default=ML/'models/nav/real_maps_20261010_A2/nav_latest.pth')
    p.add_argument('--fast-checkpoint',type=Path,help='Opt-in full-map learned navigator; compare with geometry-routed A2, no expensive action search')
    p.add_argument('--fast-only',action='store_true',help='Engineering single-controller smoke test, not comparative evidence')
    p.add_argument('--fixture-data',type=Path,help='Reuse archived map/seed/fixture.json starting worlds for exact development regressions; never label these fresh validation')
    p.add_argument('--full-round',action='store_true',help='Separate continuous original-duration assisted hybrid/A2 evaluation; never first-fall scoring')
    p.add_argument('--navigator-first',action='store_true',help='Continuous search: physically check the frozen learned proposal before hand-built controls; acceptance gates unchanged')
    p.add_argument('--geometry-reference',action='store_true',help='Full rounds: add frozen A2 with geometry routing and no physical search; cyclic branch order across maps')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--round-wall-limit-s',type=float,default=1200.)
    p.add_argument('--fallback-cooldown',type=int,default=32,help='Real decisions between failed full searches; fallback is explicitly counted')
    p.add_argument('--output',type=Path,default=ML/'dynamics_reports/reliability_20261012')
    p.add_argument('--workers',type=int,default=1,help='Parallel native branches; maximum8 total games')
    p.add_argument('--cache-dir',type=Path,help='Fingerprint-bound persistent static graph/query/encoding cache')
    p.add_argument('--only-branch',choices=['fast_navigator','geometry_navigator','physics_plan','frozen_navigator','physics_plan_reference'])
    p.add_argument('--map-index-offset',type=int,default=0)
    p.add_argument('--prepared-parent',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--landing-continuation',type=int,default=0,help='Planner: a candidate that ends airborne is continued with ordinary route following for up to this many replies and scored at its landing instead of being rejected; 0 keeps the original rejection')
    p.add_argument('--pickup-landing-continuation',type=int,default=0,help='Planner: only a candidate whose forecast already collects the gem but is still airborne at the horizon is continued for up to this many replies and scored at its landing; 0 keeps the original rejection')
    p.add_argument('--ballistic-reserve-s',type=float,default=0.,help='Planner: stop forecasting new candidates this many seconds before the search deadline so the ballistic landing projections of the candidates already forecast still run')
    p.add_argument('--safe-fallback',action='store_true',help='Planner: when a search finds nothing, brake instead of using the local actor if the free roll along the current velocity leaves the floor within ~1 s')
    p.add_argument('--ballistic-landing',action='store_true',help='Planner (operator-approved 10-14): a candidate still airborne at the horizon is continued with NO input (coarse parabola filter, exact engine projection for the best few) and judged at its settled landing; the sent plan is that prefix plus the no-input tail')
    p.add_argument('--opportunistic-powerups',type=float,default=4.,help='Planner (default 4 since 2026-10-17 v58, adopted; v53 tried 8): while holding no powerup, pick up a visible one whose walking detour on the way to the current gem is at most this many units (0 = off)')
    p.add_argument('--checked-powerup-detours',action='store_true',help='Optional powerups need a connected pickup-floor route or a checked pickup; try up to three eligible items')
    p.add_argument('--component-crossing',action='store_true',help='Planner: a gem on another walking component is pursued via the narrowest gap between the components (route to the launch cell, then jump to the landing cell with landing-continued candidates); general, no map rules')
    p.add_argument('--blast-value-u',type=float,default=10.,help='Planner: a candidate that fires the Blast is charged meter * this many route units (opportunity cost of the emptied meter); 0 = free Blast (pre-2026-10-14 22:30 behaviour)')
    p.add_argument('--stall-rule-s',type=float,default=5.,help='Planner: seconds without >= 1 u of route progress toward the current gem before the inventory hypotheses are asked for a powerup that makes it reachable (fetch it) or the gem is dropped for --stall-skip-s; 0 = off (pre-v20)')
    p.add_argument('--stall-cluster-u',type=float,default=6.,help='Planner: gems within this distance of a stalled gem count as the same target for the stall timer and the skip (0 = per gem)')
    p.add_argument('--stall-rise-u',type=float,default=1.5,help='Planner: the stall rule applies only when the gem is at least this far above the marble (0 = any stalled gem)')
    p.add_argument('--stall-budget-s',type=float,default=6.,help='Planner: wall-clock budget for the one powerup-fetch search that a stall triggers (0 = the ordinary search budget)')
    p.add_argument('--stall-skip-s',type=float,default=20.,help='Planner: how long a stalled, unhelpable gem stays dropped')
    p.add_argument('--end-velocity-weight',type=float,default=.12,help='Planner: cost per u/s of a candidate end speed (negative = credit; +0.12 = pre-v17 penalty)')
    p.add_argument('--waypoint-brake-law',action='store_true',help='Planner: restore the pre-v16 stopping law (brake for the next waypoint and to a stop at the gem); default = brake on the remaining route length with a %.0f u/s floor'%6.)
    p.add_argument('--brake-decel',type=float,default=7.,help='Planner proposals: deceleration (u/s^2) assumed by the stopping law target_speed = sqrt(2*decel*distance)')
    p.add_argument('--speed-cap',type=float,default=11.,help='Planner proposals: top target speed (u/s); 13.5 = v26 and 2026-10-22 step C (both tied in game)')
    p.add_argument('--travel-top',type=float,default=None,help='2026-10-22 step C: top target speed on long legs (search.TRAVEL_TOP, default 13.5; 16 with --speed-cap 13.5 tied in game)')
    p.add_argument('--legacy-fast-proposals',action='store_true',help='Diagnostic control: reproduce the previous compiled fast candidates as normal-speed duplicates')
    p.add_argument('--throttle-gain',type=float,default=4.,help='Planner proposals: commanded acceleration (u/s^2) per unit of stick; 12 = pre-v23')
    p.add_argument('--throttle-cap',type=float,default=1.,help='Planner proposals: stick ceiling; 0.85 = pre-v23')
    p.add_argument('--no-safe-hold',action='store_true',help='Planner: pre-v22 fallback (the unchecked actor drives whenever no useful plan is found)')
    p.add_argument('--stall-raised-only',action='store_true',help='Planner: pre-v22 stall rule (timer only for gems at least --stall-rise-u above the marble)')
    p.add_argument('--no-braking-backup',action='store_true',help='Planner: pre-v22 selection (no braking-backup check of the chosen plan after its horizon)')
    p.add_argument('--corner-proposals',action='store_true',help='Planner v38 (under test): through proposals that slow to the turn speed at the gem')
    p.add_argument('--raised-blast-first',action='store_true',help='Planner v39 (under test): Blast families first below a nearby raised gem')
    p.add_argument('--pickup-research',type=float,default=0.,help='2026-10-28 (under test, default 0 = off): a kept pickup plan is searched again every decision; a plan for the same gem that collects it and costs this many u less replaces it (PICKUP_RESEARCH_U)')
    p.add_argument('--direct-lead',action='store_true',help='2026-10-28 (under test, default off): the direct_use_* Super Speed kicks lead for the speed already carried, so a running marble can kick into a sharp turn (search.DIRECT_LEAD)')
    p.add_argument('--no-hold-research',action='store_true',help='Planner: control arm without HOLD_RESEARCH (a safe hold runs unsearched)')
    p.add_argument('--order-route-copy',action='store_true',help='2026-10-29 (under test, default off): order_choice searches alternative first targets on a private copy of the route (ORDER_ROUTE_COPY)')
    p.add_argument('--no-query-route-copy',action='store_true',help='Planner: control arm without QUERY_ROUTE_COPY (detour queries on the shared route)')
    p.add_argument('--query-route-copy',action='store_true',help='2026-10-29 (under test, default off): the powerup detour queries and searches use a private copy of the route; a selected detour commits the shared one (QUERY_ROUTE_COPY)')
    p.add_argument('--stall-ground',action='store_true',help='2026-10-29 (under test, default off): the stall rule counts route progress only on the ground (STALL_GROUND_MS 50)')
    p.add_argument('--hold-wide',action='store_true',help='2026-10-29 (under test, default off): after a search overrun the best gate-checked plan is taken even when the actor is safe, if it collects or makes route progress (HOLD_WIDE)')
    p.add_argument('--hold-research',action='store_true',help='2026-10-28 (under test, default off): a safe hold is searched again every decision and any useful plan replaces it; an overrun keeps the hold (HOLD_RESEARCH)')
    p.add_argument('--keep-plan',action='store_true',help='Planner (under test): after a pickup, the running plan remainder replaces the A2 fallback while searches find nothing useful')
    p.add_argument('--open-top',action='store_true',help='Planner (v36, under test): top target speed 13.5 u/s far from drops (11 within 4 u, linear to 8 u)')
    p.add_argument('--no-through-gem',action='store_true',help='Planner: pre-v22 scoring (a pickup plan is scored by its end distance from the collected gem) and no through proposals')
    p.add_argument('--pickup-min-speed',type=float,default=6.,help='Planner: floor on the target speed when driving at a gem (u/s); 0 = stop at the gem')
    p.add_argument('--blast-floor-u',type=float,default=0.,help='Planner: fixed charge (route units) for any candidate that fires the Blast, on top of meter * --blast-value-u; 0 = none (v12/v13 behaviour)')
    p.add_argument('--detour-blast-ratio',type=float,default=1.5,help='Planner: when the walking route is at least this many times the straight-line distance to the gem and the Blast meter is charged, forecast the Blast+jump families first; 0 = never')
    p.add_argument('--climb-crossings',action='store_true',help='Planner (with --component-crossing): also stage climbs onto higher levels (strong components, Blast charge phase, far-side landing rule); v8-v10 of 2026-10-14, lost points on Concentric/Cube, default off')
    p.add_argument('--use-margin-s',type=float,default=0.,help='Planner: nominal rolling-cost margin for powerup use (8 u/s). Super Jump must additionally save this many forecast seconds to the target, or target plus next visible gem when non-use completes both. Without a forecasted non-use pickup keep the cost-margin rule; 0 disables the margins')
    p.add_argument('--use-first',action='store_true',help='Planner: when holding a powerup, forecast its use candidates right after the two route candidates so the search deadline cannot starve them')
    p.add_argument('--use-horizon',type=int,default=0,help='Planner: powerup-use candidates (Super Jump, Super Speed, Bounce, Absorber) are forecast over at least this many replies so the effect is judged over its duration; Helicopter keeps 96; 0 keeps the ordinary horizon')
    p.add_argument('--interleave-candidates',action='store_true',help='Planner: evaluate candidate families round-robin (drive, jump, blast, powerup, steering) so a search deadline does not starve the later families; acceptance gates unchanged')
    p.add_argument('--record-video',type=Path,default=None,help='Operator viewing: film the real round to this MP4 (one frame per 64 ms decision, plays at 1x; implies --watch without real-time pacing; keep the window uncovered)')
    p.add_argument('--watch',action='store_true',help='Operator viewing only: visible game window with the free camera (-aifreecam), every frame drawn, replies paced to real time; one worker, not comparison evidence')
    p.add_argument('--connected-mode',choices=('off','retain','score','refine','order'),default=None,
                   help='Experimental connected-pickup planning; disabled by default')
    p.add_argument('--connected-research-handoff',action='store_true',default=None,
                   help='Experimental: compare a checked pickup continuation through ordinary plan re-search')
    a=p.parse_args()
    from nav.marble_dynamics import connected
    connected.configure(a)
    if getattr(a,'record_video',None):a.watch=True   # the window must be visible and drawn every frame
    if not 1<=a.workers<=8:p.error('Workers must be1?8')
    if a.workers>1 and not a.full_round:p.error('Parallel workers require full rounds')
    if a.cache_dir and not (a.sweep_dll and a.query_cache and a.geometry_route):p.error('Persistent caches require compiled/query/geometry routing')
    if a.only_branch and not a.full_round:p.error('Branch restriction requires full rounds')
    if a.checked_recovery and not a.full_round:raise ValueError('Checked recovery requires natural full-round evaluation')
    if (a.actor_task_during_recovery or a.recovery_preserve_search_cooldown) and not a.checked_recovery:
        raise ValueError('Recovery task/cooldown variants require checked recovery')
    if a.preflight_only and (not a.full_round or not a.checked_recovery or a.recovery_reference or a.geometry_reference):raise ValueError('Preflight-only requires full checked-recovery rounds without comparison flags')
    if a.recovery_reference and (not a.checked_recovery or not a.full_round or a.geometry_reference):raise ValueError('Recovery reference requires checked recovery/full rounds, without geometry reference')
    if a.checked_recovery_replies<4 or a.checked_recovery_budget_s<=0:raise ValueError('Positive complete recovery limits required')
    if a.brake_continuation<0 or a.recovery_horizon<0 or a.proposal_samples<1:p.error('Continuation/recovery lengths must be nonnegative; proposal count must be positive')
    if a.clearance_cache and not a.geometry_route:p.error('--clearance-cache requires --geometry-route')
    if any(h<4 or h>=a.horizon for h in a.short_horizons):p.error('Short horizons must be at least4 and below the primary horizon')
    if a.terminal_stop_replies and a.terminal_stop_replies<4:p.error('Terminal stopping check must be disabled or at least4 replies')
    if a.search_budget_s<0 or not math.isfinite(a.search_budget_s):p.error('Search budget must be finite and nonnegative')
    if not 0<=a.refine_candidates<=12:p.error('Refinement count must be between 0 and 12')
    if a.full_round and a.fixture_data:p.error('Full rounds use natural native starts, never archived restores')
    if a.random_starts and not a.full_round:p.error('Randomized opening requires full rounds')
    if a.distinct_from_pools and not a.random_starts:p.error('Distinct-opening checks require --random-starts')
    if a.start_seed_manifest and not a.random_starts:p.error('Opening seed manifest requires --random-starts')
    a.start_seeds=json.loads(a.start_seed_manifest.read_text())['maps'] if a.start_seed_manifest else {}
    if a.start_seed_manifest and any(name not in a.start_seeds for name in a.maps):p.error('Opening seed manifest does not cover every map')
    if a.navigator_first and not a.full_round:p.error('--navigator-first applies only to continuous rounds')
    if a.geometry_reference and not (a.full_round and a.geometry_route):p.error('--geometry-reference requires --full-round --geometry-route')
    if a.fast_checkpoint and not (a.full_round and a.geometry_route):p.error('--fast-checkpoint requires full rounds and geometry routing')
    if a.fast_only and not a.fast_checkpoint:p.error('--fast-only requires a fast checkpoint')
    if a.rounds<1 or a.round_wall_limit_s<=0 or a.fallback_cooldown<0:p.error('Invalid full-round bounds')
    a.output.mkdir(parents=True,exist_ok=False);fingerprint=sha(a.checkpoint);results=[]
    sources={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
    if a.start_seed_manifest:sources[str(a.start_seed_manifest)]=sha(a.start_seed_manifest)
    if a.fast_checkpoint:
        a.fast_checkpoint=a.fast_checkpoint.resolve()
        sources[str(a.fast_checkpoint)]=sha(a.fast_checkpoint)
    for name in a.maps:
        for path in (TerrainMap.resolve(name),ML/'collision_maps'/(name+'.npz'),ML/'collision_maps'/(name+'.json')):
            sources[str(path)]=sha(path)
    # Capture imported actor/bridge/recovery modules as well as dynamics code.
    sources.update({str(p):sha(p) for p in (ML/'nav').glob('*.py')})
    for path in (ML.parent/'Marble Blast Platinum/platinum/client/scripts/ai/mlAgent.cs',
                 ML.parent/'Marble Blast Platinum/platinum/client/scripts/physics.cs',
                 ML.parent/'Marble Blast Platinum/platinum/server/scripts/game.cs',
                 ML.parent/'Marble Blast Platinum/platinum/client/scripts/ai/trainingReplay.cs',
                 ML.parent/'Marble Blast Platinum/platinum/server/scripts/modes/hunt.cs',
                 ML.parent/'Marble Blast Platinum/platinum/server/scripts/huntGems.cs',
                 ML.parent/'Marble Blast Platinum/marbleblast_geometry_probe.exe',Path(__file__).with_name('engine_dynamics.inc'),
                 ML/'nav/routing.py',ML/'nav/terrain.py',ML/'nav/collision/mesh.py'):
        sources[str(path)]=sha(path)
    sources[str(ML/'nav/source_archive.py')]=sha(ML/'nav/source_archive.py')
    if a.sweep_dll:
        for path in (a.sweep_dll,ML/'nav/collision/experimental_sweep.py',ML/'nav/collision/sweep_kernel.cpp',ML/'nav/collision/build_sweep_kernel.ps1'):
            sources[str(path)]=sha(path)
        dest=a.output/'external_artifacts'/a.sweep_dll.name;dest.parent.mkdir();dest.write_bytes(a.sweep_dll.read_bytes())
    if NATIVE_FORECAST:
        from nav.native.marble_sim import DEFAULT_DLL as _native_dll
        for path in sorted((ML/'nav/native').glob('*.py'))+[ML/'nav/native/marble_sim.cpp',ML/'nav/native/controllers.inc',
                                                            ML/'nav/native/build.ps1',Path(_native_dll)]:
            sources[str(path)]=sha(path)
        dest=a.output/'external_artifacts'/'marble_sim.dll';dest.parent.mkdir(exist_ok=True);dest.write_bytes(Path(_native_dll).read_bytes())
    # Preserve executable Python/script source alongside hashes so later edits
    # cannot erase the exact implementation that produced this batch.
    if a.prepared_parent:
        parent=json.loads((a.prepared_parent/'prepared.json').read_text())
        if any(parent['source_hashes'].get(source)!=digest for source,digest in sources.items()):
            raise ValueError('Parallel child inputs differ from parent declaration')
        os.link(str(a.prepared_parent/'source_snapshot.zip'),str(a.output/'source_snapshot.zip'))
    else:
        snapshot_sources(a.output,[Path(source) for source in sources
            if Path(source).suffix.lower() in ('.py','.cs','.inc','.cpp','.ps1')])
    atomic_json(a.output/'prepared.json',dict(maps=a.maps,seeds=a.seeds,random_starts=a.random_starts,start_seed_manifest=str(a.start_seed_manifest) if a.start_seed_manifest else None,distinct_from_pools=list(map(str,a.distinct_from_pools)),parallel_workers=a.workers,cache_dir=str(a.cache_dir) if a.cache_dir else None,only_branch=a.only_branch,decisions=a.decisions,horizon=a.horizon,commit=a.commit,reuse_plan=a.reuse_plan,brake_continuation=a.brake_continuation,recovery_horizon=a.recovery_horizon,geometry_route=a.geometry_route,resource_acquisition=a.resource_acquisition,preserve_resources=a.preserve_resources,recharge_continuation=a.recharge_continuation,landing_search=a.landing_search,proposal_seed=a.proposal_seed,proposal_samples=a.proposal_samples,regular_blast_prediction=True,regular_blast_proposals=True,
                checkpoint=str(a.checkpoint),checkpoint_sha256=fingerprint,source_hashes=sources,fixture_data=str(a.fixture_data) if a.fixture_data else None,special_blast_prediction=True,
                through_pickup_ticks=a.through_pickup_ticks,refine_candidates=a.refine_candidates,refine_failure_only=True,legacy_fast_proposals=a.legacy_fast_proposals,
                query_cache=a.query_cache,clearance_cache=a.clearance_cache,global_goals=a.global_goals,
                sweep_dll=str(a.sweep_dll) if a.sweep_dll else None,
                short_horizons=a.short_horizons,
                terminal_stop_replies=a.terminal_stop_replies,
                terminal_stop_scope=a.terminal_stop_scope,
                physics_frame_ms=a.physics_frame_ms,decision_ms=64,
                search_budget_s=a.search_budget_s,
                recheck_risky_plans=a.recheck_risky_plans,mega_proposals=a.mega_proposals,pickup_stop=a.pickup_stop,edge_hits=a.edge_hits,wall_rebounds=a.wall_rebounds,
                checked_recovery=a.checked_recovery,checked_recovery_replies=a.checked_recovery_replies,
                checked_recovery_budget_s=a.checked_recovery_budget_s,recovery_reference=a.recovery_reference,
                actor_task_during_recovery=a.actor_task_during_recovery,
                recovery_preserve_search_cooldown=a.recovery_preserve_search_cooldown,
                preflight_only=a.preflight_only,
                full_round=a.full_round,rounds=a.rounds,round_wall_limit_s=a.round_wall_limit_s,
                completed_candidates_on_deadline=a.full_round,
                navigator_first=a.navigator_first,
                geometry_reference=a.geometry_reference,
                fast_checkpoint=str(a.fast_checkpoint) if a.fast_checkpoint else None,
                fast_only=a.fast_only,
                continuous_branch_order='fast_navigator only (engineering smoke)' if a.fast_only else 'Alternating fast_navigator/geometry_navigator, offset(seed+map_index)%2' if a.fast_checkpoint else 'physics_plan only (engineering preflight)' if a.preflight_only else 'Alternating physics_plan/physics_plan_reference, offset(seed+map_index)%2' if a.recovery_reference else 'Cyclic physics_plan/geometry_navigator/frozen_navigator, offset(seed+map_index)%3' if a.geometry_reference else 'physics_plan/frozen_navigator',
                rescue_progress_contract='real gem/resource destination; per-target credited-distance anchors; recovery/landing subgoals earn no credit',
                rescue_refusal_contract='Skip explicitly unavailable quick respawn; reset actor only after acceptance; 1ns tolerance at the 8s native-clock threshold',
                fallback_cooldown=a.fallback_cooldown,
                selection='Reused archived starting worlds: development regression' if a.fixture_data else 'Predeclared fresh-seed validation on familiar geometry; no outcome-based fixture selection',training=False))
    if a.workers>1:
        from nav.marble_dynamics.scaling_loop import parallel_pool
        parallel_pool(a,sys.argv[1:])
        changed=[source for source,digest in sources.items() if sha(source)!=digest]
        atomic_json(a.output/'input_integrity.json',dict(passed=not changed,changed=changed,source_count=len(sources)))
        if changed:raise ValueError('Parallel pool input mutation')
        if a.random_starts:
            starts=audit_start_layouts(json.loads((a.output/'summary.json').read_text())['branches'],a.distinct_from_pools)
            atomic_json(a.output/'start_layout_audit.json',starts)
            if not starts['passed']:raise ValueError('Randomized opening audit failed: '+str(starts['failures']))
        return
    # Warm/load the immutable policy before connecting an owned game.
    for map_index,name in enumerate(a.maps):
        if a.cache_dir:
            from nav.marble_dynamics.static_cache import cached_terrain,cached_walking,load_queries,save_queries,save_clearance
            terrain=cached_terrain(TerrainMap.resolve(name),a.cache_dir)
        else:terrain=TerrainGrid(TerrainMap.resolve(name))
        path=ML/'collision_maps'/(name+'.npz')
        mesh=(CachedCompiledSweepMap if a.query_cache else CompiledSweepMap)(path,a.sweep_dll) if a.sweep_dll else (CachedCollisionMap if a.query_cache else CollisionMap)(path)
        if a.cache_dir:load_queries(mesh,a.sweep_dll,a.cache_dir)
        engine=GeneralPhysics(mesh)
        if NATIVE_FORECAST:
            from nav.native import attach
            attach(engine)
        engine.bridge_physics_ms=a.physics_frame_ms
        engine.terminal_stop_replies=a.terminal_stop_replies
        engine.terminal_stop_scope=a.terminal_stop_scope
        engine.landing_replies=getattr(a,'landing_continuation',0)
        engine.pickup_landing_replies=getattr(a,'pickup_landing_continuation',0)
        engine.use_horizon=getattr(a,'use_horizon',0)
        engine.use_first=getattr(a,'use_first',False)
        engine.blast_value_u=float(getattr(a,'blast_value_u',10.))
        engine.blast_floor_u=float(getattr(a,'blast_floor_u',0.))
        import nav.marble_dynamics.gem_demo as _gem_demo
        _gem_demo.END_VELOCITY_WEIGHT=float(getattr(a,'end_velocity_weight',.12))
        _gem_demo.THROTTLE_GAIN=float(getattr(a,'throttle_gain',4.));_gem_demo.THROTTLE_CAP=float(getattr(a,'throttle_cap',1.))
        _gem_demo.BRAKE_DECEL=float(getattr(a,'brake_decel',7.))
        _gem_demo.TARGET_SPEED_CAP=float(getattr(a,'speed_cap',11.))
        if getattr(a,'travel_top',None) is not None:
            import nav.marble_dynamics.search as _search_mod;_search_mod.TRAVEL_TOP=float(a.travel_top)
        import nav.marble_dynamics.search as _search
        _search.ROUTE_SPEED_LAW=not getattr(a,'waypoint_brake_law',False)
        _search.PICKUP_MIN_SPEED=float(getattr(a,'pickup_min_speed',6.))
        _search.FAST_PROPOSALS=not getattr(a,'legacy_fast_proposals',False)
        _search.THROUGH_GEM=not getattr(a,'no_through_gem',False)
        _search.THROUGH_BOX=bool(getattr(a,'through_pickup_ticks',False))
        _search.REFINE_CANDIDATES=int(getattr(a,'refine_candidates',0))
        _search.OPEN_TOP=13.5 if getattr(a,'open_top',False) else 0.
        _search.RAISED_BLAST_FIRST=bool(getattr(a,'raised_blast_first',False))
        _search.CORNER_PROPOSALS=CORNER_DEFAULT or bool(getattr(a,'corner_proposals',False))
        _search.BRAKING_BACKUP=not getattr(a,'no_braking_backup',False)
        engine.detour_blast_ratio=float(getattr(a,'detour_blast_ratio',1.5) or 0.) or math.inf
        engine.use_margin_s=float(getattr(a,'use_margin_s',0.) or 0.)
        engine.use_margin_u=engine.use_margin_s*float(getattr(engine,'ballistic_time_rate',8.) or 8.)
        engine.interleave_candidates=getattr(a,'interleave_candidates',False)
        engine.recheck_risky_plans=getattr(a,'recheck_risky_plans',False)
        engine.mega_enabled=getattr(a,'mega_proposals',False)
        engine.pickup_stop=getattr(a,'pickup_stop',False)
        engine.edge_hits=getattr(a,'edge_hits',False)
        import nav.marble_dynamics.search as _S_ep;_S_ep.EDGE_POPS=bool(getattr(a,'edge_pops',True))   # 2026-11-04 edge pops (matched control --no-edge-pops)
        import nav.marble_dynamics.spawn_value as _SV_f;_SV_f.SV_ON=bool(getattr(a,'spawn_value',True))   # 2026-11-04 spawn value (matched control --no-spawn-value)
        if getattr(a,'old_spawn_prices',False):_S_ep.BUMP_COST_U=50.;_S_ep.LEDGE_DROP_U=30.   # 2026-11-04 matched control --old-spawn-prices (PICKUP_RESEARCH_U below)
        engine.lip_skill=getattr(a,'lip_skill',True)
        engine.wall_rebounds=getattr(a,'wall_rebounds',True)
        engine.pad_hops=getattr(a,'pad_hops',False)
        engine.resource_cap=getattr(a,'resource_cap',True)
        from nav.marble_dynamics import search as _search_cp
        engine.cluster_penalties=getattr(a,'cluster_penalties',_search_cp.CLUSTER_PENALTIES)
        global SPAWN_ORDER;SPAWN_ORDER=bool(getattr(a,'spawn_order',SPAWN_ORDER));_search_cp.SS_RIDE=bool(getattr(a,'ss_ride',False));_gem_demo_mod.TIME_COST=bool(getattr(a,'time_cost',False))
        _search_cp.LATE_PAD_JUMPS=bool(getattr(a,'late_pad_jumps',_search_cp.LATE_PAD_JUMPS))
        from nav.marble_dynamics import crossings as _crossings_mod
        _crossings_mod.GAP_ROUTES=bool(getattr(a,'gap_routes',_crossings_mod.GAP_ROUTES))
        from nav.marble_dynamics import climbs as _climbs_mod
        _climbs_mod.CLIMB_SKILL=bool(getattr(a,'climb_skill',_climbs_mod.CLIMB_SKILL))
        if not getattr(a,'route_map',True):
            from nav.marble_dynamics.geometry_route import route_map_off;route_map_off()
        _search_cp.POW_LAUNCH=bool(getattr(a,'pow_launch',_search_cp.POW_LAUNCH))
        _search_cp.POWERUP_THROUGH=bool(getattr(a,'powerup_through',True))
        _search_cp.LAND_SHORT=bool(getattr(a,'land_short',False))
        _search_cp.POW_LAUNCH_ROLL=bool(getattr(a,'roll_launches',False))
        _search_cp.LAUNCH_COMPLETE=bool(getattr(a,'launch_completion',False) or _search_cp.LAUNCH_COMPLETE) and not getattr(a,'no_launch_completion',False)
        _search_cp.FAST_SUPPORTED=bool(getattr(a,'fast_supported',False))
        if getattr(a,'sj_use_gain',None) is not None:_search_cp.SJ_USE_GAIN=bool(a.sj_use_gain)
        _crossings_mod.GAP_STAGING_GIVE_UP=bool(getattr(a,'gap_staging_give_up',False) or _crossings_mod.GAP_STAGING_GIVE_UP)
        if getattr(a,'no_gap_staging_give_up',False):_crossings_mod.GAP_STAGING_GIVE_UP=False
        global DETOUR_BY_TIME;DETOUR_BY_TIME=bool(getattr(a,'detour_by_time',False) or DETOUR_BY_TIME)
        global STALL_STILL_S;STALL_STILL_S=1.5 if getattr(a,'stall_still',False) else STALL_STILL_S
        if getattr(a,'no_stall_still',False):STALL_STILL_S=0.
        _search_cp.DIRECT_LEAD=bool(getattr(a,'direct_lead',False) or _search_cp.DIRECT_LEAD)
        global HOLD_RESEARCH;HOLD_RESEARCH=bool(getattr(a,'hold_research',False) or HOLD_RESEARCH) and not getattr(a,'no_hold_research',False)
        global ORDER_ROUTE_COPY;ORDER_ROUTE_COPY=bool(getattr(a,'order_route_copy',False) or ORDER_ROUTE_COPY)
        global QUERY_ROUTE_COPY;QUERY_ROUTE_COPY=bool(getattr(a,'query_route_copy',False) or QUERY_ROUTE_COPY) and not getattr(a,'no_query_route_copy',False)
        global STALL_GROUND_MS;STALL_GROUND_MS=50. if getattr(a,'stall_ground',False) else STALL_GROUND_MS
        global HOLD_WIDE;HOLD_WIDE=bool(getattr(a,'hold_wide',False) or HOLD_WIDE)
        global PICKUP_RESEARCH_U;PICKUP_RESEARCH_U=float(getattr(a,'pickup_research',0.) or PICKUP_RESEARCH_U)
        if getattr(a,'old_spawn_prices',False):PICKUP_RESEARCH_U=0.   # 2026-11-04 matched control --old-spawn-prices
        from nav.marble_dynamics import gap_links as _gap_links_mod
        _gap_links_mod.ROLL_REAL=bool(getattr(a,'roll_real',False) or _gap_links_mod.ROLL_REAL)
        _search_cp.CORNER_SLOW=bool(getattr(a,'slow_corners',_search_cp.CORNER_SLOW))
        _search_cp.TL_JUMP_FOLLOW=bool(getattr(a,'tl_jump_follow',_search_cp.TL_JUMP_FOLLOW))
        engine.time_price=getattr(a,'time_price',False);_gem_demo_mod.set_time_price(engine.time_price)
        if engine.time_price:engine.ballistic_time_rate=_gem_demo_mod.TIME_PRICE_U_S
        engine.pad_arrival=getattr(a,'pad_arrival',True)
        _gem_demo.THROUGH_DETOUR_FIX=bool(getattr(a,'through_detour_credit',False))
        if a.geometry_route:
            a.geometry_terrain=cached_walking(terrain,mesh,a.sweep_dll,a.cache_dir,memo=a.clearance_cache) if a.cache_dir else walking_terrain(terrain,engine.mesh)
            if a.clearance_cache and not a.cache_dir:a.geometry_terrain.ground_clearance=MemoGroundClearance(a.geometry_terrain.ground_clearance)
            atomic_json(a.output/(name+'.geometry_route.json'),a.geometry_terrain.geometry_route_report)
            if NATIVE_FORECAST:engine.native_sim.bind_clearance(a.geometry_terrain)
        engine.ballistic_landing=getattr(a,'ballistic_landing',False)
        engine.ballistic_reserve_s=getattr(a,'ballistic_reserve_s',0.)
        engine.opportunistic_powerups=getattr(a,'opportunistic_powerups',0.)
        engine.checked_powerup_detours=getattr(a,'checked_powerup_detours',False)
        engine.mission_bounds=None
        try:
            from nav.marble_dynamics.fast_nav import mission_inbounds
            engine.mission_bounds=mission_inbounds(json.loads((ML/'collision_maps'/(name+'.json')).read_text()))
        except (ValueError,OSError):engine.mission_bounds=None
        engine.crossings=None
        if getattr(a,'component_crossing',False):
            from nav.marble_dynamics.crossings import Crossings
            engine.crossings=Crossings(a.geometry_terrain if a.geometry_route else terrain,mesh=engine.mesh,climbs=getattr(a,'climb_crossings',False))
        FrozenNavigator(terrain,a.checkpoint)
        for seed in a.seeds:
            # New native games load scripts from disk. Refuse a mixed-version
            # batch if source changed since the archived declaration.
            if any(sha(Path(source))!=fingerprint for source,fingerprint in sources.items()):
                raise RuntimeError('Batch source changed after preparation; use a new output for the new version')
            folder=a.output/name/str(seed);folder.mkdir(parents=True)
            if a.full_round:
                kinds=continuous_branches(a,map_index+a.map_index_offset,seed)
                if a.only_branch:
                    if a.only_branch not in kinds:raise ValueError('Branch not in declared comparison')
                    kinds=(a.only_branch,)
                for kind in kinds:
                    if any(sha(Path(source))!=digest for source,digest in sources.items()):
                        raise RuntimeError('Full-round source changed during declared batch')
                    native_seed=a.start_seeds[name]['seed'] if a.start_seed_manifest else seed
                    with game(name,a.port,obs_ms=64,seed=native_seed,process_cap=8,random_start=a.random_starts,watch=a.watch) as (env,proc):
                        env.set_game_rules(False)
                        # The mechanics game factory warms up midround. Wait for
                        # the NEXT actual native round; do not pretend that warm
                        # prefix or a REPLAYRESTORE is a complete natural start.
                        while not env.round_ended:
                            _,outcome=env.step(NOOP_ACTION,repeat=1)
                            if outcome['reconnected']:raise RuntimeError('Reconnect during pre-round warmup')
                        env.wait_new_round()
                        for ri in range(1,a.rounds+1):
                            try:
                                result=full_round_branch(env,proc,name,seed,kind,a,terrain,engine,fingerprint,ri)
                            except Exception as exc:
                                dest=folder/kind/str(ri);dest.mkdir(parents=True,exist_ok=True)
                                result=dict(map=name,seed=seed,branch=kind,round=ri,status='invalid',
                                    score_valid=False,reason=repr(exc),policy_training=False)
                                atomic_json(dest/'failure_context.json',dict(
                                    dynamics=env.msg.dynamics,raw=env.msg.obs.tolist(),
                                    time_left_s=env.time_left_s(),round_ended=env.round_ended,
                                    reconnected=env.reconnected,recent_lines=env.recent_lines))
                                stem=runtime_stem(a,name,seed,kind,ri)
                                raw=RUNTIME/(stem+'.jsonl');journal=raw.with_suffix('.decisions.jsonl')
                                for path,label in ((raw,'native'),(journal,'decisions')):
                                    if path.exists():archive(path,dest/(label+'.failed.jsonl.gz'))
                                atomic_json(dest/'failed.json',result)
                                results.append(result);atomic_json(a.output/'summary.json',dict(branches=results,
                                    full_round=True,policy_training_started=False))
                                raise
                            results.append(result)
                            if sha(a.checkpoint)!=fingerprint:raise RuntimeError('Protected checkpoint changed')
                            atomic_json(a.output/'summary.json',dict(branches=results,checkpoint_unchanged=True,
                                policy_training_started=False,full_round=True))
                            if ri<a.rounds:env.wait_new_round()
                    if any(sha(Path(source))!=digest for source,digest in sources.items()):
                        raise RuntimeError('Full-round source changed during declared batch')
                if a.cache_dir:
                    save_queries(mesh);save_clearance(a.geometry_terrain)
                continue
            with game(name,a.port,obs_ms=64,seed=seed,process_cap=8) as (env,proc):
                if a.physics_frame_ms==16:env.control('FIXEDSTEP 16 64')
                command(env,'DYNAMICSLIVE 1','dynamics_live');env.control('REPLAYCAPTURE 1')
                for _ in range(8):env.step(NOOP_ACTION,repeat=1)
                world=copy.deepcopy(env.replay_world);world['native_reference']=copy.deepcopy(env.msg.dynamics['native']['state'])
                fixture_source=None
                if a.fixture_data:
                    fixture_path=a.fixture_data/name/str(seed)/'fixture.json'
                    original=json.loads(fixture_path.read_text());world=copy.deepcopy(original['world'])
                    restore(env,world)
                    fixture_source=dict(path=str(fixture_path),sha256=sha(fixture_path),development_regression=True)
                atomic_json(folder/'fixture.json',dict(world=world,catalog=env.replay_catalog,dynamics=env.msg.dynamics,source=fixture_source))
                branches=('frozen_navigator','physics_plan') if seed%2 else ('physics_plan','frozen_navigator')
                for kind in branches:
                    try:
                        result=branch(env,proc,world,name,seed,kind,a,terrain,engine,fingerprint)
                    except Exception as exc:
                        dest=folder/kind;dest.mkdir(exist_ok=True)
                        try:command(env,'DYNAMICSRECORD off','dynamics_record')
                        except Exception:pass
                        stem=runtime_stem(a,name,seed,kind)
                        raw=RUNTIME/(stem+'.jsonl');journal=RUNTIME/(stem+'.decisions.jsonl')
                        if raw.exists():archive(raw,dest/'native.failed.jsonl.gz')
                        if journal.exists():
                            archived=[json.loads(l) for l in journal.read_text().splitlines()]
                            atomic_json(dest/'decisions.failed.json',archived)
                        result=dict(map=name,seed=seed,branch=kind,status='invalid',reason=repr(exc),policy_training_started=False)
                        atomic_json(dest/'failed.json',result)
                        results.append(result);atomic_json(a.output/'summary.json',dict(branches=results,checkpoint_unchanged=sha(a.checkpoint)==fingerprint,policy_training_started=False))
                        raise
                    results.append(result)
                    if sha(a.checkpoint)!=fingerprint:raise RuntimeError('Protected checkpoint changed')
                    atomic_json(a.output/'summary.json',dict(branches=results,checkpoint_unchanged=True,policy_training_started=False))
                    if (a.output/'STOP').exists():return


if __name__=='__main__':main()
