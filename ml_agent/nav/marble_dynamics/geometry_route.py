"""Conservative walking proposals checked against full-map walls and ceilings.

This experimental layer only supplies route aims/costs. Jump/air/powerup futures
are still evaluated by the complete mechanics model; a floor graph cannot
certify a maneuver. Original terrain arrays and serialized geometry are retained.
"""
import collections
import copy
import time

import numpy as np

from nav.collision.mesh import CollisionMap
from nav.routing import RoutePlanner
from nav.collision.experimental_sweep import CompiledSweepMap,CachedCompiledSweepMap


class ObstacleGeometry(CollisionMap):
    def __init__(self,mesh):
        self.__dict__=mesh.__dict__.copy()
        self.obstacles=self.normals[:,2]<=.4

    def query_aabb(self,lo,hi):
        ids=super().query_aabb(lo,hi)
        return ids[self.obstacles[ids]]


class CompiledObstacleGeometry(ObstacleGeometry,CompiledSweepMap):pass
class CachedCompiledObstacleGeometry(ObstacleGeometry,CachedCompiledSweepMap):pass


class GroundClearance:
    def __init__(self,mesh,radius=.189750001):
        kind=ObstacleGeometry
        if hasattr(mesh,'kernel'):
            kind=CachedCompiledObstacleGeometry if hasattr(mesh,'query_regions') else CompiledObstacleGeometry
        self.mesh=kind(mesh);self.radius=radius
        self.checked=0;self.blocked=0;self.point_cache={}

    def point_clear(self,point):
        key=tuple(point)
        if key not in self.point_cache:
            self.point_cache[key]=not len(self.mesh.sphere_contacts(point,self.radius-1e-6)['triangle_ids'])
        return self.point_cache[key]

    def segment(self,start,end):
        self.checked+=1
        # Starts at exact contact need a small geometric tolerance: the sweep
        # requires a clear start. This 1e-6u clearance never changes physics.
        radius=self.radius-1e-6
        if not self.point_clear(start) or not self.point_clear(end):
            self.blocked+=1;return False
        hit=self.mesh.sweep_sphere(start,end,radius)
        if hit is None:hit=self.mesh.sweep_sphere(end,start,radius)
        clear=hit is None
        self.blocked+=int(not clear)
        return clear

    def __call__(self,floor_points):
        centers=[np.asarray(p)+[0,0,self.radius+.001] for p in floor_points]
        return all(self.segment(a,b) for a,b in zip(centers,centers[1:]))


JUMP_STEP_U=0.       # (OFF: sim 10-24 1.2 u = episodes +2.1 percent slower, 0.8 u = -1.1 percent, noise; the TreasureBox trip route it was
                     # meant to shorten did not change) 2026-10-24 (operator: trips between gem groups): a step up to this high, pruned from the walking graph because a
                     # straight roll hits its face, is kept as a JUMP edge when a jump arc clears the geometry (rise at the lower
                     # cell to JUMP_CLEAR_U over the upper floor, cross above the lip, come down on the upper cell). Without it every
                     # pad, box and raised floor needed a ramp: planned routes ran 1.5x the straight line (Concentric 2.3x) and
                     # plans that crossed a step scored as if they had made no progress. 0 = off (the walking graph of before).
JUMP_CLEAR_U=.35     # ... the arc's height over the upper floor (the marble's jump apex is about 1.4 u)
JUMP_EDGE_COST_U=1.  # ... extra route length charged per jump edge (the hop's time)
CLIMB_EDGES=True     # 2026-10-25 (operator: a real route to gems on raised places): the ROUTE graph (goal fields, waypoints) also gets a
                     # climb edge from a floor node to a neighbouring higher node the walk lacks, when a jump (+ Blast) arc clears the
                     # geometry (straight up from the lower cell to CLIMB_EDGE_CLEAR_U over the upper floor, across, down onto it).
                     # Without them a gem on a block, pad or deck had a goal field covering only its own patch (244 of 1760 spawn
                     # points on the 10 maps) and route distance fell back to the straight line + 5 u: driving under a deck read as
                     # progress, a far raised gem was steered at in a straight line into walls. Walking tests (crossings.reachable,
                     # the climb skill's walk time, the tour's walk distances) keep the walk-only graph (_graph_nojump).
CLIMB_EDGES_BETWEEN=True # ... only between walking regions the marble cannot walk between both ways (strongly connected components of the
                         # walking graph): a raised place reachable by ramps keeps its walking routes (with climb edges inside walked
                         # areas too, Sprawl's 10566 edges sent routes up 2-6 u climbs where walking was fine: sim +13 %, pair route1
                         # Sprawl 157 vs 185)
CLIMB_EDGE_MAX_U=6.5 # ... rises up to this (an open jump + Blast with a full meter, climbs.open_meter)
CLIMB_EDGE_CLEAR_U=.5
CLIMB_EDGE_BACK_U=.25    # the arc may also start this far back from the upper cell, on the floor there (a walk cell's centre can touch
                         # the step's face: Duplex's 0.5 u gem pads were all cut off with the centre start)
CLIMB_HOP_U=1.2      # up to this rise a plain jump: CLIMB_HOP_COST_U of route length; higher: CLIMB_COST_U + CLIMB_COST_PER_U per u of rise
CLIMB_HOP_COST_U=4.  # (JUMP_STEP_U's 1 u made routes hop over pads as shortcuts: sim 10-24, no gain)
CLIMB_COST_U=10.
CLIMB_COST_PER_U=4.

WALL_CELL_REPAIR=True   # 2026-12-27: a walk cell whose CENTRE is within a marble radius of a wall or pad side fails every swept-sphere
                        # edge check below and is left a one-node walking component (Duplex 3112 of 16996 nodes). A marble on it is "on
                        # another island": a crossing to the cell 1 u away is staged and it dithers at the run-up point. repair_wall_cells
                        # finds a clear stand-in point inside the cell (same floor, in sight of the centre), re-checks the source graph's
                        # edges from it and restores the clear ones (sim: Duplex 63 s a round in such loops -> 4 s).
REP_OFFSETS=(.25,.4)    # stand-in point offsets, fraction of the cell size, 8 directions each
REP_DZ=.15              # the stand-in point's floor is within this of the node's floor
BEND_LINKS=True         # 2026-12-27: the edge check sweeps the sphere along the STRAIGHT chord between two cell centres; where a ramp meets a
                        # deck the chord passes under the bend and touches the deck's side face hidden under the ramp, so ramp top and deck
                        # lose their link both ways (Concentric: a gem 3 u up a ramp read as 100 u away). restore_bend_links re-checks every
                        # removed edge with clear end points along the real floor and restores it when the floor is continuous and clear.
BEND_STEP_U=.125        # floor sample spacing along the chord
BEND_LIFT_U=.02         # the centre rides this far above the marble radius (a chord between two tangent positions at a bend dips 5 mm)
BEND_STEP_MAX_U=.12     # a floor step above this between two samples (beyond what the slope explains) is not rolling ground
BEND_NORMAL_Z=.7        # walkable floor: normal z at least this (45 degrees)
BEND_RAY_U=.3           # each floor sample is looked for within this of the floor followed so far (never an upper deck)
BEND_END_DZ=.3          # the floor under a cell centre must be within this of the node's height (walk_z is the cell's median)
BEND_MAX_DZ=1.5         # only edges up to this rise or drop are re-checked (terrain.STEP_UP)
STEP_DOWN_LINKS=True    # 2026-12-27: the edge check keeps or removes BOTH directions of an edge on one swept sphere along the straight chord
                        # between the two cell centres. Across a step the chord dips through the step's upper corner, so the edge goes both
                        # ways: right for the way up (a 0.25 u riser stops a 0.19 u marble), wrong for the way down (it just rolls off). Every
                        # staircase tread, curb and pad lost its way down: a gem two treads away on a stepped tower top read as 42 u away
                        # (off the tower and back up, sim Sprawl (-27, 17, 6): 50 s of failed climbs). restore_step_down_links re-checks
                        # every removed edge to a LOWER cell along the roll-off path (level out over the lower cell, then straight down
                        # onto it) and restores a clear one, one way, at the source graph's cost.
STEP_DOWN_MIN_U=.05     # a lower cell: at least this far below (down to terrain.DOWN_MAX)
STEP_DOWN_LIFTS=(.001,.03,.08)   # the centre rides this far above the marble radius (rim / trim tolerance, as the other route-map checks)


def route_map_off():
    """--no-route-map (the matched control of the 2026-10-25 route map): no climb edges, and route lookups take the cell's nearest
    level again (terrain.ROUTE_LEVEL_TOL_U = 0). Call before the walking terrain is built."""
    global CLIMB_EDGES
    import nav.terrain as _terrain
    CLIMB_EDGES=False;_terrain.ROUTE_LEVEL_TOL_U=0.


def climb_edges(terrain,check,points,walk,mesh=None,regions=None):
    """{(a, b): rise} directed climb edges from node a to an 8-neighbour node b higher by 0.05..CLIMB_EDGE_MAX_U that the walking
    graph `walk` lacks, with the jump (+ Blast) arc clear (see CLIMB_EDGES). points: the nodes' sphere centres; mesh: the full mesh
    (floor raycasts for the backed-off start); regions: per node its walking region (pairs inside one region are skipped)."""
    walk=walk.tocoo();have=set(zip(walk.row.tolist(),walk.col.tolist()))
    idx=terrain._node_idx;nodes=terrain._nodes;KW,H,W=terrain.walkable.shape
    r=check.radius+.001
    def arc(pa,pb):
        top=float(pb[2])+CLIMB_EDGE_CLEAR_U;b_up=np.array([pb[0],pb[1],top])
        starts=[pa]
        if mesh is not None and CLIMB_EDGE_BACK_U>0:
            d=np.asarray(pa[:2],dtype=float)-np.asarray(pb[:2],dtype=float);n=float(np.hypot(d[0],d[1]))
            if n>1e-9:
                q=np.array([pa[0]+d[0]/n*CLIMB_EDGE_BACK_U,pa[1]+d[1]/n*CLIMB_EDGE_BACK_U,pa[2]])
                hit=mesh.raycast(q+[0,0,1.],q-[0,0,2.],cull_backfaces=True)
                if hit is not None and float(hit['normal'][2])>.75:
                    q[2]=float(hit['point'][2])+r
                    starts.append(q)
        for s in starts:
            s_up=np.array([s[0],s[1],top])
            if check.segment(s,s_up) and check.segment(s_up,b_up) and check.segment(b_up,pb):
                return True
        return False
    out={}
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)):
        bj=nodes[:,1]+dy;bi=nodes[:,2]+dx
        sel=np.where((bj>=0)&(bj<H)&(bi>=0)&(bi<W))[0]
        for kb in range(KW):
            ib=idx[kb,bj[sel],bi[sel]];ok=ib>=0
            a=sel[ok];b=ib[ok]
            dz=points[b,2]-points[a,2]
            m=(dz>.05)&(dz<=CLIMB_EDGE_MAX_U)
            if regions is not None:m&=regions[a]!=regions[b]
            for aa,bb,d in zip(a[m].tolist(),b[m].tolist(),dz[m].tolist()):
                if (aa,bb) in have or (aa,bb) in out:continue
                if arc(points[aa],points[bb]):
                    out[(aa,bb)]=float(d)
    return out


def walking_terrain(terrain,mesh):
    """Copy graph metadata and prune crossing edges; never edit the source grid.

    Use walking adjacency as guidance rather than the old approximate jump
    edges, which omit vertical collision. Full dynamics proposes jumps directly.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    started=time.perf_counter();copy_grid=copy.copy(terrain)
    check=GroundClearance(mesh);graph=terrain._graph_nojump.tocoo()
    nodes=terrain._nodes
    points=np.column_stack((terrain.wxs[nodes[:,2]],terrain.wys[nodes[:,1]],
        terrain.walk_z[nodes[:,0],nodes[:,1],nodes[:,2]]))+[0,0,check.radius+.001]
    cache={};keep=[]
    for a,b in zip(graph.row,graph.col):
        key=(min(int(a),int(b)),max(int(a),int(b)))
        if key not in cache:cache[key]=check.segment(points[a],points[b])
        keep.append(cache[key])
    keep=np.asarray(keep,dtype=bool)
    data=np.asarray(graph.data,dtype=float).copy();jump_edges=0
    if JUMP_STEP_U:
        r=check.radius+.001
        for n,(a,b) in enumerate(zip(graph.row,graph.col)):
            if keep[n]:continue
            dz=float(points[b][2]-points[a][2])
            if not (.05<dz<=JUMP_STEP_U):continue
            top=float(points[b][2])+JUMP_CLEAR_U
            a_up=np.array([points[a][0],points[a][1],top]);b_up=np.array([points[b][0],points[b][1],top])
            if check.segment(points[a],a_up) and check.segment(a_up,b_up) and check.segment(b_up,points[b]):
                keep[n]=True;data[n]+=JUMP_EDGE_COST_U;jump_edges+=1
    filtered=coo_matrix((data[keep],(graph.row[keep],graph.col[keep])),shape=graph.shape).tocsr()
    copy_grid._graph=filtered;copy_grid._graph_nojump=filtered
    _,labels=connected_components(filtered,directed=True,connection='weak')
    copy_grid.component=np.full_like(terrain.component,-1)
    copy_grid.component[nodes[:,0],nodes[:,1],nodes[:,2]]=labels
    copy_grid.climb_edges={}
    if CLIMB_EDGES:
        # the route graph = the walking graph + climb edges; components and _graph_nojump stay walk-only
        regions=connected_components(filtered,directed=True,connection='strong')[1] if CLIMB_EDGES_BETWEEN else None
        ce=climb_edges(terrain,check,points,filtered,mesh,regions)
        if ce:
            ab=np.array(list(ce.keys()),dtype=np.int64);rise=np.array(list(ce.values()),dtype=float)
            na=nodes[ab[:,0]];nb=nodes[ab[:,1]]
            cost=(terrain.walk_res*np.hypot(na[:,1]-nb[:,1],na[:,2]-nb[:,2])
                  +np.where(rise<=CLIMB_HOP_U,CLIMB_HOP_COST_U,CLIMB_COST_U+CLIMB_COST_PER_U*rise))
            fc=filtered.tocoo()
            copy_grid._graph=coo_matrix((np.concatenate([fc.data,cost]),(np.concatenate([fc.row,ab[:,0]]),np.concatenate([fc.col,ab[:,1]]))),
                                        shape=graph.shape).tocsr()
        copy_grid.climb_edges=ce
    wall_cells=repair_wall_cells(copy_grid,terrain,mesh) if WALL_CELL_REPAIR else None
    bend_links=restore_bend_links(copy_grid,terrain,mesh) if BEND_LINKS else None
    step_links=restore_step_down_links(copy_grid,terrain,check) if STEP_DOWN_LINKS else None
    copy_grid.ground_clearance=check
    copy_grid.geometry_route_report=dict(source_geometry_sha256=mesh.info['mesh_sha256'],
        compiled_walking_sweep=hasattr(check.mesh,'kernel'),
        original_walk_edges=int(graph.nnz),retained_walk_edges=int(filtered.nnz),
        removed_walk_edges=int(graph.nnz-filtered.nnz),unique_pairs_checked=len(cache),
        original_approximate_jump_edges=int(terrain.jump_edges),jump_step_edges=int(jump_edges),jump_step_u=float(JUMP_STEP_U),
        climb_edges=len(copy_grid.climb_edges),wall_cell_repair=wall_cells,bend_links=bend_links,step_down_links=step_links,
        construction_s=time.perf_counter()-started,
        contract='Conservative wall/ceiling-filtered walking guidance; complete dynamics still proposes jumps/air/powerups.')
    return copy_grid

def repair_wall_cells(result, source, mesh):
    """WALL_CELL_REPAIR: see the constants above. Edits `result` (the walking terrain) in place; returns a report dict."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    check = GroundClearance(mesh); r = check.radius + .001
    nodes = result._nodes; N = len(nodes); res = float(result.walk_res)
    floor = np.column_stack((result.wxs[nodes[:, 2]], result.wys[nodes[:, 1]],
                             result.walk_z[nodes[:, 0], nodes[:, 1], nodes[:, 2]])).astype(float)
    points = floor + [0, 0, r]
    walk = result._graph_nojump.tocoo()
    deg = np.bincount(walk.row, minlength=N) + np.bincount(walk.col, minlength=N)
    lone = np.where(deg == 0)[0]
    rep = {}; blocked = 0
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (.7071, .7071), (.7071, -.7071), (-.7071, .7071), (-.7071, -.7071)]
    for a in lone.tolist():
        c = points[a]
        if check.point_clear(c):
            continue                                   # a real one-cell island
        blocked += 1; found = None
        for f in REP_OFFSETS:
            for dx, dy in dirs:
                q = np.array([c[0] + dx * f * res, c[1] + dy * f * res, floor[a, 2]])
                hit = mesh.raycast(q + [0, 0, .6], q - [0, 0, .6], cull_backfaces=True)
                if hit is None or float(hit['normal'][2]) <= .75: continue
                z = float(hit['point'][2])
                if abs(z - floor[a, 2]) > REP_DZ: continue
                p = np.array([q[0], q[1], z + r])
                if not check.point_clear(p): continue
                if mesh.raycast(c, p) is not None or mesh.raycast(p, c) is not None: continue   # the other side of a thin wall
                found = p; break
            if found is not None: break
        if found is not None: rep[a] = found
    src = source._graph_nojump.tocoo()
    have = set(zip(walk.row.tolist(), walk.col.tolist()))
    cache = {}; add_r = []; add_c = []; add_d = []
    for a, b, d in zip(src.row.tolist(), src.col.tolist(), src.data.tolist()):
        if a not in rep and b not in rep: continue
        if (a, b) in have: continue
        key = (min(a, b), max(a, b))
        if key not in cache:
            pa = rep.get(a, points[a]); pb = rep.get(b, points[b])
            cache[key] = bool(check.segment(pa, pb))
        if cache[key]:
            add_r.append(a); add_c.append(b); add_d.append(d)
    if not add_r:
        return dict(nodes=N, lone=int(len(lone)), blocked_centre=blocked, stand_in=len(rep), restored_edges=0, unchanged=True)
    new_walk = coo_matrix((np.concatenate([walk.data, np.asarray(add_d, dtype=float)]),
                           (np.concatenate([walk.row, np.asarray(add_r, dtype=np.int64)]),
                            np.concatenate([walk.col, np.asarray(add_c, dtype=np.int64)]))), shape=walk.shape).tocsr()
    ncomp0 = int(connected_components(result._graph_nojump, directed=True, connection='weak')[0])
    ncomp, labels = connected_components(new_walk, directed=True, connection='weak')
    comp = np.full_like(result.component, -1); comp[nodes[:, 0], nodes[:, 1], nodes[:, 2]] = labels
    ce = dict(getattr(result, 'climb_edges', {}) or {}); ce0 = len(ce)
    if ce:
        have2 = have | set(zip(add_r, add_c))
        regions = connected_components(new_walk, directed=True, connection='strong')[1] if CLIMB_EDGES_BETWEEN else None
        ce = {(a, b): v for (a, b), v in ce.items()
              if (a, b) not in have2 and (regions is None or regions[a] != regions[b])}
    graph = new_walk
    if ce:
        ab = np.array(list(ce.keys()), dtype=np.int64); rise = np.array(list(ce.values()), dtype=float)
        na = nodes[ab[:, 0]]; nb = nodes[ab[:, 1]]
        cost = (res * np.hypot(na[:, 1] - nb[:, 1], na[:, 2] - nb[:, 2])
                + np.where(rise <= CLIMB_HOP_U, CLIMB_HOP_COST_U, CLIMB_COST_U + CLIMB_COST_PER_U * rise))
        fc = new_walk.tocoo()
        graph = coo_matrix((np.concatenate([fc.data, cost]), (np.concatenate([fc.row, ab[:, 0]]), np.concatenate([fc.col, ab[:, 1]]))),
                           shape=walk.shape).tocsr()
    result._graph = graph; result._graph_nojump = new_walk; result.component = comp; result.climb_edges = ce
    result.rep_points = rep
    deg2 = np.bincount(new_walk.tocoo().row, minlength=N) + np.bincount(new_walk.tocoo().col, minlength=N)
    report = dict(nodes=N, lone=int(len(lone)), blocked_centre=blocked, stand_in=len(rep), restored_edges=len(add_r),
                  still_lone=int((deg2 == 0).sum()), components=(ncomp0, int(ncomp)), climb_edges=(ce0, len(ce)))
    return report


def _floor_under(mesh, x, y, z_hi, z_lo):
    hit = mesh.raycast(np.array([x, y, z_hi]), np.array([x, y, z_lo]), cull_backfaces=True)
    if hit is None:
        return None
    return np.asarray(hit['point'], dtype=float), np.asarray(hit['normal'], dtype=float)


def follows_floor(mesh, check, fa, fb, why=None):
    """True when a marble can roll from floor point fa to floor point fb along the floor between them."""
    r = check.radius + .001 + BEND_LIFT_U
    d = fb - fa; L = float(np.hypot(d[0], d[1])); n = max(2, int(np.ceil(L / BEND_STEP_U)))
    prev = None; prev_floor = None
    for s in range(n + 1):
        f = s / n
        x = fa[0] + d[0] * f; y = fa[1] + d[1] * f
        zc = fa[2] if prev_floor is None else prev_floor[2]     # the ray starts just above the floor followed so far (never an upper deck)
        hit = _floor_under(mesh, x, y, zc + BEND_RAY_U, zc - BEND_RAY_U)
        if hit is None:
            if why is not None: why['no floor on the way'] += 1
            return False
        p, nrm = hit
        if nrm[2] < BEND_NORMAL_Z:
            if why is not None: why['steep floor on the way'] += 1
            return False
        if prev_floor is not None:
            run = L / n
            slope_dz = run * np.sqrt(max(0., 1. - nrm[2] ** 2)) / max(nrm[2], 1e-6)
            if abs(p[2] - prev_floor[2]) > slope_dz + BEND_STEP_MAX_U:
                if why is not None: why['floor step on the way'] += 1
                return False
        c = p + r * nrm
        if not check.point_clear(c):
            if why is not None: why['blocked point on the way'] += 1
            return False
        if prev is not None and not check.segment(prev, c):
            if why is not None: why['blocked piece on the way'] += 1
            return False
        prev = c; prev_floor = p
    if abs(prev_floor[2] - fb[2]) > .05:
        if why is not None: why['arrives on another floor'] += 1
        return False
    return True


def restore_step_down_links(result, source, check):
    """STEP_DOWN_LINKS: see the constants above. Edits `result` (the walking terrain) in place; returns a report dict. The links go into
    the walking graph and the route graph; the walking components are recomputed (weak), climb edges are left as they are."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    import nav.terrain as T
    nodes = result._nodes
    P = np.column_stack((result.wxs[nodes[:, 2]], result.wys[nodes[:, 1]], result.walk_z[nodes[:, 0], nodes[:, 1], nodes[:, 2]])).astype(float)
    raw = source._graph_nojump.tocoo(); walk = result._graph_nojump.tocsr(); route = result._graph.tocsr()
    have = set(zip(*walk.nonzero())); r = check.radius
    rows, cols, data = [], [], []; tried = 0; by = {}
    for a, b, w in zip(raw.row.tolist(), raw.col.tolist(), raw.data.tolist()):
        dz = float(P[b, 2] - P[a, 2])
        if not (-T.DOWN_MAX <= dz <= -STEP_DOWN_MIN_U) or (a, b) in have:
            continue
        tried += 1
        for lift in STEP_DOWN_LIFTS:
            pa = P[a] + [0., 0., r + lift]; mid = np.array([P[b, 0], P[b, 1], pa[2]]); pb = P[b] + [0., 0., r + lift]
            if check.segment(pa, mid) and check.segment(mid, pb):
                rows.append(a); cols.append(b); data.append(float(w))
                k = min(int(-dz / .5), 12); by[k] = by.get(k, 0) + 1
                break
    if rows:
        add = coo_matrix((data, (rows, cols)), shape=walk.shape).tocsr()
        # the route graph never holds a -> b for a lower b already (climb edges go up), so a plain sum is safe
        result._graph_nojump = (walk + add).tocsr(); result._graph = (route + add).tocsr()
        _, labels = connected_components(result._graph_nojump, directed=True, connection='weak')
        comp = np.full_like(result.component, -1); comp[nodes[:, 0], nodes[:, 1], nodes[:, 2]] = labels; result.component = comp
    return dict(tried=tried, restored=len(rows), by_half_u={str(k): int(v) for k, v in sorted(by.items())})


def restore_bend_links(result, source, mesh):
    """BEND_LINKS: see the constants above. Edits `result` (the walking terrain) in place; returns a report dict."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    check = GroundClearance(mesh); r = check.radius + .001
    nodes = result._nodes; N = len(nodes); res = float(result.walk_res)
    floor = np.column_stack((result.wxs[nodes[:, 2]], result.wys[nodes[:, 1]],
                             result.walk_z[nodes[:, 0], nodes[:, 1], nodes[:, 2]])).astype(float)
    rep_points = getattr(result, 'rep_points', {}) or {}
    walk = result._graph_nojump.tocoo()
    have = set(zip(walk.row.tolist(), walk.col.tolist()))
    src = source._graph_nojump.tocoo()
    why = collections.Counter(); cache = {}; add = []; bins = collections.Counter()
    for a, b, d in zip(src.row.tolist(), src.col.tolist(), src.data.tolist()):
        if (a, b) in have:
            continue
        why['removed edges'] += 1
        dz = floor[b, 2] - floor[a, 2]
        if abs(dz) > BEND_MAX_DZ:
            why['rise or drop above %.1f' % BEND_MAX_DZ] += 1; continue
        key = (min(a, b), max(a, b))
        if key not in cache:
            pa = floor[a] + [0, 0, r]; pb = floor[b] + [0, 0, r]
            if a in rep_points or b in rep_points:
                why['pairs with a stand-in point (repair.py)'] += 1; cache[key] = False
            elif not check.point_clear(pa) or not check.point_clear(pb):
                why['pairs with a blocked end point'] += 1; cache[key] = False
            else:
                why['pairs re-checked along the floor'] += 1
                # the end points: the real floor under the cell centres
                ha = _floor_under(mesh, floor[a, 0], floor[a, 1], floor[a, 2] + BEND_END_DZ, floor[a, 2] - BEND_END_DZ)
                hb = _floor_under(mesh, floor[b, 0], floor[b, 1], floor[b, 2] + BEND_END_DZ, floor[b, 2] - BEND_END_DZ)
                if ha is None or hb is None:
                    why['no floor under a cell centre'] += 1; cache[key] = False
                else:
                    cache[key] = bool(follows_floor(mesh, check, ha[0], hb[0], why))
                    if cache[key]:
                        why['pairs restored'] += 1
        if cache[key]:
            add.append((a, b, d)); bins[round(abs(dz) * 4) / 4] += 1
    report = dict(nodes=N, removed=int(why['removed edges']), restored_edges=len(add), by_rise={str(k): int(v) for k, v in sorted(bins.items())})
    if not add:
        return report
    ar = np.asarray([e[0] for e in add], dtype=np.int64); ac = np.asarray([e[1] for e in add], dtype=np.int64); ad = np.asarray([e[2] for e in add], dtype=float)
    new_walk = coo_matrix((np.concatenate([walk.data, ad]), (np.concatenate([walk.row, ar]), np.concatenate([walk.col, ac]))), shape=walk.shape).tocsr()
    ncomp0 = int(connected_components(result._graph_nojump, directed=True, connection='weak')[0])
    ncomp, labels = connected_components(new_walk, directed=True, connection='weak')
    comp = np.full_like(result.component, -1); comp[nodes[:, 0], nodes[:, 1], nodes[:, 2]] = labels
    ce = dict(getattr(result, 'climb_edges', {}) or {}); ce0 = len(ce)
    if ce:
        have2 = have | set(zip(ar.tolist(), ac.tolist()))
        regions = connected_components(new_walk, directed=True, connection='strong')[1] if CLIMB_EDGES_BETWEEN else None
        ce = {(a, b): v for (a, b), v in ce.items() if (a, b) not in have2 and (regions is None or regions[a] != regions[b])}
    graph = new_walk
    if ce:
        ab = np.array(list(ce.keys()), dtype=np.int64); rise = np.array(list(ce.values()), dtype=float)
        na = nodes[ab[:, 0]]; nb = nodes[ab[:, 1]]
        cost = (res * np.hypot(na[:, 1] - nb[:, 1], na[:, 2] - nb[:, 2])
                + np.where(rise <= CLIMB_HOP_U, CLIMB_HOP_COST_U, CLIMB_COST_U + CLIMB_COST_PER_U * rise))
        fc = new_walk.tocoo()
        graph = coo_matrix((np.concatenate([fc.data, cost]), (np.concatenate([fc.row, ab[:, 0]]), np.concatenate([fc.col, ab[:, 1]]))), shape=walk.shape).tocsr()
    result._graph = graph; result._graph_nojump = new_walk; result.component = comp; result.climb_edges = ce
    report.update(components=(ncomp0, int(ncomp)), climb_edges=(ce0, len(ce)))
    return report
