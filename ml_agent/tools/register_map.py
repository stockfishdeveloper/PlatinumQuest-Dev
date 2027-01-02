"""One step to make a standard Hunt map known to the map-data chain (2026-12-31, all standard Hunt maps).

    python tools/register_map.py Narrows_Hunt [more maps]    those maps
    python tools/register_map.py                             every map of configs/standard_hunt_maps.json

The list of the standard maps, their tier, their group (how much is missing before the planner can play them) and their
special objects is configs/standard_hunt_maps.json. For each map this tool finds the mission, checks that every geometry
file it places exists, writes its row in
docs/MAP_AUDIT_STANDARD_HUNT.json (the facts nav/collision/collect.py checks an engine export against: mission path and
hash, the geometry files with the number of surfaces their collision hulls use) and prints where the map stands in the
data chain: terrain map, collision map, trip model, respawn table, and what would stop the planner there (an in-bounds
box it cannot read, geometry that moves, spawn rules that do not load). No game is started and no map data is built.

The first ten maps keep their own list (configs/real_maps_20261009.json) and audit file; nothing here touches them.
"""
import collections
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

ML = Path(__file__).resolve().parents[1]
ROOT = ML.parent
if str(ML) not in sys.path:
    sys.path.insert(0, str(ML))

LIST = ML / 'configs/standard_hunt_maps.json'
AUDIT = ML / 'docs/MAP_AUDIT_STANDARD_HUNT.json'
HUNT = ROOT / 'Marble Blast Platinum/platinum/data/multiplayer/hunt'
TIERS = ('beginner', 'intermediate', 'advanced', 'expert')
TRIP_MODELS = Path('C:/Users/doug/pq_trip_models')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    tmp = Path(str(path) + '.new')                 # OneDrive: write beside, then replace
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))


def standard_maps():
    """{tier: [map names]} from the game's four standard Hunt folders (the operator's definition, 12-31)."""
    out = {}
    for tier in TIERS:
        out[tier] = sorted({p.name.split('.')[0] for p in (HUNT / tier).glob('*_Hunt.m*') if p.suffix in ('.mis', '.mcs')})
    return out


def inbounds_problem(objects):
    """None when the planner can read the mission's in-bounds box (nav/marble_dynamics/fast_nav.py mission_inbounds:
    exactly one InBoundsTrigger, not rotated, an axis-aligned box), else the reason."""
    import numpy as np
    boxes = [o['fields'] for o in objects if o['class_name'] == 'Trigger' and o['fields'].get('datablock', '').lower() == 'inboundstrigger']
    if len(boxes) != 1:
        return '%d InBoundsTrigger volumes (the planner wants exactly one)' % len(boxes)
    f = boxes[0]
    rotation = np.fromstring(f.get('rotation', '1 0 0 0'), sep=' ')
    poly = np.fromstring(f.get('polyhedron', ''), sep=' ')
    scale = np.fromstring(f.get('scale', '1 1 1'), sep=' ')
    if len(rotation) != 4 or rotation[3] != 0:
        return 'the InBoundsTrigger is rotated'
    if poly.shape != (12,) or scale.shape != (3,) or (scale <= 0).any():
        return 'the InBoundsTrigger has an unusual shape'
    edges = poly[3:].reshape(3, 3)
    if not np.array_equal((edges != 0).astype(int).sum(axis=1), [1, 1, 1]) or not np.array_equal(np.abs(edges).argmax(axis=1), [0, 1, 2]):
        return 'the InBoundsTrigger is not an axis-aligned box'
    holes = sum(1 for o in objects if o['class_name'] == 'Trigger' and o['fields'].get('datablock', '').lower() == 'outofboundstrigger')
    if holes:
        return '%d OutOfBoundsTrigger volumes inside the map (the planner does not read them)' % holes
    return None


def audit_row(name):
    """The audit row of one map and its chain status. Raises when the mission or a geometry file is missing."""
    import hxDif
    from generate_terrain_map import resolve_mission, parse_interiors, parse_moving_interiors
    from nav.collision.mission import mission_objects
    mission = Path(resolve_mission(name))
    if mission.name.split('.')[0] != name:
        raise FileNotFoundError(name + ': no mission file with exactly this name (found ' + mission.name + ')')
    text = io.open(str(mission), encoding='utf-8', errors='ignore').read()
    objects = mission_objects(text)
    classes = collections.Counter(o['class_name'] for o in objects)
    triggers = collections.Counter(o['fields'].get('datablock', '') for o in objects if o['class_name'] == 'Trigger')
    placed = len(re.findall(r'new InteriorInstance\(\s*[^)\s]*\s*\)\s*\{[^}]*interiorFile', text))
    moving = parse_moving_interiors(str(mission))
    instances = parse_interiors(str(mission))                    # raises when no geometry file exists
    if len(instances) + len(moving) != placed:
        raise FileNotFoundError('%s: %d geometry blocks, %d files found' % (name, placed, len(instances) + len(moving)))
    sources, cache = [], {}
    for dif_path, pos, rot, scale in instances:
        if dif_path not in cache:
            level = hxDif.Dif.Load(dif_path).interiors[0]
            hull = [int(x) for x in level.hullSurfaceIndices]
            cache[dif_path] = {'path': str(Path(dif_path).relative_to(ROOT)), 'sha256': sha(dif_path),
                               'render_surface_count_level0': len(level.surfaces), 'null_surfaces_level0': len(level.nullSurfaces),
                               'null_surfaces_referenced_by_hulls': len({x & 0x7fffffff for x in hull if x & 0x80000000}),
                               'render_surfaces_referenced_by_hulls': len({x for x in hull if not x & 0x80000000}),
                               'convex_hulls_level0': len(level.convexHulls)}
        sources.append(dict(cache[dif_path], position=list(pos), rotation=list(rot), scale=list(scale)))
    path_items = sum(1 for o in objects if o['class_name'] in ('Item', 'StaticShape', 'TSStatic') and o['fields'].get('path'))
    row = {'map': name, 'mission': str(mission.relative_to(ROOT)), 'mission_sha256': sha(mission),
           'mission_classes': dict(classes), 'trigger_datablocks': dict(triggers),
           'interior_instances': len(instances), 'source_files': sources,
           'moving_interiors': ['%s|%s' % m for m in moving], 'pathed_interiors': int(classes.get('PathedInterior', 0)),
           'objects_on_a_path': path_items}
    # ---- where the map stands (printed, and kept in the row as of this run)
    stops = []
    problem = inbounds_problem(objects)
    if problem:
        stops.append(problem)
    if moving or classes.get('PathedInterior') or path_items:
        stops.append('moving objects: %d platforms, %d moving geometry blocks, %d items or shapes on a path'
                     % (classes.get('PathedInterior', 0), len(moving), path_items))
    try:
        from tools.sim_bench.hunt_world import MissionHunt
        hunt = MissionHunt(name)
        spawn = '%d gems, %d respawn points' % (len(hunt.gem_positions), len(hunt.triggers))
    except Exception as e:
        spawn = None
        stops.append('spawn rules do not load: ' + str(e))
    terrain = ML / 'terrain_maps' / ('terrain_' + name + '.npz')
    levels = None
    if terrain.exists():
        import numpy as np
        with np.load(str(terrain), allow_pickle=False) as d:
            levels = int(d['heights'].shape[0])
    pack = TRIP_MODELS / (name + '.kpack')
    recorded = (ML / 'dynamics_reports/overnight_20261026/spawn1_explore_candidate' / name / '5150321/physics_plan/1/decisions.jsonl.gz').exists() \
        or any((ML / 'dynamics_reports/all_maps' / name).glob(name + '/*/physics_plan/1/decisions.jsonl.gz'))
    row['status'] = {'terrain_map': terrain.exists(), 'terrain_levels': levels,
                     'collision_map': (ML / 'collision_maps' / (name + '.npz')).exists(),
                     'recorded_round': bool(recorded), 'trip_model': pack.exists(), 'respawn_table': (pack / 'respawn.npz').exists(),
                     'spawn_rules': spawn, 'stops': stops}
    return row


def main():
    listed = json.loads(LIST.read_text(encoding='utf-8'))
    tiers = standard_maps()
    every = [m for t in TIERS for m in listed['tiers'][t]]
    for t in TIERS:
        if tiers[t] != listed['tiers'][t]:
            print('NOTE: the game folder %s and %s differ: %s' % (t, LIST.name, sorted(set(tiers[t]) ^ set(listed['tiers'][t]))))
    names = sys.argv[1:] or every
    report = json.loads(AUDIT.read_text(encoding='utf-8')) if AUDIT.exists() else {'schema': 'standard_hunt_map_audit_v1', 'maps': []}
    rows = {r['map']: r for r in report['maps']}
    print('%-28s %-12s %2s %7s %9s %5s %5s %7s  %s' % ('map', 'tier', 'gr', 'terrain', 'collision', 'round', 'trip', 'respawn', 'what the planner has no answer for yet'))
    failed = 0
    for name in names:
        tier = next((t for t in TIERS if name in tiers[t]), 'not standard')
        try:
            row = audit_row(name)
        except Exception as e:
            failed += 1
            print('%-28s %-12s FAILED: %s' % (name, tier, e), flush=True)
            continue
        row['tier'] = tier
        known = listed['maps'].get(name, {})
        row['group'] = known.get('group'); row['objects'] = known.get('objects', [])
        if row['objects']:
            row['status']['stops'].append('objects: ' + ', '.join(row['objects']))
        rows[name] = row
        s = row['status']
        yes = lambda v: 'yes' if v else '-'
        print('%-28s %-12s %2s %7s %9s %5s %5s %7s  %s' % (name, tier, row['group'], ('%d lv' % s['terrain_levels']) if s['terrain_map'] else '-',
              yes(s['collision_map']), yes(s['recorded_round']), yes(s['trip_model']), yes(s['respawn_table']), '; '.join(s['stops']) or '-'), flush=True)
    report['maps'] = [rows[m] for m in every if m in rows] + [r for n, r in rows.items() if n not in every]
    atomic_json(AUDIT, report)
    print('%d maps in %s, %d failed' % (len(report['maps']), AUDIT, failed))


if __name__ == '__main__':
    main()
