"""nav/marble_dynamics/teleports.py   The teleport pads of a map (2027-01-01, all standard Hunt maps).

The game (server/scripts/teleporter.cs): a marble that enters a TeleportTrigger box is put at the trigger's destination after the
trigger's delay (2 s when the mission sets none), with its speed and spin set to zero; leaving the box before that cancels it. The
place it is put: the middle of the destination trigger's box when either object sets centerDestPoint, else the destination's
position + 3 u in height. Read from the mission file the collision data names, so a new map needs nothing by hand.
links(engine): the pads that have floor under them and under their destination. points(engine): the floor point under each pad,
as extra targets of the map's motion model (tools/trip_models/build_model.py). A map without pads has none.
Left out: a pad that is turned (rotation other than none), one that needs a gem count, one without a destination in the mission."""
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BLOCK = re.compile(r'new\s+Trigger\s*\(\s*([^)\s]*)\s*\)\s*\{(.*?)\};', re.S | re.I)
FIELD = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
DEFAULT_DELAY_MS = 2000.
DROP_U = 3.0              # a destination that is not centred: the marble is put this far above the destination's position


def _numbers(text):
    try: return [float(x) for x in text.split()]
    except ValueError: return []


def _true(text):
    text = (text or '').strip().lower()
    if text in ('', '0', 'false'): return False
    try: return float(text) != 0.
    except ValueError: return True


def _box(fields):
    """World box (lo, hi) of a trigger that is not turned: position + scale * (the polyhedron's origin and its three edges)."""
    pos = _numbers(fields.get('position', '')); scale = _numbers(fields.get('scale', '1 1 1')); rot = _numbers(fields.get('rotation', '1 0 0 0'))
    poly = _numbers(fields.get('polyhedron', '0 0 0 1 0 0 0 -1 0 0 0 1'))
    if len(pos) != 3 or len(scale) != 3 or len(poly) != 12 or (len(rot) == 4 and abs(rot[3]) > 1e-6): return None
    pos = np.array(pos); scale = np.array(scale); P = np.array(poly).reshape(4, 3)
    corners = [pos + scale * (P[0] + a * P[1] + b * P[2] + c * P[3]) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    return np.min(corners, axis=0), np.max(corners, axis=0)


def read(info):
    """The mission's teleport pads: [dict(lo, hi (3,) the pad's box, dest (3,) where the marble is put, delay_s)]."""
    text = (ROOT / info['mission'].replace('\\', '/')).read_text(encoding='utf-8', errors='replace')
    triggers = []
    for name, body in BLOCK.findall(text):
        fields = {k.lower(): v for k, v in FIELD.findall(body)}; fields['_name'] = name.strip().strip('"').lower(); triggers.append(fields)
    named = {t['_name']: t for t in triggers if t['_name']}; out = []
    for t in triggers:
        if t.get('datablock', '').lower() != 'teleporttrigger': continue
        d = named.get(t.get('destination', '').strip().lower()); box = _box(t)
        if d is None or box is None: continue
        if (_numbers(t.get('gemstoactivate', '')) or [0.])[0] > 0 or (_numbers(t.get('gemstodeactivate', '')) or [-1.])[0] > -1: continue
        if _true(t.get('centerdestpoint')) or _true(d.get('centerdestpoint')):
            dbox = _box(d)
            if dbox is None: continue
            dest = .5 * (dbox[0] + dbox[1])
        else:
            p = _numbers(d.get('position', ''))
            if len(p) != 3: continue
            dest = np.array(p) + [0., 0., DROP_U]
        delay = (_numbers(t.get('delay', '')) or [DEFAULT_DELAY_MS])[0]
        out.append(dict(lo=box[0], hi=box[1], dest=dest, delay_s=float(delay) / 1000.))
    return out


def _floor(engine, x, y, z_top, z_bottom):
    hit = engine.mesh.raycast(np.array([x, y, z_top]), np.array([x, y, z_bottom]), cull_backfaces=True)
    return np.array([x, y, float(hit['point'][2])]) if hit and hit['normal'][2] > .7 else None


def links(engine):
    """The pads with floor under them and floor under their destination: read()'s dicts + pad (3,) the floor point under the
    middle of the pad's box, land (3,) the floor point the marble comes down on. Kept on the engine."""
    found = getattr(engine, '_teleports', None)
    if found is None:
        found = []
        try: records = read(engine.mesh.info)
        except Exception: records = []
        for r in records:
            c = .5 * (r['lo'] + r['hi'])
            pad = _floor(engine, c[0], c[1], r['hi'][2] + .1, r['lo'][2] - 1.5)
            land = _floor(engine, r['dest'][0], r['dest'][1], r['dest'][2] + .1, r['dest'][2] - 30.)
            if pad is not None and land is not None: found.append(dict(r, pad=pad, land=land))
        engine._teleports = found
    return found


def points(engine):
    """The floor point under every pad, (n, 3)."""
    return np.array([r['pad'] for r in links(engine)], dtype=float).reshape(-1, 3)
