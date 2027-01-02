"""Force fields of a map: fans, tornados, magnets (2027-01-01, all standard Hunt maps).

The engine adds StaticShape::getForce of every force object, divided by the marble's mass, to the marble's acceleration right after
gravity (Marble::getExternalForces). One rule serves every kind of object; the kinds differ only in their datablock values
(server/scripts/hazards.cs). The objects come from the collision export (<map>.json: datablock and transform of every shape), so a
new map needs nothing by hand. Measured on Nadir's first recorded round: without the rule the step was off on 465 of 576 steps of
16 ms near a fan (up to 0.007 u a step); with it on none (largest 0.0000017 u). The compiled step (nav/native/marble_sim.cpp,
external_force) gives the same numbers.

A slot = (kind, radius, arc cosine, strength, fixed vector or None). A strength ('fan', k) is k times the mission's fan strength
(core/server/missionload.cs: MissionInfo.fanStrength, 40 when the mission has none)."""
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FAN = [('cone', 10.0, 0.7, ('fan', 1.0), None)]
SMALL_FAN = [('cone', 5.0, 0.7, ('fan', 0.25), None)]
TORNADO = [('spherical', 8.0, 0.0, -60.0, None), ('spherical', 3.0, 0.0, 60.0, None), ('field', 3.0, 0.0, 250.0, (0.0, 0.0, 1.0))]
MAGNET = [('cone', 10.0, 0.7, -90.0, None)]
FORCE_DB = {'DuctFan': FAN, 'DuctFan_PQ': FAN, 'DuctFan_MBU': FAN, 'DuctFan_': FAN,
            'SmallDuctFan': SMALL_FAN, 'SmallDuctFan_PQ': SMALL_FAN, 'SmallDuctFan_MBU': SMALL_FAN,
            'Tornado': TORNADO, 'Tornado_PQ': TORNADO, 'Tornado_Graffiti': TORNADO, 'Magnet': MAGNET}
KIND_CODE = {'spherical': 0, 'field': 1, 'cone': 2}


def fan_strength(info):
    try:
        text = (ROOT / info['mission'].replace('\\', '/')).read_text(encoding='utf-8', errors='replace')
    except Exception:
        return 40.0
    m = re.search(r'fanStrength\s*=\s*"([-\d.]+)"', text, re.I)
    return float(m.group(1)) if m else 40.0


def force_objects(info):
    """The force slots of a collision map's objects: dicts of kind, radius, arc, strength (float32), node and axis (float32 x 3).
    The node is the object's origin; a cone blows along the object's own z axis (checked on Nadir's fans)."""
    out = []; fan = None
    for o in info.get('objects', ()):
        for kind, radius, arc, strength, vector in FORCE_DB.get(o.get('datablock'), ()):
            if isinstance(strength, tuple):
                if fan is None: fan = fan_strength(info)
                strength = strength[1] * fan
            M = np.array(o['transform'], dtype=np.float32).reshape(4, 4)
            out.append(dict(kind=kind, radius=np.float32(radius), arc=np.float32(arc), strength=np.float32(strength), node=M[:3, 3].copy(),
                            axis=np.array(vector, np.float32) if vector is not None else M[:3, 2].copy()))
    return out


def external_force(objects, p):
    """StaticShape::getForce summed over the force objects, in the engine's float32; returns float64 x 3."""
    force = np.zeros(3, np.float32); pos = np.asarray(p, np.float32)
    for o in objects:
        v = pos - o['node']; dot = np.float32(np.sqrt(np.float32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])))
        if o['radius'] < dot: continue
        strength = np.float32((np.float32(1.0) - dot / o['radius']) * o['strength'])
        if o['kind'] == 'spherical':
            if dot != 0: force = force + v * np.float32(strength / dot)
        elif o['kind'] == 'field':
            force = force + o['axis'] * strength
        elif dot != 0:
            u = v * np.float32(np.float32(1.0) / dot); nd = np.float32(o['axis'][0] * u[0] + o['axis'][1] * u[1] + o['axis'][2] * u[2])
            if o['arc'] < nd: force = force + ((u * strength) * np.float32(nd - o['arc'])) / np.float32(np.float32(1.0) - o['arc'])
    return force.astype(float)


def native_rows(objects):
    """Rows of 10 float32 for ms_set_forces: [kind code, radius, arc, strength, node xyz, axis xyz]."""
    return np.ascontiguousarray([[KIND_CODE[o['kind']], o['radius'], o['arc'], o['strength']] + list(o['node']) + list(o['axis']) for o in objects],
                                dtype=np.float32).reshape(-1, 10)
