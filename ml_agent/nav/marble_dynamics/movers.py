"""Moving floors: the platforms of a map (the engine's PathedInterior) in the planner's physics. 2027-01-01.

What the engine does (Marble::advancePhysics, PathedInterior::computeNextPathStep / advance), measured against recorded
rides (Lupus lift: every decision within 1.3e-6 u; Nadir, four sideways platforms: 1096 of 1100 within 1e-4 u):
  - a platform follows its marker path; per 8 ms slice it gets ONE velocity = (its path point one slice on - where it is
    now) / slice, in float32, and it is moved AFTER the marble;
  - a touched platform polygon is a contact like any other, with that velocity as the contact's surface velocity;
  - the bounce / stop rule works on the marble's velocity RELATIVE to the surface; its "slide along" branch is only for
    surfaces that stand still; after the 7th round of the rule the touched platforms stand still for the slice;
  - support force, jump and rolling friction use the relative velocity too;
  - the marble's own sweep leaves platforms out: a platform it does not touch yet only SHORTENS the slice to the moment
    of first touch (a sweep with the relative velocity);
  - the game lists a platform's contacts before those of fixed geometry.

Data: the collision export keeps platform geometry apart (moving_* arrays of the npz, <snapshot>.moving.gz) at its place
at export time; the map's json lists the platforms under 'movers' (object id, place at export time, marker path).
Where a platform is at a game clock comes from the game: every state message reports, per platform, its path time and
its target (mlAgent.cs liveDynamicsPlatforms -> nav/protocol.py -> state['platforms'] = (clock_ms, rows of
(id, path_ms, target, x, y, z))). A state without that report takes the old step, platforms absent, exactly as before.

GeneralPhysics.step hands over to step_moving() only for a map with platforms and a state that carries the report.
The compiled step (nav/native/marble_sim.cpp, ABI 17) holds the same rules; native_attach / native_sync feed it."""
import gzip
import json
import math

import numpy as np

from nav.marble_dynamics.state_copy import clone as clone_state

F = np.float32
ZERO = np.zeros(3)
REPORT_CLOCK_OFFSET_MS = 0      # the report's path time belongs to the state's clock + this (measured: calibrate probe)
MATCH_TOLERANCE_U = 0.05        # a reported platform belongs to the mover whose path puts it within this of the reported place
INACTIVE = -3                   # target value the compiled step reads as "no report for this platform: leave it out"


def path_point(P, ms_next, smooth, total, ms):
    """The engine's PathManager::getPathPosition: point on the marker path at path time ms (clamped to the total)."""
    n = len(P)
    if total <= 0 or n < 2: return P[0]
    ms = min(max(float(ms), 0.0), total); start = 0
    while start + 1 < n and ms > ms_next[start]:                      # strict >, as the engine
        ms -= ms_next[start]; start += 1
    end = (start + 1) % n; u = ms / max(1.0, ms_next[start]); A = P[start]; B = P[end]; kind = smooth[start]
    if kind == 0: return A * (1 - u) + B * u
    if kind == 2:
        s = math.sin(u * math.pi - math.pi / 2) * 0.5 + 0.5
        return A * (1 - s) + B * s
    pre = start - 1 if start >= 1 else n - 1; post = end + 1 if end + 1 < n else 1
    p0 = P[pre]; p3 = P[post]; t3 = math.pow(u, 3.0); t2 = math.pow(u, 2.0)
    return 0.5 * ((((((3 * A - 3 * B) + p3) - p0) * t3 + (((2 * p0 - 5 * A) + 4 * B) - p3) * t2) + (B - p0) * u) + 2 * A)


class Mover:
    """One platform: its polygons at the place of the export, its path, and (per step) where it is with its slice velocity."""
    def __init__(self, mesh, rec, arrays):
        from nav.collision.mesh import CollisionMap
        self.id = int(rec['object_id']); sel = arrays['moving_object_ids'] == self.id
        cm = CollisionMap.__new__(CollisionMap); cm.path = mesh.path; cm.info = mesh.info
        cm.source_triangles = arrays['moving_triangles'][sel].astype(np.float64); cm.normals = arrays['moving_normals'][sel].astype(np.float64)
        cm.material_ids = arrays['moving_material_ids'][sel]; cm.object_ids = arrays['moving_object_ids'][sel]
        cm.surface_keys = arrays['moving_surface_keys'][sel]; cm.planes = arrays['moving_planes'][sel].astype(np.float64)
        cm.boundary_edges = arrays['moving_boundary_edges'][sel]
        n = cm.planes[:, :3]; nn = np.einsum('ij,ij->i', n, n); signed = np.einsum('ikj,ij->ik', cm.source_triangles, n) + cm.planes[:, 3, None]
        cm.triangles = cm.source_triangles - signed[:, :, None] * n[:, None, :] / nn[:, None, None]
        cm.max_plane_projection_u = float(np.max(np.abs(signed) / np.sqrt(nn)[:, None]))
        cm.lo = np.minimum(cm.triangles.min(axis=1), cm.source_triangles.min(axis=1)); cm.hi = np.maximum(cm.triangles.max(axis=1), cm.source_triangles.max(axis=1))
        cm.bounds = np.stack([cm.lo.min(axis=0), cm.hi.max(axis=0)]); cm.objects = mesh.objects
        self.mesh = cm; self.export_origin = np.array(rec['export_origin'], float)
        self.P = np.array(rec['markers'], dtype=np.float64); self.ms_next = [float(x) for x in rec['ms_next']]; self.smooth = [int(x) for x in rec['smooth']]
        self.total = float(sum(self.ms_next[:len(self.P) - 1])) if len(self.P) > 1 else 0.0
        self.offset = np.array(rec['offset'], float); self.initial = float(rec.get('initial', 0.0)); self.name = rec.get('name', '')
        self.polygons = []; self.polygon_ids = []
        # the report of the game (sync): path time at a game clock, target (-1 loops, -2 loops backward, >= 0 travels there and stops)
        self.ref_path = self.initial; self.ref_clock = 0; self.target = int(rec.get('target', -1)); self.active = False
        self.X = None; self.vel = np.zeros(3); self.stopped = False; self.path = 0.0

    def add_polygon(self, q, materials):
        nrm = np.asarray(q['normal'], F).astype(float); vs = np.asarray(q['vertices'], F).astype(float); prev = np.roll(vs, 1, axis=0)
        en = -np.cross(nrm, vs - prev); ln = np.linalg.norm(en, axis=1); en = np.divide(en, ln[:, None], out=np.zeros_like(en), where=ln[:, None] > 0)
        first = len(self.polygon_ids)
        self.polygons.append(dict(vertices=vs, normal=nrm, d=float(F(q['plane_d'])), edges=en, edge_valid=ln > 0, first_triangle=first,
                                  material=materials[int(self.mesh.material_ids[first])] if first < len(self.mesh.material_ids) else materials[0]))
        self.polygon_ids.extend([len(self.polygons) - 1] * (len(vs) - 2))

    def origin(self, path_ms): return path_point(self.P, self.ms_next, self.smooth, self.total, path_ms) + self.offset

    def path_after(self, path, ms):
        """PathedInterior::computeNextPathStep: the path time `ms` later, by the platform's target."""
        if self.total <= 0: return path
        if self.target == -1: return (path + ms) % self.total
        if self.target == -2: return (path - ms) % self.total
        delta = float(self.target) - path
        if delta < -ms: delta = -ms
        elif delta > ms: delta = ms
        return path + delta

    def begin(self, clock_ms):
        self.path = self.path_after(self.ref_path, float(clock_ms - self.ref_clock)); self.X = self.origin(self.path).astype(F)
        self.vel = np.zeros(3); self.stopped = False

    def next_slice(self, ms):
        self.stopped = False; self.path = self.path_after(self.path, float(ms))
        self.vel = ((self.origin(self.path).astype(F) - self.X) * F(1000) / F(ms)).astype(F).astype(float)

    def advance(self, seconds):
        if self.stopped or not self.vel.any(): return
        self.X = (self.X + self.vel.astype(F) * F(seconds * 1000.0) / F(1000)).astype(F)

    def contacts(self, p, radius):
        from nav.marble_dynamics.physics import unit, cross3
        d = self.X.astype(float) - self.export_origin; q = p - d; out = []
        lo, hi = self.mesh.bounds
        if (q < lo - radius - .001).any() or (q > hi + radius + .001).any(): return out
        for polygon in self.polygons:
            n = polygon['normal']; vertices = polygon['vertices']; edges = polygon['edges']
            distance = float(n[1] * q[1] + n[2] * q[2] + n[0] * q[0] + polygon['d'])
            if abs(F(distance)) > radius + .0001: continue
            projected = float(n[0] * q[0] + n[1] * q[1] + n[2] * q[2] + polygon['d'])
            contact = q - n * projected; point = contact.copy(); rejected = False
            native_radius = F(radius); radicand = float(F(native_radius * native_radius)) - distance * distance
            separation = float(F(math.sqrt(radicand))) if radicand >= 0. else float('nan')
            for j, vertex in enumerate(vertices):
                if not polygon['edge_valid'][j]: continue
                edge = edges[j]; vd = float(edge @ (contact - vertex))
                if vd < 0:
                    if vd < -(separation + .0001): rejected = True; break
                    before = vertices[j - 1]; along = unit(cross3(edge, n))
                    if along @ (contact - vertex) >= 0:
                        if (-along) @ (contact - before) >= 0: point = contact - edge * vd; break
                        point = before
                    else: point = vertex
            if rejected: continue
            delta = q - point; dist = float(np.linalg.norm(delta))
            if dist > radius + .0001: continue
            out.append(dict(normal=delta / dist if dist else n, point=point + d, distance=dist, triangle_id=-1, polygon_id=-1,
                            material=polygon['material'], plane_normal=n, sv=self.vel.copy(), mover=self))
        return out

    def first_touch(self, p, vrel, seconds, radius):
        """Time (s) of the first touch within `seconds` for a marble moving at vrel relative to the platform, or None."""
        d = self.X.astype(float) - self.export_origin; q = p - d
        lo, hi = self.mesh.bounds; reach = np.abs(vrel) * seconds + radius + .5
        if (q < lo - reach).any() or (q > hi + reach).any(): return None
        hit = self.mesh.sweep_sphere(q, q + vrel * seconds, radius, native_dt_s=seconds)
        return seconds * hit['t'] if hit else None


def load_movers(mesh):
    """The map's platforms from its collision data; [] for a map without any (or exported before platforms were listed)."""
    recs = mesh.info.get('movers')
    if not recs or not mesh.info.get('moving_triangles'): return []
    with np.load(mesh.path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k.startswith('moving_')}
    movers = [Mover(mesh, rec, arrays) for rec in recs]; by = {m.id: m for m in movers}; seen = set(); materials = mesh.info['materials']
    with gzip.open(str(mesh.path.parent / mesh.info['raw_snapshot_file']) + '.moving.gz', 'rt') as f:
        for line in f:
            if not line.strip(): continue
            q = json.loads(line)
            if q.get('kind') != 'polygon' or q['object_id'] not in by: continue
            key = (q['object_id'], q['surface_key'], q['material_index'], tuple(sorted(tuple(v) for v in q['vertices'])), tuple(q['normal']))
            if key in seen: continue
            seen.add(key); by[q['object_id']].add_polygon(q, materials)
    for m in movers:
        if len(m.polygon_ids) != len(m.mesh.triangles): raise ValueError('Platform fan membership mismatch (object %d)' % m.id)
    return movers


_SYNC = {}      # id(movers list) -> the report last applied, and the platform id -> mover matches found so far


def sync(movers, platforms):
    """Apply the game's report to the movers: state['platforms'] = (clock_ms, rows of (id, path_ms, target, x, y, z)).
    A reported platform belongs to the mover whose path puts it at the reported place; a mover with no report is left out."""
    memo = _SYNC.setdefault(id(movers), dict(seen=None, match={}))
    if memo['seen'] is platforms: return
    memo['seen'] = platforms; clock, rows = platforms[0], platforms[1]; match = memo['match']; used = set()
    for m in movers: m.active = False
    for row in rows:
        pid = int(row[0]); k = match.get(pid)
        if k is None:
            place = np.array(row[3:6], float); best = None
            for j, m in enumerate(movers):
                if j in used: continue
                e = float(np.linalg.norm(m.origin(float(row[1])) - place))
                if best is None or e < best[0]: best = (e, j)
            if best is None or best[0] > MATCH_TOLERANCE_U: continue
            k = best[1]; match[pid] = k
        m = movers[k]; used.add(k)
        m.ref_path = float(row[1]); m.ref_clock = int(clock) + REPORT_CLOCK_OFFSET_MS; m.target = int(row[2]); m.active = True


def cancel_moving(v, w, contacts, centered, no_bounce, s, params, flags):
    """Marble::velocityCancel with surface velocities (GeneralPhysics.cancel for contacts that do not move)."""
    from nav.marble_dynamics.physics import unit, cross3
    slide = centered; r = s['radius']; any_mover = any(c['mover'] is not None for c in contacts)
    for iteration in range(14 if any_mover else 7):
        changed = False
        for c in contacts:
            n = c['normal']; sv = v - c['sv']; dot = float(sv[2] * n[2] + sv[1] * n[1] + sv[0] * n[0])
            if not ((iteration == 0 and dot < 0) or dot < -.0001): continue
            speed = np.linalg.norm(v); normal_v = n * dot
            if no_bounce: v = v - normal_v
            elif not c['sv'].any() and not slide and dot > -params['max_dot_slide'] * speed:
                v = v - normal_v; v = unit(v) * speed; slide = True
            elif dot > -params['min_bounce_velocity']: v = v - normal_v
            else:
                base = .01 if s['effects'][4][0] else .9 if s['effects'][3][0] else params['bounce_restitution']
                restitution = c['material']['restitution'] * base
                tangent = cross3(w, -n * r) + sv - dot * n; mag = np.linalg.norm(tangent)
                if mag > 1e-12:
                    friction = float(F(params['bounce_kinetic_friction'] * c['material']['friction']))
                    delta_mag = min(friction * 2.5 * (-dot) / r, mag / r)
                    dw = cross3(n, tangent / mag) * delta_mag
                    w = w + dw; v = v - cross3(dw, n * r)
                v = v - (1 + restitution) * normal_v
            changed = True
        if any_mover and iteration >= 6 and not flags['stopped']:
            flags['stopped'] = True                       # squeeze rule: the touched platforms stand still for this slice
            for c in contacts:
                c['sv'] = ZERO
                if c['mover'] is not None: c['mover'].stopped = True
            if no_bounce: break
        if not changed: break
    return v, w


def step_moving(engine, state, move, dt_ms=16, diagnostic=False):
    """GeneralPhysics.step with the moving-floor rules. Same state, move, events and error contract."""
    from nav.marble_dynamics.physics import unit, cross3, grazing_contacts, external_force
    sync(engine.movers, state['platforms']); movers = [m for m in engine.movers if m.active]
    s = clone_state(state); params = s['parameters']; r = float(F(s['radius']))
    s['radius'] = r
    for key, value in params.items():
        if key != 'effect_duration_ms': params[key] = float(F(value))
    p = np.asarray(s['position'], float); v = np.asarray(s['velocity'], float); w = np.asarray(s['spin'], float)
    if s['mode'] != 0: raise ValueError('Only ordinary playable marble mode is modeled')
    side, forward = engine.axes(s, move, dt_ms)
    gravity = np.asarray(s['gravity_direction'], float)
    direction = side * move['x'] + forward * move['y']
    clock = int(s.get('clock_ms', 0))
    deadlines = s.get('effect_end_clock_ms', [clock + int(e[1]) for e in s['effects']])
    held = int(s['held'])
    if move.get('use') and held:
        if held == 1: v = v - gravity * 20.
        elif held == 2:
            if 'best_contact_normal' not in s: raise ValueError('Super Speed requires recorded previous best-contact normal')
            previous = np.asarray(s['best_contact_normal'], float)
            aim = forward.astype(F)
            projection = float(F(previous) @ aim)
            boost = (aim - previous * projection).astype(F)
            length = np.sqrt(boost @ boost)
            boost = boost / length if length else np.asarray([1, 0, 0], F)
            v = v + (boost * F(25.)).astype(float)
        elif 3 <= held <= 5:
            s['effects'][held] = [True, params.get('effect_duration_ms', [5000] * 6)[held]]
        else: raise ValueError('Script-driven activation requires an external-event model')
        s['held'] = 0
        duration = params.get('effect_duration_ms', [5000, 1000, 1000, 5000, 5000, 5000])[held]
        s['effects'][held] = [True, duration]; deadlines[held] = clock + duration
    for m in movers: m.begin(clock)
    total = dt_ms / 1000.; events = []; iterations = 0
    while total > 1e-10:
        chunk = min(.008, total); left = chunk
        for m in movers: m.next_slice(int(round(chunk * 1000)))
        while left > 1e-10:
            contacts = []
            for m in movers: contacts += m.contacts(p, r)                 # a platform's contacts come first, as in the game
            contacts += [dict(c, sv=ZERO, mover=None) for c in engine.contacts(p, r, ambiguities=events)]
            control = np.zeros(3); desired = np.zeros(3)
            centered = move['x'] == 0 and move['y'] == 0
            radius_up = -gravity * r
            if not centered:
                rolling = cross3(w, radius_up)
                current = np.array([rolling @ side, rolling @ forward])
                target = np.asarray([move['x'], move['y']], dtype=float) * params['max_roll_velocity']
                for j in range(2):
                    if target[j] > 0 and current[j] > target[j] or target[j] < 0 and current[j] < target[j]: target[j] = current[j]
                desired = cross3(radius_up, side * target[0] + forward * target[1]) / (r * r)
                control = desired - w
                control *= min(1., params['angular_acceleration'] / max(np.linalg.norm(control), 1e-12))
            if not centered and len(contacts) > 1:
                dots, fragile = grazing_contacts(v, contacts, params['min_bounce_velocity'])
                if fragile: events.append(dict(kind='ambiguous_contact', position=p.tolist(), grazing_contacts=fragile, normal_velocities=dots,
                                               reason='Near-zero first contact can change slide/bounce branch before later impact'))
            flags = dict(stopped=False)
            v, w = cancel_moving(v, w, contacts, centered, False, s, params, flags)
            A = gravity * params['gravity'] * (.25 if s['effects'][5][0] else 1.)
            if engine.force_objects: A = A + external_force(engine.force_objects, p) / params.get('mass', 1.)
            if not contacts: A = A + direction * params['air_acceleration'] * (2. if s['effects'][5][0] else 1.)
            force_contacts = [c for c in contacts if c['material']['force'] != 0]
            if force_contacts:
                n = unit(sum((c['normal'] for c in force_contacts), np.zeros(3)))
                impulse = force_contacts[-1]['material']['force'] / params.get('mass', 1.)
                dot = n @ v
                if impulse > dot: A = A + n * (impulse - max(0., dot)) / left
            nf = [-float(c['normal'] @ A) for c in contacts]
            best = int(np.argmax(nf)) if nf and max(nf) > 0 else None
            angular = np.zeros(3)
            if best is not None:
                c = contacts[best]; n = c['normal']; normal_force = nf[best]
                s['best_contact_normal'] = n.tolist()
                events.append(dict(kind='support', normal=n.tolist(), triangle_id=c['triangle_id']))
                if move.get('jump'):
                    impulse = params['jump_impulse'] - max(0., float(F((v - c['sv']) @ n)))
                    if impulse > 0: v = v + n * impulse; events.append(dict(kind='jump', normal=n.tolist()))
            for c in contacts:
                force = -float(c['normal'] @ A)
                if force > 0 and (v - c['sv']) @ c['normal'] <= .0001: A = A + c['normal'] * force
            if best is not None:
                c = contacts[best]; n = c['normal']
                at_contact = cross3(w, -n * r) + v - c['sv']
                mag = np.linalg.norm(at_contact)
                slipping = False; angular_friction = np.zeros(3); linear_friction = np.zeros(3)
                if mag > 1e-12:
                    mu = float(F(params['kinetic_friction'] * c['material']['friction']))
                    if mu < 0: raise ValueError('Random-force material is not modeled')
                    alpha = mu * 2.5 * normal_force / r; accel = normal_force * mu
                    delta = (r * alpha + accel) * left
                    slipping = mag >= delta
                    if mag < delta and delta > 0: alpha *= mag / delta; accel *= mag / delta
                    contact_dir = at_contact / mag
                    angular_friction = cross3(n, contact_dir) * alpha
                    linear_friction = -accel * contact_dir
                if not slipping:
                    add = cross3(radius_up, A) / (r * r)
                    if centered:
                        control = desired - (angular * left + w)
                        control *= min(1., params['braking_acceleration'] / max(np.linalg.norm(control), 1e-12))
                    linear_add = -cross3(control, -n * r)
                    at_mag = np.linalg.norm(linear_add + cross3(add, -n * r))
                    static = float(F(params['static_friction'] * c['material']['friction']))
                    kinetic = float(F(params['kinetic_friction'] * c['material']['friction']))
                    if static * normal_force < float(F(at_mag)): linear_add *= kinetic * normal_force / max(float(F(at_mag)), 1e-12)
                    A = A + linear_add; angular = angular + add
                A = A + linear_friction; angular = angular + angular_friction
            angular = angular + control
            v = v + A * left; w = w + angular * left
            v, w = cancel_moving(v, w, contacts, centered, True, s, params, flags)
            # Marble::computeFirstPlatformIntersect: a platform not touched yet only shortens the slice to the first touch
            move_time = left
            for m in movers:
                if any(c['mover'] is m for c in contacts): continue
                vrel = v - m.vel
                if float(F(math.sqrt(vrel @ vrel))) < .001: continue
                t = m.first_touch(p, vrel, move_time, r)
                if t is not None and t < move_time: move_time = t
            native_speed = float(F(math.sqrt(v[2] * v[2] + v[1] * v[1] + v[0] * v[0])))
            stationary = native_speed < .001
            hit = None if stationary else engine.mesh.sweep_sphere(p, p + v * move_time, r, native_dt_s=move_time)
            if hit:
                elapsed = move_time * hit['t']; p = np.asarray(hit['center'])
                v = v - A * (left - elapsed); w = w - angular * (left - elapsed)
                events.append(dict(kind='collision', normal=hit['normal'], point=hit['point'], triangle_id=hit['triangle_id']))
                if elapsed < 1e-9: p = p + np.asarray(hit['normal']) * 1e-8
            else:
                elapsed = move_time
                if not stationary: p = p + v * move_time
                if move_time < left: v = v - A * (left - move_time); w = w - angular * (left - move_time)
            for m in movers: m.advance(elapsed)                          # PathedInterior::advance: after the marble
            left = left - elapsed if (hit or move_time < left) else 0.
            if not np.isfinite(p).all() or np.linalg.norm(v) > 1000: raise ValueError('Prediction diverged')
            iterations += 1
            if iterations > 10:
                if left > 1e-10: events.append(dict(kind='native_solver_limit', discarded_time_s=left, position=p.tolist(), iterations=iterations))
                break
        total -= chunk
    if move.get('trigger1'): v = v * .8; w = w * .8
    for i, effect in enumerate(s['effects']):
        if effect[0]:
            effect[1] = max(0, deadlines[i] - clock)
            if clock > deadlines[i]: effect[0] = False
    s['clock_ms'] = clock; s['effect_end_clock_ms'] = deadlines
    s['position'] = p.tolist(); s['velocity'] = v.tolist(); s['spin'] = w.tolist()
    return s, events


# ------------------------------------------------------------------ the compiled step (nav/native/marble_sim.py)
def native_attach(sim, engine, movers, arr):
    """Register the map's platforms with a NativeSim: one geometry handle each (its polygons at the place of the export)."""
    import ctypes
    from nav.native.marble_sim import _ptr
    L = sim.lib; P = ctypes.c_void_p
    L.ms_add_mover.restype = ctypes.c_int; L.ms_add_mover.argtypes = [P, P, P, P, ctypes.c_int, P, P, P]
    L.ms_set_mover_clock.restype = None; L.ms_set_mover_clock.argtypes = [P, ctypes.c_int, ctypes.c_double, ctypes.c_longlong, ctypes.c_int]
    L.ms_set_movers_active.restype = None; L.ms_set_movers_active.argtypes = [P, ctypes.c_int]
    materials = engine.mesh.info['materials']
    props = arr([[float(m['friction']), float(m['restitution']), float(m['force'])] for m in materials], np.float64)
    sim._movers = []; sim._mover_engine = engine
    for mv in movers:
        cm = mv.mesh; cm._face_geometry(np.asarray([], dtype=np.int64)); n = len(cm.triangles)
        args = [arr(cm.triangles, np.float64), arr(cm.source_triangles, np.float64), arr(cm.planes, np.float64), arr(cm.boundary_edges, np.uint8),
                arr(cm._face_ab, np.float64), arr(cm._face_ac, np.float64), arr(cm._face_cross, np.float64), arr(cm._face_nn, np.float64),
                arr(cm.lo, np.float64), arr(cm.hi, np.float64), arr(cm.material_ids, np.int32), arr(cm.object_ids, np.int64), arr(mv.polygon_ids, np.int32)]
        geo = L.ms_create(n, *[_ptr(a) for a in args], len(materials), _ptr(props)); pl = mv.polygons
        L.ms_set_polygons(geo, len(pl), _ptr(arr([len(q['vertices']) for q in pl], np.int32)), _ptr(arr(np.concatenate([q['vertices'] for q in pl]), np.float64)),
                          _ptr(arr([q['normal'] for q in pl], np.float64)), _ptr(arr([q['d'] for q in pl], np.float64)),
                          _ptr(arr(np.concatenate([q['edges'] for q in pl]), np.float64)), _ptr(arr(np.concatenate([q['edge_valid'] for q in pl]), np.uint8)),
                          _ptr(arr([q['first_triangle'] for q in pl], np.int32)))
        L.ms_add_mover(sim.handle, geo, _ptr(arr(mv.export_origin, np.float64)), _ptr(arr(mv.offset, np.float64)), len(mv.P), _ptr(arr(mv.P, np.float64)),
                       _ptr(arr(mv.ms_next, np.float64)), _ptr(arr(mv.smooth, np.int32)))
        sim._movers.append(geo)


def native_sync(sim, platforms):
    """The state about to be stepped carries this platform report (None = no report: the platforms are left out)."""
    L = sim.lib
    if platforms is None:
        L.ms_set_movers_active(sim.handle, 0); return
    movers = sim._mover_engine.movers; sync(movers, platforms)
    for k, m in enumerate(movers):
        L.ms_set_mover_clock(sim.handle, k, float(m.ref_path), int(m.ref_clock), int(m.target) if m.active else INACTIVE)
    L.ms_set_movers_active(sim.handle, 1)
