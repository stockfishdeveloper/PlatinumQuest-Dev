"""nav/marble_dynamics/lift_stops.py   Where a moving platform can be boarded and left (2027-01-01).

From the map data alone (movers.py: a platform's polygons and marker path; the fixed collision mesh): the stops of a platform's
loop (path time with zero speed) where fixed floor lies level with its top on some side. Per stop and side: a staging point (where
the marble waits), a leave point (where it stands after getting off), an approach point further out (where a trip to the stop
ends), and the place on the platform that is held during the ride. The same rule on every map; a map without platforms has none.
lift_points(engine): the approach points, as extra targets of the map's motion model (tools/trip_models/build_model.py)."""
import numpy as np

STAGE_OUT_U = 1.3         # staging point: this far out from the platform's edge, on the fixed floor
LEAVE_OUT_U = 1.6         # leave point: this far out from the edge on the other stop's floor
APPROACH_OUT_U = 3.2      # approach point: where a trip to the stop ends (room to brake before the edge)
LEVEL_U = 0.12            # fixed floor counts as level with the platform's top within this
HOLD_IN_U = 1.1           # place held on the platform: this far inside the edge it will be left over


def top_box(m):
    """The platform's top face at the export place: lo xy, hi xy, z."""
    up = m.mesh.normals[:, 2] > .9; T = m.mesh.triangles[up].reshape(-1, 3); z = float(T[:, 2].max()); T = T[T[:, 2] > z - .05]
    return T[:, :2].min(0), T[:, :2].max(0), z


def shift(m, clock):
    """Where the platform is at a game clock, as a shift from its export place, by the last report (movers.sync)."""
    return m.origin(m.path_after(m.ref_path, float(clock - m.ref_clock))) - m.export_origin


def stations(engine, m, step_ms=25.0):
    """The stops of the loop with fixed floor level with the platform's top: [dict(path0, dwell_ms, shift, z, sides=[...])].
    A side = dict(out=(2,) unit, mid=(2,) edge point in the world at the stop, width, stage=(3,), leave=(3,), hold=(2,) in the platform frame)."""
    if m.total <= 0: return []
    n = int(round(m.total / step_ms)); O = np.array([m.origin(k * step_ms) for k in range(n + 1)])
    still = np.linalg.norm(O[1:] - O[:-1], axis=1) < 1e-9; out = []; k = 0
    while k < n:
        if not still[k]: k += 1; continue
        j = k
        while j < n and still[j]: j += 1
        out.append([k * step_ms, (j - k) * step_ms, O[k] - m.export_origin]); k = j
    if len(out) > 1 and still[0] and still[-1] and np.allclose(out[0][2], out[-1][2]):      # one stop across the loop's seam
        last = out.pop(); out[0] = [last[0], last[1] + out[0][1], last[2]]
    lo, hi, z0 = top_box(m); res = []
    for path0, dwell, d in out:
        z = z0 + d[2]; sides = []
        for axis in (0, 1):
            for sign in (-1, 1):
                o = np.zeros(2); o[axis] = sign; edge = (hi if sign > 0 else lo)[axis] + d[axis]; other = 1 - axis; good = []
                for t in np.arange(lo[other] + .25, hi[other] - .2, .5):
                    q = np.zeros(2); q[axis] = edge + sign * .6; q[other] = t + d[other]
                    hit = engine.mesh.raycast(np.array([q[0], q[1], z + .6]), np.array([q[0], q[1], z - .6]), cull_backfaces=True)
                    if hit and hit['normal'][2] > .9 and abs(hit['point'][2] - z) <= LEVEL_U: good.append((t + d[other], hit['point'][2]))
                if len(good) < 2: continue
                ts = np.array([g[0] for g in good]); mid = np.zeros(2); mid[axis] = edge; mid[other] = float(np.median(ts)); fz = float(np.median([g[1] for g in good]))

                def floor_at(dist):
                    q = mid + o * dist; h = engine.mesh.raycast(np.array([q[0], q[1], fz + .6]), np.array([q[0], q[1], fz - .6]), cull_backfaces=True)
                    return np.array([q[0], q[1], h['point'][2]]) if h and h['normal'][2] > .9 and abs(h['point'][2] - z) <= LEVEL_U else None
                stage = next((p for p in (floor_at(STAGE_OUT_U), floor_at(.9)) if p is not None), None)
                leave = next((p for p in (floor_at(LEAVE_OUT_U), floor_at(1.1)) if p is not None), None)
                if stage is None or leave is None: continue
                if any(floor_at(x) is None for x in (.3, .6, .9, 1.2, 1.6, 2.)): continue      # level floor with room to wait on: a marble cannot roll up a step
                approach = next((p for p in (floor_at(APPROACH_OUT_U), floor_at(2.4), floor_at(1.8)) if p is not None), stage)
                hold = mid - o * min(HOLD_IN_U, .45 * float((hi - lo)[axis])) - d[:2]
                sides.append(dict(out=o, mid=mid, width=float(ts.max() - ts.min() + .5), stage=stage, leave=leave, approach=approach, hold=hold, floor_z=fz))
        if sides: res.append(dict(path0=float(path0), dwell_ms=float(dwell), shift=np.array(d), z=float(z), sides=sides))
    return res


def all_stops(engine):
    """Per platform of the map: its stops (see stations). Kept on the engine."""
    found = getattr(engine, '_lift_stops', None)
    if found is None:
        found = [stations(engine, m) for m in getattr(engine, 'movers', [])]; engine._lift_stops = found
    return found


def lift_points(engine):
    """The approach point of every stop side of every platform, (n, 3), at floor height."""
    out = [side['approach'] for stops in all_stops(engine) for stop in stops for side in stop['sides']]
    return np.array(out, dtype=float).reshape(-1, 3)
