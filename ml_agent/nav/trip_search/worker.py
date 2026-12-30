"""nav/trip_search/worker.py   A dedicated trip-search process (2026-12-28), started by hook.py in the planner's parent process:
builds the map's engine like a candidate worker, loads the hook (and with it the map's model, env K_MAP), then answers search jobs
(job id, SearchProposal, wall-clock deadline) with the record hook.solve returns. Only the newest waiting job is run."""


def main(conn, init):
    import sys, os, traceback
    try:
        sys.path[:0] = [p for p in init['sys_path'] if p not in sys.path]
        from nav.host_power import full_speed; full_speed()           # 2026-12-29: no Windows power throttling for a search process
        os.environ['T_ROLE'] = 'searcher'
        import argparse
        import nav.marble_dynamics.parallel_search as PS
        PS._load_overrides(init['overrides'])
        a = argparse.Namespace(**init['args'])
        if init.get('setup'):
            import importlib
            mod, fn = init['setup'].split(':'); terrain, geometry, engine = getattr(importlib.import_module(mod), fn)(a, init['map'])
        else:
            terrain, geometry, engine = PS.build_engine(a, init['map'])
        from nav.trip_search import hook
        conn.send(('ready', os.getpid()))
        while True:
            msg = conn.recv()
            while conn.poll():
                m2 = conn.recv()
                if m2[0] == 'stop' or msg[0] == 'stop': return
                msg = m2
            if msg[0] == 'stop': return
            _, jid, prop, wall = msg
            try: meta = hook.solve(prop, engine, wall_deadline=wall)
            except Exception: meta = dict(status='error', err=traceback.format_exc()[-600:])
            conn.send(('res', jid, meta))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        return
    except Exception:
        try: conn.send(('fatal', traceback.format_exc()[-900:]))
        except Exception: pass
