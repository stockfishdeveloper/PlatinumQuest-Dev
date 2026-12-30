"""nav/host_power   Full machine speed for the planner's processes (2026-12-29).

Windows 11 runs a process without a visible window at reduced speed once the PC has been left alone for about ten minutes (no
keyboard or mouse input): its threads move onto the small cores and a plain Python loop takes 1.6x as long (measured 2026-12-28
22:29, i7-13700KF, Balanced plan, build 26300). The planner works against the clock (64 ms decisions in real-time play, a fixed
time allowance in the lockstep bench), so a round watched hands-off, and every unattended campaign, planned with about 60 percent
of the machine: in real-time play the game waited 25-28 s of a Duplex round for the planner instead of 5-6 s.

full_speed() exempts the calling process from that throttling (SetProcessInformation ProcessPowerThrottling, the call
nav/learned_nav/unthrottle.py makes; the process owner may make it, no admin, no system setting changes). Every planner process
calls it for itself when it starts. full_speed_games() does the same for the running games (a hidden bench game is throttled too).

Switch for the baseline arm of a paired check: env PQ_FULL_SPEED=0."""
import os


def enabled():
    return os.name == 'nt' and os.environ.get('PQ_FULL_SPEED', '1') != '0'


def full_speed(*pids):
    """Exempts this process (or the given process ids) from power throttling; returns the ids it succeeded on."""
    if not enabled(): return []
    try:
        from nav.learned_nav.unthrottle import unthrottle
        return [p for p in (pids or (os.getpid(),)) if unthrottle(p)]
    except Exception:
        return []


def full_speed_games():
    """The running games (the real-time exe and the pool exe)."""
    if not enabled(): return []
    try:
        from nav.learned_nav.unthrottle import game_pids
        pids = game_pids('marbleblast_realtime.exe') + game_pids()
        return full_speed(*pids) if pids else []
    except Exception:
        return []
