"""Generate labelled frames in the simulator: the student drives, the privileged teacher labels.

Every frame stores what the teacher would do from the state actually reached, so the student
also learns to recover from its own mistakes (DAgger). With --student omitted the teacher drives.
"""
from __future__ import annotations
import argparse
import multiprocessing as mp
import multiprocessing.util
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

os.environ.setdefault("SDL_VIDEO_HIGHDPI_DISABLED", "1")
sys.path.insert(0, str(Path(__file__).parent.parent))

from racer.bench_teacher import TRACKS
from racer.store import INDEX, EpisodeWriter, state_labels
from submission.policy import halve

SUBMISSION = Path(__file__).parent.parent/"submission"
_engine, _agent = None, None
# Tracks where student3 placed worst in runs/final_h2h (mean position 5 or more); --extra-weak repeats them.
WEAK = ("minigolf", "fortmagma", "xr591", "snowtuxpeak", "black_forest", "sandtrack", "stk_enterprise", "abyss",
        "zengarden")
# Extreme scenarios: the executed action is overridden for a while to put the kart somewhere a clean race
# rarely goes. Labels stay the teacher's, so every frame of the mess and of the way out says what to do.
CHAOS = ("wall", "spin", "stop", "reverse", "coast")


def chaos_event(rng):
    """(kind, duration in ticks, direction) of one forced mistake."""
    kind = rng.choice(CHAOS)
    ticks = {"wall": (60, 150), "spin": (40, 90), "stop": (60, 180), "reverse": (90, 150), "coast": (90, 180)}[kind]
    return kind, rng.randint(*ticks), rng.choice((-1.0, 1.0))


def chaos_action(kind, direction, speed):
    a = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
         "rescue": False}
    if kind == "wall":        # Full lock with throttle: into a wall or off the road.
        a.update(steer=direction, acceleration=1.0)
    elif kind == "spin":      # A skid forced at full lock, usually a spin or a slide off the line.
        a.update(steer=direction, acceleration=1.0, drift=True)
    elif kind == "stop":      # Brake to a standstill mid-track (held brake at rest would reverse).
        a.update(brake=abs(speed) > 1.0)
    elif kind == "reverse":   # Reverse with lock: ends up stopped across or against the track.
        a.update(steer=direction, brake=True)
    # "coast": no throttle, the field closes in and passes.
    return a


def _init(student):
    """The student is the submitted Agent class itself, so collection drives exactly what will race."""
    global _engine, _agent
    import torch
    from stk_agent.config import RaceSettings
    from stk_agent.engine import Engine
    _engine = Engine(RaceSettings(quality="sd", width=640, height=360))
    mp.util.Finalize(None, lambda: _engine.close(force=True), exitpriority=10)
    torch.set_num_threads(1)
    if student:
        sys.path.insert(0, str(SUBMISSION))
        from agent import Agent
        _agent = Agent({"checkpoint": student, "device": "cpu", "threads": 1})


def episode(job):
    """One episode; a dead engine is reported and replaced instead of failing the rest of the queue."""
    global _engine
    try:
        return _episode(job)
    except Exception as e:
        from stk_agent.config import RaceSettings
        from stk_agent.engine import Engine
        _engine.close(force=True)
        _engine = Engine(RaceSettings(quality="sd", width=640, height=360))
        return {"track": job[0], "frames": 0, "finished": False, "position": 8, "distance": 0.0, "error": str(e)[:200],
                "events": 0, "slot": job[2]}


def _episode(job):
    from stk_agent.config import Participant, RaceSettings
    from stk_agent.env import kart_state
    from stk_agent.types import ACTION_NAMES
    from racer.teacher import GO_TICK, Params, Teacher, pulse
    track, seed, slot, difficulty, laps, beta, noise, chaos, out = job
    rng = random.Random(seed)
    # "name@rev" drives the track in reverse; the episode keeps the full spec as its track name.
    name, _, direction = track.partition("@")
    settings = RaceSettings(track=name, seed=seed, quality="sd", width=640, height=360, difficulty=difficulty,
                            laps=laps, max_seconds=420.0, policy_hz=30, tick_hz=60, reverse=direction == "rev")
    start = _engine.reset([Participant("a", slot)], settings)
    # The privileged rescue is only a late fallback, so the data also shows the agent's own rescues.
    teacher = Teacher(start["track"], slot, Params(stuck_ticks=200, lost_ticks=360))
    if _agent:
        _agent.reset()
    writer = EpisodeWriter(out, track, start["roster"][slot]["kart"])
    snap = start["snapshot"]
    prev_drift, finished, was_firing = False, False, False
    # Segments of student or teacher control, plus occasional steering bursts that force recoveries.
    teacher_until, burst_until, burst = 0, 0, 0.0
    chaos_until, event, events = 0, None, 0
    use_teacher = _agent is None or rng.random() < beta
    while True:
        tick = snap["frame_id"]
        rgb = snap["rgb"]["a"]
        k = kart_state(snap["state"], slot)
        timers = (teacher.stuck, teacher.lost)
        label = teacher.act(snap["state"])
        writer.add(halve(rgb), **label, prev_drift=float(prev_drift), **state_labels(k, tick))
        # The agent sees every frame, as in a race, so its frame stack and timers stay right.
        student = _agent.act(rgb).as_dict() if _agent else None
        if tick >= teacher_until:
            use_teacher = _agent is None or rng.random() < beta
            teacher_until = tick + rng.randint(120, 480)
        if use_teacher or student is None or tick < GO_TICK:
            action = {name: label[name] for name in ACTION_NAMES}
        else:
            action = {**student, "rescue": student["rescue"] or label["rescue"]}
        if noise and tick > GO_TICK + 120:
            if tick >= burst_until and rng.random() < noise:
                burst_until, burst = tick + rng.randint(10, 50), rng.choice((-1.0, 1.0))*rng.uniform(0.5, 1.0)
            if tick < burst_until:
                action = {**action, "steer": burst, "drift": False}
        if chaos and tick > GO_TICK + 120 and not k["has_finished_race"]:
            if tick >= chaos_until and tick >= burst_until and rng.random() < chaos:
                kind, length, direction = chaos_event(rng)
                chaos_until, event, events = tick + length, (kind, direction), events + 1
            if tick < chaos_until:
                action = chaos_action(event[0], event[1], k["speed"])
        # Lets labels.py tell a stop forced by the collector from the kart being really stuck.
        writer.rows[-1][INDEX["forced"]] = float(tick < chaos_until)
        if tick < chaos_until and label["rescue"]:
            # The forced action replaced the teacher's rescue: it did not happen, so the teacher must not
            # believe it did (it would wait a full stuck period again before asking once the event ends).
            teacher.stuck, teacher.lost = timers
            teacher.rescue_hold = 0
        action = pulse(action, was_firing)
        was_firing = action["fire"]
        # Rows are written before the action is chosen; record the executed rescue so the animation
        # after the agent's own rescues is masked too.
        # During a forced mistake the teacher's rescue is not executed, so it must not mask the rows after it.
        writer.rows[-1][INDEX["rescue"]] = float(action["rescue"] or (label["rescue"] and tick >= chaos_until))
        prev_drift = bool(action["drift"])
        teacher.observe(action)
        if _agent:
            _agent.sync(action)
            if student and student["rescue"] and not action["rescue"]:
                # Same for the agent: a rescue it asked for but that was not executed must not lock it out.
                _agent.rescue_left = _agent.rescue_block = 0
        for i in range(settings.action_repeat):
            # Frames are only needed at policy rate; copying the others would dominate the run time.
            snap = _engine.step({"a": action}, render=i == settings.action_repeat-1)
        k = kart_state(snap["state"], slot)
        if k["has_finished_race"]:
            finished = True
            break
        if snap["sim_time"] >= settings.max_seconds or not snap["running"]:
            break
    writer.finish()
    return {"track": track, "frames": len(writer.rows), "finished": finished, "position": k["position"],
            "distance": k["overall_distance"], "events": events, "slot": slot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--student")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--beta", type=float, default=0.3, help="Fraction of control segments driven by the teacher")
    ap.add_argument("--noise", type=float, default=0.002, help="Per-step chance of a steering burst")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chaos", type=float, default=0.0, help="Per-step chance of a forced mistake (see CHAOS)")
    ap.add_argument("--per-track", type=int, help="Episodes per track, instead of --episodes in rotation")
    ap.add_argument("--extra-weak", type=int, default=0, help="Extra episodes on each WEAK track")
    ap.add_argument("--back-share", type=float, default=0.0, help="Share of episodes started from the last slot")
    ap.add_argument("--difficulty", type=int, nargs="+", default=[1, 2, 2, 2])
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS), help="Track names; 'name@rev' for reverse")
    ap.add_argument("--weak", nargs="+", default=list(WEAK), help="Tracks that get --extra-weak episodes")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.per_track:
        tracks = ([t for _ in range(args.per_track) for t in args.tracks]
                  + [t for _ in range(args.extra_weak) for t in args.weak])
    else:
        tracks = [args.tracks[i % len(args.tracks)] for i in range(args.episodes)]
    jobs = []
    for track in tracks:
        slot = 7 if rng.random() < args.back_share else rng.randrange(8)
        jobs.append((track, rng.randrange(2**31), slot, rng.choice(args.difficulty), rng.choice((1, 2)),
                     args.beta, args.noise, args.chaos, args.out))
    # Long tracks first, so the pool does not end waiting on one slow episode.
    jobs.sort(key=lambda j: j[0].partition("@")[0] not in ("black_forest", "volcano_island", "stk_enterprise", "xr591"))
    started, frames, rows = time.time(), 0, []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(args.student,)) as pool:
        for future in as_completed([pool.submit(episode, j) for j in jobs]):
            r = future.result()
            rows.append(r)
            frames += r["frames"]
            if r.get("error"):
                print("ERROR", r["track"], r["error"], flush=True)
            print(f"{len(rows)}/{len(jobs)} {r['track']:22s} frames {r['frames']:6d} finished {r['finished']} pos {r['position']} "
                  f"from {r['slot']+1} events {r['events']} "
                  f"| total {frames} at {frames/(time.time()-started):.0f} fps", flush=True)
    print(f"done: finished {sum(r['finished'] for r in rows)}/{len(rows)}, wins {sum(r['position']==1 for r in rows)}, frames {frames}", flush=True)


if __name__ == "__main__":
    main()
