"""Privileged driver used only to generate training labels.

Reads simulator state that the submitted agent never receives. Nothing in this
file may be imported by submission/agent.py.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

UP = np.array([0.0, 1.0, 0.0])

# pystk2 enums, checked against the installed binding.
BUBBLEGUM, CAKE, BOWLING, ZIPPER, PLUNGER, SWITCH, SWATTER, RUBBERBALL, PARACHUTE, ANVIL = range(1, 11)
ITEM_BOX, ITEM_BANANA, ITEM_NITRO_BIG, ITEM_NITRO_SMALL, ITEM_GUM = 0, 1, 2, 3, 4
ATTACH_BOMB, ATTACH_SHIELD, ATTACH_NONE = 2, 6, 9

GO_TICK = 301
# Pressing accelerate first inside ticks 240-256 gives the full start boost; earlier or later does not.
BOOST_TICK = 246


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


class TrackLine:
    """Racing line over the main loop, with a plain centerline on side branches."""

    def __init__(self, track, margin=1.6, iterations=400, relax=0.45):
        nodes = np.asarray(track["path_nodes"], np.float64)
        self.width = np.asarray(track["path_width"], np.float64).reshape(-1)
        offsets, values = track["successor_offsets"], track["successor_values"]
        n = len(nodes)
        self.n = n
        self.center = nodes[:, 0].copy()
        self.next = np.array([values[offsets[i]] if offsets[i+1] > offsets[i] else (i+1) % n for i in range(n)])
        loop, seen, i = [], set(), 0
        while i not in seen:
            seen.add(i)
            loop.append(i)
            i = int(self.next[i])
        self.loop = np.array(loop[loop.index(i):])
        self.line = self.center.copy()
        self._optimize(margin, iterations, relax)
        steps = self.line[self.next] - self.line
        self.step_len = np.maximum(np.linalg.norm(steps, axis=1), 1e-3)
        headings = np.arctan2(steps[:, 0], steps[:, 2])
        # Signed heading change between node i and its successor; positive turns right.
        self.turn = (headings[self.next] - headings + np.pi) % (2*np.pi) - np.pi

    def _optimize(self, margin, iterations, relax):
        idx = self.loop
        if len(idx) < 8:
            return
        c = self.center[idx]
        tangent = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
        tangent[:, 1] = 0
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
        normal = np.cross(UP, tangent)
        limit = np.maximum(self.width[idx]/2 - margin, 0.0)
        alpha = np.zeros(len(idx))
        for _ in range(iterations):
            p = c + alpha[:, None]*normal
            target = (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))/2
            alpha = np.clip(alpha + relax*np.sum((target-p)*normal, axis=1), -limit, limit)
        self.line[idx] = c + alpha[:, None]*normal

    def corner(self, node, meters):
        """Signed heading change and its largest same-direction run over the next meters."""
        total, peak, i, done = 0.0, 0.0, int(node), 0.0
        while done < meters:
            total += self.turn[i]
            if abs(total) > abs(peak):
                peak = total
            done += self.step_len[i]
            i = int(self.next[i])
        return peak


@dataclass
class Params:
    margin: float = 2.5
    look_base: float = 3.0
    look_time: float = 0.55
    look_max: float = 34.0
    gain: float = 1.25
    # Inside a skid the kart keeps turning into it: steer only moves the turn rate between about
    # 0.75x and 2x the normal limit, so a skid is only safe in corners that are long and sharp.
    drift_speed: float = 14.0
    drift_ratio: float = 0.85
    drift_width: float = 9.0
    drift_cooldown: int = 60
    drift_horizon: float = 1.3
    drift_exit: float = 0.2
    drift_min_ticks: int = 66
    skid_low: float = 0.75
    skid_high: float = 2.0
    nitro_steer: float = 0.3
    nitro_turn: float = 0.35
    nitro_horizon: float = 1.2
    brake_turn: float = 1.15
    brake_speed: float = 19.0
    brake_steer: float = 0.9
    brake_hold: float = 0.0       # Hysteresis made the expert ~1.5 s slower per race (57% -> 50% wins).
    lateral_rate: float = 0.4
    item_range: float = 30.0
    item_window: float = 4.0
    avoid_window: float = 1.5
    pass_range: float = 11.0
    pass_window: float = 1.6
    pass_shift: float = 2.2
    stuck_ticks: int = 110
    lost_ticks: int = 210
    fire_range: float = 24.0


def pulse(action, was_firing):
    """The game fires on a press, so a held button would never use the next item."""
    return {**action, "fire": bool(action["fire"] and not was_firing)}


class Teacher:
    def __init__(self, track, slot, params=None):
        self.p = params or Params()
        self.line = TrackLine(track, margin=self.p.margin)
        self.slot = slot
        self.reset()

    def reset(self):
        self.tick = 0
        self.drifting = 0
        self.drift_dir = 0
        self.drift_ready = 0
        self.stuck = 0
        self.lost = 0
        self.rescue_hold = 0
        self.foreign = False
        self.foreign_age = 0
        self.foreign_dir = 0
        self.braking = False
        self.lateral = 0.0

    def observe(self, action):
        """Track the skid the kart is really in, since steer changes meaning inside a skid.

        A skid the teacher did not ask for is adopted only if the teacher would start the same skid
        within a few steps (act() checks); otherwise the label is 'release the skid', which is what the
        student must learn after a spurious press.
        """
        if action["rescue"]:
            self.stuck = self.lost = 0
        if not action["drift"]:
            self.drifting = 0
            self.foreign = False
        elif self.foreign:
            self.foreign_age += 1
        elif not self.drifting:
            self.foreign = True
            self.foreign_age = 0
            self.foreign_dir = 1 if action["steer"] >= 0 else -1
        elif (1 if action["steer"] >= 0 else -1) != self.drift_dir and self.drifting == 2:
            # Simultaneous onset in the other direction: not the teacher's skid.
            self.drifting = 0
            self.foreign = True
            self.foreign_age = 0
            self.foreign_dir = -self.drift_dir

    def _target(self, k, loc, look):
        i = int(k["node"])
        n = self.line.next
        prev = self.line.line[i]
        for _ in range(80):
            j = int(n[i])
            cur = self.line.line[j]
            if np.linalg.norm(cur-loc) >= look:
                a, b = np.linalg.norm(prev-loc), np.linalg.norm(cur-loc)
                if b - a > 1e-6 and a < look:
                    return prev + (cur-prev)*(look-a)/(b-a)
                return cur
            prev, i = cur, j
        return prev

    def _item_shift(self, state, loc, f, r, tgt, k):
        """Lateral target shift toward pickups and away from hazards; meters, positive right."""
        p = self.p
        want_box = k["powerup"]["type"] == 0
        want_nitro = k["energy"] < 2.5
        path = unit(tgt-loc)
        side = np.cross(UP, path)
        shift, best = 0.0, p.item_range
        for it in state["items"]:
            d = np.asarray(it["location"]) - loc
            ahead = float(d @ path)
            if not -1.0 < ahead < p.item_range:
                continue
            lat = float(d @ side)
            ty = it["type"]
            hazard = ty in (ITEM_BANANA, ITEM_GUM)
            # Fade in with distance and out once it no longer matters, so the label never jumps.
            near = (ahead - 4.0)/4.0 if hazard else (ahead + 1.0)/3.0
            ramp = min(1.0, (p.item_range - ahead)/8.0, near)
            if ramp <= 0:
                continue
            if hazard:
                if abs(lat) < p.avoid_window and ahead < best:
                    best, shift = ahead, (-1.0 if lat >= 0 else 1.0)*(p.avoid_window + 0.5 - abs(lat))*ramp
            elif abs(lat) < p.item_window and ahead < best:
                if (ty == ITEM_BOX and want_box) or (ty in (ITEM_NITRO_BIG, ITEM_NITRO_SMALL) and want_nitro):
                    best, shift = ahead, lat*ramp
        return shift

    def _pass_shift(self, state, loc, path, side):
        p = self.p
        shift, best = 0.0, p.pass_range
        for other in state["karts"]:
            if other["id"] == self.slot or other["has_finished_race"]:
                continue
            d = np.asarray(other["location"]) - loc
            ahead = float(d @ path)
            lat = float(d @ side)
            if 1.0 < ahead < best and abs(lat) < p.pass_window:
                ramp = min(1.0, (p.pass_range - ahead)/4.0, (ahead - 1.0)/2.0)
                best, shift = ahead, (-1.0 if lat >= 0 else 1.0)*p.pass_shift*ramp
        return shift

    def _fire(self, state, k, loc, f, r):
        p = self.p
        kind = k["powerup"]["type"]
        if not kind:
            return False
        pos = k["position"]
        others = [o for o in state["karts"] if o["id"] != self.slot and not o["has_finished_race"]]
        ahead, behind = False, False
        for o in others:
            d = np.asarray(o["location"]) - loc
            fwd, lat = float(d @ f), float(d @ r)
            if 0 < fwd < p.fire_range and abs(lat) < max(2.0, 0.22*fwd):
                ahead = True
            if -14 < fwd < 0 and abs(lat) < 3.0:
                behind = True
        near = any(np.linalg.norm(np.asarray(o["location"])-loc) < 6.5 for o in others)
        if kind == ZIPPER:
            return abs(self.line.corner(k["node"], max(k["speed"]*0.9, 8))) < 0.3
        if kind in (CAKE, BOWLING, PLUNGER):
            return ahead
        if kind == BUBBLEGUM:
            return True
        if kind == SWATTER:
            return near and ahead
        if kind in (RUBBERBALL, PARACHUTE, ANVIL):
            return pos > 1
        if kind == SWITCH:
            return True
        return False

    def act(self, state):
        """Called once per policy step (every two ticks)."""
        p = self.p
        idle = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
        tick = self.tick
        self.tick += 2
        if tick < GO_TICK:
            # The kart cannot move yet, so the only useful input is the boost press.
            return {**idle, "acceleration": 1.0 if tick >= BOOST_TICK else 0.0, "curv": 0.0}
        k = next(x for x in state["karts"] if x["id"] == self.slot)
        loc = np.asarray(k["location"], np.float64)
        f = np.asarray(k["front"], np.float64) - loc
        f[1] = 0
        f = unit(f)
        r = np.cross(UP, f)
        v = float(k["speed"])
        idle["curv"] = 0.0
        rescue = {**idle, "rescue": True}
        if self.rescue_hold > 0:
            self.rescue_hold -= 1
            return rescue
        if tick > GO_TICK + 180 and abs(v) < 2.0:
            self.stuck += 2
        else:
            self.stuck = 0
        self.lost = self.lost + 2 if tick > GO_TICK + 180 and not k["is_on_road"] and not k["jumping"] else 0
        if self.stuck > p.stuck_ticks or self.lost > p.lost_ticks:
            self.stuck = self.lost = 0
            self.rescue_hold = 2
            self.drifting = 0
            self.foreign = False
            return rescue
        look = float(np.clip(p.look_base + p.look_time*abs(v), 4.0, p.look_max))
        target = self._target(k, loc, look)
        path = unit(target-loc)
        side = np.cross(UP, path)
        limit = max(self.line.width[int(k["node"])]/2 - 1.0, 0.5)
        shift = self._item_shift(state, loc, f, r, target, k)
        passing = self._pass_shift(state, loc, path, side)
        wanted = float(np.clip(shift + passing*(1.0 - min(1.0, abs(shift))), -limit, limit))
        self.lateral += float(np.clip(wanted - self.lateral, -p.lateral_rate, p.lateral_rate))
        target = target + side*self.lateral
        d = target-loc
        d[1] = 0
        alpha = math.atan2(float(d @ r), float(d @ f))
        # Far from the line the target can be tens of metres away; capping the distance keeps the
        # correction from fading, and a target behind the kart always gets full lock.
        dist = min(max(float(np.linalg.norm(d)), 1.0), look)
        wheel = max(float(k["wheel_base"]), 0.5)
        angle = max(float(k["max_steer_angle"]), 0.02)
        kappa = 2*math.sin(alpha)/dist
        fraction = p.gain*kappa*wheel/math.tan(angle)
        if abs(alpha) > math.pi/2:
            fraction = math.copysign(2.0, alpha)
        steer = float(np.clip(fraction, -1.0, 1.0))

        horizon = max(v*p.drift_horizon, 12.0)
        corner = self.line.corner(k["node"], horizon)
        # Worth skidding only if the corner needs more turn than the minimum a skid imposes at this speed.
        sharp = abs(corner)/horizon > p.drift_ratio*p.skid_low*math.tan(angle)/wheel
        wide = self.line.width[int(k["node"])] >= p.drift_width and bool(k["is_on_road"])
        action = {**idle, "steer": steer, "acceleration": 1.0, "curv": float(np.clip(fraction, -2.0, 2.0))}
        onset = v > p.drift_speed and sharp and wide and corner*alpha > 0 and abs(fraction) > 0.55
        if self.foreign and self.foreign_age <= 6 and onset and corner*self.foreign_dir > 0:
            # The student pressed a few steps early into a skid the teacher would start: adopt it.
            self.foreign = False
            self.drifting = 2*(self.foreign_age + 1)
            self.drift_dir = self.foreign_dir
        if self.foreign:
            pass
        elif self.drifting:
            self.drifting += 2
            near = self.line.corner(k["node"], max(v*0.5, 8.0))
            inward = fraction*self.drift_dir
            finished = abs(near) < p.drift_exit or near*self.drift_dir < 0
            # Leave early only when the skid would carry the kart off the line.
            if (finished and self.drifting >= p.drift_min_ticks) or inward < 0.2 or not k["is_on_road"]:
                self.drifting = 0
                self.drift_ready = tick + p.drift_cooldown
            else:
                action["drift"] = True
                span = p.skid_high - p.skid_low
                action["steer"] = float(np.clip(2*(inward-p.skid_low)/span - 1, -1.0, 1.0))*self.drift_dir
        elif onset and tick >= self.drift_ready:
            self.drifting = 2
            self.drift_dir = 1 if corner > 0 else -1
            action["drift"] = True
            action["steer"] = float(self.drift_dir)
        if not action["drift"]:
            straight = abs(self.line.corner(k["node"], max(v*p.nitro_horizon, 10.0))) < p.nitro_turn
            action["nitro"] = bool(k["energy"] > 0 and abs(steer) < p.nitro_steer and straight)
            # Hysteresis: a brake that releases as soon as speed dips would chatter every other step.
            hard = abs(corner) > p.brake_turn and abs(steer) > p.brake_steer
            self.braking = hard and v > (p.brake_speed - p.brake_hold if self.braking else p.brake_speed)
            if self.braking:
                action.update(acceleration=0.0, brake=True)
        action["fire"] = bool(self._fire(state, k, loc, f, r))
        return action
