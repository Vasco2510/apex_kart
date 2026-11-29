"""Submitted agent: acts from the RGB frame only, plus its own short memory."""
from collections import deque
import numpy as np
import torch
from stk_agent import Action
from policy import HISTORY, STACK, Net, halve, stored

GO_TICK = 301        # The grid is released at this tick on every track.
BOOST_TICK = 246     # First pressing accelerate inside ticks 240-256 earns the full start boost.
SKID_LOW, SKID_HIGH = 0.75, 2.0   # Inside a skid steer only moves the turn rate between these multiples.


def skid_steer(curv, direction):
    """Steer that asks a skid in `direction` for curvature `curv`; the inverse of the training relabel."""
    inward = curv*direction
    return float(np.clip(2*(inward - SKID_LOW)/(SKID_HIGH - SKID_LOW) - 1, -1.0, 1.0))*direction


class Agent:
    def __init__(self, config):
        self.config = config
        torch.set_num_threads(int(config.get("threads", 2)))
        self.device = torch.device(config.get("device", "cpu"))
        self.ticks_per_step = 60 // int(config.get("policy_hz", 30))
        self.boost_tick = int(config.get("boost_tick", BOOST_TICK))
        self.net = Net()
        state = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
        self.net.load_state_dict(state["net"])
        self.net.to(self.device).eval()
        self.feed_prev_drift = bool(state.get("feed_prev_drift", True))
        self.fire_above = float(config.get("fire_above", 0.5))
        self.drift_on = float(config.get("drift_on", 0.6))
        self.drift_off = float(config.get("drift_off", 0.35))
        self.drift_max = int(config.get("drift_max_steps", 200))     # Only catches a latched head.
        self.drift_rest = int(config.get("drift_cooldown_steps", 30))  # The teacher waits 60 ticks too.
        self.stuck_above = float(config.get("stuck_above", 0.6))
        self.stuck_steps = int(config.get("stuck_streak", 12))
        # A rescue also fires when most of a window looks stopped or off the road; one misread frame must not reset it.
        self.slow_window = deque(maxlen=int(config.get("slow_steps", 60)))
        self.off_window = deque(maxlen=int(config.get("lost_steps", 105)))
        self.window_share = float(config.get("window_share", 0.8))
        self.reset()

    def reset(self):
        self.step = 0
        self.frames = deque(maxlen=HISTORY)
        self.drifting = 0
        self.drift_dir = 0
        self.drift_cooldown = 0
        self.exec_drift = False
        self.exec_dir = 0
        self.exec_len = 0
        self.was_firing = False
        self.stuck_streak = 0
        self.rescue_left = 0
        self.rescue_block = 0
        self.speed_ema = 0.0
        self.road_ema = 1.0
        self.slow_window.clear()
        self.off_window.clear()

    def _full(self, window):
        return len(window) == window.maxlen and sum(window) >= self.window_share*window.maxlen

    def _start_rescue(self):
        self.slow_window.clear()
        self.off_window.clear()
        self.stuck_streak = 0
        self.drifting = 0
        self.drift_cooldown = 45     # No skid during the rescue animation.
        self.rescue_left = 2
        self.rescue_block = 150      # The rescue animation takes seconds; do not trigger it again meanwhile.

    def _rescue(self, tick, speed, on_road, stuck):
        """Vision-only safety net: rescue when the net says stuck, or the gauge reads stopped, for long enough."""
        if self.rescue_block > 0:
            self.rescue_block -= 1
        if self.rescue_left > 0:
            self.rescue_left -= 1
            return True
        self.speed_ema = 0.7*self.speed_ema + 0.3*speed
        self.road_ema = 0.7*self.road_ema + 0.3*on_road
        if tick > GO_TICK + 120:
            self.slow_window.append(self.speed_ema < 2.5)
            self.off_window.append(self.road_ema < 0.5)
            self.stuck_streak = self.stuck_streak + 1 if stuck > self.stuck_above else 0
        wanted = (self._full(self.slow_window) or self._full(self.off_window)
                  or self.stuck_streak >= self.stuck_steps)
        if wanted and self.rescue_block == 0:
            self._start_rescue()
            return True
        return False

    def _steer(self, curv, p_drift, speed, on_road):
        """Skid with hysteresis and a length cap, and translate curvature into steer for the current skid state."""
        if self.drift_cooldown > 0:
            self.drift_cooldown -= 1
        if self.drifting:
            # The teacher also leaves a skid once the corner no longer pulls into it.
            if p_drift < self.drift_off or self.drifting >= self.drift_max or curv*self.drift_dir < 0.2:
                self.drifting = 0
                self.drift_cooldown = self.drift_rest
            else:
                self.drifting += 1
                return skid_steer(curv, self.drift_dir), True
        elif (p_drift > self.drift_on and abs(curv) > 0.55 and self.drift_cooldown == 0
              and speed > 14.0 and on_road > 0.5):
            self.drifting = 1
            self.drift_dir = 1 if curv >= 0 else -1
            return float(self.drift_dir), True
        return float(np.clip(curv, -1.0, 1.0)), False

    def sync(self, action):
        """Training only: after a teacher override, align the skid, fire and rescue memory with what was executed.

        Inside a skid the executed steer is remapped and often points against the skid, so the direction
        is only ever read on the onset step, where both the teacher and the agent steer exactly +/-dir.
        """
        if action["drift"]:
            if not self.exec_drift:
                self.exec_dir = 1 if action["steer"] >= 0 else -1
                self.exec_len = 0
            self.exec_len += 1
            if not self.drifting or self.drift_dir != self.exec_dir:
                self.drifting, self.drift_dir = self.exec_len, self.exec_dir
            self.drift_cooldown = 0
        else:
            self.drifting = 0
        self.exec_drift = bool(action["drift"])
        self.was_firing = bool(action["fire"])
        if action["rescue"] and self.rescue_left == 0 and self.rescue_block == 0:
            self._start_rescue()
            self.rescue_left = 0

    @torch.inference_mode()
    def act(self, rgb):
        tick = self.step*self.ticks_per_step
        self.step += 1
        self.frames.appendleft(stored(halve(rgb)))
        if tick < GO_TICK:
            return Action(acceleration=1.0 if tick >= self.boost_tick else 0.0)
        stack = np.stack([self.frames[min(k, len(self.frames)-1)] for k in STACK]).transpose(0, 3, 1, 2)
        prev = float(self.drifting > 0) if self.feed_prev_drift else 0.0
        out = self.net(torch.from_numpy(stack[None]).to(self.device), torch.tensor([prev], device=self.device))
        p = torch.sigmoid(out["buttons"][0]).tolist()
        status = torch.sigmoid(out["status"][0]).tolist()
        speed = out["aux"][0, 0].item()*30
        rescue = self._rescue(tick, speed, status[0], status[1])
        steer, drift = (0.0, False) if rescue else self._steer(out["steer"].item(), p[3], speed, status[0])
        # The game fires on a press, so a held button would never use the next item.
        self.was_firing = p[4] > self.fire_above and not self.was_firing
        return Action(steer=steer, acceleration=float(p[0] > 0.5), brake=p[1] > 0.5, nitro=p[2] > 0.5,
                      drift=drift, fire=self.was_firing, rescue=rescue)

    def close(self):
        pass
