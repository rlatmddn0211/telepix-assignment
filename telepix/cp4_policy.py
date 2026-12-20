"""Shared ACT preprocessing, causal state history and observation-only inference."""

from bisect import bisect_right
from collections import deque
from itertools import accumulate

import numpy as np
import torch

from .act_smoke import CAMERAS, CHUNK, EXECUTE, STATE, build_policy as make_act

HISTORY = 20  # 1 s at the 20 Hz control rate, independent of the prediction rate.
ENSEMBLE_DECAY = 0.01  # ACT exponential weights, index zero is the oldest forecast.


def build_policy(device, history=False):
    return make_act(device, state_dim=14 if history else 7)


class HistoryDataset(torch.utils.data.Dataset):
    """Append the same episode's normalized state from one second earlier."""

    def __init__(self, base):
        self.base = base
        self.lengths = base.lengths
        self.ends = list(accumulate(self.lengths))
        if not self.ends or min(self.lengths) <= 0 or self.ends[-1] != len(base):
            raise ValueError("Invalid episode lengths")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        start = self.ends[episode-1] if episode else 0
        row = self.base[index]
        previous = self.base[max(start, index-HISTORY)][STATE]
        return {**row, STATE: torch.cat((row[STATE], previous))}


class PolicyError(ValueError):
    """A malformed observation or prediction must stop this trial."""


def _stats(info, name):
    stats = info["stats"][name]
    mu, std = (torch.tensor(stats[k], dtype=torch.float32) for k in ("mean", "std"))
    if (mu.shape != (7,) or std.shape != (7,) or not torch.isfinite(mu).all()
            or not torch.isfinite(std).all() or (std < 0).any()):
        raise ValueError(f"Invalid statistics for {name}")
    return mu, std.clamp_min(info["floor"])


class ACTRunner:
    """One policy, one action queue. Call step exactly once per new 20 Hz state."""

    def __init__(self, policy, info, execute=EXECUTE, *, ensemble="none"):
        if execute not in (1, EXECUTE):
            raise ValueError("Execute either one or four actions at a time")
        modes = ("none", "gripper_pair") if execute == EXECUTE else ("none", "gripper_exp", "all_exp")
        if ensemble not in modes:
            raise ValueError(f"Invalid ensemble {ensemble!r} for execute={execute}")
        if info["fps"] != 20 or info["chunk"] != CHUNK or info["floor"] != 1e-6:
            raise ValueError("Incompatible CP3 metadata")
        features = policy.config.input_features
        if set(features) != {*CAMERAS, STATE} or features[STATE].shape not in ((7,), (14,)):
            raise ValueError("Expected two cameras and 7 or 14 measured state features")
        self.history = features[STATE].shape == (14,)
        self.policy = policy.eval()
        self.device = next(policy.parameters()).device
        self.execute = execute
        self.ensemble = ensemble
        self._forecasts = deque(maxlen=2 if ensemble == "gripper_pair" else CHUNK)
        self.state_mean, self.state_scale = _stats(info, STATE)
        self.action_mean, self.action_scale = _stats(info, "action")
        self.states = deque(maxlen=HISTORY+1)
        self.queue = deque()
        self.reset()

    def reset(self):
        self.policy.reset()
        self.states.clear()
        self.queue.clear()
        self._forecasts.clear()
        self.last_chunk = None
        self.queries = 0

    @property
    def needs_images(self):
        return not self.queue

    def _commands(self):
        """Combine predictions for the same execution tick, before motion limiting."""
        commands = self.last_chunk[:self.execute].copy()
        if self.ensemble == "none":
            return commands
        self._forecasts.append(self.last_chunk.copy())
        n = len(self._forecasts)
        if n == 1:
            return commands
        if self.ensemble == "gripper_pair":
            # At a 5 Hz query, the previous prediction is four controls older.
            old = self._forecasts[0][self.execute:2*self.execute, 6]
            commands[:, 6] = (old + commands[:, 6]) * 0.5
        else:
            # At 20 Hz the oldest chunk predicts now in slot n-1, the newest in 0.
            aligned = np.stack([c[n-1-i] for i, c in enumerate(self._forecasts)])
            weights = np.exp(-ENSEMBLE_DECAY * np.arange(n))
            channels = slice(None) if self.ensemble == "all_exp" else 6
            commands[0, channels] = np.average(aligned[:, channels], axis=0, weights=weights)
        return commands

    def _observation(self, images):
        if images is None or set(images) != {"external", "wrist"}:
            raise PolicyError("Expected external and wrist RGB only")
        state = self.states[-1]
        if self.history:
            state = torch.cat((state, self.states[0]))
        obs = {STATE: state.unsqueeze(0).to(self.device)}
        for key in CAMERAS:
            rgb = images[key.rsplit(".", 1)[1]]
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (240, 320, 3):
                raise PolicyError(f"Invalid camera image: {key}")
            chw = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
            obs[key] = chw.contiguous().float().div_(255).unsqueeze(0).to(self.device)
        return obs

    @torch.inference_mode()
    def step(self, measured, images=None):
        state = torch.as_tensor(measured, dtype=torch.float32, device="cpu")
        if state.shape != (7,) or not torch.isfinite(state).all():
            raise PolicyError("Invalid joint angles or measured jaw gap")
        self.states.append((state - self.state_mean) / self.state_scale)
        if self.needs_images:
            chunk = self.policy.predict_action_chunk(self._observation(images))
            if not isinstance(chunk, torch.Tensor) or chunk.shape != (1, CHUNK, 7):
                raise PolicyError("Invalid ACT chunk shape")
            physical = chunk[0].float().cpu() * self.action_scale + self.action_mean
            if not torch.isfinite(physical).all():
                raise PolicyError("Non-finite ACT action")
            self.last_chunk = physical.double().numpy()
            self.queue.extend(self._commands())
            self.queries += 1
        elif images is not None:
            raise PolicyError("Unexpected images while actions remain queued")
        return self.queue.popleft()
