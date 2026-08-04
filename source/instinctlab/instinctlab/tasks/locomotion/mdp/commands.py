"""Velocity-command generators for locomotion tasks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class SlowUniformVelocityCommand(UniformVelocityCommand):
    """Uniform velocity commands with a dedicated slow linear-speed bucket."""

    cfg: SlowUniformVelocityCommandCfg

    def __init__(self, cfg: SlowUniformVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_slow_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        random = torch.empty(len(env_ids), device=self.device)
        self.is_slow_env[env_ids] = random.uniform_(0.0, 1.0) <= self.cfg.rel_slow_envs
        slow_ids = env_ids[self.is_slow_env[env_ids]]
        if len(slow_ids) == 0:
            return

        min_speed, max_speed = self.cfg.slow_lin_vel_range
        speed = torch.empty(len(slow_ids), device=self.device).uniform_(min_speed, max_speed)
        heading = torch.empty(len(slow_ids), device=self.device).uniform_(-torch.pi, torch.pi)
        self.vel_command_b[slow_ids, 0] = speed * torch.cos(heading)
        self.vel_command_b[slow_ids, 1] = speed * torch.sin(heading)


@configclass
class SlowUniformVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for uniform commands with explicit slow-walk coverage."""

    class_type: type = SlowUniformVelocityCommand

    rel_slow_envs: float = 0.0
    """Fraction of environments assigned a slow linear-speed command."""

    slow_lin_vel_range: tuple[float, float] = (0.1, 0.35)
    """Magnitude range for slow planar velocity commands in m/s."""

    def __post_init__(self):
        if not 0.0 <= self.rel_slow_envs <= 1.0:
            raise ValueError(f"rel_slow_envs must be in [0, 1], received {self.rel_slow_envs}.")
        min_speed, max_speed = self.slow_lin_vel_range
        if min_speed < 0.0 or max_speed < min_speed:
            raise ValueError(
                "slow_lin_vel_range must satisfy 0 <= min <= max, "
                f"received {self.slow_lin_vel_range}."
            )
