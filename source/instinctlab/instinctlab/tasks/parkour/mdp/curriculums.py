from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_parkour(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    survival_ratio: float = 0.9,
    min_goal_successes: int = 1,
    min_goal_progress: float = 0.5,
    stand_tracking_threshold: tuple[float, float] = (0.5, 0.8),
) -> torch.Tensor:
    """Update terrain levels from task success instead of velocity reward alone.

    Position-controlled terrains advance after reaching a meaningful target and
    surviving the episode. Random-velocity terrains use Go2-style maximum travel
    distance. Zero-command terrains advance only when the robot survives while
    remaining stable.
    """
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")

    episode_steps = env.episode_length_buf[env_ids]
    has_episode = episode_steps > 0
    episode_fraction = episode_steps.float() / float(env.max_episode_length)
    survived = episode_fraction >= survival_ratio

    goal_attempts = command.metrics["goal_attempts"][env_ids]
    goal_successes = command.metrics["goal_successes"][env_ids]
    best_goal_progress = command.metrics["best_goal_progress"][env_ids]
    random_velocity = command.random_velocity_indices[env_ids]
    has_goal_attempt = goal_attempts > 0

    # Goal-based parkour terrains: reaching the target demonstrates obstacle
    # traversal. Random standing samples on these terrains remain neutral.
    goal_terrain = ~random_velocity
    goal_solved = goal_successes >= min_goal_successes
    move_up_goal = has_episode & goal_terrain & has_goal_attempt & survived & goal_solved
    move_down_goal = (
        has_episode & goal_terrain & has_goal_attempt & ~goal_solved & (best_goal_progress < min_goal_progress)
    )

    # Random-velocity terrains follow the Go2 curriculum using maximum episode
    # displacement. The integrated command distance makes the demotion test
    # independent of command resampling frequency.
    max_move_distance = command.metrics["max_move_distance"][env_ids]
    commanded_distance = command.metrics["commanded_distance_xy"][env_ids]
    moving_random = random_velocity & (commanded_distance > 1e-3)
    terrain_cfg = terrain.cfg.terrain_generator
    sub_terrain_border_width = getattr(terrain_cfg, "sub_terrain_border_width", 0.0) or 0.0
    terrain_length = max(0.0, terrain_cfg.size[0] - 2.0 * sub_terrain_border_width)
    move_up_random = has_episode & moving_random & survived & (max_move_distance > terrain_length / 2)
    move_down_random = has_episode & moving_random & (
        ~survived | (max_move_distance < commanded_distance * 0.5)
    )

    # Dedicated zero-command terrain: completing the episode with high linear
    # and yaw tracking scores means the robot remained stationary and stable.
    standing_random = random_velocity & ~moving_random
    tracking_xy = command.metrics["tracking_exp_vel_xy"][env_ids]
    tracking_yaw = command.metrics["tracking_exp_vel_yaw"][env_ids]
    standing_good = (tracking_xy >= stand_tracking_threshold[1]) & (tracking_yaw >= stand_tracking_threshold[1])
    standing_poor = (tracking_xy < stand_tracking_threshold[0]) | (tracking_yaw < stand_tracking_threshold[0])
    move_up_standing = has_episode & standing_random & survived & standing_good
    move_down_standing = has_episode & standing_random & (~survived | standing_poor)

    move_up = move_up_goal | move_up_random | move_up_standing
    move_down = (move_down_goal | move_down_random | move_down_standing) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
