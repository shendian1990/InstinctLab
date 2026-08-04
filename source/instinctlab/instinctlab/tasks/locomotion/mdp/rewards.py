# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab.utils.string import resolve_matching_names_values

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold_min: float,
    threshold_max: float,
    command_threshold: float,
) -> torch.Tensor:
    """Reward feet while their current air time is within a useful interval."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    current_air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    in_range = torch.logical_and(current_air_time > threshold_min, current_air_time < threshold_max)
    reward = torch.sum(in_range.float(), dim=1)

    in_air = current_air_time > 0.0
    mean_air_time = torch.sum(current_air_time * in_air.float()) / torch.clamp(torch.sum(in_air), min=1)
    env.extras.setdefault("step", {})["Metrics/air_time_mean"] = mean_air_time

    command = env.command_manager.get_command(command_name)
    total_command = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    reward *= total_command > command_threshold
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def soft_landing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str | None = None,
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize high foot-contact forces on the first control step after landing."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_magnitude = torch.linalg.norm(forces, dim=-1)
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]

    landing_impact = force_magnitude * first_contact.float()
    cost = torch.sum(landing_impact, dim=1)

    num_landings = torch.sum(first_contact.float())
    mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1.0)
    # InstinctLab consumes per-control-step reward metrics from ``extras["step"]``.
    # robot_lab uses ``extras["log"]``, which is reserved here for episode/reset data.
    env.extras.setdefault("step", {})["Metrics/landing_force_mean"] = mean_landing_force

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        linear_norm = torch.linalg.norm(command[:, :2], dim=1)
        angular_norm = torch.abs(command[:, 2])
        cost *= (linear_norm + angular_norm > command_threshold).float()
    return cost


class GaitReward(ManagerTermBase):
    """Reward a two-pair quadruped gait such as a diagonal trot."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.std = float(cfg.params["std"])
        self.command_name = cfg.params["command_name"]
        self.max_err = float(cfg.params["max_err"])
        self.velocity_threshold = float(cfg.params["velocity_threshold"])
        self.command_threshold = float(cfg.params["command_threshold"])
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]

        synced_feet_pair_names = cfg.params["synced_feet_pair_names"]
        if len(synced_feet_pair_names) != 2 or any(len(pair) != 2 for pair in synced_feet_pair_names):
            raise ValueError("GaitReward requires exactly two synchronized pairs of feet.")
        self.synced_feet_pairs = [
            self.contact_sensor.find_bodies(pair_names)[0] for pair_names in synced_feet_pair_names
        ]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std: float,
        command_name: str,
        max_err: float,
        velocity_threshold: float,
        command_threshold: float,
        synced_feet_pair_names: tuple[tuple[str, str], tuple[str, str]],
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        del std, command_name, max_err, velocity_threshold, command_threshold
        del synced_feet_pair_names, asset_cfg, sensor_cfg

        pair_0, pair_1 = self.synced_feet_pairs
        sync_reward = self._sync_reward(pair_0[0], pair_0[1]) * self._sync_reward(pair_1[0], pair_1[1])
        async_reward = (
            self._async_reward(pair_0[0], pair_1[0])
            * self._async_reward(pair_0[1], pair_1[1])
            * self._async_reward(pair_0[0], pair_1[1])
            * self._async_reward(pair_1[0], pair_0[1])
        )

        command = env.command_manager.get_command(self.command_name)
        command_magnitude = torch.linalg.norm(command, dim=1)
        body_speed = torch.linalg.norm(self.asset.data.root_com_lin_vel_b[:, :2], dim=1)
        active = torch.logical_or(
            command_magnitude > self.command_threshold,
            body_speed > self.velocity_threshold,
        )
        reward = torch.where(active, sync_reward * async_reward, 0.0)
        upright_scale = torch.clamp(-self.asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
        return reward * upright_scale

    def _sync_reward(self, foot_0: int, foot_1: int) -> torch.Tensor:
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        air_error = torch.clamp(torch.square(air_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        contact_error = torch.clamp(
            torch.square(contact_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2
        )
        return torch.exp(-(air_error + contact_error) / self.std)

    def _async_reward(self, foot_0: int, foot_1: int) -> torch.Tensor:
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        error_0 = torch.clamp(
            torch.square(air_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2
        )
        error_1 = torch.clamp(
            torch.square(contact_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2
        )
        return torch.exp(-(error_0 + error_1) / self.std)


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track planar velocity in the body frame, as in robot_lab."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b[:, :2]),
        dim=1,
    )
    reward = torch.exp(-lin_vel_error / std**2)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track yaw velocity in the body frame, as in robot_lab."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b[:, 2]
    )
    reward = torch.exp(-ang_vel_error / std**2)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Reward tracking of planar velocity commands in the gravity-aligned robot frame."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize default-pose offsets at near-zero command, as in robot_lab."""
    reward = torch.sum(
        torch.abs(
            env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
            - env.scene[asset_cfg.name].data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) < command_threshold
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids] * asset.data.applied_torque[:, asset_cfg.joint_ids]),
        dim=1,
    )


def hip_pos_deviation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize squared hip-joint offsets from the default pose."""
    asset: Articulation = env.scene[asset_cfg.name]
    error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(error), dim=1)


class VariablePostureReward(ManagerTermBase):
    """Reward closeness to the default pose with command-dependent tolerances."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset: Articulation = env.scene[asset_cfg.name]
        joint_names = asset_cfg.joint_names if asset_cfg.joint_names is not None else asset.joint_names
        self.std_standing = self._resolve_std(cfg.params["std_standing"], joint_names, env.device)
        self.std_walking = self._resolve_std(cfg.params["std_walking"], joint_names, env.device)
        self.std_running = self._resolve_std(cfg.params["std_running"], joint_names, env.device)

    @staticmethod
    def _resolve_std(std_by_joint: dict[str, float], joint_names: list[str], device: str) -> torch.Tensor:
        _, _, values = resolve_matching_names_values(std_by_joint, joint_names)
        std = torch.tensor(values, device=device, dtype=torch.float32)
        if torch.any(std <= 0):
            raise ValueError(f"VariablePostureReward standard deviations must be positive. Received: {values}")
        return std

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std_standing: dict[str, float],
        std_walking: dict[str, float],
        std_running: dict[str, float],
        asset_cfg: SceneEntityCfg,
        command_name: str,
        walking_threshold: float = 0.5,
        running_threshold: float = 1.5,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running
        asset: Articulation = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        standing = total_speed < walking_threshold
        running = total_speed >= running_threshold
        walking = torch.logical_not(torch.logical_or(standing, running))
        std = (
            self.std_standing * standing.unsqueeze(1)
            + self.std_walking * walking.unsqueeze(1)
            + self.std_running * running.unsqueeze(1)
        )
        joint_error = (
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        )
        reward = torch.exp(-torch.mean(torch.square(joint_error) / torch.square(std), dim=1))
        reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
        return reward


def joint_mirror(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    reward = torch.sum(contact, dim=-1).float()
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < 0.1
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w.unsqueeze(1)
    foot_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w.unsqueeze(1)
    foot_pos_b = torch.zeros_like(foot_pos)
    foot_vel_b = torch.zeros_like(foot_vel)
    for index in range(len(asset_cfg.body_ids)):
        foot_pos_b[:, index, :] = quat_apply_inverse(asset.data.root_quat_w, foot_pos[:, index, :])
        foot_vel_b[:, index, :] = quat_apply_inverse(asset.data.root_quat_w, foot_vel[:, index, :])
    foot_z_error = torch.square(foot_pos_b[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(foot_vel_b[:, :, :2], dim=2))
    reward = torch.sum(foot_z_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


class FeetClearance(ManagerTermBase):
    """Penalize insufficient swing-foot clearance.

    When downward foot height sensors are provided, clearance is measured from the
    foot sole to the highest sampled terrain point. Otherwise, the latest contact
    height supports environments that do not configure foot height sensors.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.sensor_cfg: SceneEntityCfg = cfg.params["sensor_cfg"]
        self.asset: RigidObject = env.scene[self.asset_cfg.name]
        num_feet = len(self.asset_cfg.body_ids)
        self.height_sensor_names: tuple[str, ...] = tuple(cfg.params.get("height_sensor_names") or ())
        if self.height_sensor_names and len(self.height_sensor_names) != num_feet:
            raise ValueError(
                f"FeetClearance received {len(self.height_sensor_names)} height sensors for {num_feet} feet."
            )
        self.height_sensors: tuple[RayCaster, ...] = tuple(
            env.scene[sensor_name] for sensor_name in self.height_sensor_names
        )
        collision_offset = cfg.params.get("foot_collision_offset")
        self.foot_collision_offset = (
            torch.tensor(collision_offset, device=env.device, dtype=torch.float32).view(1, 1, 3)
            if collision_offset is not None
            else None
        )
        self.contact_height = torch.zeros((env.num_envs, num_feet), device=env.device)
        self.has_contact_height = torch.zeros((env.num_envs, num_feet), dtype=torch.bool, device=env.device)

    def _terrain_clearance(
        self, foot_height: torch.Tensor, foot_height_offset: float, foot_collision_radius: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sole clearance and a mask indicating valid terrain ray hits."""
        ray_hits = torch.stack([sensor.data.ray_hits_w[..., 2] for sensor in self.height_sensors], dim=1)
        finite_hits = torch.isfinite(ray_hits)
        terrain_height = torch.where(finite_hits, ray_hits, -torch.inf).amax(dim=-1)
        valid = finite_hits.any(dim=-1)
        if self.foot_collision_offset is not None:
            foot_quat = self.asset.data.body_quat_w[:, self.asset_cfg.body_ids]
            offset = self.foot_collision_offset.expand(foot_quat.shape[0], foot_quat.shape[1], 3)
            sole_height = foot_height + quat_apply(foot_quat, offset)[..., 2] - foot_collision_radius
        else:
            sole_height = foot_height - foot_height_offset
        clearance = torch.clamp(sole_height - terrain_height, min=0.0)
        return clearance, valid

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.contact_height[env_ids] = 0.0
        self.has_contact_height[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        target_clearance: float,
        command_threshold: float,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        height_sensor_names: tuple[str, ...] | list[str] | None = None,
        foot_height_offset: float = 0.0,
        foot_collision_offset: tuple[float, float, float] | None = None,
        foot_collision_radius: float = 0.0,
    ) -> torch.Tensor:
        del asset_cfg, sensor_cfg, height_sensor_names, foot_collision_offset
        contact_sensor: ContactSensor = env.scene.sensors[self.sensor_cfg.name]
        foot_height = self.asset.data.body_pos_w[:, self.asset_cfg.body_ids, 2]
        foot_vel_xy = self.asset.data.body_lin_vel_w[:, self.asset_cfg.body_ids, :2]
        forces = torch.linalg.norm(contact_sensor.data.net_forces_w[:, self.sensor_cfg.body_ids], dim=-1)
        contacts = forces > 1.0

        self.contact_height = torch.where(contacts, foot_height, self.contact_height)
        self.has_contact_height |= contacts
        in_air = torch.logical_and(torch.logical_not(contacts), self.has_contact_height)
        contact_relative_clearance = torch.clamp(foot_height - self.contact_height, min=0.0)
        if self.height_sensors:
            terrain_clearance, valid_terrain = self._terrain_clearance(
                foot_height, foot_height_offset, foot_collision_radius
            )
            # Missing terrain hits are treated conservatively as zero clearance;
            # do not mix takeoff-relative height into terrain-relative semantics.
            clearance = torch.where(valid_terrain, terrain_clearance, torch.zeros_like(terrain_clearance))
        else:
            clearance = contact_relative_clearance
        deficit = torch.relu(target_clearance - clearance)
        cost = torch.sum(deficit * torch.linalg.norm(foot_vel_xy, dim=-1) * in_air.float(), dim=1)

        command = env.command_manager.get_command(command_name)
        total_command = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        cost *= total_command > command_threshold
        cost *= torch.clamp(-self.asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
        return cost


class FeetSwingHeight(ManagerTermBase):
    """Penalize steps whose peak swing-foot clearance is too low.

    Downward foot height sensors provide terrain-relative sole clearance on rough
    terrain. The latest contact height supports environments that do not configure
    foot height sensors.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.sensor_cfg: SceneEntityCfg = cfg.params["sensor_cfg"]
        self.asset: RigidObject = env.scene[self.asset_cfg.name]
        num_feet = len(self.asset_cfg.body_ids)
        self.height_sensor_names: tuple[str, ...] = tuple(cfg.params.get("height_sensor_names") or ())
        if self.height_sensor_names and len(self.height_sensor_names) != num_feet:
            raise ValueError(
                f"FeetSwingHeight received {len(self.height_sensor_names)} height sensors for {num_feet} feet."
            )
        self.height_sensors: tuple[RayCaster, ...] = tuple(
            env.scene[sensor_name] for sensor_name in self.height_sensor_names
        )
        collision_offset = cfg.params.get("foot_collision_offset")
        self.foot_collision_offset = (
            torch.tensor(collision_offset, device=env.device, dtype=torch.float32).view(1, 1, 3)
            if collision_offset is not None
            else None
        )
        self.contact_height = torch.zeros((env.num_envs, num_feet), device=env.device)
        self.peak_clearance = torch.zeros((env.num_envs, num_feet), device=env.device)
        self.has_contact_height = torch.zeros((env.num_envs, num_feet), dtype=torch.bool, device=env.device)

    def _terrain_clearance(
        self, foot_height: torch.Tensor, foot_height_offset: float, foot_collision_radius: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sole clearance and a mask indicating valid terrain ray hits."""
        ray_hits = torch.stack([sensor.data.ray_hits_w[..., 2] for sensor in self.height_sensors], dim=1)
        finite_hits = torch.isfinite(ray_hits)
        terrain_height = torch.where(finite_hits, ray_hits, -torch.inf).amax(dim=-1)
        valid = finite_hits.any(dim=-1)
        if self.foot_collision_offset is not None:
            foot_quat = self.asset.data.body_quat_w[:, self.asset_cfg.body_ids]
            offset = self.foot_collision_offset.expand(foot_quat.shape[0], foot_quat.shape[1], 3)
            sole_height = foot_height + quat_apply(foot_quat, offset)[..., 2] - foot_collision_radius
        else:
            sole_height = foot_height - foot_height_offset
        clearance = torch.clamp(sole_height - terrain_height, min=0.0)
        return clearance, valid

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.contact_height[env_ids] = 0.0
        self.peak_clearance[env_ids] = 0.0
        self.has_contact_height[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        target_clearance: float,
        command_threshold: float,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        height_sensor_names: tuple[str, ...] | list[str] | None = None,
        foot_height_offset: float = 0.0,
        foot_collision_offset: tuple[float, float, float] | None = None,
        foot_collision_radius: float = 0.0,
    ) -> torch.Tensor:
        del asset_cfg, sensor_cfg, height_sensor_names, foot_collision_offset
        contact_sensor: ContactSensor = env.scene.sensors[self.sensor_cfg.name]
        foot_height = self.asset.data.body_pos_w[:, self.asset_cfg.body_ids, 2]
        forces = torch.linalg.norm(contact_sensor.data.net_forces_w[:, self.sensor_cfg.body_ids], dim=-1)
        contacts = forces > 1.0
        first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, self.sensor_cfg.body_ids]
        valid_landing = torch.logical_and(first_contact, self.has_contact_height)

        in_air = torch.logical_and(torch.logical_not(contacts), self.has_contact_height)
        contact_relative_clearance = torch.clamp(foot_height - self.contact_height, min=0.0)
        if self.height_sensors:
            terrain_clearance, valid_terrain = self._terrain_clearance(
                foot_height, foot_height_offset, foot_collision_radius
            )
            # Missing terrain hits are treated conservatively as zero clearance;
            # do not mix takeoff-relative height into terrain-relative semantics.
            clearance = torch.where(valid_terrain, terrain_clearance, torch.zeros_like(terrain_clearance))
        else:
            clearance = contact_relative_clearance
        self.peak_clearance = torch.where(
            in_air,
            torch.maximum(self.peak_clearance, clearance),
            self.peak_clearance,
        )

        error = torch.relu(1.0 - self.peak_clearance / target_clearance)
        cost = torch.sum(torch.square(error) * valid_landing.float(), dim=1)
        num_landings = torch.sum(valid_landing.float())
        mean_peak_clearance = torch.sum(self.peak_clearance * valid_landing.float()) / torch.clamp(
            num_landings, min=1.0
        )
        env.extras.setdefault("step", {})["Metrics/peak_clearance_mean"] = mean_peak_clearance

        self.contact_height = torch.where(contacts, foot_height, self.contact_height)
        self.has_contact_height |= contacts
        self.peak_clearance = torch.where(first_contact, torch.zeros_like(self.peak_clearance), self.peak_clearance)

        command = env.command_manager.get_command(command_name)
        total_command = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        cost *= total_command > command_threshold
        cost *= torch.clamp(-self.asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
        return cost


def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    command_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize world-frame planar velocity of feet that are in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    )
    asset: RigidObject = env.scene[asset_cfg.name]
    slip_speed = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    cost = torch.sum(torch.square(slip_speed) * contacts.float(), dim=1)

    num_contacts = torch.sum(contacts.float())
    mean_slip_speed = torch.sum(slip_speed * contacts.float()) / torch.clamp(num_contacts, min=1.0)
    env.extras.setdefault("step", {})["Metrics/slip_velocity_mean"] = mean_slip_speed

    command = env.command_manager.get_command(command_name)
    total_command = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    cost *= total_command > command_threshold
    cost *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return cost


def upright(
    env: ManagerBasedRLEnv,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward an upright base with a bounded exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    tilt_error = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return torch.exp(-tilt_error / std**2)


def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        ray_hits = sensor.data.ray_hits_w[..., 2]
        if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
            adjusted_target_height = asset.data.root_link_pos_w[:, 2]
        else:
            adjusted_target_height = target_height + torch.mean(ray_hits, dim=1)
    else:
        adjusted_target_height = target_height
    reward = torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(asset.data.root_lin_vel_b[:, 2])
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def undesired_contacts(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    reward = torch.sum(is_contact, dim=1).float()
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward
