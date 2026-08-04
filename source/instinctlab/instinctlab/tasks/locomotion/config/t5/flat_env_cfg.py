import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg, mdp
from isaaclab.managers import EventTermCfg as Event
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import instinctlab.envs.mdp as instinct_mdp
import instinctlab.tasks.locomotion.mdp as locomotion_mdp
from instinctlab.assets.resources.t5.t5 import (
    T5_ACTION_SCALE,
    T5_CFG,
    T5_NOMINAL_BASE_HEIGHT,
)

T5_FOOT_NAMES = ("FL_foot_link", "FR_foot_link", "RL_foot_link", "RR_foot_link")
T5_FOOT_HEIGHT_SENSOR_NAMES = (
    "fl_foot_height_scanner",
    "fr_foot_height_scanner",
    "rl_foot_height_scanner",
    "rr_foot_height_scanner",
)
T5_FOOT_COLLISION_OFFSET = (0.008, 0.0, 0.003)
T5_FOOT_COLLISION_RADIUS = 0.026


def t5_foot_height_scanner(foot_name: str) -> RayCasterCfg:
    """Create a conservative local terrain-height scanner for one T5 foot."""
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{foot_name}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.008, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.04, size=[0.04, 0.04]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )

# ============================================================================
# Scene Configuration
# ============================================================================


@configclass
class T5FlatSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot = T5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    fl_foot_height_scanner = t5_foot_height_scanner("FL_foot_link")
    fr_foot_height_scanner = t5_foot_height_scanner("FR_foot_link")
    rl_foot_height_scanner = t5_foot_height_scanner("RL_foot_link")
    rr_foot_height_scanner = t5_foot_height_scanner("RR_foot_link")
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


# ============================================================================
# Actions Configuration
# ============================================================================


@configclass
class T5FlatActionsCfg:
    joint_pos = instinct_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=T5_ACTION_SCALE, use_default_offset=True
    )


# ============================================================================
# Commands Configuration
# ============================================================================


@configclass
class T5FlatCommandsCfg:
    base_velocity = locomotion_mdp.SlowUniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,
        rel_slow_envs=0.15,
        slow_lin_vel_range=(0.1, 0.35),
        rel_heading_envs=0.5,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=locomotion_mdp.SlowUniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
        ),
    )


# ============================================================================
# Observations Configuration
# ============================================================================


@configclass
class T5FlatPolicyObsCfg(ObsGroup):
    base_ang_vel = ObsTerm(func=instinct_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(
        func=instinct_mdp.projected_gravity,
        noise=Unoise(n_min=-0.05, n_max=0.05),
    )
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-1.5, n_max=1.5))
    actions = ObsTerm(func=instinct_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = False


@configclass
class T5FlatCriticObsCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=instinct_mdp.base_ang_vel)
    projected_gravity = ObsTerm(
        func=instinct_mdp.projected_gravity,
    )
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel)
    actions = ObsTerm(func=instinct_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class T5FlatObservationsCfg:
    policy: T5FlatPolicyObsCfg = T5FlatPolicyObsCfg()
    critic: T5FlatCriticObsCfg = T5FlatCriticObsCfg()


# ============================================================================
# Rewards Configuration
# ============================================================================


@configclass
class T5FlatRewardsCfg:
    # Expanded from robot_lab's T5RoughEnvCfg plus its T5FlatEnvCfg overrides.
    is_terminated = RewTerm(func=mdp.is_terminated, weight=-150.0)

    # Root penalties.
    lin_vel_z_l2 = RewTerm(func=locomotion_mdp.lin_vel_z_l2, weight=-3.0)
    ang_vel_xy_l2 = RewTerm(func=locomotion_mdp.ang_vel_xy_l2, weight=-0.05)
    base_height_l2 = RewTerm(
        func=locomotion_mdp.base_height_l2,
        weight=-2.0,
        params={
            # InstinctLab uses mjlab's taller 0.65/-1.2 nominal stance; robot_lab's
            # 0.551 target belongs to its older 0.8/-1.5 stance.
            "target_height": T5_NOMINAL_BASE_HEIGHT,
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),
            "sensor_cfg": None,
        },
    )

    # Joint penalties and posture rewards.
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    hip_pos_deviation = RewTerm(
        func=locomotion_mdp.hip_pos_deviation,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_power = RewTerm(
        func=locomotion_mdp.joint_power,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    stand_still = RewTerm(
        func=locomotion_mdp.stand_still,
        weight=-0.25,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.05,
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        },
    )
    variable_posture = RewTerm(
        func=locomotion_mdp.VariablePostureReward,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "FR_hip_joint",
                    "FR_thigh_joint",
                    "FR_calf_joint",
                    "FL_hip_joint",
                    "FL_thigh_joint",
                    "FL_calf_joint",
                    "RR_hip_joint",
                    "RR_thigh_joint",
                    "RR_calf_joint",
                    "RL_hip_joint",
                    "RL_thigh_joint",
                    "RL_calf_joint",
                ],
            ),
            "std_standing": {
                ".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.05,
                ".*(FR|FL|RR|RL)_calf_joint.*": 0.1,
            },
            "std_walking": {
                ".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.3,
                ".*(FR|FL|RR|RL)_calf_joint.*": 0.6,
            },
            "std_running": {
                ".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.3,
                ".*(FR|FL|RR|RL)_calf_joint.*": 0.6,
            },
            "walking_threshold": 0.05,
            "running_threshold": 1.5,
        },
    )
    joint_mirror = RewTerm(
        func=locomotion_mdp.joint_mirror,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [
                ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
                ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
            ],
        },
    )

    # Action and contact penalties.
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    undesired_contacts = RewTerm(
        func=locomotion_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["^(?!.*.*_foot_link).*"]),
            "threshold": 1.0,
        },
    )

    # Velocity tracking.
    track_lin_vel_xy_exp = RewTerm(
        func=locomotion_mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    track_ang_vel_z_exp = RewTerm(
        func=locomotion_mdp.track_ang_vel_z_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # Foot rewards.
    feet_air_time = RewTerm(
        func=locomotion_mdp.feet_air_time,
        weight=0.2,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
            "threshold_min": 0.05,
            "threshold_max": 0.5,
            "command_threshold": 0.05,
        },
    )
    feet_contact_without_cmd = RewTerm(
        func=locomotion_mdp.feet_contact_without_cmd,
        weight=0.1,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
        },
    )
    feet_gait = RewTerm(
        func=locomotion_mdp.GaitReward,
        weight=0.05,
        params={
            "std": math.sqrt(0.5),
            "command_name": "base_velocity",
            "max_err": 0.2,
            "velocity_threshold": 0.25,
            "command_threshold": 0.1,
            "synced_feet_pair_names": (
                ("FL_foot_link", "RR_foot_link"),
                ("FR_foot_link", "RL_foot_link"),
            ),
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )
    soft_landing = RewTerm(
        func=locomotion_mdp.soft_landing,
        weight=-0.002,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
            "command_threshold": 0.05,
        },
    )
    foot_slip = RewTerm(
        func=locomotion_mdp.feet_slip,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
            "command_name": "base_velocity",
            "command_threshold": 0.05,
        },
    )
    feet_clearance = RewTerm(
        func=locomotion_mdp.FeetClearance,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=list(T5_FOOT_NAMES), preserve_order=True),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(T5_FOOT_NAMES), preserve_order=True
            ),
            "height_sensor_names": list(T5_FOOT_HEIGHT_SENSOR_NAMES),
            "foot_collision_offset": T5_FOOT_COLLISION_OFFSET,
            "foot_collision_radius": T5_FOOT_COLLISION_RADIUS,
            "target_clearance": 0.1,
            "command_threshold": 0.05,
        },
    )
    feet_swing_height = RewTerm(
        func=locomotion_mdp.FeetSwingHeight,
        weight=-0.15,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=list(T5_FOOT_NAMES), preserve_order=True),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=list(T5_FOOT_NAMES), preserve_order=True
            ),
            "height_sensor_names": list(T5_FOOT_HEIGHT_SENSOR_NAMES),
            "foot_collision_offset": T5_FOOT_COLLISION_OFFSET,
            "foot_collision_radius": T5_FOOT_COLLISION_RADIUS,
            "target_clearance": 0.1,
            "command_threshold": 0.05,
        },
    )
    upright = RewTerm(
        func=locomotion_mdp.upright,
        weight=1.0,
        params={"std": math.sqrt(0.1), "asset_cfg": SceneEntityCfg("robot")},
    )


# ============================================================================
# Terminations Configuration
# ============================================================================


@configclass
class T5FlatTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        time_out=False,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    "torso_link",
                ],
            ),
            "threshold": 1.0,
        },
    )


# ============================================================================
# Events Configuration
# ============================================================================


@configclass
class T5FlatEventsCfg:
    physics_material = Event(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.25, 0.8),
            "dynamic_friction_range": (0.2, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = Event(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
        },
    )
    base_com = Event(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {
                "x": (-0.025, 0.025),
                "y": (-0.04, 0.04),
                "z": (-0.03, 0.03),
            },
        },
    )
    actuator_pd_gains = Event(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.7, 1.2),
            "damping_distribution_params": (0.6, 1.5),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    joint_armature = Event(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    encoder_bias = Event(
        func=instinct_mdp.randomize_default_joint_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "offset_distribution_params": (-0.015, 0.015),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    base_external_force_torque = Event(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )
    reset_base = Event(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.1, 0.1),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_hip_joints = Event(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.06, 0.06),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"]),
        },
    )
    reset_thigh_joints = Event(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_joint"]),
        },
    )
    reset_calf_joints = Event(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_calf_joint"]),
        },
    )
    push_robot = Event(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


# ============================================================================
# Curriculum Configuration
# ============================================================================


@configclass
class T5FlatCurriculumCfg:
    # terrain_levels = CurrTerm(func=locomotion_mdp.terrain_levels_vel)
    pass


@configclass
class T5FlatMonitorCfg:
    pass


# ============================================================================
# Environment Configuration
# ============================================================================


@configclass
class T5FlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: T5FlatSceneCfg = T5FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: T5FlatActionsCfg = T5FlatActionsCfg()
    commands: T5FlatCommandsCfg = T5FlatCommandsCfg()
    observations: T5FlatObservationsCfg = T5FlatObservationsCfg()
    rewards: T5FlatRewardsCfg = T5FlatRewardsCfg()
    terminations: T5FlatTerminationsCfg = T5FlatTerminationsCfg()
    monitors: T5FlatMonitorCfg = T5FlatMonitorCfg()
    events: T5FlatEventsCfg = T5FlatEventsCfg()
    curriculum: T5FlatCurriculumCfg = T5FlatCurriculumCfg()
    viewer: ViewerCfg = ViewerCfg(
        eye=(2.0, 2.0, 0.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_root", asset_name="robot"
    )

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
        self.run_name = ""


@configclass
class T5FlatEnvCfg_PLAY(T5FlatEnvCfg):
    scene: T5FlatSceneCfg = T5FlatSceneCfg(num_envs=1, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        # self.observations.policy.enable_corruption = False
        self.commands.base_velocity.resampling_time_range = (2.0, 2.0)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
