import copy
import math

from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import instinctlab.envs.mdp as instinct_mdp
import instinctlab.tasks.locomotion.mdp as locomotion_mdp
from instinctlab.assets.resources.t5.t5 import T5_ACTION_SCALE, T5_CFG
from instinctlab.sensors import (
    Grid3dPointsGeneratorCfg,
    NoisyGroupedRayCasterCameraCfg,
    VolumePointsCfg,
)
from instinctlab.tasks.locomotion.config.t5.flat_env_cfg import (
    T5_FOOT_COLLISION_OFFSET,
    T5_FOOT_COLLISION_RADIUS,
    T5_FOOT_HEIGHT_SENSOR_NAMES,
    T5_FOOT_NAMES,
    T5FlatEventsCfg,
    T5FlatRewardsCfg,
    t5_foot_height_scanner,
)
from instinctlab.tasks.parkour import mdp
from instinctlab.tasks.parkour.config.parkour_env_cfg import (
    ROUGH_TERRAINS_CFG,
    ObservationsCfg,
    ParkourEnvCfg,
    SceneCfg,
    TerminationsCfg,
)

ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(ROUGH_TERRAINS_CFG)
for sub_terrain_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.values():
    sub_terrain_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class T5ParkourSceneCfg(SceneCfg):
    fl_foot_height_scanner = t5_foot_height_scanner("FL_foot_link")
    fr_foot_height_scanner = t5_foot_height_scanner("FR_foot_link")
    rl_foot_height_scanner = t5_foot_height_scanner("RL_foot_link")
    rr_foot_height_scanner = t5_foot_height_scanner("RR_foot_link")


@configclass
class T5ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=T5_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class T5ObservationsCfg:
    """Parkour observations."""

    policy: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()
    critic: ObservationsCfg.CriticCfg = ObservationsCfg.CriticCfg()


@configclass
class T5ParkourRewards(T5FlatRewardsCfg):
    """T5 locomotion regularization augmented with Parkour task rewards."""

    # Absolute base height is not meaningful when climbing terrain.
    base_height_l2 = None
    # Keep structural body collisions expensive, but allow light calf brushes
    # while stepping onto obstacles. Calf penetration remains covered by the
    # virtual-obstacle volume-point penalty below.
    undesired_contacts = RewTerm(
        func=locomotion_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["torso_link", ".*_hip_link", ".*_thigh_link"]
            ),
            "threshold": 5.0,
        },
    )
    calf_contacts = RewTerm(
        func=locomotion_mdp.undesired_contacts,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link"),
            "threshold": 5.0,
        },
    )
    heading_error = RewTerm(
        func=mdp.heading_error, weight=-1.0, params={"command_name": "base_velocity"}
    )
    dont_wait = RewTerm(
        func=mdp.dont_wait_continuous,
        weight=-1.0,
        params={"command_name": "base_velocity", "minimum_velocity": 0.15},
    )
    backward_velocity = RewTerm(
        func=mdp.backward_velocity,
        weight=-2.0,
        params={"command_name": "base_velocity", "full_penalty_command": 0.3},
    )
    #is_alive = RewTerm(func=mdp.is_alive, weight=1.5)
    volume_points_penetration = RewTerm(
        func=mdp.volume_points_penetration,
        weight=-4.0,
        params={"sensor_cfg": SceneEntityCfg("leg_volume_points")},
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


@configclass
class T5EventsCfg(T5FlatEventsCfg):
    """T5 domain randomization plus Parkour virtual-obstacle registration."""

    register_virtual_obstacles = EventTerm(
        func=instinct_mdp.register_virtual_obstacle_to_sensor,
        mode="startup",
        params={"sensor_cfgs": SceneEntityCfg("leg_volume_points")},
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )


@configclass
class T5TerminationsCfg(TerminationsCfg):
    pass


@configclass
class T5ParkourEnvCfg(ParkourEnvCfg):
    scene: T5ParkourSceneCfg = T5ParkourSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: T5ActionsCfg = T5ActionsCfg()
    observations: T5ObservationsCfg = T5ObservationsCfg()
    rewards: T5ParkourRewards = T5ParkourRewards()
    events: T5EventsCfg = T5EventsCfg()
    terminations: T5TerminationsCfg = T5TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
        # T5 has no parkour motion prior, so begin on low obstacles and let the
        # velocity-tracking curriculum introduce harder terrain progressively.
        self.scene.terrain.max_init_terrain_level = 2
        self.scene.robot = T5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.motion_reference = None

        # Replace G1 biped sensors with T5 quadruped sensors. The volume grid
        # follows the calf collision box (center=(0.02, 0.0, -0.18),
        # size=(0.045, 0.045, 0.25)) in each calf link's local frame.
        self.scene.left_height_scanner = None
        self.scene.right_height_scanner = None
        self.scene.leg_volume_points = VolumePointsCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*_calf_link",
            points_generator=Grid3dPointsGeneratorCfg(
                x_min=0.0,
                x_max=0.04,
                x_num=3,
                y_min=-0.02,
                y_max=0.02,
                y_num=3,
                z_min=-0.30,
                z_max=-0.06,
                z_num=5,
            ),
            debug_vis=False,
        )
        # Scan from slightly behind the foot to 15 cm ahead. The highest hit is
        # used by the clearance rewards, so a stair edge raises the requested
        # swing height before the foot collides with it.
        for scanner_name in T5_FOOT_HEIGHT_SENSOR_NAMES:
            scanner_cfg = getattr(self.scene, scanner_name)
            scanner_cfg.offset.pos = (0.06, 0.0, 2.0)
            scanner_cfg.pattern_cfg.size = (0.18, 0.10)
            scanner_cfg.pattern_cfg.resolution = 0.04
        self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
        # Keep self-collision meshes out of the ray caster. The physical mount
        # is also placed ahead of the torso so the cropped lower-half FOV does
        # not contain the front hip, thigh, or calf links in nominal motion.
        self.scene.camera.mesh_prim_paths = ["/World/ground"]
        self.scene.camera.offset = NoisyGroupedRayCasterCameraCfg.OffsetCfg(
            pos=(0.34, 0.0, 0.12),
            rot=(math.cos(math.radians(11.5)), 0.0, math.sin(math.radians(11.5)), 0.0),
            convention="world",
        )
        self.terminations.root_height.params["minimum_height"] = 0.2


@configclass
class T5ParkourEnvCfg_PLAY(T5ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.episode_length_s = 10.0
        self.viewer = ViewerCfg(
            eye=[3.0, 2.0, 1.2],
            lookat=[0.0, 0.0, 0.3],
            origin_type="asset_root",
            asset_name="robot",
        )
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.debug_vis = True
        self.scene.leg_volume_points.debug_vis = True
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
