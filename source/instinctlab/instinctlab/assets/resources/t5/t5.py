"""Isaac Lab configuration for the T5 quadruped."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

T5_URDF_PATH = Path(__file__).resolve().parent / "urdf" / "t5.urdf"

# Values mirrored from mjlab's t5_constants.py.
T5_NOMINAL_BASE_HEIGHT = 0.618
EFFORT_LIMIT = 250.0
VELOCITY_LIMIT = 10.0
HIP_ARMATURE = 0.05
THIGH_ARMATURE = 0.04
CALF_ARMATURE = 0.01

ACTION_DELAY_MIN_LAG = 0
ACTION_DELAY_MAX_LAG = 5
# Isaac Lab's DelayedPDActuatorCfg samples one lag per environment on reset;
# mjlab's hold probability and update period have no direct actuator-config equivalent.

HIP_STIFFNESS = 120.0
HIP_DAMPING = 4.0
THIGH_STIFFNESS = 120.0
THIGH_DAMPING = 4.0
CALF_STIFFNESS = 120.0
CALF_DAMPING = 2.0


T5_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(T5_URDF_PATH),
        fix_base=False,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=False,
        self_collision=True,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0,
                damping=0.0,
            )
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, T5_NOMINAL_BASE_HEIGHT),
        joint_pos={
            ".*_hip_joint": 0.0,
            ".*_thigh_joint": 0.65,
            ".*_calf_joint": -1.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=EFFORT_LIMIT,
            effort_limit_sim=EFFORT_LIMIT,
            velocity_limit=VELOCITY_LIMIT,
            velocity_limit_sim=VELOCITY_LIMIT,
            stiffness=HIP_STIFFNESS,
            damping=HIP_DAMPING,
            armature=HIP_ARMATURE,
            min_delay=ACTION_DELAY_MIN_LAG,
            max_delay=ACTION_DELAY_MAX_LAG,
        ),
        "thighs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_thigh_joint"],
            effort_limit=EFFORT_LIMIT,
            effort_limit_sim=EFFORT_LIMIT,
            velocity_limit=VELOCITY_LIMIT,
            velocity_limit_sim=VELOCITY_LIMIT,
            stiffness=THIGH_STIFFNESS,
            damping=THIGH_DAMPING,
            armature=THIGH_ARMATURE,
            min_delay=ACTION_DELAY_MIN_LAG,
            max_delay=ACTION_DELAY_MAX_LAG,
        ),
        "calves": DelayedPDActuatorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit=EFFORT_LIMIT,
            effort_limit_sim=EFFORT_LIMIT,
            velocity_limit=VELOCITY_LIMIT,
            velocity_limit_sim=VELOCITY_LIMIT,
            stiffness=CALF_STIFFNESS,
            damping=CALF_DAMPING,
            armature=CALF_ARMATURE,
            min_delay=ACTION_DELAY_MIN_LAG,
            max_delay=ACTION_DELAY_MAX_LAG,
        ),
    },
)
"""T5 articulation configured to match mjlab's T5 constants."""


T5_ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
}
"""Joint-position action scales used by the mjlab T5 policy."""
