"""Script to play a checkpoint if an RL agent from Instinct-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import subprocess
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with Instinct-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=3000, help="Length of the recorded video (in steps).")
parser.add_argument("--video_start_step", type=int, default=0, help="Start step for the simulation.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--exportonnx", action="store_true", default=False, help="Export policy as ONNX model.")
parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode.")
parser.add_argument("--no_resume", default=None, action="store_true", help="Force play in no resume mode.")
# custom play arguments
parser.add_argument("--env_cfg", action="store_true", default=False, help="Load configuration from file.")
parser.add_argument("--agent_cfg", action="store_true", default=False, help="Load configuration from file.")
parser.add_argument("--sample", action="store_true", default=False, help="Sample actions instead of using the policy.")
parser.add_argument("--zero_act_until", type=int, default=0, help="Zero actions until this timestep.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many simulation steps; zero runs forever.")
parser.add_argument(
    "--gait_log_interval",
    type=int,
    default=0,
    help="Print compact foot-contact and base vertical-motion diagnostics at this step interval.",
)
parser.add_argument(
    "--gait_log_envs",
    type=int,
    default=1,
    help="Number of leading environments included in gait diagnostics.",
)
parser.add_argument(
    "--no_terminate", action="store_true", default=False, help="Do not remove termination conditions in simulation."
)
parser.add_argument(
    "--aux_reward",
    action="store_true",
    default=False,
    help="Whether to assign auxiliary rewards to each of the env's reward term.",
)
# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import numpy as np
import torch

from instinct_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
import isaaclab.utils.math as math_utils
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import load_yaml
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

# Import extensions to set up environment tasks
import instinctlab.tasks  # noqa: F401
from instinctlab.managers.reward_manager import MultiRewardManager
from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

# wait for attach if in debug mode
if args_cli.debug:
    # import typing; typing.TYPE_CHECKING = True
    import debugpy

    ip_address = ("0.0.0.0", 6789)
    print("Process: " + " ".join(sys.argv[:]))
    print("Is waiting for attach at address: %s:%d" % ip_address, flush=True)
    debugpy.listen(ip_address)
    debugpy.wait_for_client()
    debugpy.breakpoint()


def main():
    """Play with Instinct-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: InstinctRlOnPolicyRunnerCfg = cli_args.parse_instinct_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    agent_cfg.load_run = args_cli.load_run
    if agent_cfg.load_run is not None:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if os.path.isabs(agent_cfg.load_run):
            resume_path = get_checkpoint_path(
                os.path.dirname(agent_cfg.load_run), os.path.basename(agent_cfg.load_run), agent_cfg.load_checkpoint
            )
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        log_dir = os.path.dirname(resume_path)
    elif not args_cli.no_resume:
        raise RuntimeError(
            f"\033[91m[ERROR] No checkpoint specified and play.py resumes from a checkpoint by default. Please specify"
            f" a checkpoint to resume from using --load_run or use --no_resume to disable this behavior.\033[0m"
        )
    else:
        print(f"[INFO] No experiment directory specified. Using default: {log_root_path}")
        log_dir = os.path.join(log_root_path, agent_cfg.run_name + "_play")
        resume_path = "model_scratch.pt"

    if args_cli.env_cfg:
        env_cfg = load_yaml(os.path.join(log_dir, "params", "env.yaml"))
    if args_cli.agent_cfg:
        agent_cfg_dict = load_yaml(os.path.join(log_dir, "params", "agent.yaml"))
    else:
        agent_cfg_dict = agent_cfg.to_dict()

    # Match robot_lab's standard play behavior: use a free world-space camera.
    # Asset tracking rewrites the camera pose every render frame, which causes
    # native viewport orbit and zoom interactions to immediately reset.
    if isinstance(env_cfg, dict):
        env_cfg.setdefault("viewer", {})["origin_type"] = "world"
    else:
        env_cfg.viewer.origin_type = "world"

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == args_cli.video_start_step,
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "name_prefix": f"model_{resume_path.split('_')[-1].split('.')[0]}",
        }
        print("[INFO] Recording videos during playing.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # react to custom play arguments
    if args_cli.no_terminate:
        # NOTE: This is only applicable with shadowing task
        env.unwrapped.termination_manager._term_cfgs = [
            env.unwrapped.termination_manager._term_cfgs[
                env.unwrapped.termination_manager._term_names.index("dataset_exhausted")
            ]
        ]
        env.unwrapped.termination_manager._term_names = ["dataset_exhausted"]

    # wrap around environment for instinct-rl
    env = InstinctRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg_dict, log_dir=None, device=agent_cfg.device)
    if agent_cfg.load_run is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    if args_cli.sample:
        policy = ppo_runner.alg.actor_critic.act
    else:
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    if agent_cfg.load_run is not None:
        export_model_dir = os.path.join(log_dir, "exported")
        if args_cli.exportonnx:
            assert env.unwrapped.num_envs == 1, "Exporting to ONNX is only supported for single environment."
            if not os.path.exists(export_model_dir):
                os.makedirs(export_model_dir)
            obs, _ = env.get_observations()
            ppo_runner.export_as_onnx(obs, export_model_dir)

    # reset environment
    obs, _ = env.get_observations()
    timestep = 0
    gait_log = None
    if args_cli.gait_log_interval > 0:
        robot = env.unwrapped.scene["robot"]
        contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
        terrain = env.unwrapped.scene["terrain"]
        foot_ids, foot_names = contact_sensor.find_bodies(".*_foot_link")
        robot_foot_ids, robot_foot_names = robot.find_bodies(".*_foot_link")
        assert foot_names == robot_foot_names, (foot_names, robot_foot_names)
        num_tracked_envs = min(args_cli.gait_log_envs, env.unwrapped.num_envs)

        # TerrainImporter stores a column index, not the sub-terrain name. Rebuild
        # TerrainGenerator's deterministic curriculum column-to-name mapping.
        terrain_names_by_column = []
        terrain_generator_cfg = terrain.cfg.terrain_generator
        if terrain_generator_cfg is not None and terrain_generator_cfg.curriculum:
            sub_terrain_names = list(terrain_generator_cfg.sub_terrains.keys())
            proportions = np.asarray(
                [cfg.proportion for cfg in terrain_generator_cfg.sub_terrains.values()], dtype=np.float64
            )
            proportions /= np.sum(proportions)
            cumulative_proportions = np.cumsum(proportions)
            terrain_names_by_column = [
                sub_terrain_names[
                    int(np.min(np.where(column / terrain_generator_cfg.num_cols + 0.001 < cumulative_proportions)[0]))
                ]
                for column in range(terrain_generator_cfg.num_cols)
            ]

        reward_manager = env.unwrapped.reward_manager
        gait_log = {
            "robot": robot,
            "sensor": contact_sensor,
            "terrain": terrain,
            "terrain_names_by_column": terrain_names_by_column,
            "reward_manager": reward_manager,
            "reward_names": list(reward_manager.active_terms),
            "num_envs": num_tracked_envs,
            "foot_ids": foot_ids,
            "foot_names": foot_names,
            "robot_foot_ids": robot_foot_ids,
            "height": [],
            "vel_z": [],
            "vel_x": [],
            "vel_y": [],
            "cmd": [],
            "pitch": [],
            "pitch_rate": [],
            "roll": [],
            "flight": [],
            "contact_count": [],
            "peak_force": [],
            "foot_height": [],
            "foot_contact": [],
            "action_rms": [],
            "action_delta_rms": [],
            "rewards": [],
            "reward_terms": [],
            "dones": [],
            "terrain_levels": [],
            "terrain_types": [],
            "previous_actions": None,
        }
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            if timestep < args_cli.zero_act_until:
                actions[:] = 0.0
            # env stepping
            obs, rewards, dones, infos = env.step(actions)
        timestep += 1

        if gait_log is not None:
            robot = gait_log["robot"]
            sensor = gait_log["sensor"]
            foot_ids = gait_log["foot_ids"]
            robot_foot_ids = gait_log["robot_foot_ids"]
            num_tracked_envs = gait_log["num_envs"]
            tracked_slice = slice(0, num_tracked_envs)
            forces = torch.linalg.norm(sensor.data.net_forces_w[tracked_slice, foot_ids], dim=-1)
            contacts = forces > 1.0
            roll, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[tracked_slice])
            command = env.unwrapped.command_manager.get_command("base_velocity")[tracked_slice]
            previous_actions = gait_log["previous_actions"]
            if previous_actions is None:
                action_delta_rms = torch.zeros(num_tracked_envs, device=actions.device)
            else:
                action_delta_rms = torch.sqrt(torch.mean(torch.square(actions[tracked_slice] - previous_actions), dim=-1))
            gait_log["previous_actions"] = actions[tracked_slice].clone()

            gait_log["height"].append(robot.data.root_pos_w[tracked_slice, 2].cpu().numpy())
            gait_log["vel_z"].append(robot.data.root_com_lin_vel_b[tracked_slice, 2].cpu().numpy())
            gait_log["vel_x"].append(robot.data.root_com_lin_vel_b[tracked_slice, 0].cpu().numpy())
            gait_log["vel_y"].append(robot.data.root_com_lin_vel_b[tracked_slice, 1].cpu().numpy())
            gait_log["cmd"].append(command.cpu().numpy())
            gait_log["pitch"].append(pitch.cpu().numpy())
            gait_log["pitch_rate"].append(robot.data.root_com_ang_vel_b[tracked_slice, 1].cpu().numpy())
            gait_log["roll"].append(roll.cpu().numpy())
            gait_log["flight"].append((torch.sum(contacts, dim=-1) == 0).float().cpu().numpy())
            gait_log["contact_count"].append(torch.sum(contacts, dim=-1).float().cpu().numpy())
            gait_log["peak_force"].append(torch.max(forces, dim=-1).values.cpu().numpy())
            gait_log["foot_height"].append(
                robot.data.body_pos_w[tracked_slice, robot_foot_ids, 2].cpu().numpy()
            )
            gait_log["foot_contact"].append(contacts.cpu().numpy())
            gait_log["action_rms"].append(
                torch.sqrt(torch.mean(torch.square(actions[tracked_slice]), dim=-1)).cpu().numpy()
            )
            gait_log["action_delta_rms"].append(action_delta_rms.cpu().numpy())
            gait_log["rewards"].append(rewards[tracked_slice].cpu().numpy())
            gait_log["reward_terms"].append(
                gait_log["reward_manager"]._step_reward[tracked_slice].detach().cpu().numpy()
            )
            gait_log["dones"].append(dones[tracked_slice].float().cpu().numpy())
            gait_log["terrain_levels"].append(gait_log["terrain"].terrain_levels[tracked_slice].cpu().numpy())
            gait_log["terrain_types"].append(gait_log["terrain"].terrain_types[tracked_slice].cpu().numpy())
            if timestep % args_cli.gait_log_interval == 0:
                command_history = np.asarray(gait_log["cmd"])
                vel_x = np.asarray(gait_log["vel_x"])
                vel_z = np.asarray(gait_log["vel_z"])
                pitch_history = np.rad2deg(np.asarray(gait_log["pitch"]))
                pitch_rate = np.rad2deg(np.asarray(gait_log["pitch_rate"]))
                foot_height = np.asarray(gait_log["foot_height"])
                foot_contact = np.asarray(gait_log["foot_contact"], dtype=bool)
                reward_terms = np.asarray(gait_log["reward_terms"])
                terrain_names_by_column = gait_log["terrain_names_by_column"]
                done_history = np.asarray(gait_log["dones"])
                terrain_level_history = np.asarray(gait_log["terrain_levels"])
                terrain_type_history = np.asarray(gait_log["terrain_types"])
                print(f"\n[GAIT window={len(vel_x):04d} steps ending at step={timestep:05d}]", flush=True)
                for env_index in range(num_tracked_envs):
                    # Metrics spanning an automatic reset mix two unrelated terrain
                    # episodes. Select the longest reset-free part of this window.
                    reset_indices = np.flatnonzero(done_history[:, env_index])
                    segment_boundaries = [0, *reset_indices.tolist(), len(vel_x)]
                    segments = [
                        (segment_boundaries[index], segment_boundaries[index + 1])
                        for index in range(len(segment_boundaries) - 1)
                        if segment_boundaries[index + 1] > segment_boundaries[index]
                    ]
                    segment_start, segment_end = max(segments, key=lambda segment: segment[1] - segment[0])
                    segment = slice(segment_start, segment_end)
                    segment_steps = segment_end - segment_start
                    terrain_column = int(terrain_type_history[segment, env_index][-1])
                    terrain_level = int(terrain_level_history[segment, env_index][-1])
                    terrain_name = (
                        terrain_names_by_column[terrain_column]
                        if terrain_column < len(terrain_names_by_column)
                        else f"column_{terrain_column}"
                    )
                    cmd_x = command_history[segment, env_index, 0]
                    vx = vel_x[segment, env_index]
                    vx_error = vx - cmd_x
                    moving_command = cmd_x > 0.3
                    stalled = moving_command & (vx < 0.15)
                    backwards = moving_command & (vx < 0.0)
                    contact_height = np.asarray(
                        [
                            np.median(
                                foot_height[segment, env_index, foot_index][
                                    foot_contact[segment, env_index, foot_index]
                                ]
                            )
                            if np.any(foot_contact[segment, env_index, foot_index])
                            else np.min(foot_height[segment, env_index, foot_index])
                            for foot_index in range(foot_height.shape[2])
                        ]
                    )
                    swing_clearance = np.max(
                        foot_height[segment, env_index] - contact_height[None, :], axis=0
                    )
                    current_contacts = foot_contact[segment, env_index][-1]
                    contact_bits = " ".join(
                        f"{name.split('_')[0]}:{int(contact)}"
                        for name, contact in zip(gait_log["foot_names"], current_contacts.tolist())
                    )
                    mean_reward_terms = np.mean(reward_terms[segment, env_index], axis=0)
                    top_reward_indices = np.argsort(np.abs(mean_reward_terms))[-5:][::-1]
                    top_rewards = ", ".join(
                        f"{gait_log['reward_names'][index]}={mean_reward_terms[index]:+.2f}"
                        for index in top_reward_indices
                    )
                    reset_count = int(np.sum(done_history[:, env_index]))
                    print(
                        f"  env={env_index:02d} terrain={terrain_name} level={terrain_level} "
                        f"samples={segment_steps} resets={reset_count} "
                        f"cmd_x={np.mean(cmd_x):+.2f} vx={np.mean(vx):+.2f}[{np.min(vx):+.2f},{np.max(vx):+.2f}] "
                        f"vx_err_rms={np.sqrt(np.mean(np.square(vx_error))):.2f} "
                        f"stall/back={np.mean(stalled):.0%}/{np.mean(backwards):.0%}",
                        flush=True,
                    )
                    print(
                        f"    pitch={np.mean(pitch_history[segment, env_index]):+.1f}deg "
                        f"range=[{np.min(pitch_history[segment, env_index]):+.1f},"
                        f"{np.max(pitch_history[segment, env_index]):+.1f}] "
                        f"pitch_rate_rms={np.sqrt(np.mean(np.square(pitch_rate[segment, env_index]))):.1f}deg/s "
                        f"vz_rms={np.sqrt(np.mean(np.square(vel_z[segment, env_index]))):.2f}m/s "
                        f"height_p2p={np.ptp(np.asarray(gait_log['height'])[segment, env_index]):.3f}m "
                        f"action/delta_rms={np.mean(np.asarray(gait_log['action_rms'])[segment, env_index]):.2f}/"
                        f"{np.mean(np.asarray(gait_log['action_delta_rms'])[segment, env_index]):.2f} "
                        f"flight={np.mean(np.asarray(gait_log['flight'])[segment, env_index]):.0%} "
                        f"contacts={np.mean(np.asarray(gait_log['contact_count'])[segment, env_index]):.1f} "
                        f"peakF={np.max(np.asarray(gait_log['peak_force'])[segment, env_index]):.0f}N "
                        f"clearance={swing_clearance.round(3).tolist()} contact=[{contact_bits}] "
                        f"reward={np.mean(np.asarray(gait_log['rewards'])[segment, env_index]):+.3f} ({top_rewards})",
                        flush=True,
                    )
                for key in (
                    "height",
                    "vel_z",
                    "vel_x",
                    "vel_y",
                    "cmd",
                    "pitch",
                    "pitch_rate",
                    "roll",
                    "flight",
                    "contact_count",
                    "peak_force",
                    "foot_height",
                    "foot_contact",
                    "action_rms",
                    "action_delta_rms",
                    "rewards",
                    "reward_terms",
                    "dones",
                    "terrain_levels",
                    "terrain_types",
                ):
                    gait_log[key].clear()

        # override reward terms if auxiliary reward is enabled
        if args_cli.aux_reward:
            # NOTE: This is only applicable when reward_term has `.reward` to be overridden
            aux_rewards = ppo_runner.alg.compute_auxiliary_reward(infos["observations"])
            for aux_reward_name, aux_reward in aux_rewards.items():
                aux_term_cfg = env.unwrapped.reward_manager.get_term_cfg(aux_reward_name)  # type: ignore
                aux_term_cfg.func.reward[:] = aux_reward * getattr(ppo_runner.alg, aux_reward_name + "_coef", 1.0)

        # exit the loop if video_length is meet
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
        if args_cli.max_steps > 0 and timestep >= args_cli.max_steps:
            break

    # close the simulator
    env.close()

    if args_cli.video:
        subprocess.run(
            [
                "code",
                "-r",
                os.path.join(log_dir, "videos", "play", f"model_{resume_path.split('_')[-1].split('.')[0]}-step-0.mp4"),
            ]
        )


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
