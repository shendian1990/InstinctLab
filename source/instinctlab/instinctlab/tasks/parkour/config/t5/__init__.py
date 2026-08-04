import gymnasium as gym

from . import agents

task_entry = "instinctlab.tasks.parkour.config.t5"


gym.register(
    id="Instinct-Parkour-T5-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.t5_parkour_cfg:T5ParkourEnvCfg",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:T5ParkourPPORunnerCfg",
    },
)

gym.register(
    id="Instinct-Parkour-T5-Play-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{task_entry}.t5_parkour_cfg:T5ParkourEnvCfg_PLAY",
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:T5ParkourPPORunnerCfg",
    },
)
