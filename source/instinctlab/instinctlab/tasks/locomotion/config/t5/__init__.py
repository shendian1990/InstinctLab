import gymnasium as gym

from . import agents
from .flat_env_cfg import T5FlatEnvCfg, T5FlatEnvCfg_PLAY

gym.register(
    id="Instinct-Locomotion-Flat-T5-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": T5FlatEnvCfg,
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:T5FlatPPORunnerCfg",
    },
)

gym.register(
    id="Instinct-Locomotion-Flat-T5-Play-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": T5FlatEnvCfg_PLAY,
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:T5FlatPPORunnerCfg",
    },
)
