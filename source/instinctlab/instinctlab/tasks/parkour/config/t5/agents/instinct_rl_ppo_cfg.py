from isaaclab.utils import configclass

from instinctlab.utils.wrappers.instinct_rl import (
    InstinctRlConv2dHeadCfg,
    InstinctRlEncoderMoEActorCriticCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlPpoAlgorithmCfg,
)


@configclass
class DepthEncoderConv2dCfg(InstinctRlConv2dHeadCfg):
    output_size = 128
    channels = [4]
    kernel_sizes = [3]
    strides = [1]
    hidden_sizes = [256, 256]
    paddings = [1]
    nonlinearity = "ReLU"
    last_nonlinearity = "LeakyReLU"
    last_layer_norm = True
    use_maxpool = True
    component_names = ["depth_image"]


@configclass
class EncoderConfigs:
    depth_encoder = DepthEncoderConv2dCfg()


@configclass
class T5ParkourPolicyCfg(InstinctRlEncoderMoEActorCriticCfg):
    init_noise_std = 1.0
    num_moe_experts = 4
    actor_hidden_dims = [256, 128, 64]
    critic_hidden_dims = [256, 128, 64]
    activation = "elu"
    encoder_configs = EncoderConfigs()
    critic_encoder_configs = EncoderConfigs()


@configclass
class T5ParkourAlgorithmCfg(InstinctRlPpoAlgorithmCfg):
    class_name = "PPO"
    value_loss_coef = 0.5
    value_loss_type = "huber"
    value_loss_delta = 10.0
    value_bootstrap_clip = 50.0
    return_clip = 50.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.006
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate = 3.0e-4
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 0.5


@configclass
class T5ParkourPPORunnerCfg(InstinctRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    log_interval = 10
    experiment_name = "t5_parkour"
    resume = False
    load_run = ""
    empirical_normalization = True
    normalizers = {
        "policy": {"class_name": "EmpiricalNormalization", "eps": 1.0e-2, "until": 50_000_000},
        "critic": {"class_name": "EmpiricalNormalization", "eps": 1.0e-2, "until": 50_000_000},
    }
    policy = T5ParkourPolicyCfg()
    algorithm = T5ParkourAlgorithmCfg()
