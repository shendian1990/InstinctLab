#!/usr/bin/env python3
"""Export an InstinctRL feed-forward ActorCritic checkpoint to ONNX.

This is a standalone counterpart to mjlab's runner-based ONNX exporter. It
reconstructs the actor MLP from ``model_*.pt`` and embeds the policy empirical
normalizer so the resulting model accepts raw deployment observations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml
from onnx.reference import ReferenceEvaluator
from torch import nn

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "elu": nn.ELU,
    "relu": nn.ReLU,
    "selu": nn.SELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "identity": nn.Identity,
}


class DeployPolicy(nn.Module):
    """Actor MLP preceded by the training-time empirical normalizer."""

    def __init__(
        self,
        actor: nn.Module,
        mean: torch.Tensor | None,
        std: torch.Tensor | None,
        eps: float,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.eps = eps
        if mean is not None and std is not None:
            self.register_buffer("obs_mean", mean)
            self.register_buffer("obs_std", std)
        else:
            self.obs_mean = None
            self.obs_std = None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.obs_mean is not None and self.obs_std is not None:
            obs = (obs - self.obs_mean) / (self.obs_std + self.eps)
        return self.actor(obs)


def _activation_from_run(checkpoint_path: Path) -> str:
    agent_path = checkpoint_path.parent / "params" / "agent.yaml"
    if not agent_path.is_file():
        return "elu"
    agent_cfg = yaml.safe_load(agent_path.read_text())
    return str(agent_cfg.get("policy", {}).get("activation", "elu")).lower()


def _build_actor(
    model_state: dict[str, torch.Tensor], activation_name: str
) -> tuple[nn.Sequential, int, int]:
    linear_indices = sorted(
        int(key.split(".")[1])
        for key in model_state
        if key.startswith("actor.") and key.endswith(".weight")
    )
    if not linear_indices:
        raise ValueError("checkpoint has no feed-forward actor.*.weight layers")
    if activation_name not in ACTIVATIONS:
        raise ValueError(
            f"unsupported activation {activation_name!r}; "
            f"choose one of {sorted(ACTIVATIONS)}"
        )

    modules: list[nn.Module] = []
    actor_state: dict[str, torch.Tensor] = {}
    for layer_number, checkpoint_index in enumerate(linear_indices):
        weight = model_state[f"actor.{checkpoint_index}.weight"]
        bias_key = f"actor.{checkpoint_index}.bias"
        if bias_key not in model_state:
            raise ValueError(f"missing {bias_key}")
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        module_index = len(modules)
        modules.append(linear)
        actor_state[f"{module_index}.weight"] = weight
        actor_state[f"{module_index}.bias"] = model_state[bias_key]
        if layer_number != len(linear_indices) - 1:
            modules.append(ACTIVATIONS[activation_name]())

    actor = nn.Sequential(*modules)
    actor.load_state_dict(actor_state)
    actor.eval()
    input_dim = int(model_state[f"actor.{linear_indices[0]}.weight"].shape[1])
    output_dim = int(model_state[f"actor.{linear_indices[-1]}.weight"].shape[0])
    return actor, input_dim, output_dim


def export_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    *,
    activation: str | None = None,
    opset: int = 18,
    normalizer_eps: float = 1e-2,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint is missing model_state_dict")

    activation_name = activation or _activation_from_run(checkpoint_path)
    actor, input_dim, output_dim = _build_actor(
        checkpoint["model_state_dict"], activation_name
    )

    normalizer = checkpoint.get("policy_normalizer_state_dict")
    mean = normalizer.get("_mean") if normalizer else None
    std = normalizer.get("_std") if normalizer else None
    if (mean is None) != (std is None):
        raise ValueError("policy normalizer must contain both _mean and _std")
    if mean is not None and mean.shape[-1] != input_dim:
        raise ValueError(
            f"normalizer dimension {mean.shape[-1]} does not match actor input {input_dim}"
        )

    policy = DeployPolicy(actor, mean, std, normalizer_eps).eval()
    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        policy,
        dummy,
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={},
        dynamo=False,
    )

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    metadata = {
        "source_checkpoint": str(checkpoint_path.resolve()),
        "input_dim": str(input_dim),
        "output_dim": str(output_dim),
        "activation": activation_name,
        "observation_normalizer_embedded": str(mean is not None).lower(),
    }
    for key, value in metadata.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(onnx_model, output_path)

    rng = np.random.default_rng(0)
    test_input = rng.standard_normal((1, input_dim), dtype=np.float32)
    with torch.no_grad():
        expected = policy(torch.from_numpy(test_input)).numpy()
    actual = ReferenceEvaluator(onnx_model).run(None, {"input": test_input})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.isfinite(actual).all() or max_error > 1e-5:
        raise RuntimeError(f"ONNX verification failed: max_abs_error={max_error}")

    print(f"Exported: {output_path}")
    print(f"Shape: [1, {input_dim}] -> [1, {output_dim}]")
    print(f"Normalizer embedded: {mean is not None}")
    print(f"Max PyTorch/ONNX error: {max_error:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an InstinctRL feed-forward ActorCritic checkpoint to ONNX."
    )
    parser.add_argument("checkpoint", type=Path, help="path to model_*.pt")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output path (default: <run>/exported/actor.onnx)",
    )
    parser.add_argument(
        "--activation",
        choices=sorted(ACTIVATIONS),
        default=None,
        help="actor activation (default: read params/agent.yaml, otherwise elu)",
    )
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--normalizer-eps", type=float, default=1e-2)
    args = parser.parse_args()

    output = args.output or args.checkpoint.parent / "exported" / "actor.onnx"
    export_checkpoint(
        args.checkpoint,
        output,
        activation=args.activation,
        opset=args.opset,
        normalizer_eps=args.normalizer_eps,
    )


if __name__ == "__main__":
    main()
