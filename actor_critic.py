"""Utility functions for configuring the neural network used by SB3 SAC.

This file does not implement neural networks directly. Instead, it builds the
`policy_kwargs` dictionary passed to Stable Baselines3's SAC constructor.

The configuration controls:
- Hidden layer sizes (`net_arch`)
- Activation function (`activation_fn`)
- Initial exploration scale (`log_std_init`)

Separating this logic keeps the training code clean and makes it easier to
change network architectures from a config file.
"""

from __future__ import annotations

import torch.nn as nn

# ---------------------------------------------------------------------------
# Supported activation functions
# ---------------------------------------------------------------------------

_ACTIVATION_MAP: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
}


def build_policy_kwargs(config: dict) -> dict:
    """Create the `policy_kwargs` dictionary used by SB3 SAC.

    Reads the network settings from `config["network"]`.

    Supported options:
        net_arch (list[int])      : hidden layer sizes (default: [256, 256])
        activation_fn (str)       : 'relu', 'tanh', or 'elu' (default: 'relu')
        log_std_init (float)      : initial log standard deviation for policy (default: -3)

    Returns:
        dict: policy_kwargs ready for `SAC(policy_kwargs=...)`
    """

    net_cfg = config.get("network", {})

    net_arch: list[int] = net_cfg.get("net_arch", [256, 256])
    activation_name: str = net_cfg.get("activation_fn", "relu").lower()
    log_std_init: float = net_cfg.get("log_std_init", -3)

    if activation_name not in _ACTIVATION_MAP:
        raise ValueError(
            f"Unsupported activation_fn '{activation_name}'. "
            f"Choose from: {list(_ACTIVATION_MAP.keys())}"
        )

    return {
        "net_arch": net_arch,
        "activation_fn": _ACTIVATION_MAP[activation_name],
        "log_std_init": log_std_init,
    }


def get_architecture_summary(policy_kwargs: dict) -> str:
    """Generate a short string describing the network architecture.

    Used for logging at training start.

    Example output:
        "MLP [256, 256] | activation=ReLU | log_std_init=-3"
    """
    net_arch = policy_kwargs.get("net_arch", [])
    activation_fn = policy_kwargs.get("activation_fn", nn.ReLU)
    log_std_init = policy_kwargs.get("log_std_init", -3)

    activation_name = activation_fn.__name__ if hasattr(activation_fn, "__name__") else str(activation_fn)

    return f"MLP {net_arch} | activation={activation_name} | log_std_init={log_std_init}"
