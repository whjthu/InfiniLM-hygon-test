"""Min-SNR loss weights for a fixed diffusion scheduler on the host."""

from math import isfinite


def loss_weights(alpha_cumprod, prediction_type, gamma):
    """Return a per-timestep table without touching the training RNG or device."""
    if type(gamma) not in (int, float) or not isfinite(gamma) or gamma <= 0:
        raise ValueError("Min-SNR gamma must be finite and positive")
    if prediction_type not in {"epsilon", "v_prediction"}:
        raise ValueError("Unsupported Min-SNR prediction target")

    result = []
    for alpha in alpha_cumprod:
        if type(alpha) not in (int, float) or not isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("Invalid scheduler alpha_cumprod")
        clipped = min(alpha, gamma * (1 - alpha))
        if prediction_type == "epsilon":
            result.append(clipped / alpha if alpha else 1.0)
        else:
            result.append(clipped)
    if not result:
        raise ValueError("Empty scheduler alpha_cumprod")
    return tuple(result)
