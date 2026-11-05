"""Deterministic DDIM and exact two-to-one progressive targets.

No clipping inside the trajectory: clipping invalidates the linear target
derivation. Images are clipped only for visualization and FID serialization.
"""

import torch


def time_grid(steps=32):
    """Nested grid with an explicit clean endpoint (-1)."""
    if type(steps) is not int or steps < 2 or steps > 1000:
        raise ValueError("Use 2..1000 steps.")
    return [*torch.linspace(999, 0, steps).round().int().tolist(), -1]


def alpha_sigma(alphas_cumprod, timestep, like):
    if timestep < 0:
        return like.new_tensor(1), like.new_tensor(0)
    abar = alphas_cumprod[timestep].to(device=like.device, dtype=like.dtype)
    return abar.sqrt(), (1 - abar).sqrt()


def predict_x0(x_t, epsilon, timestep, alphas_cumprod):
    alpha, sigma = alpha_sigma(alphas_cumprod, timestep, x_t)
    return (x_t - sigma * epsilon) / alpha


def ddim_step(x_t, epsilon, timestep, next_timestep, alphas_cumprod):
    x0 = predict_x0(x_t, epsilon, timestep, alphas_cumprod)
    alpha_next, sigma_next = alpha_sigma(alphas_cumprod, next_timestep, x_t)
    return alpha_next * x0 + sigma_next * epsilon


def sample(model, alphas_cumprod, noise, grid):
    """Exactly one forward per edge; no stochastic draws after initial z."""
    x = noise.clone()
    for timestep, next_timestep in zip(grid[:-1], grid[1:]):
        t = torch.tensor(timestep, device=x.device, dtype=torch.long)
        epsilon = model(x, t).sample
        x = ddim_step(x, epsilon, timestep, next_timestep, alphas_cumprod)
    return x


@torch.no_grad()
def progressive_target(teacher, x_t, t, middle, end, alphas_cumprod):
    """x0 target whose single DDIM step equals two frozen teacher steps."""
    epsilon = teacher(x_t, torch.tensor(t, device=x_t.device)).sample
    x_mid = ddim_step(x_t, epsilon, t, middle, alphas_cumprod)
    epsilon_mid = teacher(
        x_mid, torch.tensor(middle, device=x_t.device)
    ).sample
    x_end = ddim_step(x_mid, epsilon_mid, middle, end, alphas_cumprod)
    alpha_t, sigma_t = alpha_sigma(alphas_cumprod, t, x_t)
    alpha_end, sigma_end = alpha_sigma(alphas_cumprod, end, x_t)
    ratio = sigma_end / sigma_t
    return (x_end - ratio * x_t) / (alpha_end - ratio * alpha_t)


def distillation_loss(student, x_t, target_x0, t, alphas_cumprod):
    """Truncated-SNR x0 MSE, as in the progressive distillation paper."""
    prediction = student(x_t, torch.tensor(t, device=x_t.device)).sample
    x0 = predict_x0(x_t, prediction, t, alphas_cumprod)
    alpha, sigma = alpha_sigma(alphas_cumprod, t, x_t)
    weight = (alpha.square() / sigma.square()).clamp(min=1)
    return weight * (x0 - target_x0.detach()).square().mean()
