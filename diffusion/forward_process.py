import torch

from diffusion.noise_schedule import NoiseSchedule


class ForwardDiffusion:
    def __init__(self, noise_schedule):
        self.noise_schedule = noise_schedule

    def add_noise(self, x_start, t, noise=None):

        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self.noise_schedule.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = (
            self.noise_schedule.sqrt_one_minus_alphas_cumprod[t]
        )

        sqrt_alpha = sqrt_alpha.reshape(-1, 1)
        sqrt_one_minus_alpha = sqrt_one_minus_alpha.reshape(-1, 1)

        x_noisy = (
            sqrt_alpha * x_start
            + sqrt_one_minus_alpha * noise
        )

        return x_noisy
