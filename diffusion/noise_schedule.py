
import torch


class NoiseSchedule:
    def __init__(
        self,
        timesteps=500,
        beta_start=1e-4,
        beta_end=0.02
    ):
        self.timesteps = timesteps

        # 1. Generate a linear noise schedule
        self.betas = torch.linspace(
            beta_start,
            beta_end,
            timesteps
        )

        # 2. Calculate alpha values
        self.alphas = 1.0 - self.betas

        # 3. Calculate cumulative product of alphas
        self.alphas_cumprod = torch.cumprod(
            self.alphas,
            dim=0
        )

        # 4. Calculate square root of cumulative alpha
        self.sqrt_alphas_cumprod = torch.sqrt(
            self.alphas_cumprod
        )

        # 5. Calculate square root of one minus cumulative alpha
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            1.0 - self.alphas_cumprod
        )
