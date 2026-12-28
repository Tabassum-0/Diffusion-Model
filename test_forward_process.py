
import torch

from diffusion.noise_schedule import NoiseSchedule
from diffusion.forward_process import ForwardDiffusion


# Initialize noise schedule
schedule = NoiseSchedule()

# Initialize forward diffusion
diffusion = ForwardDiffusion(schedule)

# Generate some sample input data
x_start = torch.randn(100, 2)

# Select different timesteps
t = torch.tensor([0, 50, 100, 250, 499] * 20)

# Apply forward diffusion
x_noisy = diffusion.add_noise(x_start, t)

print("Original shape:", x_start.shape)
print("Noisy shape:", x_noisy.shape)

print("Original mean:", x_start.mean().item())
print("Noisy mean:", x_noisy.mean().item())

print("\nForward diffusion executed successfully!")

assert x_noisy.shape == x_start.shape
assert torch.isfinite(x_noisy).all()
