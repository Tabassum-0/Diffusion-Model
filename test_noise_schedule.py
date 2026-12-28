
import torch
from diffusion.noise_schedule import NoiseSchedule

schedule = NoiseSchedule()

print("Betas:", schedule.betas.shape)
print("Alphas:", schedule.alphas.shape)
print("Cumulative Alphas:", schedule.alphas_cumprod.shape)

print("First beta:", schedule.betas[0].item())
print("Last beta:", schedule.betas[-1].item())

print("First cumulative alpha:", schedule.alphas_cumprod[0].item())
print("Last cumulative alpha:", schedule.alphas_cumprod[-1].item())

assert torch.all(schedule.betas > 0)
assert torch.all(schedule.betas < 1)
assert torch.all(schedule.alphas > 0)
assert torch.all(schedule.alphas < 1)

assert torch.all(
    schedule.alphas_cumprod[1:] < schedule.alphas_cumprod[:-1]
)

print("\nAll tests passed!")
