
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

from diffusion.noise_schedule import NoiseSchedule
from diffusion.forward_process import ForwardDiffusion


# 1. Load the Branin dataset
dataset = pd.read_csv("data/Branin_Dataset.csv")

X = dataset[["x1", "x2"]].values

# 2. Normalize input variables to [-1, 1]
X_min = X.min(axis=0)
X_max = X.max(axis=0)

X_normalized = 2 * (X - X_min) / (X_max - X_min) - 1

# 3. Convert data into PyTorch tensor
x_start = torch.tensor(
    X_normalized,
    dtype=torch.float32
)

# 4. Initialize diffusion
schedule = NoiseSchedule()
diffusion = ForwardDiffusion(schedule)

# 5. Define timesteps to visualize
timesteps = [0, 50, 100, 250, 499]

# 6. Create visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes = axes.flatten()

for i, timestep in enumerate(timesteps):

    t = torch.full(
        (x_start.shape[0],),
        timestep,
        dtype=torch.long
    )

    x_noisy = diffusion.add_noise(x_start, t)

    x_noisy = x_noisy.numpy()

    axes[i].scatter(
        x_noisy[:, 0],
        x_noisy[:, 1],
        s=5,
        alpha=0.4
    )

    axes[i].set_title(f"Timestep: {timestep}")
    axes[i].set_xlabel("X1")
    axes[i].set_ylabel("X2")

# 7. Display original dataset for comparison
axes[5].scatter(
    x_start[:, 0].numpy(),
    x_start[:, 1].numpy(),
    s=5,
    alpha=0.4
)

axes[5].set_title("Original Dataset")
axes[5].set_xlabel("X1")
axes[5].set_ylabel("X2")

plt.tight_layout()

# 8. Save visualization
plt.savefig(
    "data/forward_diffusion_visualization.png",
    dpi=300
)

plt.close()
