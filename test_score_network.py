
import torch

from diffusion.score_network import ScoreNetwork

# Initialize model
model = ScoreNetwork()

# Create sample batch
batch_size = 128

x_t = torch.randn(batch_size, 2)
t = torch.rand(batch_size)
y = torch.randn(batch_size)

# Forward pass
score = model(x_t, t, y)

print("Input shape:", x_t.shape)
print("Output shape:", score.shape)

print("Number of parameters:",
      sum(p.numel() for p in model.parameters()))

assert score.shape == (batch_size, 2)
assert torch.isfinite(score).all()

print("Score network test passed!")
