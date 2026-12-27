
import torch
import torch.nn as nn


class ScoreNetwork(nn.Module):

    def __init__(self, input_dim=2, hidden_dim=1024):

        super().__init__()

        # Input: noisy design x_t, timestep t, objective value y
        self.network = nn.Sequential(

            nn.Linear(input_dim + 2, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x_t, t, y):

        # Ensure t and y have shape (batch_size, 1)
        if t.dim() == 1:
            t = t.unsqueeze(1)

        if y.dim() == 1:
            y = y.unsqueeze(1)

        # Combine noisy input, timestep and conditioning value
        model_input = torch.cat(
            [x_t, t, y],
            dim=1
        )

        # Predict the score
        score = self.network(model_input)

        return score
