
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from environment.Branin import branin


# 1. Load our offline dataset
dataset = pd.read_csv("data/Branin_Dataset.csv")

# 2. Create a grid of input coordinates
x1 = np.linspace(-5, 10, 200)
x2 = np.linspace(0, 15, 200)

X1, X2 = np.meshgrid(x1, x2)

# 3. Calculate objective values over the grid
Z = branin(X1, X2)

# 4. Draw the objective landscape
plt.figure(figsize=(10, 7))

contour = plt.contourf(
    X1, X2, Z,
    levels=50,
    cmap="viridis"
)

plt.colorbar(contour, label="Objective Value")

# 5. Overlay our 5000 dataset samples
plt.scatter(
    dataset["x1"],
    dataset["x2"],
    s=8,
    color="red",
    alpha=0.35,
    label="Offline Dataset"
)

# 6. Add labels and title
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Branin Optimization Landscape and Offline Dataset")

plt.legend()
plt.tight_layout()

# 7. Save and display
plt.savefig("data/branin_visualization.png", dpi=150)
plt.show()
