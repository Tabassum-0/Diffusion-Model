import numpy as np
import pandas as pd

from environment.Branin import branin


# Number of samples
N_SAMPLES = 5000

# Input boundaries
X1_MIN, X1_MAX = -5, 10
X2_MIN, X2_MAX = 0, 15

# Reproducibility
np.random.seed(42)

# Generate random designs
x1 = np.random.uniform(X1_MIN, X1_MAX, N_SAMPLES)
x2 = np.random.uniform(X2_MIN, X2_MAX, N_SAMPLES)

# Evaluate objective values
y = branin(x1, x2)

# Organize the dataset
dataset = pd.DataFrame({
    "x1": x1,
    "x2": x2,
    "y": y
})

# Save dataset
dataset.to_csv("data/Branin_Dataset.csv", index=False)

print("Dataset generated successfully!")
print(dataset.head())

print("\nDataset shape:", dataset.shape)

best_design = dataset.loc[dataset["y"].idxmax()]

print("\nBest design:")
print(best_design)

print("\nBest objective value:", dataset["y"].max())
print("Worst objective value:", dataset["y"].min())
