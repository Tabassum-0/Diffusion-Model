import numpy as np

from environment.Branin import branin

x1 = -np.pi
x2 = 12.275

result = branin(x1, x2)

print("Input x1:", x1)
print("Input x2:", x2)
print("Objective value:", result)
