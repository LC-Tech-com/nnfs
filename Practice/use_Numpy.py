
import numpy as np

inputs = [2, 4, 1, 5]

weights = [
    [1, 0.2, -2, 0.8],
    [-3, 0.3, 2, 1],
    [0.2, 0.9, -5, -0.3]
]

biases = [1, 3, 2]

output = np.dot(weights, inputs) + biases

print(output)
