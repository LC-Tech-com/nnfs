"""
Activation_ReLU

"""

import numpy as np
import nnfs
from nnfs.datasets import spiral_data

# inputs = [0, 2, -1, 2.2, 0, -10, -3]
# output = []

X = [
    [2, 4, 1, 5],
    [1, 3, 1.2, 4],
    [-1, 0.3, 0.5, 3]
]

X, y = spiral_data(100, 3)

class Layer_Dense:

    def __init__(self, n_inputs, n_neurons):
      self.n_weights =  np.random.randn(n_inputs, n_neurons)
      self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.n_output = np.dot(inputs, self.n_weights) + self.biases

class Activation_ReLU:
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)

# layer1 = Layer_Dense(2, 5)
# activation1 = Activation_ReLU()

# layer1.forward(X)
# print("Before activating ReLU")
# print("="*50)
# print(layer1.n_output)
# print("")
# activation1.forward(layer1.n_output)
# print("After activating ReLU")
# print("="*50)
# print(activation1.output)
#
# for i in inputs:
#     if i <= 0:
#         output.append(0)
#     elif i >= 0:
#         output.append(i)
#     output.append(max(i, 0))
# print(output)

"""
Softmax Activation

"""
import numpy as np

inputs = [
    [2, 4, 1, 5],
    [1, 3, 1.2, 4],
    [-1, 0.3, 0.5, 3]
]

x = np.array(inputs)
E = 2.71828182846
# X = x.reshape(x.shape[0], -1)
# output = []
# for expected_result in X:
#     output.append(E**expected_result)
output = E**x
print(output)
