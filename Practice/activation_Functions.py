"""
Activation_ReLU

"""

import numpy as np
import nnfs
from nnfs.datasets import spiral_data
import math 
nnfs.init()

# inputs = [0, 2, -1, 2.2, 0, -10, -3]
# output = []

X, y = spiral_data(samples=100, classes=3)

class Layer_Dense:

    def __init__(self, n_inputs, n_neurons):
      self.n_weights =  np.random.randn(n_inputs, n_neurons)
      self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.output = np.dot(inputs, self.n_weights) + self.biases

class Activation_ReLU:

    def forward(self, inputs):
        self.output = np.maximum(0, inputs)

# layer1 = Layer_Dense(2, 5)
# activation1 = Activation_ReLU()
#
# layer1.forward(X)
# print("Before activating ReLU")
# print("="*50)
# print(layer1.output)
# print("")
# activation1.forward(layer1.output)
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
#EXPONENTIATION 


layer_outputs = [
    [2, -3, 1, 5]
    # [1, 3, -2, 4],
    # [-1, 0.3, 0.5, 3]
]

x = np.array(layer_outputs)
# E = 2.71828182846
E = math.e
expo_value = np.exp(x)

# X = x.reshape(x.shape[0], -1)
# output = []
# for expected_result in x:
#     output.append(E**expected_result)

print("")
## output = E**x
# print("Exponentiation function")
# print(np.round(output))
# print(np.maximum(0, layer_outputs))

# NORMALIZATION

norm_sum = np.sum(expo_value, axis=1, keepdims=True)
norm_values = expo_value / norm_sum

# np.set_printoptions(suppress=True, precision=5)
# print('Normalised Values:')
# print(norm_values)
# print('')
# print('Sum of the Normalised Values:')
# print(np.sum(norm_values, axis=1))
#

class Softmax_Activation:
    def forward(self, inputs):  
        over_expo_fn = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        norm_values = np.sum(over_expo_fn, axis=1, keepdims=True)
        self.output = over_expo_fn / norm_values
        # print(self.output[:4])
layer1 = Layer_Dense(2,3)
activation1 = Activation_ReLU() 

layer2 = Layer_Dense(3,3)
activation2 = Softmax_Activation()

layer1.forward(X)
activation1.forward(layer1.output)

layer2.forward(activation1.output)
activation2.forward(layer2.output)

np.set_printoptions(suppress=True, precision=4)

print("")
print("ReLU activation:")
print(activation1.output[:4])

print("")
print("Softmax activation:")
print(activation2.output [:4])
