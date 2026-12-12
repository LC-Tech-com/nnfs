"""
using zip

"""
# inputs = [ 2, 4, 1, 5]
#
# weights = [[1, 0.2, -2, 0.8],
#            [-3, 0.3, 2, 1],
#            [0.2, 0.9, -5, -0.3]]
#
# biases = [ 1, 3, 2, 5]
#
# output = []
#
# for n_weights, n_biases in zip (weights, biases):
#     n_output = 0
#     for n_inputs, n_weight in zip (inputs, n_weights):
#         n_output += n_inputs*n_weight
#     n_output += n_biases
#     output.append(n_output)
#
# print("="*20)
# print("Using Zip")
# print()
# print(output)

"""
using numpy

"""
# import numpy as np
#
# inputs = [2, 4, 1, 5]
#
# weights = [
#     [1, 0.2, -2, 0.8],
#     [-3, 0.3, 2, 1],
#     [0.2, 0.9, -5, -0.3]
# ]
#
# biases = [1, 3, 2]
#
# output = np.dot(weights, inputs) + biases
#
# print("="*20)
# print("Using Numpy")
# print()
# print(output)

"""
Adding Layers

"""
# import numpy as np
#
# inputs = [
#     [2, 4, 1, 5],
#     [1, 3, 1.2, 4],
#     [-1, 0.3, 0.5, 3]
# ]
#
# weight1 = [
#     [1, 0.2, -2, 0.8],
#     [-3, 0.3, 2, 1],
#     [0.2, 0.9, -5, -0.3]
# ]
#
#
# weight2 = [
#     [1, 0.3, -2],
#     [-1, 2, 2],
#     [2, 0.2, -0.3]
# ]
#
# biase1= [1, 3, 2]
#
# biase2= [2, 1, 4]
#
# output1 = np.dot(inputs, np.array(weight1).T) + biase1
# print("="*30)
# print("Output 1: ")
# print()
# print(output1)
#
# output2 = np.dot(output1, weight2) + biase2
# print("="*30)
# print("Output 2: ")
# print()
# print(output2)
#

"""
creating Object

"""
# import numpy as np
# np.random.seed(0)
# import os
#
# # X = [
# #     [2, 4, 1, 5],
# #     [1, 3, 1.2, 4],
# #     [-1, 0.3, 0.5, 3]
# # ]
#
# dataDir = "/home/lctech/Dev/Brain_Tumer_ioAI/Resized data/"
# dataPath = os.path.join(dataDir, "resized_ioUS_images.npy")
#
# loadData = np.load(dataPath)
# reshapeData = loadData.reshape(loadData.shape[0], -1 )
#
# X = reshapeData
#
# print(np.shape(X))
#
# class init_layers:
#     def __init__(self, n_inputs, n_neuron):
#         self.weights = 0.00008 * np.random.randn(n_inputs, n_neuron)
#         self.biases = np.zeros((1, n_neuron))
#
#     def forward(self, inputs):
#         self.output = np.dot(inputs, self.weights) + self.biases
#
# layer1 = init_layers(262144, 8)
# layer2 = init_layers(8, 8)
# layer3 = init_layers(8, 8)
# layer4 = init_layers(8, 2)
#
# layer1.forward(X)
# layer2.forward(layer1.output)
# layer3.forward(layer2.output)
# layer4.forward(layer3.output)
# if __name__ == "__name__":
#
#     print(layer4.output)
#

"""
Activation Functions

"""
# from nnfs.datasets import spiral_data
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# np.random.seed(0)
#
# filePath = "/home/lctech/Dev/Brain_Tumer_ioAI/Resized data/"
# dataPath = os.path.join(filePath, "resized_ioUS_images.npy")
#
# loadData = np.load(dataPath)
# reshapeData = loadData.reshape(loadData.shape[0], -1 )
#
# X = reshapeData
#
# class Layer_Dense:
#         def __init__(self, n_inputs, n_neurons):
#             self.weight = 0.0008*np.random.randn(n_inputs,n_neurons)
#             self.biases = np.zeros((1, n_neurons))
#         def forward(self, inputs):
#             self.n_ouput = np.dot(inputs, self.weight) + self.biases
# class Activation_ReLU:
#     def forward(self, inputs):
#         self.output = np.maximum(0, inputs)
        # output = []
        # for i in inputs:
        #     if i >= 0:
        #         output.append(i)
        #     elif i <=0:
        #         output.append(0)


# layer1 = Layer_Dense(262144, 5)
# activation1 = Activation_ReLU()
# #print("-Before ReLU activation-")
# #print(layer1.n_ouput)
#
# layer1.forward(X)
# activation1.forward(layer1.n_ouput)
#
# print("-After ReLU activation-")
# print(activation1.output)

"""
Exponential Function 

"""
import numpy as np 
import math

x = [[-1, 0.2, -5, 2],
     [-10, 4, 1, -0.3]
]
e = math.e 
X = np.array(x)
inputs = X.reshape(X.shape[0], -1)
# E = 2.71828282846

outputs = []
for output in inputs:
    outputs.append(e**output)

print(outputs)


