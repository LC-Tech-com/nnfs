import numpy as np
np.random.seed(0)

X = [
    [2, 4, 1, 5],
    [1, 3, 1.2, 4],
    [-1, 0.3, 0.5, 3]
]

class init_layer:

    def __init__(self, n_inputs, n_neurons):
      self.n_weights =  np.random.randn(n_inputs, n_neurons)
      self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.n_output = np.dot(inputs, self.n_weights) + self.biases

layer1 = init_layer(4, 5)
layer2 = init_layer(5,4)

layer1.forward(X)
output1 = layer1.n_output

print(output1)
print("="*64)

layer2.forward(layer1.n_output)
output2 = layer2.n_output

print(output2)
