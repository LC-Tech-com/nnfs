import numpy as np

inputs = [
    [2, 4, 1, 5],
    [1, 3, 1.2, 4],
    [-1, 0.3, 0.5, 3]
]

weight1 = [
    [1, 0.2, -2, 0.8],
    [-3, 0.3, 2, 1],
    [0.2, 0.9, -5, -0.3]
]


weight2 = [
    [1, 0.3, -2],
    [-1, 2, 2],
    [2, 0.2, -0.3]
]

biase1= [1, 3, 2]

biase2= [2, 1, 4]

output1= np.dot(inputs, np.array(weight1).T) + biase1

# print(output1)
# print(np.array(output1).shape)

output2= np.dot(output1, np.array(weight2).T) + biase2

print("="*20)
print(output2)
