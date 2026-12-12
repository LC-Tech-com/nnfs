from .create_Obj import init_layer
print("imported")
from dummy_Data import spiral_data as dummy_Data

from nnfs.datasets import spiral_data

inputs = [0, 2, -1, 2.2, 0, -10, -3]

X = [
    [2, 4, 1, 5],
    [1, 3, 1.2, 4],
    [-1, 0.3, 0.5, 3]
]

X, y  = spiral_data(100, 3)
