from ..Practice.practice import init_layers 
import numpy as np
import os 

dataDir = "/home/lctech/Dev/Brain_Tumer_ioAI/Resized data/"
dataPath = os.path.join(dataDir, "resized_ioUS_images.npy")

loadData = np.load(dataPath)
reshapeData = loadData.reshape(loadData.shape[0], -1 )

X = reshapeData 

layer1 = init_layers(262144, 8)

layer1.forward(X)

print(layer1.output)
