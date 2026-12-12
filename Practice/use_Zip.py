
inputs = [ 2, 4, 1, 5]

weights = [[1, 0.2, -2, 0.8],
           [-3, 0.3, 2, 1],
           [0.2, 0.9, -5, -0.3]]

biases = [ 1, 3, 2, 5]

result = []
for n_weights, n_biases in zip(weights, biases):
    n_output = 0
    for n_weight, n_input in zip(n_weights, inputs):
        n_output += n_weight*n_input 
    n_output += n_biases 
    result.append(n_output)

print(result)
