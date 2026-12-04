import numpy as np
import random
import logging

logging.basicConfig(level=logging.INFO)

class NN(object):
    
    # nn_structure = [784, 30, 10]
    # training_data = [ ( X_1, Y_1 ), ( X_2, Y_2 ), ... , ( X_50000, Y_50000 ) ]
    def __init__(self, nn_structure, dropout_p = 1.0):
        self.NN_structure_len = len(nn_structure)
        self.w = [np.random.randn(b, a) for a, b in zip(nn_structure[:-1], nn_structure[1:])]
        self.b = [np.random.randn(b, 1) for b in nn_structure[1:]]
        self.dropout_p = dropout_p #NEW_CODE

    # Helper function for dropout: randomly returns 1 or 0
    # based on the neuron keep probability threshold
    def bernoulli(self, p: float) -> int: 
        return int(random.random() < p)


    # Generate a binary column-vector mask for dropout
    def generate_mask(self, layer_num):
        mask = np.array([self.bernoulli(self.dropout_p) for i in range(0, len(self.b[layer_num])])
        mask = mask.reshape(len(mask),1)
        return mask


    def sigma(self, x):
        return 1 / (1 + np.exp(-x))


    def sigma_derivative(self, x):
        s = self.sigma(x)
        return s * (1 - s)


    def feedforward(self, a):

        # Perform a forward pass through the hidden and output layers.
        # Scale activations by dropout_p when passing through hidden layers during inference.
        i = 0
        for temp_w, temp_b in zip(self.w, self.b):
            if i > 0:
                z = temp_w @ (self.dropout_p*a) + temp_b
            else:
                z = temp_w @ (a) + temp_b
            a = self.sigma(z)
            i+=1

        return a
        

    def SGD(self, training_data, epochs, mini_batch_len, eta, test_data = None):
        
        for epoch in range(0, epochs):
            random.shuffle(training_data)

            for i in range(0,len(training_data)//mini_batch_len):
                mini_batch = training_data[i*mini_batch_len: (i+1)*mini_batch_len]
                self.update_mini_batch(mini_batch, eta)

            if test_data:
                accuracy = self.evaluate(test_data)
                logging.info(f"For epoch {epoch} accuracy is {accuracy}")
            

    def evaluate(self, test_data):

        trues_count = 0
        for x, y in test_data:
            if np.argmax(self.feedforward(x)) == y:
                trues_count+=1
        
        return trues_count/len(test_data)


    
    # Backpropagation for the quadratic cost function
    def backprop(self, x, y, masks):
        
        n = self.NN_structure_len
        a, z = [], []     
        a.append(x)
        nabla_C0_w, nabla_C0_b = [], []
        
        # Perform a forward pass to compute weighted inputs (z) and activations (a)
        for i in range(0, len(self.w)):
            z.append( self.w[i] @ a[i] + self.b[i] )
            if i < len(self.w)-1:
                a.append( masks[i]*self.sigma(z[i]) )
            else:
                a.append( self.sigma(z[i]) )

        # Initialize gradient accumulators for weights and biases
        for w, b in zip(self.w, self.b):
            nabla_C0_w.append(np.zeros(w.shape))
            nabla_C0_b.append(np.zeros(b.shape))
            
        # Compute the output layer error (only for the final layer)
        delta_L = 2 * (a[-1] - y) * self.sigma_derivative(z[-1]) # BP1
        
        # Store weight and bias gradients for the output layer
        nabla_C0_w[-1] = delta_L @ a[-2].transpose()
        nabla_C0_b[-1] = delta_L

        # Backpropagate the error through the hidden layers using recursive formulas
        for i in range(0, n-2):
            delta_l = ( self.w[-1-i].transpose() @ delta_L ) * self.sigma_derivative(z[-2-i]) * masks[-1-i] # BP2
            delta_L = delta_l
            nabla_C0_w[n-3-i] = delta_l @ a[n-3-i].transpose() # BP4
            nabla_C0_b[n-3-i] = delta_l # BP3
        
        return (nabla_C0_w, nabla_C0_b)


    def update_mini_batch(self, mini_batch, eta):

        nabla_C0_w, nabla_C0_b = [], []
        
        # Initialize gradient accumulators for weight matrices and bias column vectors
        for w, b in zip(self.w, self.b):
            nabla_C0_w.append(np.zeros(w.shape))
            nabla_C0_b.append(np.zeros(b.shape))

        # Generate a list of dropout masks for each hidden layer
        masks = []
        for m in range(0, len(self.w)-1):
            masks.append(self.generate_mask(m))
        
        # Iterate through each training sample (x, y) in the mini-batch,
        # compute gradients via backpropagation, and accumulate them
        n = len(mini_batch)
        for i in range(0, n):
            x, y = mini_batch[i][0], mini_batch[i][1]
            temp_nabla_C0_w, temp_nabla_C0_b = self.backprop(x, y, masks)
            
            for j in range(0, len(self.w)):
                nabla_C0_w[j] += temp_nabla_C0_w[j]
                nabla_C0_b[j] += temp_nabla_C0_b[j]

        # Update weights and biases using the averaged gradients over the mini-batch
        for j in range(0, len(self.w)): 
            self.w[j] = self.w[j] - eta*nabla_C0_w[j]/n
            self.b[j] = self.b[j] - eta*nabla_C0_b[j]/n

    
    def print_matrix(self, data, name="Object"):
        if isinstance(data, (list, tuple)):
            for i, item in enumerate(data, start=1):
                self.print_matrix(item, name=f"{name} [{i}]")
            return
        matrix = np.asarray(data)
        print(np.array2string(matrix, precision=3, suppress_small=True))
        print()
