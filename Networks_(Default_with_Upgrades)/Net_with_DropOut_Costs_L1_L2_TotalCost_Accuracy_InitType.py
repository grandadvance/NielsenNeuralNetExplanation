import numpy as np
import random
import logging

logging.basicConfig(level=logging.INFO)

def SoftMax(x):
    return np.exp(x-np.max(x)) / np.sum(np.exp(x-np.max(x)))

def sigma(x):
    return 1 / (1 + np.exp(-x))


def sigma_derivative(x):
    s = sigma(x)
    return s * (1 - s)


class QuadraticCost(object):
    
    @staticmethod
    def CostFunc(z, a, y) -> float:
        return 0.5*np.sum((a-y)**2)

    @staticmethod
    def DeltaOut(z, a, y):
        return (a - y)*sigma_derivative(z)
    

class CrossEntropyCost(object):

    @staticmethod
    def CostFunc(z, a, y) -> float:
        a = np.clip(a, 1e-12, 1.0 - 1e-12)
        return -np.sum(y * np.log(a) + (1 - y) * np.log(1 - a))

    @staticmethod
    def DeltaOut(z, a, y):
        return a - y

class LogLikelihoodCost(object):

    @staticmethod
    def CostFunc(z, a, y) -> float:
        a = np.clip(a, 1e-12, 1.0 - 1e-12)
        return -np.sum(np.nan_to_num(y*np.log(a)))

    @staticmethod
    def DeltaOut(z, a, y):
        return a-y   

class NN(object):
    
    # nn_structure = [784, 30, 10]
    # training_data = [ ( X_1, Y_1 ), ( X_2, Y_2 ), ... , ( X_50000, Y_50000 ) ]
    def __init__(
                self, nn_structure,
                dropout_p = 1.0,
                seed = 42,
                cost = QuadraticCost,
                regularization_type = "L2",
                lmbda = 0,
                init_type = "nielsen"):
        self.init_type = init_type
        self.nn_structure = nn_structure
        self.NN_structure_len = len(nn_structure)
        self.w_b_init(seed = seed)
        self.dropout_p = dropout_p
        self.cost = cost
        self.regularization_type = regularization_type
        self.lmbda = lmbda

        
    def w_b_init(self, seed) -> None:
        RNG = np.random.default_rng(seed=seed)
        self.w = []
        
        for n_in, n_out in zip(self.nn_structure[:-1], self.nn_structure[1:]):
            scales = {
                "standard": 1.0,                         # 1-я глава Нильсена: N(0, 1)
                "nielsen":  1 / (n_in ** 0.5),           # 3-я глава Нильсена: N(0, 1/sqrt(n_in))
                "xavier":   (2 / (n_in + n_out)) ** 0.5, # Xavier / Glorot (для Sigmoid/Tanh)
                "he":       (2 / n_in) ** 0.5            # He / Kaiming (для ReLU)
            }
            
            if self.init_type not in scales:
                raise ValueError(f"Неизвестный тип инициализации: {self.init_type}")
                
            scale = scales[self.init_type]
            self.w.append(scale * RNG.standard_normal((n_out, n_in)))

        self.b = [
            RNG.standard_normal((n_out, 1))
            for n_out in self.nn_structure[1:]
        ]
    
    
    # Helper function for dropout: randomly returns 1 or 0
    # based on the neuron keep probability threshold
    def bernoulli(self, p: float) -> int: 
        return int(random.random() < p)


    # Generate a binary column-vector mask for dropout
    def generate_mask(self, layer_num):
        mask = np.array([self.bernoulli(self.dropout_p) for i in range(0, len(self.b[layer_num]))])
        mask = mask.reshape(len(mask),1)
        return mask


    def feedforward(self, a):

        # Perform a forward pass through the hidden and output layers.
        # Scale activations by dropout_p when passing through hidden layers during inference.
        i = 0
        for temp_w, temp_b in zip(self.w, self.b):
            if i > 0:
                z = temp_w @ (self.dropout_p*a) + temp_b
            else:
                z = temp_w @ a + temp_b

            if self.cost == LogLikelihoodCost and i==len(self.w)-1:
                a = SoftMax(z)
            else:
                a = sigma(z)
            i+=1

        return a


    # total_cost function with regularization
    def total_cost(self, data, convert=False, n_train=None):
        if n_train is None:
            n_train = len(data)

        total = 0.0
        for x, y in data:
            a = self.feedforward(x)
            if convert:
                y = np.eye(self.nn_structure[-1])[y].reshape(-1, 1)
            total += self.cost.CostFunc(None, a, y)
        total /= len(data)

        if self.regularization_type == "L2":
            total += 0.5 * (self.lmbda / n_train) * sum(np.sum(w**2) for w in self.w)
        elif self.regularization_type == "L1":
            total += (self.lmbda / n_train) * sum(np.sum(np.abs(w)) for w in self.w)
            
        return total
    

    def SGD(self, training_data, epochs, mini_batch_len, eta, test_data=None, validation_data = None):
        n_total = len(training_data)
        best_accuracy = 0.0
        epoch_counter = 0
        best_w = None
        best_b = None
        for epoch in range(epochs):
            random.shuffle(training_data)

            for k in range(0, n_total, mini_batch_len):
                mini_batch = training_data[k : k + mini_batch_len]
                self.update_mini_batch(mini_batch, eta, n_total)

            if validation_data:
                accuracy = self.evaluate(validation_data)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_w = [w.copy() for w in self.w]
                    best_b = [b.copy() for b in self.b]
                    epoch_counter = 0
                elif accuracy <= best_accuracy:
                    epoch_counter+=1

            if epoch_counter > 10:
                break
            
            if test_data:
                accuracy = self.evaluate(test_data)
                cost_val = self.total_cost(test_data, convert=True, n_train=n_total)
            else:
                accuracy = self.evaluate(training_data, convert=True)
                cost_val = self.total_cost(training_data, convert=False, n_train=n_total)
                
            logging.info(f"For epoch {epoch} accuracy is {accuracy}")
            logging.info(f"For epoch {epoch} total cost is {cost_val}")

        if validation_data and best_w is not None: 
            self.w = best_w
            self.b = best_b
        
    def evaluate(self, data, convert=False):

        trues_count = 0
        for x, y in data:
            if convert:
                y = np.argmax(y)
            if np.argmax(self.feedforward(x)) == y:
                trues_count+=1
            
        return trues_count/len(data)


    
    # Backpropagation for the quadratic cost function
    def backprop(self, x, y, masks):
        
        n = self.NN_structure_len
        a, z = [], []     
        a.append(x)
        nabla_C0_w, nabla_C0_b = [], []
        
        # Perform a forward pass to compute weighted inputs (z) and activations (a)
        for i in range(len(self.w)):
            z.append(self.w[i] @ a[i] + self.b[i])
            if i < len(self.w) - 1:
                a.append(masks[i] * sigma(z[i]))
            else:
                a.append(SoftMax(z[i]) if self.cost == LogLikelihoodCost else sigma(z[i]))

        # Initialize gradient accumulators for weights and biases
        nabla_C0_w = [None] * len(self.w)
        nabla_C0_b = [None] * len(self.b)
            
        # Compute the output layer error (only for the final layer)
        # delta_L = 2 * (a[-1] - y) * self.sigma_derivative(z[-1]) # BP1

        delta_L = self.cost.DeltaOut(z[-1], a[-1], y)
        
        # Store weight and bias gradients for the output layer
        nabla_C0_w[-1] = delta_L @ a[-2].transpose()
        nabla_C0_b[-1] = delta_L

        # Backpropagate the error through the hidden layers using recursive formulas
        for i in range(0, n-2):
            delta_l = ( self.w[-1-i].transpose() @ delta_L ) * sigma_derivative(z[-2-i]) * masks[-1-i] # BP2
            delta_L = delta_l
            nabla_C0_w[n-3-i] = delta_l @ a[n-3-i].transpose() # BP4
            nabla_C0_b[n-3-i] = delta_l # BP3
        
        return (nabla_C0_w, nabla_C0_b)


    def update_mini_batch(self, mini_batch, eta, n_total):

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
        for j in range(len(self.w)):
            if self.regularization_type == "L2":
                self.w[j] = (1 - eta * self.lmbda / n_total) * self.w[j] - eta * nabla_C0_w[j] / n
            elif self.regularization_type == "L1":
                self.w[j] = self.w[j] - (eta * self.lmbda / n_total) * np.sign(self.w[j]) - eta * nabla_C0_w[j] / n
            elif self.regularization_type is None:
                self.w[j] = self.w[j] - eta * nabla_C0_w[j] / n
            else:
                raise ValueError(f"Неизвестный тип регуляризации: {self.regularization_type}")

            self.b[j] = self.b[j] - eta * nabla_C0_b[j] / n

    
    def print_matrix(self, data, name="Object"):
        if isinstance(data, (list, tuple)):
            for i, item in enumerate(data, start=1):
                self.print_matrix(item, name=f"{name} [{i}]")
            return
        matrix = np.asarray(data)
        print(np.array2string(matrix, precision=3, suppress_small=True))
        print()
