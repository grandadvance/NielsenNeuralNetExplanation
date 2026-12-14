import gzip
import pickle
import numpy as np
from Net_with_DropOut_Costs_L1_L2_TotalCost_Accuracy_InitType import NN, QuadraticCost, CrossEntropyCost, LogLikelihoodCost

# 1. Распаковка mnist.pkl.gz -> 3 кортежа (images, labels)
with gzip.open("data/mnist.pkl.gz", "rb") as f:
    tr_d, va_d, te_d = pickle.load(f, encoding="latin1")

# 2. Преобразование в формат [(x, y), ...]
# Для train: x -> (784, 1), y -> one-hot (10, 1)
training_data = [
    (x.reshape(784, 1), np.eye(10)[y].reshape(10, 1))
    for x, y in zip(tr_d[0], tr_d[1])
]

# Для validation и test: x -> (784, 1), y -> int
validation_data = [(x.reshape(784, 1), int(y)) for x, y in zip(va_d[0], va_d[1])]
test_data       = [(x.reshape(784, 1), int(y)) for x, y in zip(te_d[0], te_d[1])]

# 3. Точные гиперпараметры из книги Нильсена
net = NN(
    nn_structure=[784, 30, 10],
    dropout_p=1.0,                 # без дропаута (базовый прогон гл. 3)
    seed=42,
    cost=CrossEntropyCost,         # кросс-энтропия из гл. 3
    regularization_type="L2",
    lmbda=5.0,                     # lambda = 5.0 для N_train = 50 000
    init_type="nielsen"            # N(0, 1 / sqrt(n_in))
)

net.SGD(
    training_data=training_data,
    epochs=30,
    mini_batch_len=10,
    eta=0.5,
    test_data=validation_data      # по книге на этапе экспериментов мониторим validation_data
)

# 4. Контрольный замер на test_data после завершения обучения
print(f"Test accuracy: {net.evaluate(test_data):.4f}")

