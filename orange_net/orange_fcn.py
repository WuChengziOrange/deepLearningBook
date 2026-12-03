# %%
import numpy as np
from collections import OrderedDict
from onn.layers import *
from onn.optimizer import *
from onn.trainer import Trainer
from dataset.mnist import load_mnist


# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)


class orange_fcn(Network):
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        super().__init__()
        self.layers = [affine(hidden_size, 1), relu(), affine(output_size, 2)]
        for layer in self.layers:
            layer.set_optimizer(Adam(lr=0.001))


network = orange_fcn(784, 50, 10)
params_name = "orange_fcn_model.pkl"
tranner = Trainer(network, x_train, t_train, x_test, t_test)


if __name__ == "__main__":
    params_exist = False
    try:
        with open(params_name, "rb") as f:
            params_exist = True
    except FileNotFoundError:
        params_exist = False

    if not params_exist:
        tranner.train()
        network.save_params(params_name)
        print("Model saved as", params_name)
        network.params_size()
    else:
        network.load_params(params_name)
        network.params_size()
        tranner.test()
