# %%
from dataset.mnist import load_mnist
from onn.layers import *
from onn.optimizer import *
from onn.trainer import Trainer

# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)


class orange_fcn(Network):
    def __init__(self, hidden_list: list, output_size):
        super().__init__()
        self.layers = []
        for i, hidden_size in enumerate(hidden_list):
            self.layers.append(affine(hidden_size, i))
            self.layers.append(relu())
        self.layers.append(affine(output_size, len(hidden_list) + 1))
        for layer in self.layers:
            layer.set_optimizer(Adam(lr=0.001))


network = orange_fcn([30], 10)
params_name = "orange_fcn_model.pkl"
trainer = Trainer(network, x_train, t_train, x_test, t_test, epochs=10)


if __name__ == "__main__":
    if network.load_params(params_name):
        network.params_size()
        trainer.test()
    else:
        print("retraining model...")
        trainer.train()
        network.save_params(params_name)
        print(f"Parameters saved to {params_name}")
        network.params_size()
