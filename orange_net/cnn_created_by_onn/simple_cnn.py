# %%
import numpy as np
from dataset.mnist import load_mnist
from numpy.typing import DTypeLike
from onn.layers import *
from onn.optimizer import *
from onn.trainer import Trainer


class my_simple_cnn(Network):
    def __init__(self, dtype: DTypeLike = np.float32):
        super().__init__(dtype=dtype)
        self.layers = [
            Convolution(30, 5),
            # batch_normalization(),
            relu(),
            Pooling(),
            Convolution(20, 3),
            # batch_normalization(),
            relu(),
            Pooling(),
            # Convolution(10, 5),
            # batch_normalization(),
            # relu(),
            # Pooling(),
            # affine(30),
            # batch_normalization(),
            # relu(),
            affine(10),
        ]

        for layer in self.layers:
            layer.set_optimizer(Adam(lr=0.001))


# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)

# 处理花费时间较长的情况下减少数据
# x_train, t_train = x_train[:5000], t_train[:5000]
# x_test, t_test = x_test[:1000], t_test[:1000]

max_epochs = 10

network = my_simple_cnn(dtype=np.float32)
trainer = Trainer(
    network,
    x_train,
    t_train,
    x_test,
    t_test,
    epochs=max_epochs,
    mini_batch_size=100,
    evaluate_sample_num_per_epoch=1000,
    verbose=True,
)
params_file = "my_simple_cnn_params.pkl"

if __name__ == "__main__":
    if network.load_params(params_file):
        network.params_size()
        trainer.test()
    else:
        print("Failed to load parameters, retraining model...")
        trainer.train()
        network.save_params(params_file)
        print(f"Parameters saved to {params_file}")
        network.params_size()

# %%
trainer.train()
# 保存训练好的参数
network.save_params(params_file)
print(f"Parameters saved to {params_file}")
network.params_size()

# %% load parameters
network.load_params(params_file)
network.params_size()
# %%
