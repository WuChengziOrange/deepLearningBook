# %%
from dataset.mnist import load_mnist
from onn.layers import *
from onn.optimizer import *
from onn.trainer import Trainer


class my_simple_cnn(Network):
    def __init__(self):
        self.layers = OrderedDict()
        self.layers["Conv1"] = Convolution(30, 5, 5, 1, 0, 1)
        self.layers["BN1"] = batch_normalization(2)
        self.layers["Relu1"] = relu()
        self.layers["Pool1"] = Pooling(2, 2, 2, 0)
        self.layers["Affine1"] = affine(100, 3)
        self.layers["BN2"] = batch_normalization(4)
        self.layers["Relu2"] = relu()
        self.layers["Affine2"] = affine(10, 2)
        self.last_layer = softmax_with_loss()

        for layer in self.layers.values():
            layer.set_optimizer(Adam(lr=0.001))


# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)

# 处理花费时间较长的情况下减少数据
x_train, t_train = x_train[:5000], t_train[:5000]
x_test, t_test = x_test[:1000], t_test[:1000]

max_epochs = 20

network = my_simple_cnn()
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
trainer.train()
# 保存训练好的参数
network.save_params("my_simple_cnn_params.pkl")
print("Parameters saved to my_simple_cnn_params.pkl")
# %%
nbypes = 0
for k, v in network.layers.items():
    for param_name, param_value in v.params.items():
        print(f"{k} - {param_name}: {param_value.shape} {param_value.dtype}")
        nbypes += param_value.size * param_value.itemsize
print(f"Total number of bytes: {nbypes}")
