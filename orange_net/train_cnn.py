# coding: utf-8
# %%
import sys, os

# 获取当前这个py文件所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 拼接 book_src 的绝对路径
sys.path.append(os.path.join(BASE_DIR, "..", "book_src"))
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from orange_cnn import SimpleConvNet, orange_cnn_with_bn
from common.trainer import Trainer

# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)

# 处理花费时间较长的情况下减少数据
x_train, t_train = x_train[:5000], t_train[:5000]
x_test, t_test = x_test[:1000], t_test[:1000]

max_epochs = 20

network = SimpleConvNet(input_dim=(1,28,28),
                        conv_param = {'filter_num': 30, 'filter_size': 5, 'pad': 0, 'stride': 1},
                        hidden_size=100, output_size=10, weight_init_std=0.01)

trainer = Trainer(network, x_train, t_train, x_test, t_test,
                  epochs=max_epochs, mini_batch_size=100,
                  optimizer='Adam', optimizer_param={'lr': 0.001},
                  evaluate_sample_num_per_epoch=1000)

network_bn =orange_cnn_with_bn(input_dim=(1,28,28),
                        conv_param = {'filter_num': 30, 'filter_size': 5, 'pad': 0, 'stride': 1},
                        hidden_size=100, output_size=10, weight_init_std=0.01)

trainer_bn = Trainer(network_bn, x_train, t_train, x_test, t_test,
                  epochs=max_epochs, mini_batch_size=100,
                  optimizer='Adam', optimizer_param={'lr': 0.001},
                  evaluate_sample_num_per_epoch=1000)
# %% train
trainer_bn.train()
trainer.train()
#%% 保存参数
network.save_params("params.pkl")
print("Saved Network Parameters!")

#%% 绘制图形
def draw_graph(trainer):
    markers = {'train': 'o', 'test': 's'}
    x = np.arange(max_epochs)
    plt.plot(x, trainer.train_acc_list, marker='o', label='train', markevery=2)
    plt.plot(x, trainer.test_acc_list, marker='s', label='test', markevery=2)
    plt.xlabel("epochs")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.0)
    plt.legend(loc='lower right')
    plt.show()

def draw_compare_graph(trainer1, trainer2):
    markers = {'train': 'o', 'test': 's'}
    x = np.arange(max_epochs)
    plt.plot(x, trainer1.train_acc_list, marker='o', label='train_bn', markevery=2)
    plt.plot(x, trainer1.test_acc_list, marker='s', label='test_bn', markevery=2)
    plt.plot(x, trainer2.train_acc_list, marker='o', label='train', markevery=2)
    plt.plot(x, trainer2.test_acc_list, marker='s', label='test', markevery=2)
    plt.xlabel("epochs")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.0)
    plt.legend(loc='lower right')
    plt.show()

draw_compare_graph(trainer_bn, trainer)
# %%
