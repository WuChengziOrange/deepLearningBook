# %%
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm


class Trainer:
    """进行神经网络的训练的类"""

    def __init__(
        self,
        network,
        x_train: NDArray,
        t_train: NDArray,
        x_test: NDArray,
        t_test: NDArray,
        epochs=20,
        mini_batch_size=100,
        evaluate_sample_num_per_epoch=None,
        verbose=True,
    ):
        self.network = network
        self.verbose = verbose
        self.x_train, self.t_train = x_train, t_train
        self.x_test, self.t_test = x_test, t_test
        self.epochs = epochs
        self.batch_size = mini_batch_size
        self.evaluate_sample_num_per_epoch = evaluate_sample_num_per_epoch

        self.train_size = x_train.shape[0]
        self.iter_per_epoch = max(self.train_size / mini_batch_size, 1)
        self.max_iter = int(epochs * self.iter_per_epoch)
        self.current_iter = 0
        self.current_epoch = 0
        self.pbar = None

        self.train_loss_list = []
        self.train_acc_list = []
        self.test_acc_list = []

    def train_step(self):
        batch_mask = np.random.choice(self.train_size, self.batch_size)
        x_batch = self.x_train[batch_mask]
        t_batch = self.t_train[batch_mask]

        loss = self.network.gradient_backward(x_batch, t_batch)
        self.train_loss_list.append(loss)
        if self.pbar is not None:
            self.pbar.update(1)
            self.pbar.set_postfix(epoch=self.current_epoch, loss=f"{loss:.4f}")

        if self.current_iter % self.iter_per_epoch == 0:
            self.current_epoch += 1

            x_train_sample, t_train_sample = self.x_train, self.t_train
            x_test_sample, t_test_sample = self.x_test, self.t_test
            if self.evaluate_sample_num_per_epoch is not None:
                t = self.evaluate_sample_num_per_epoch
                x_train_sample, t_train_sample = self.x_train[:t], self.t_train[:t]
                x_test_sample, t_test_sample = self.x_test[:t], self.t_test[:t]

            train_acc = self.network.accuracy(x_train_sample, t_train_sample)
            test_acc = self.network.accuracy(x_test_sample, t_test_sample)
            self.train_acc_list.append(train_acc)
            self.test_acc_list.append(test_acc)

            if self.verbose:
                tqdm.write(
                    f"epoch {self.current_epoch}: "
                    f"train acc {train_acc:.4f}, test acc {test_acc:.4f}"
                )
        self.current_iter += 1

    def train(self):
        self.pbar = tqdm(total=self.max_iter, desc="training") if self.verbose else None
        try:
            for _ in range(self.max_iter):
                self.train_step()
        finally:
            if self.pbar is not None:
                self.pbar.close()
                self.pbar = None

        test_acc = self.network.accuracy(self.x_test, self.t_test)

        if self.verbose:
            print("=============== Final Test Accuracy ===============")
            print("test acc:" + str(test_acc))
            self.draw_graph()

    def test(self):
        test_acc = self.network.accuracy(self.x_test, self.t_test)
        if self.verbose:
            print("=============== Test Accuracy ===============")
            print("test acc:" + str(test_acc))

    def draw_graph(self):
        x = np.arange(self.max_iter // self.iter_per_epoch)
        plt.plot(x, self.train_acc_list, marker="o", label="train", markevery=2)
        plt.plot(x, self.test_acc_list, marker="s", label="test", markevery=2)
        plt.xlabel("epochs")
        plt.ylabel("accuracy")
        plt.ylim(0, 1.0)
        plt.legend(loc="lower right")
        plt.show()


if __name__ == "__main__":
    pass
