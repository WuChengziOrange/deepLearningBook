# %%
from __future__ import annotations

import pickle

import numpy as np
from numpy.typing import DTypeLike, NDArray

from .util import *


class Network:
    def __init__(self, dtype: DTypeLike = np.float32):
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be np.float32 or np.float64")
        self.layers = []
        self.last_layer = softmax_with_loss()

    def predict(self, x) -> NDArray:
        x = np.asarray(x, dtype=self.dtype)
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        """求损失函数
        参数x是输入数据、t是教师标签
        """
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x, t, batch_size=100):
        if t.ndim != 1:
            t = np.argmax(t, axis=1)

        acc = 0.0

        for i in range(int(x.shape[0] / batch_size)):
            tx = x[i * batch_size : (i + 1) * batch_size]
            tt = t[i * batch_size : (i + 1) * batch_size]
            y = self.predict(tx)
            y = np.argmax(y, axis=1)
            acc += np.sum(y == tt)

        return acc / x.shape[0]

    def gradient_backward(self, x, t):
        """求梯度（误差反向传播法）

        Parameters
        ----------
        x : 输入数据
        t : 教师标签

        Returns
        -------
        loss of the network after backward propagation
        """
        # forward
        loss = self.loss(x, t)

        # backward
        dout = 1
        dout = self.last_layer.backward()

        layers = list(self.layers)
        layers.reverse()

        for layer in layers:
            dout = layer.backward(dout)
            layer.update()
        return loss

    def save_params(self, file_name="params.pkl"):
        params = []
        for layer in self.layers:
            params.append(layer.params)

        with open(file_name, "wb") as f:
            pickle.dump(params, f)

    def load_params(self, file_name="params.pkl"):
        try:
            with open(file_name, "rb") as f:
                params = pickle.load(f)

            for layer, val in zip(self.layers, params):
                layer.load_params(
                    {
                        key: value
                        if value.dtype.kind == "V"
                        else np.asarray(value, dtype=self.dtype)
                        for key, value in val.items()
                    }
                )
        except (FileNotFoundError, OSError) as e:
            print(
                f"Failed to open parameters file {file_name}: {type(e).__name__}: {e}"
            )
            return False
        except (KeyError, ValueError) as e:
            print(f"Failed to load params: {type(e).__name__}: {e}")
            for layer in self.layers:
                layer.params = {}
            return False
        return True

    def params_size(self):
        nbypes = 0
        rows = []
        for layer_idx, layer in enumerate(self.layers):
            for param_name, param_value in layer.params.items():
                rows.append(
                    (
                        str(layer_idx),
                        param_name,
                        str(param_value.shape),
                        str(param_value.dtype),
                        str(layer.img_outshape()),
                    )
                )
                nbypes += param_value.size * param_value.itemsize

        headers = ("Layer", "Parameter", "Shape", "Dtype", "Out size")
        widths = [
            max(len(headers[i]), max(len(row[i]) for row in rows))
            for i in range(len(headers))
        ]

        def format_row(row):
            return "  ".join(f"{cell:<{width}}" for cell, width in zip(row, widths))

        print(format_row(headers))
        print("-" * len(format_row(headers)))
        for row in rows:
            print(format_row(row))
            if "MaxPooling" in row:
                # Print an empty line after MaxPooling layer for better readability
                print()
        print(f"\nTotal number of bytes: {nbypes:,} ({nbypes / 1024**2:.2f} MiB)")


class layer:
    """
    这是一个抽象类，所有的层都继承自这个类
    filter_shape:
        batchNormalization: (vector_length, )
        affine: (input_dim, output_dim)
        convolution: (filter_num, channel, filter_height, filter_width, stride, pad)
    """

    def __init__(self):
        self.optimizer = None
        self.params = {}
        self.grads = {}
        self.outshape = None

    def forward(self, input: NDArray):
        raise NotImplementedError

    def backward(self, dout: NDArray):
        raise NotImplementedError

    def update(self):
        if self.optimizer is not None:
            self.optimizer.update(self.params, self.grads)

    def load_params(self, params):
        self.params = params

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def img_outshape(self):
        if self.outshape:
            return self.outshape[1:]
        return "None"


class relu(layer):
    def __init__(self):
        super().__init__()
        self.mask = None

    def forward(self, input: NDArray):
        if self.params == {}:
            self.params = {"Relu": np.array([], dtype=np.float32)}
        self.mask = input <= 0
        output = input
        output[self.mask] = 0
        self.outshape = output.shape
        return output

    def backward(self, dout: NDArray):
        dout[self.mask] = 0
        dinput = dout
        return dinput

    def set_optimizer(self, optimizer):
        # Relu layer does not have learnable parameters, so optimizer is not used
        self.optimizer = None


class affine(layer):
    def __init__(self, neurons: int, layer_idx: int | str = ""):
        """
        neurons: the number of neurons in this layer
        layer_idx: int|str, index of the affine layer
        """
        super().__init__()
        self.neurons = neurons
        self.prefix = f"FC{layer_idx}_"

    def parameter_init(self, input: NDArray):
        input_dim, output_dim = input.shape[1], self.neurons
        scale = np.sqrt(2.0 / input_dim)  # He initialization
        self.w = (np.random.randn(input_dim, output_dim) * scale).astype(input.dtype)
        self.b = np.zeros(output_dim, dtype=input.dtype)
        self.params = {self.prefix + "w": self.w, self.prefix + "b": self.b}

    def load_params(self, params: dict[str, NDArray]):
        self.params = params
        self.w = self.params[self.prefix + "w"]
        self.b = self.params[self.prefix + "b"]
        # shape check
        shapes = {
            "param_w": self.w.shape[1],
            "param_b": self.b.shape[0],
            "network_defined_neurons": self.neurons,
        }
        if len(set(shapes.values())) != 1:
            raise ValueError(f"Shape mismatch: {shapes}")

    def forward(self, input: NDArray):
        self.input_shape = input.shape
        if input.ndim == 1:
            # if don't have batch dim
            input = input.reshape(1, -1)
        else:
            # have batch dim, this may be a shape like (batch_size, 30, 12, 12),
            # so we need to flatten it to (batch_size, 30*12*12)
            # and we need to restore the original shape in backward
            input = input.reshape(input.shape[0], -1)
        self.input = input
        if self.params == {}:
            # fill params here
            self.parameter_init(input)
        out = input @ self.w + self.b
        self.outshape = out.shape
        return out

    def backward(self, dout: NDArray):
        self.dw = self.input.T @ dout
        # 后层在最初计算反向传播的时候，已经除以 batchsize 了，所以这里直接加就可以了
        self.db = dout.sum(axis=0)
        dx = dout @ self.w.T
        self.grads = {self.prefix + "w": self.dw, self.prefix + "b": self.db}
        return dx.reshape(*self.input_shape)

    @property
    def dW(self):
        return self.dw


class batch_normalization(layer):
    def __init__(self, momentum=0.9, layer_idx: int | str = ""):
        super().__init__()
        self.prefix = f"BN{layer_idx}_"
        self.momentum = momentum
        self.eps = 10e-7
        # Conv层的情况下为4维，全连接层的情况下为2维
        # self.input_shape = None

        # backward时使用的中间数据
        self.std = None

    def parameter_init(self, input):
        input_dim = input.shape[1]
        self.gamma = np.ones(input_dim, dtype=input.dtype)
        self.beta = np.zeros(input_dim, dtype=input.dtype)
        # 测试时使用的平均值和方差
        self.running_mean = np.zeros(input_dim, dtype=input.dtype)
        self.running_var = np.ones(input_dim, dtype=input.dtype)

        self.params = {
            self.prefix + "gamma": self.gamma,
            self.prefix + "beta": self.beta,
            self.prefix + "mean": self.running_mean,
            self.prefix + "var": self.running_var,
        }

    def load_params(self, params: dict[str, NDArray]):
        self.params = params
        self.gamma = self.params[self.prefix + "gamma"]
        self.beta = self.params[self.prefix + "beta"]
        self.running_mean = self.params[self.prefix + "mean"]
        self.running_var = self.params[self.prefix + "var"]
        # parameter check
        shapes = {
            "gamma": self.gamma.shape[0],
            "beta": self.beta.shape[0],
            "running_mean": self.running_mean.shape[0],
            "running_var": self.running_var.shape[0],
        }
        if len(set(shapes.values())) != 1:
            raise ValueError(f"Shape mismatch: {shapes}")

    def forward(self, input: NDArray, train_flg=True):
        self.input_shape = input.shape
        if input.ndim != 2:
            N, _C, _H, _W = input.shape
            input = input.reshape(N, -1)

        self.input = input
        if self.params == {}:
            self.parameter_init(input)

        if train_flg:
            # mean over batch axis
            mean = input.mean(axis=0)
            var = input.var(axis=0)
            std = (var + self.eps) ** 0.5
            self.running_mean = self.running_mean * self.momentum + mean * (
                1 - self.momentum
            )
            self.running_var = self.running_var * self.momentum + var * (
                1 - self.momentum
            )
        else:
            mean = self.running_mean
            var = self.running_var
            std = (var + self.eps) ** 0.5
        self.std = std
        self.input_hat = (input - mean) / std
        out = self.gamma * self.input_hat + self.beta
        out = out.reshape(*self.input_shape)
        self.outshape = out.shape
        return out

    def backward(self, dout: NDArray):
        origin_shape = dout.shape
        if dout.ndim != 2:
            N, _C, _H, _W = dout.shape
            dout = dout.reshape(N, -1)
        self.dbeta = dout.sum(axis=0)
        self.dgamma = (dout * self.input_hat).sum(axis=0)
        self.dinput_hat = self.gamma * dout

        part1 = (self.dinput_hat - self.dinput_hat.mean(axis=0)) / self.std
        part2 = (
            (self.dinput_hat * self.input_hat).mean(axis=0) * self.input_hat / self.std
        )
        dx = part1 - part2

        self.grads = {
            self.prefix + "gamma": self.dgamma,
            self.prefix + "beta": self.dbeta,
            self.prefix + "mean": np.zeros_like(self.running_mean),
            self.prefix + "var": np.zeros_like(self.running_var),
        }

        return dx.reshape(*origin_shape)


class Convolution(layer):
    def __init__(
        self,
        fn: int,
        fh: int,
        fw: int | None = None,
        stride: int = 1,
        pad: int = 0,
        layer_idx: int | str = "",
    ):
        super().__init__()
        self.filter_profile = fn, fh, fw or fh
        self.stride, self.pad = stride, pad

        self.prefix = f"Conv{layer_idx}_"

    def parameter_init(self, input: NDArray):
        c = input.shape[1]  # n,c,h,w
        fn, fh, fw = self.filter_profile
        scale = np.sqrt(2.0 / (c * fh * fw))  # He initialization
        self.W = (np.random.randn(fn, c, fh, fw) * scale).astype(input.dtype)
        self.b = np.zeros(fn, dtype=input.dtype)

        self.params = {self.prefix + "W": self.W, self.prefix + "b": self.b}

    def load_params(self, params: dict[str, NDArray]):
        self.params = params
        self.W = self.params[self.prefix + "W"]
        self.b = self.params[self.prefix + "b"]
        # parameters shape check
        fn, _c, fh, fw = self.W.shape
        if self.b.shape[0] != fn or (fn, fh, fw) != self.filter_profile:
            raise ValueError(
                f"Shape mismatch: b={self.b.shape[0]} (expected {fn}), "
                f"W={self.W.shape} (expected filter profile {self.filter_profile})"
            )

    def forward(self, input: NDArray):
        FN, FH, FW = self.filter_profile
        N, _C, H, W = input.shape
        out_h = 1 + int((H + 2 * self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2 * self.pad - FW) / self.stride)
        if self.params == {}:
            self.parameter_init(input)
        col = im2col(input, FH, FW, self.stride, self.pad)
        col_W = self.W.reshape(FN, -1).T

        # out = np.dot(col, col_W) + self.b
        out = col @ col_W + self.b
        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

        self.input = input
        self.col = col
        self.col_W = col_W
        self.outshape = out.shape
        return out

    def backward(self, dout: NDArray):
        FN, C, FH, FW = self.W.shape
        dout = dout.transpose(0, 2, 3, 1).reshape(-1, FN)

        self.db = np.sum(dout, axis=0)
        self.dW = self.col.T @ dout
        self.dW = self.dW.transpose(1, 0).reshape(FN, C, FH, FW)

        dcol = dout @ self.col_W.T
        dx = col2im(dcol, self.input.shape, FH, FW, self.stride, self.pad)
        # fill grads dict
        self.grads = {self.prefix + "W": self.dW, self.prefix + "b": self.db}

        return dx


class Pooling(layer):
    def __init__(
        self,
        fh: int = 2,
        fw: int | None = None,
        stride: int | None = None,
        pad: int = 0,
    ):
        super().__init__()
        fw = fw or fh
        stride = stride or fh
        self.pool_h, self.pool_w, self.stride, self.pad = (fh, fw, stride, pad)

    def forward(self, input: NDArray):
        if self.params == {}:
            self.params = {
                "MaxPooling": np.empty(
                    (self.pool_h, self.pool_w), dtype=np.dtype((np.void, 0))
                )
            }
        N, C, H, W = input.shape
        out_h = int(1 + (H - self.pool_h) / self.stride)
        out_w = int(1 + (W - self.pool_w) / self.stride)

        col = im2col(input, self.pool_h, self.pool_w, self.stride, self.pad)
        col = col.reshape(-1, self.pool_h * self.pool_w)

        arg_max = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        out = out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)

        self.input = input
        self.arg_max = arg_max
        self.outshape = out.shape
        return out

    def backward(self, dout: NDArray):
        dout = dout.transpose(0, 2, 3, 1)

        pool_size = self.pool_h * self.pool_w
        dmax = np.zeros((dout.size, pool_size), dtype=dout.dtype)
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        dmax = dmax.reshape(dout.shape + (pool_size,))

        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)  # type: ignore
        dx = col2im(
            dcol, self.input.shape, self.pool_h, self.pool_w, self.stride, self.pad
        )

        return dx

    def out_size(self, C, H, W):
        FH, FW = self.pool_h, self.pool_w
        out_h = 1 + int((H + 2 * self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2 * self.pad - FW) / self.stride)
        return C, out_h, out_w

    def set_optimizer(self, optimizer):
        # Relu layer does not have learnable parameters, so optimizer is not used
        self.optimizer = None


if __name__ == "__main__":
    pass
