# %%
import numpy as np
from numpy.typing import NDArray
from collections import OrderedDict
import pickle
from .util import *

class Network:
    def __init__(self):
        self.layers = OrderedDict()
        self.last_layer = softmax_with_loss()


    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        """求损失函数
        参数x是输入数据、t是教师标签
        """
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x, t, batch_size=100):
        if t.ndim != 1 : t = np.argmax(t, axis=1)

        acc = 0.0

        for i in range(int(x.shape[0] / batch_size)):
            tx = x[i*batch_size:(i+1)*batch_size]
            tt = t[i*batch_size:(i+1)*batch_size]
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

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)
            layer.update()
        return loss

    def save_params(self, file_name="params.pkl"):
        params = OrderedDict()
        for name,layer in self.layers.items():
            params[name] = layer.params

        with open(file_name, 'wb') as f:
            pickle.dump(params, f)

    def load_params(self, file_name="params.pkl"):
        with open(file_name, 'rb') as f:
            params = pickle.load(f)

        for key, val in params.items():
            self.layers[key].load_params(val)

class layer:
    '''
    这是一个抽象类，所有的层都继承自这个类
    filter_shape:
        batchNormalization: (vector_length, )
        affine: (input_dim, output_dim)
        convolution: (filter_num, channel, filter_height, filter_width, stride, pad)
    '''

    def __init__(self, filter_profile:tuple, prefix:str):
        self.optimizer =  None
        self.filter_profile = filter_profile
        self.prefix = prefix
        self.params = {}
        self.grads = {}
        self.parameter_init()

    def parameter_init(self):
        raise NotImplementedError

    def forward(self, input: NDArray):
        raise NotImplementedError

    def backward(self, dout: NDArray):
        raise NotImplementedError

    def update(self):
        if self.optimizer is not None:
            self.optimizer.update(self.params, self.grads)

    def load_params(self,params):
        pass

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

class relu(layer):
    def __init__(self, filter_profile:tuple, layer_idx:int):
        super().__init__(filter_profile, f"ReLU{str(layer_idx)}_")
        # self.mask = None
    def parameter_init(self):
        self.mask = None

    def _params_rebinding(self):
        self.mask = None

    def forward(self, input: NDArray):
        self.mask = input <= 0
        output = input
        output[self.mask] = 0

        return output

    def backward(self, dout: NDArray):
        dout[self.mask] = 0
        dinput = dout
        return dinput

    def set_optimizer(self, optimizer):
        # Relu layer does not have learnable parameters, so optimizer is not used
        self.optimizer = None

class affine(layer):
    def __init__(self, filter_profile:tuple, layer_idx:int):
        '''Affine layer

        filter_profile: tuple of (input_dim, output_dim)
        layer_idx: int, index of the affine layer
        '''
        super().__init__(filter_profile, f"FC{str(layer_idx)}_")

    def parameter_init(self):
        input_dim, output_dim = self.filter_profile
        scale = np.sqrt(2.0 / input_dim)  # He initialization
        self.w = (np.random.randn(input_dim, output_dim) * scale).astype(np.float32)
        self.b = np.zeros(output_dim, dtype=np.float32)
        self.params={self.prefix+"w": self.w, self.prefix+"b": self.b}

    def load_params(self, params):
            self.params = params
            self.w = self.params[self.prefix+"w"]
            self.b = self.params[self.prefix+"b"]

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
        return input @ self.w + self.b

    def backward(self, dout: NDArray):
        self.dw = self.input.T @ dout
        # 后层在最初计算反向传播的时候，已经除以 batchsize 了，所以这里直接加就可以了
        self.db = dout.sum(axis=0)
        dx = dout @ self.w.T
        self.grads={self.prefix+"w": self.dw, self.prefix+"b": self.db}
        return dx.reshape(*self.input_shape)

    def out_size(self):
        return self.w.shape[1]

    @property
    def dW(self):
        return self.dw

class batch_normalization(layer):
    def __init__(self, filter_profile:tuple, layer_idx:int, momentum = 0.9):
        super().__init__(filter_profile, f"BN{str(layer_idx)}_")
        self.momentum = momentum
        self.eps = 10e-7
        # Conv层的情况下为4维，全连接层的情况下为2维
        # self.input_shape = None

        # backward时使用的中间数据
        self.std = None


    def _params_rebinding(self, gamma, beta, momentum = 0.9, running_mean = None, running_var = None):
        self.gamma = gamma
        self.beta = beta
        self.momentum = momentum
        self.eps = 10e-7
        # Conv层的情况下为4维，全连接层的情况下为2维
        self.input_shape = None

        # 测试时使用的平均值和方差
        self.running_mean = running_mean
        self.running_var = running_var

        # backward时使用的中间数据
        self.batch_size = None
        self.xc = None
        self.std = None
        self.dgamma = None
        self.dbeta = None

    def parameter_init(self):
        input_dim,  = self.filter_profile
        self.gamma = np.ones(input_dim, dtype=np.float32)
        self.beta = np.zeros(input_dim, dtype=np.float32)
        # 测试时使用的平均值和方差
        self.running_mean = np.zeros(input_dim, dtype=np.float32)
        self.running_var = np.ones(input_dim, dtype=np.float32)

        self.params={self.prefix+"gamma": self.gamma, self.prefix+"beta": self.beta,
                     self.prefix+"mean": self.running_mean, self.prefix+"var": self.running_var}

    def load_params(self, params):
            self.params = params
            self.gamma = self.params[self.prefix+"gamma"]
            self.beta = self.params[self.prefix+"beta"]
            self.running_mean = self.params[self.prefix+"mean"]
            self.running_var = self.params[self.prefix+"var"]

    def forward(self, input: NDArray, train_flg = True):
        self.input_shape = input.shape
        if input.ndim != 2:
            N, C, H, W = input.shape
            input = input.reshape(N, -1)

        if self.running_mean is None or self.running_var is None:
            return input

        self.input = input
        if train_flg:
            # mean over batch axis
            mean = input.mean(axis=0)
            var = input.var(axis = 0)
            std = (var + self.eps) ** 0.5
            self.running_mean = self.running_mean * self.momentum + mean * (1 - self.momentum)
            self.running_var = self.running_var * self.momentum + var * (1 - self.momentum)
        else:
            mean = self.running_mean
            var = self.running_var
            std = (var + self.eps) ** 0.5
        self.std = std
        self.input_hat = (input - mean) / std
        out = self.gamma * self.input_hat + self.beta
        return out.reshape(*self.input_shape)

    def backward(self, dout: NDArray):
        origin_shape = dout.shape
        if dout.ndim != 2:
            N, C, H, W = dout.shape
            dout = dout.reshape(N, -1)
        self.dbeta = dout.sum(axis = 0)
        self.dgamma = (dout * self.input_hat).sum(axis = 0)
        self.dinput_hat = self.gamma * dout

        part1 = (self.dinput_hat - self.dinput_hat.mean(axis = 0)) / self.std
        part2 = (self.dinput_hat * self.input_hat).mean(axis = 0) * self.input_hat / self.std
        dx =  part1 - part2

        self.grads={self.prefix+"gamma": self.dgamma,
                    self.prefix+"beta": self.dbeta,
                    self.prefix+"mean": np.zeros_like(self.running_mean, dtype=np.float32),
                    self.prefix+"var": np.zeros_like(self.running_var, dtype=np.float32)}

        return dx.reshape(*origin_shape)

class Convolution(layer):
    def __init__(self, filter_profile:tuple, layer_idx:int):
        '''filter_profile: (fn, c, fh, fw, stride, pad)'''
        super().__init__(filter_profile, f"Conv{str(layer_idx)}_")

    def parameter_init(self):
        fn, c, fh, fw, self.stride, self.pad = self.filter_profile
        scale = np.sqrt(2.0 / (c * fh * fw))  # He initialization
        self.W = (np.random.randn(fn, c, fh, fw) * scale).astype(np.float32)
        self.b = np.zeros(fn, dtype=np.float32)

        self.params={self.prefix+"W": self.W, self.prefix+"b": self.b}

    def load_params(self, params):
            self.params = params
            self.W = self.params[self.prefix+"W"]
            self.b = self.params[self.prefix+"b"]

    def _params_rebinding(self, W:NDArray, b:NDArray, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad

        # 中间数据（backward时使用）
        # self.input = None
        # self.col = None
        # self.col_W = None

        # 权重和偏置参数的梯度
        self.dW = None
        self.db = None

    def forward(self, input: NDArray):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = input.shape
        out_h = 1 + int((H + 2 * self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2 * self.pad - FW) / self.stride)

        col = im2col(input, FH, FW, self.stride, self.pad)
        col_W = self.W.reshape(FN, -1).T

        # out = np.dot(col, col_W) + self.b
        out = col @ col_W + self.b
        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

        self.input = input
        self.col = col
        self.col_W = col_W

        return out

    def backward(self, dout: NDArray):
        FN, C, FH, FW = self.W.shape
        dout = dout.transpose(0,2,3,1).reshape(-1, FN)

        self.db = np.sum(dout, axis=0)
        self.dW = self.col.T @ dout
        self.dW = self.dW.transpose(1, 0).reshape(FN, C, FH, FW)

        dcol = dout @ self.col_W.T
        dx = col2im(dcol, self.input.shape, FH, FW, self.stride, self.pad)
        # fill grads dict
        self.grads={self.prefix+"W": self.dW, self.prefix+"b": self.db}

        return dx
    def out_size(self, C, H, W):
        FN, FH, FW = self.W.shape[0], self.W.shape[2], self.W.shape[3]
        out_h = 1 + int((H + 2 * self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2 * self.pad - FW) / self.stride)
        return FN, out_h, out_w

class Pooling(layer):
    def __init__(self, filter_profile:tuple, layer_idx:int):
        '''
        filter_profile: tuple of (pool_h, pool_w, stride, pad)
        layer_idx: int, index of the pooling layer
        '''
        super().__init__(filter_profile, f"Pool{str(layer_idx)}_")
        # self.input = None
        # self.arg_max = None
    def parameter_init(self):
        self.pool_h, self.pool_w, self.stride, self.pad = self.filter_profile

    def _params_rebinding(self, pool_h, pool_w, stride=1, pad=0):
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.stride = stride
        self.pad = pad

        # self.input = None
        # self.arg_max = None

    def forward(self, input:NDArray):
        N, C, H, W = input.shape
        out_h = int(1 + (H - self.pool_h) / self.stride)
        out_w = int(1 + (W - self.pool_w) / self.stride)

        col = im2col(input, self.pool_h, self.pool_w, self.stride, self.pad)
        col = col.reshape(-1, self.pool_h*self.pool_w)

        arg_max = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        out = out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)

        self.input = input
        self.arg_max = arg_max

        return out

    def backward(self, dout:NDArray):
        dout = dout.transpose(0, 2, 3, 1)

        pool_size = self.pool_h * self.pool_w
        dmax = np.zeros((dout.size, pool_size))
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        dmax = dmax.reshape(dout.shape + (pool_size,))

        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1) # type: ignore
        dx = col2im(dcol, self.input.shape, self.pool_h, self.pool_w, self.stride, self.pad)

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
