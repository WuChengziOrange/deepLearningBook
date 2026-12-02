# %%
import numpy as np
from numpy.typing import NDArray
from collections import OrderedDict
import pickle
import matplotlib.pyplot as plt

class network:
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

class Trainer:
    """进行神经网络的训练的类
    """
    def __init__(self, network, x_train:NDArray, t_train:NDArray, x_test:NDArray, t_test:NDArray,
                 epochs=20, mini_batch_size=100,
                 evaluate_sample_num_per_epoch=None, verbose=True):
        self.network = network
        self.verbose = verbose
        self.x_train = x_train
        self.t_train = t_train
        self.x_test = x_test
        self.t_test = t_test
        self.epochs = epochs
        self.batch_size = mini_batch_size
        self.evaluate_sample_num_per_epoch = evaluate_sample_num_per_epoch

        self.train_size = x_train.shape[0]
        self.iter_per_epoch = max(self.train_size / mini_batch_size, 1)
        self.max_iter = int(epochs * self.iter_per_epoch)
        self.current_iter = 0
        self.current_epoch = 0

        self.train_loss_list = []
        self.train_acc_list = []
        self.test_acc_list = []

    def train_step(self):
        batch_mask = np.random.choice(self.train_size, self.batch_size)
        x_batch = self.x_train[batch_mask]
        t_batch = self.t_train[batch_mask]

        loss = self.network.gradient_backward(x_batch, t_batch)
        self.train_loss_list.append(loss)
        if self.verbose: print("train loss:" + str(loss))

        if self.current_iter % self.iter_per_epoch == 0:
            self.current_epoch += 1

            x_train_sample, t_train_sample = self.x_train, self.t_train
            x_test_sample, t_test_sample = self.x_test, self.t_test
            if not self.evaluate_sample_num_per_epoch is None:
                t = self.evaluate_sample_num_per_epoch
                x_train_sample, t_train_sample = self.x_train[:t], self.t_train[:t]
                x_test_sample, t_test_sample = self.x_test[:t], self.t_test[:t]

            train_acc = self.network.accuracy(x_train_sample, t_train_sample)
            test_acc = self.network.accuracy(x_test_sample, t_test_sample)
            self.train_acc_list.append(train_acc)
            self.test_acc_list.append(test_acc)

            if self.verbose: print("=== epoch:" + str(self.current_epoch) + ", train acc:" + str(train_acc) + ", test acc:" + str(test_acc) + " ===")
        self.current_iter += 1

    def train(self):
        for i in range(self.max_iter):
            self.train_step()

        test_acc = self.network.accuracy(self.x_test, self.t_test)

        if self.verbose:
            print("=============== Final Test Accuracy ===============")
            print("test acc:" + str(test_acc))
            self.draw_graph()

    def draw_graph(self):
        markers = {'train': 'o', 'test': 's'}
        x = np.arange(self.max_iter // self.iter_per_epoch)
        plt.plot(x, self.train_acc_list, marker='o', label='train', markevery=2)
        plt.plot(x, self.test_acc_list, marker='s', label='test', markevery=2)
        plt.xlabel("epochs")
        plt.ylabel("accuracy")
        plt.ylim(0, 1.0)
        plt.legend(loc='lower right')
        plt.show()
class Adam:
    """Adam (http://arxiv.org/abs/1412.6980v8)"""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.iter = 0
        self.m = None
        self.v = None

    def update(self, params, grads):
        if self.m is None or self.v is None:
            self.m, self.v = {}, {}
            for key, val in params.items():
                self.m[key] = np.zeros_like(val, dtype = np.float32)
                self.v[key] = np.zeros_like(val, dtype = np.float32)

        self.iter += 1
        lr_t  = self.lr * np.sqrt(1.0 - self.beta2**self.iter) / (1.0 - self.beta1**self.iter)

        for key in params.keys():
            #self.m[key] = self.beta1*self.m[key] + (1-self.beta1)*grads[key]
            #self.v[key] = self.beta2*self.v[key] + (1-self.beta2)*(grads[key]**2)
            self.m[key] += (1 - self.beta1) * (grads[key] - self.m[key])
            self.v[key] += (1 - self.beta2) * (grads[key]**2 - self.v[key])

            params[key] -= lr_t * self.m[key] / (np.sqrt(self.v[key]) + 1e-7)

            #unbias_m += (1 - self.beta1) * (grads[key] - self.m[key]) # correct bias
            #unbisa_b += (1 - self.beta2) * (grads[key]*grads[key] - self.v[key]) # correct bias
            #params[key] += self.lr * unbias_m / (np.sqrt(unbisa_b) + 1e-7)

def softmax(x: NDArray):
    if x.ndim == 2:
        x = x - np.max(x, axis=1, keepdims=True)
        y = np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)
        return y

    x = x - np.max(x)  # 溢出对策
    return np.exp(x) / np.sum(np.exp(x))


def cross_entropy_error(y: NDArray, t: NDArray):
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    # 监督数据是one-hot-vector的情况下，转换为正确解标签的索引
    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size

class softmax_with_loss():
    def __init__(self):
        self.out = np.empty(0, dtype=np.float32)

    def forward(self, input: NDArray, label: NDArray):
        self.input = input
        self.out = softmax(input)
        self.label = label
        # cross_entropy_error函数中会把label修改为非 one-hot 编码
        self.loss = cross_entropy_error(self.out, label.copy())
        return self.loss

    def backward(self):
        batch_size = self.input.shape[0]
        if self.label.size == self.out.size:  # 监督数据是one-hot-vector的情况
            dx = self.out - self.label
        else:
            dx = self.out.copy()
            dx[np.arange(batch_size), self.label] -= 1
        return dx / batch_size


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

def im_to_col(input_data:NDArray, filter_h, filter_w, stride=1, pad=0):
    # this is my implement, it's more understandable
    img = np.pad(input_data, [(0,0), (0,0), (pad, pad), (pad, pad)], 'constant')

    N, C, H, W = input_data.shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1


    res = np.zeros((N, out_h * out_w, filter_h * filter_w * C))
    for y in range(out_h):
        for x in range(out_w):
            iy, ix = y * stride, x * stride
            cube = img[:, :, iy : iy + filter_h, ix : ix + filter_w]
            res[:, y * out_w + x, :] = cube.reshape(N, -1)

    col = res.reshape(-1, filter_h * filter_w * C)

    return col

def im2col(input_data, filter_h, filter_w, stride=1, pad=0)->NDArray:
    """

    Parameters
    ----------
    input_data : 由(数据量, 通道, 高, 长)的4维数组构成的输入数据
    filter_h : 滤波器的高
    filter_w : 滤波器的长
    stride : 步幅
    pad : 填充

    Returns
    -------
    col : 2维数组
    """
    N, C, H, W = input_data.shape
    out_h = (H + 2*pad - filter_h)//stride + 1
    out_w = (W + 2*pad - filter_w)//stride + 1

    img = np.pad(input_data, [(0,0), (0,0), (pad, pad), (pad, pad)], 'constant')
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))

    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            col[:, :, y, x, :, :] = img[:, :, y : y_max : stride, x : x_max : stride]

    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, -1)
    return col

def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
    """

    Parameters
    ----------
    col :
    input_shape : 输入数据的形状（例：(10, 1, 28, 28)）
    filter_h :
    filter_w
    stride
    pad

    Returns
    -------

    """
    N, C, H, W = input_shape
    out_h = (H + 2*pad - filter_h)//stride + 1
    out_w = (W + 2*pad - filter_w)//stride + 1
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)

    img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1))
    for y in range(filter_h):
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

    return img[:, :, pad:H + pad, pad:W + pad]

def benchmark(func, data, fh, fw, stride, pad, repeat=20):
    import time
    """
    repeat: 循环执行多少次
    返回：平均单次耗时（秒）
    """
    # 预热一次，避免初次numpy分配内存的干扰
    _ = func(data, fh, fw, stride, pad)

    t0 = time.perf_counter()
    for _ in range(repeat):
        _ = func(data, fh, fw, stride, pad)
    t1 = time.perf_counter()

    avg = (t1 - t0) / repeat
    return avg

def compare_im2col():
    # 构造测试数据，N,C,H,W，你可以调大 H/W 看差距
    N, C, H, W = 8, 3, 32, 32
    x = np.random.randn(N, C, H, W)
    fh, fw = 3, 3
    stride = 1
    pad = 0
    repeat = 30

    t_book = benchmark(im2col, x, fh, fw, stride, pad, repeat=repeat)
    t_my = benchmark(im_to_col, x, fh, fw, stride, pad, repeat=repeat)

    print(f"my im_to_col   avg time: {t_my:.6f} s")
    print(f"book im2col    avg time: {t_book:.6f} s")
    print(f"speed ratio(my / book): {t_my / t_book:.2f}")

    # 顺带校验结果是否一致（非常重要！保证不是算错了只是快）
    c1 = im_to_col(x, fh, fw, stride, pad)
    c2 = im2col(x, fh, fw, stride, pad)
    print(f"output all close? {np.allclose(c1, c2)}")

def draw_pic(pic: NDArray, title: str):
    vmin, vmax = pic.min(), pic.max()
    plt.imshow(pic, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    plt.title(title)
    plt.axis("off")
    plt.show()


def plot_loss_curve(loss_list: list[float], title: str = "Loss Curve") -> None:
    """
    绘制训练损失曲线
    :param loss_list: 每一轮/每一批收集的loss
    :param title: 图标题
    """
    plt.figure(figsize=(8, 4))
    plt.plot(loss_list, color="#2E86AB", linewidth=1.5, label="train loss")
    plt.xlabel("iteration / epoch")
    plt.ylabel("loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    img = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    draw_pic(img, "test")
    loss_list = [0.1 * i for i in range(10)]
    loss_list.reverse()
    plot_loss_curve(loss_list)
    compare_im2col()
