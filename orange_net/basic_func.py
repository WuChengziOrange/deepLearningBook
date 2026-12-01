# %%
import numpy as np
from numpy.typing import NDArray

import matplotlib.pyplot as plt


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


class relu:
    def __init__(self):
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


class softmax_with_loss:
    def __init__(self):
        self.out = np.empty(0)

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


class affine:
    def __init__(self, w: NDArray, b: NDArray):
        self.w, self.b = w, b

    def forward(self, input: NDArray):
        if input.ndim == 1:
            # if don't have batch dim
            input = input.reshape(1, -1)
        else:
            # have batch dim
            input = input.reshape(input.shape[0], -1)
        self.input = input
        return input @ self.w + self.b

    def backward(self, dout: NDArray):
        self.dw = self.input.T @ dout
        # 后层在最初计算反向传播的时候，已经除以 batchsize 了，所以这里直接加就可以了
        self.db = dout.sum(axis=0)
        dx = dout @ self.w.T
        return dx

class batch_normalization:
    def __init__(self, gamma, beta, momentum = 0.9, running_mean = None, running_var = None):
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

    def forward(self, input: NDArray, train_flg = True):
        self.input_shape = input.shape
        if input.ndim != 2:
            N, C, H, W = input.shape
            input = input.reshape(N, -1)

        if self.running_mean is None or self.running_var is None:
            N, D = input.shape
            self.running_mean = np.zeros(D)
            self.running_var = np.ones(D)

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
        self.mean = mean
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
        return dx.reshape(*origin_shape)

def im_to_col(input_data:NDArray, filter_h, filter_w, stride=1, pad=0):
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
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1

    img = np.pad(input_data, [(0,0), (0,0), (pad, pad), (pad, pad)], 'constant')

    res = np.zeros((N, out_h * out_w, filter_h * filter_w * C))
    for y in range(out_h):
        for x in range(out_w):
            iy, ix = y * stride, x * stride
            cube = img[:, :, iy : iy + filter_h, ix : ix + filter_w]
            res[:, y * out_w + x, :] = cube.reshape(N, -1)

    col = res.reshape(-1, filter_h * filter_w * C)

    return col

def im2col(input_data, filter_h, filter_w, stride=1, pad=0):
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
