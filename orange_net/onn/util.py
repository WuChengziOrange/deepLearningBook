# %%
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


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


class softmax_with_loss:
    def __init__(self):
        self.out = None

    def forward(self, input: NDArray, label: NDArray):
        self.input = input
        self.out = softmax(input)
        self.label = (
            np.asarray(label, dtype=input.dtype)
            if label.size == input.size
            else label
        )
        # cross_entropy_error函数中会把label修改为非 one-hot 编码
        self.loss = cross_entropy_error(self.out, self.label.copy())
        return self.loss

    def backward(self):
        if self.out is None:
            raise RuntimeError("forward must be called before backward")

        batch_size = self.input.shape[0]
        if self.label.size == self.out.size:  # 监督数据是one-hot-vector的情况
            dx = self.out - self.label
        else:
            dx = self.out.copy()
            dx[np.arange(batch_size), self.label] -= 1
        return dx / batch_size


def im_to_col(input_data: NDArray, filter_h, filter_w, stride=1, pad=0):
    # this is my implement, it's more understandable
    img = np.pad(input_data, [(0, 0), (0, 0), (pad, pad), (pad, pad)], "constant")

    N, C, H, W = input_data.shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1

    res = np.zeros(
        (N, out_h * out_w, filter_h * filter_w * C), dtype=input_data.dtype
    )
    for y in range(out_h):
        for x in range(out_w):
            iy, ix = y * stride, x * stride
            cube = img[:, :, iy : iy + filter_h, ix : ix + filter_w]
            res[:, y * out_w + x, :] = cube.reshape(N, -1)

    col = res.reshape(-1, filter_h * filter_w * C)

    return col


def im2col(input_data, filter_h, filter_w, stride=1, pad=0) -> NDArray:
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

    img = np.pad(input_data, [(0, 0), (0, 0), (pad, pad), (pad, pad)], "constant")
    col = np.zeros(
        (N, C, filter_h, filter_w, out_h, out_w), dtype=input_data.dtype
    )

    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            col[:, :, y, x, :, :] = img[:, :, y:y_max:stride, x:x_max:stride]

    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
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
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(
        0, 3, 4, 5, 1, 2
    )

    img = np.zeros(
        (N, C, H + 2 * pad + stride - 1, W + 2 * pad + stride - 1),
        dtype=col.dtype,
    )
    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

    return img[:, :, pad : H + pad, pad : W + pad]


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
