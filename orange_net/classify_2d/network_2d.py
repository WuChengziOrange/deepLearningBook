# %%
import numpy as np
from onn.layers import *
from onn.optimizer import Adam


class network_2d(Network):
    def __init__(
        self, input_size=2, hidden_size=2, output_size=2, weight_init_std=0.01
    ):
        super().__init__(dtype=np.float32)
        self.layers = [affine(hidden_size, 1), relu(), affine(output_size, 2)]
        for layer in self.layers:
            layer.set_optimizer(Adam(lr=0.001))


if __name__ == "__main__":
    pass
