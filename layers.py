import numpy as np
import cnn

# each layer keeps its own weights, gradients and cache around the plain functions in cnn.py
# forward(X) returns the output; backward(dout) fills self.grads (same keys as self.params) and returns dX
# the optimizer updates self.params arrays in place, so never replace them with new arrays
# self.buffers hold numbers that are saved with the weights but not trained by gradient descent (batch norm's running averages)
# self.training is True while training and False for dev, test and inference; only batch norm behaves differently

class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {}
        self.buffers = {}
        self.cache = None
        self.training = True

class Conv(Layer):
    def __init__(self, rng, f, c_in, c_out, stride=1, dtype=np.float32, input_grad=True):
        super().__init__()
        self.stride = stride
        self.pad = f // 2 # same padding for odd f
        self.input_grad = input_grad # False for the first layer: backward then skips the image's gradient, which nothing uses
        weights = rng.normal(0, np.sqrt(2 / (f*f*c_in)), (f, f, c_in, c_out)) # He initialization, suited to ReLU
        self.params['W'] = weights.astype(dtype)
        self.params['b'] = np.zeros((1, 1, 1, c_out), dtype=dtype)

    def forward(self, X):
        Z, self.cache = cnn.conv_forward(X, self.params['W'], self.params['b'], self.stride, self.pad)
        return Z

    def backward(self, dZ):
        dX, self.grads['W'], self.grads['b'] = cnn.conv_backward(dZ, self.cache, self.input_grad)
        return dX

    def __repr__(self):
        f, f, c_in, c_out = self.params['W'].shape
        return f"Conv({f}x{f}, {c_in} -> {c_out})"

class ReLU(Layer):
    def forward(self, X):
        A, self.cache = cnn.relu_forward(X)
        return A

    def backward(self, dA):
        return cnn.relu_backward(dA, self.cache)

    def __repr__(self):
        return "ReLU()"

class MaxPool(Layer):
    def __init__(self, f=2, stride=2):
        super().__init__()
        self.f = f
        self.stride = stride

    def forward(self, X):
        A, self.cache = cnn.maxpool_forward(X, self.stride, self.f)
        return A

    def backward(self, dA):
        return cnn.maxpool_backward(dA, self.cache)

    def __repr__(self):
        return f"MaxPool({self.f}x{self.f}, stride {self.stride})"

class Upsample(Layer):
    def __init__(self, s):
        super().__init__()
        self.s = s

    def forward(self, X):
        A, self.cache = cnn.upsample_forward(X, self.s)
        return A

    def backward(self, dA):
        return cnn.upsample_backward(dA, self.cache)

    def __repr__(self):
        return f"Upsample(x{self.s})"

class BatchNorm(Layer):
    # normalizes every channel to mean 0 and variance 1, then scales by gamma and shifts by beta (both learned)
    # this keeps the inputs of every layer on the same scale, so a deep network trains at one learning rate
    # training uses the statistics of the current batch; dev, test and inference use running averages collected during training
    def __init__(self, channels, momentum=0.1, eps=1e-5, dtype=np.float32):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.params['gamma'] = np.ones(channels, dtype=dtype)
        self.params['beta'] = np.zeros(channels, dtype=dtype)
        self.buffers['running_mean'] = np.zeros(channels, dtype=dtype)
        self.buffers['running_var'] = np.ones(channels, dtype=dtype)

    def forward(self, X):
        if not self.training:
            X_hat = (X - self.buffers['running_mean']) / np.sqrt(self.buffers['running_var'] + self.eps)
            return self.params['gamma'] * X_hat + self.params['beta']
        out, self.cache, mean, var = cnn.batchnorm_forward(X, self.params['gamma'], self.params['beta'], self.eps)
        self.buffers['running_mean'] *= 1.0 - self.momentum
        self.buffers['running_mean'] += self.momentum * mean
        self.buffers['running_var'] *= 1.0 - self.momentum
        self.buffers['running_var'] += self.momentum * var
        return out

    def backward(self, dout):
        dX, self.grads['gamma'], self.grads['beta'] = cnn.batchnorm_backward(dout, self.cache)
        return dX

    def __repr__(self):
        return f"BatchNorm({len(self.params['gamma'])})"
