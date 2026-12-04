import numpy as np

# capital matrices are for m training examples; layout is (m, H, W, C) and conv weights are (f, f, C_in, C_out)
# instead of looping over every output pixel like cnn_reference.py, these loop over the f*f positions inside the kernel;
# each position is one strided slice of the whole batch and one matrix multiply, so a layer is 9 loop steps instead of millions
# outputs keep the input dtype: float32 for training, float64 for gradient checks

def zero_pad(X, pad):
    return np.pad(X, ((0,0), (pad,pad), (pad,pad), (0,0)), mode='constant', constant_values=(0,0))

def window(di, dj, nH, nW, stride):
    # the input pixels that kernel position (di, dj) touches, for every output pixel at once: an (m, nH, nW, C) slice
    rows = slice(di, di + stride*nH, stride)
    cols = slice(dj, dj + stride*nW, stride)
    return (slice(None), rows, cols, slice(None))

def conv_forward(A_prev, W, b, stride, pad):
    m, nH_prev, nW_prev, nC_prev = A_prev.shape
    f, f, nC_prev, nC = W.shape
    nH = (nH_prev + 2*pad - f) // stride + 1
    nW = (nW_prev + 2*pad - f) // stride + 1
    A_prev_pad = zero_pad(A_prev, pad)
    Z = np.zeros((m, nH, nW, nC), dtype=A_prev.dtype)
    for di in range(f):
        for dj in range(f):
            Z += A_prev_pad[window(di, dj, nH, nW, stride)] @ W[di, dj] # (m, nH, nW, C_in) @ (C_in, C_out)
    Z += b
    cache = (A_prev, W, b, stride, pad)
    return Z, cache

def conv_backward(dZ, cache, need_dA_prev=True):
    # need_dA_prev=False skips the gradient for the input; the first layer's input is the image, which has nothing to update
    A_prev, W, b, stride, pad = cache
    m, nH_prev, nW_prev, nC_prev = A_prev.shape
    f = W.shape[0]
    m, nH, nW, nC = dZ.shape
    A_prev_pad = zero_pad(A_prev, pad)
    dA_prev_pad = None
    if need_dA_prev:
        dA_prev_pad = np.zeros_like(A_prev_pad)
    dW = np.zeros_like(W)
    dZ_2d = dZ.reshape(-1, nC) # one row per (example, output pixel)
    for di in range(f):
        for dj in range(f):
            # copy the strided slice into one contiguous block first; np.tensordot on the strided slice was ~15x slower
            x_2d = np.ascontiguousarray(A_prev_pad[window(di, dj, nH, nW, stride)]).reshape(-1, nC_prev)
            dW[di, dj] = x_2d.T @ dZ_2d # sum over examples and output pixels -> (C_in, C_out)
            if need_dA_prev:
                dA_prev_pad[window(di, dj, nH, nW, stride)] += dZ @ W[di, dj].T
    db = dZ.sum(axis=(0, 1, 2)).reshape(b.shape)
    dA_prev = None
    if need_dA_prev:
        dA_prev = dA_prev_pad[:, pad:pad+nH_prev, pad:pad+nW_prev, :]
    return dA_prev, dW, db

def maxpool_forward(A_prev, stride, f):
    m, nH_prev, nW_prev, nC = A_prev.shape
    nH = (nH_prev - f) // stride + 1
    nW = (nW_prev - f) // stride + 1
    candidates = [] # one slice per position in the f x f window, in row-major order
    for di in range(f):
        for dj in range(f):
            candidates.append(A_prev[window(di, dj, nH, nW, stride)])
    candidates = np.stack(candidates) # (f*f, m, nH, nW, C)
    winner = candidates.argmax(axis=0) # argmax keeps the first max on ties, same as cnn_reference.py
    A = np.take_along_axis(candidates, winner[None], axis=0)[0]
    cache = (A_prev.shape, winner.astype(np.uint8), stride, f) # only the winners are needed for backward, not the whole input
    return A, cache

def maxpool_backward(dA, cache):
    shape, winner, stride, f = cache
    m, nH, nW, nC = dA.shape
    dA_prev = np.zeros(shape, dtype=dA.dtype)
    for di in range(f):
        for dj in range(f):
            position = di*f + dj
            dA_prev[window(di, dj, nH, nW, stride)] += dA * (winner == position) # gradient only goes to the pixel that won the max
    return dA_prev

def upsample_forward(A_prev, s):
    return A_prev.repeat(s, axis=1).repeat(s, axis=2), s # nearest neighbour: every pixel becomes an s x s block

def upsample_backward(dA, s):
    m, H, W, C = dA.shape
    return dA.reshape(m, H//s, s, W//s, s, C).sum(axis=(2, 4)) # each input pixel's gradient is the sum over its s x s block

def relu_forward(Z):
    return np.maximum(0, Z), Z

def relu_backward(dA, Z):
    return dA * (Z > 0)

def batchnorm_forward(X, gamma, beta, eps):
    # training mode: normalize every channel with the mean and variance of this batch, over examples and pixels
    mean = X.mean(axis=(0, 1, 2))
    var = X.var(axis=(0, 1, 2))
    inv_std = 1.0 / np.sqrt(var + eps)
    X_hat = (X - mean) * inv_std
    out = gamma * X_hat + beta
    cache = (X_hat, inv_std, gamma)
    return out, cache, mean, var

def batchnorm_backward(dout, cache):
    X_hat, inv_std, gamma = cache
    n = X_hat.shape[0] * X_hat.shape[1] * X_hat.shape[2] # numbers averaged per channel
    dbeta = dout.sum(axis=(0, 1, 2))
    dgamma = (dout * X_hat).sum(axis=(0, 1, 2))
    dX_hat = dout * gamma
    # every pixel moved the mean and the variance, so its gradient has two correction terms on top of the direct one
    dX = (inv_std / n) * (n * dX_hat - dX_hat.sum(axis=(0, 1, 2)) - X_hat * (dX_hat * X_hat).sum(axis=(0, 1, 2)))
    return dX, dgamma, dbeta
