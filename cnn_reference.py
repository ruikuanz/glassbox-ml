# Original loop-based implementation, kept as a slow but obviously-correct reference.
# tests/test_grad.py checks the vectorized cnn.py against it. Do not use for training.

import math
import numpy as np

# capital matrices are for m training examples; lowercase x, weights, bias are for one fxf slice on which convolution/pooling is being applied

def zero_pad(X, pad):
    return np.pad(X, ((0,0), (pad,pad), (pad,pad), (0,0)), mode='constant', constant_values=(0,0))

def conv(x, weights, bias):
    return np.sum(x * weights) + bias

def conv_forward(A_prev, W, b, stride, pad):
    m, nH_prev, nW_prev, nC_prev = A_prev.shape
    f, f, nC_prev, nC = W.shape
    nH = math.floor((nH_prev + 2*pad - f) / stride) + 1
    nW = math.floor((nW_prev + 2*pad - f) / stride) + 1
    Z = np.zeros((m, nH, nW, nC), dtype=float)
    A_prev_pad = zero_pad(A_prev, pad)
    for i in range(m): # training examples
        a_prev_pad = A_prev_pad[i]
        for h in range(nH):
            vs = stride * h
            ve = vs + f
            for w in range(nW):
                hs = stride * w
                he = hs + f
                for c in range(nC):
                    x = a_prev_pad[vs:ve, hs:he, :] # activation of the PREVIOUS layer
                    weights = W[:, :, :, c]
                    bias = b[0, 0, 0, c]
                    Z[i, h, w, c] = conv(x, weights, bias)
    cache = (A_prev, W, b, stride, pad)
    return Z, cache

def conv_backward(dZ, cache):
    A_prev, W, b, stride, pad = cache
    m, nH_prev, nW_prev, nC_prev = A_prev.shape
    f, f, nC_prev, nC = W.shape
    m, nH, nW, nC = dZ.shape
    dA_prev = np.zeros(A_prev.shape)
    dW = np.zeros(W.shape)
    db = np.zeros(b.shape)
    A_prev_pad = zero_pad(A_prev, pad)
    dA_prev_pad = zero_pad(dA_prev, pad)
    for i in range(m):
        a_prev_pad = A_prev_pad[i]
        da_prev_pad = dA_prev_pad[i]
        for h in range(nH):
            vs = stride * h
            ve = vs + f
            for w in range(nW):
                hs = stride * w
                he = hs + f
                for c in range(nC):
                    x = a_prev_pad[vs:ve, hs:he, :]
                    da_prev_pad[vs:ve, hs:he, :] += W[:, :, :, c] * dZ[i, h, w, c]
                    dW[:, :, :, c] += x * dZ[i, h, w, c]
                    db[:, :, :, c] += dZ[i, h, w, c]
    dA_prev = dA_prev_pad[:, pad:pad+nH_prev, pad:pad+nW_prev, :]
    return dA_prev, dW, db

def maxpool_forward(A_prev, stride, f):
    m, nH_prev, nW_prev, nC_prev = A_prev.shape
    nH = int((nH_prev - f) / stride + 1)
    nW = int((nW_prev - f) / stride + 1)
    nC = nC_prev
    A = np.zeros((m, nH, nW, nC))
    for i in range(m):
        for h in range(nH):
            vs = stride * h
            ve = vs + f
            for w in range(nW):
                hs = stride * w
                he = hs + f
                for c in range(nC):
                    x = A_prev[i, vs:ve, hs:he, c]
                    A[i, h, w, c] = np.max(x)
    cache = (A_prev, stride, f)
    return A, cache

def maxpool_backward(dA, cache):
    A_prev, stride, f = cache
    m, nH_prev, nW_prev, nC_prev = A_prev.shape
    m, nH, nW, nC = dA.shape
    dA_prev = np.zeros(A_prev.shape)
    for i in range(m):
        a_prev = A_prev[i]
        for h in range(nH):
            vs = stride * h
            ve = vs + f
            for w in range(nW):
                hs = stride * w
                he = hs + f
                for c in range(nC):
                    x = a_prev[vs:ve, hs:he, c]
                    r, s = np.unravel_index(np.argmax(x), x.shape) # argmax because the forward pass breaks ties by order in which pixels were seen
                    dA_prev[i, vs+r, hs+s, c] += dA[i, h, w, c] # gradient should only propagate to the one pixel in the fxf patch 
    return dA_prev

def relu_forward(Z):
    return np.maximum(0, Z), Z

def relu_backward(dA, Z):
    return dA * (Z > 0)
