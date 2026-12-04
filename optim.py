import math
import numpy as np

# optimizers update the model's weights in place using the gradients left by the last backward()
# state_dict/load_state_dict save and restore the optimizer's running averages so training can resume after a slurm time limit
# scalars stay Python floats so float32 weights stay float32

class SGD:
    def __init__(self, model, lr, momentum=0.9, weight_decay=0.0):
        self.model = model
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity = {}
        for name, layer, key in model.param_names():
            self.velocity[name] = np.zeros_like(layer.params[key])

    def step(self):
        for name, layer, key in self.model.param_names():
            p = layer.params[key]
            v = self.velocity[name]
            v *= self.momentum
            v += layer.grads[key]
            if self.weight_decay:
                v += self.weight_decay * p
            p -= self.lr * v

    def state_dict(self):
        state = {}
        for name in self.velocity:
            state[f"opt.v.{name}"] = self.velocity[name]
        return state

    def load_state_dict(self, state):
        for name in self.velocity:
            self.velocity[name][...] = state[f"opt.v.{name}"]

class Adam:
    def __init__(self, model, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.model = model
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay # decoupled (AdamW): shrinks the weights directly instead of going through m and v
        self.t = 0
        self.m = {}
        self.v = {}
        for name, layer, key in model.param_names():
            self.m[name] = np.zeros_like(layer.params[key])
            self.v[name] = np.zeros_like(layer.params[key])

    def step(self):
        self.t += 1
        m_correction = 1.0 - self.beta1 ** self.t # m and v start at 0, so early averages are too small without this
        v_correction = 1.0 - self.beta2 ** self.t
        for name, layer, key in self.model.param_names():
            p = layer.params[key]
            g = layer.grads[key]
            m = self.m[name]
            v = self.v[name]
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            if self.weight_decay:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * (m / m_correction) / (np.sqrt(v / v_correction) + self.eps)

    def state_dict(self):
        state = {"opt.t": np.array(self.t)}
        for name in self.m:
            state[f"opt.m.{name}"] = self.m[name]
            state[f"opt.v.{name}"] = self.v[name]
        return state

    def load_state_dict(self, state):
        self.t = int(state["opt.t"])
        for name in self.m:
            self.m[name][...] = state[f"opt.m.{name}"]
            self.v[name][...] = state[f"opt.v.{name}"]

def build_optimizer(name, model, lr, weight_decay):
    if name == 'adam':
        return Adam(model, lr, weight_decay=weight_decay)
    if name == 'sgd':
        return SGD(model, lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}; choose adam or sgd")

def learning_rate(base_lr, progress, warmup):
    # progress: how much of the whole run is done, from 0 at the start to 1 at the end; warmup: the fraction spent warming up
    # warmup: rise from 10% to 100% of base_lr, so the first steps from random weights don't overshoot
    # then cosine decay down to 1% of base_lr: big steps early to make progress, small steps late to settle into a minimum
    # (a constant learning rate keeps bouncing around the minimum, which looks like a plateau)
    if progress < warmup:
        return base_lr * (0.1 + 0.9 * progress / warmup)
    remaining = (progress - warmup) / max(1.0 - warmup, 1e-12)
    return base_lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(remaining, 1.0))))

def clip_gradients(model, max_norm):
    # if all gradients together (as one long vector) are longer than max_norm, shrink them to max_norm
    # one batch with a huge gradient (a rare class's weight times a confident mistake) then can't throw the weights far off
    # returns the length before clipping, which train.py logs
    total = 0.0
    for name, layer, key in model.param_names():
        total += float(np.sum(layer.grads[key].astype(np.float64) ** 2))
    norm = math.sqrt(total)
    if max_norm > 0 and norm > max_norm:
        scale = max_norm / norm
        for name, layer, key in model.param_names():
            layer.grads[key] *= scale
    return norm
