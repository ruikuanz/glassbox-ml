import numpy as np
from layers import Conv, ReLU, MaxPool, Upsample, BatchNorm

# architectures; a model maps X (m, H, W, 3) to logits (m, H, W, num_classes), one score per class per pixel
# model A uses num_classes=2 (background, foreground), model B uses one class per foreground class
# to try a new architecture, add a class or build_ function and a branch in build_model
# every model has the same methods, so train.py, evaluate.py and the optimizer work with any of them:
#   forward, backward, named_layers, param_names, state_dict, load_state_dict, num_params, set_training

class Network:
    # the shared bookkeeping; a subclass only has to say which layers it has (named_layers) and how data flows (forward, backward)

    def named_layers(self):
        raise NotImplementedError

    def param_names(self):
        names = [] # (name, layer, key) for every trained weight array, e.g. ('enc0.3.W', that layer, 'W')
        for layer_name, layer in self.named_layers():
            for key in layer.params:
                names.append((f"{layer_name}.{key}", layer, key))
        return names

    def buffer_names(self):
        names = [] # same for numbers that are saved but not trained, e.g. batch norm's running averages
        for layer_name, layer in self.named_layers():
            for key in layer.buffers:
                names.append((f"{layer_name}.{key}", layer, key))
        return names

    def state_dict(self):
        state = {}
        for name, layer, key in self.param_names():
            state[name] = layer.params[key]
        for name, layer, key in self.buffer_names():
            state[name] = layer.buffers[key]
        return state

    def load_state_dict(self, state):
        for name, layer, key in self.param_names():
            assert state[name].shape == layer.params[key].shape, f"{name}: checkpoint {state[name].shape} vs model {layer.params[key].shape}"
            layer.params[key][...] = state[name] # copy in place so the optimizer still points at the same arrays
        for name, layer, key in self.buffer_names():
            layer.buffers[key][...] = state[name]

    def num_params(self):
        total = 0
        for name, layer, key in self.param_names():
            total += layer.params[key].size
        return total

    def set_training(self, training):
        # True while training; False for dev, test and inference, so batch norm uses its running averages
        for layer_name, layer in self.named_layers():
            layer.training = training

class Sequential(Network):
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def named_layers(self):
        named = []
        for i in range(len(self.layers)):
            named.append((str(i), self.layers[i]))
        return named

    def __repr__(self):
        lines = []
        for i in range(len(self.layers)):
            lines.append(f"  {i}: {self.layers[i]}")
        return "Sequential(\n" + "\n".join(lines) + f"\n)  {self.num_params():,} params"

def conv_block(rng, c_in, c_out, kernel=3, input_grad=True):
    # two convolutions, each followed by batch norm and ReLU: the unit every level of the U-Net is made of
    return Sequential([
        Conv(rng, kernel, c_in, c_out, input_grad=input_grad), BatchNorm(c_out), ReLU(),
        Conv(rng, 3, c_out, c_out), BatchNorm(c_out), ReLU(),
    ])

class UNet(Network):
    # encoder: conv block, then halve the resolution, depth times; channels double at every level (width, 2*width, 4*width, ...)
    # decoder: double the resolution, glue on the encoder's output from the same level (the "skip connection"), conv block
    # the encoder sees a wide area at low resolution (what is this object?), the skip connections bring back
    # the full resolution detail (where exactly are its edges?); a 256 x 256 tile needs depth <= 8
    def __init__(self, rng, num_classes, width=16, depth=4, kernel=3):
        self.depth = depth
        widths = []
        for level in range(depth):
            widths.append(width * 2**level)
        self.encoders = []
        self.pools = []
        c_in = 3
        for level in range(depth):
            first_kernel = kernel if level == 0 else 3
            self.encoders.append(conv_block(rng, c_in, widths[level], first_kernel, input_grad=level > 0)) # level 0's input is the image
            self.pools.append(MaxPool(2, 2))
            c_in = widths[level]
        self.bottleneck = conv_block(rng, widths[-1], widths[-1])
        self.upsamples = []
        self.decoders = []
        for level in range(depth):
            c_from_below = widths[level + 1] if level + 1 < depth else widths[-1] # channels arriving from the level below
            self.upsamples.append(Upsample(2))
            self.decoders.append(conv_block(rng, c_from_below + widths[level], widths[level]))
        self.head = Conv(rng, 1, widths[0], num_classes) # 1x1 convolution: per-pixel class scores
        self.from_below_channels = [None] * depth # set in forward, used in backward to split the glued gradient

    def forward(self, X):
        assert X.shape[1] % 2**self.depth == 0 and X.shape[2] % 2**self.depth == 0, f"tile size must be divisible by {2**self.depth}"
        skips = []
        for level in range(self.depth):
            X = self.encoders[level].forward(X)
            skips.append(X)
            X = self.pools[level].forward(X)
        X = self.bottleneck.forward(X)
        for level in reversed(range(self.depth)):
            X = self.upsamples[level].forward(X)
            self.from_below_channels[level] = X.shape[-1]
            X = np.concatenate([X, skips[level]], axis=-1)
            X = self.decoders[level].forward(X)
        return self.head.forward(X)

    def backward(self, dout):
        # the same steps as forward, in reverse; a skip connection's gradient is added to the gradient coming back through the pool
        d = self.head.backward(dout)
        d_skips = [None] * self.depth
        for level in range(self.depth):
            d = self.decoders[level].backward(d)
            c = self.from_below_channels[level]
            d_skips[level] = d[..., c:]
            d = self.upsamples[level].backward(np.ascontiguousarray(d[..., :c]))
        d = self.bottleneck.backward(d)
        for level in reversed(range(self.depth)):
            d = self.pools[level].backward(d)
            d = d + d_skips[level]
            d = self.encoders[level].backward(d)
        return d # None: level 0 skips the image's gradient

    def parts(self):
        named = []
        for level in range(self.depth):
            named.append((f"enc{level}", self.encoders[level]))
        named.append(('bottleneck', self.bottleneck))
        for level in range(self.depth):
            named.append((f"dec{level}", self.decoders[level]))
        return named

    def named_layers(self):
        named = []
        for part_name, part in self.parts():
            for layer_name, layer in part.named_layers():
                named.append((f"{part_name}.{layer_name}", layer))
        named.append(('head', self.head))
        for level in range(self.depth): # no weights, but they need the training flag like everything else
            named.append((f"pool{level}", self.pools[level]))
            named.append((f"up{level}", self.upsamples[level]))
        return named

    def __repr__(self):
        lines = []
        for part_name, part in self.parts():
            block = ", ".join(str(layer) for layer in part.layers)
            lines.append(f"  {part_name}: {block}")
        lines.append(f"  head: {self.head}")
        lines.append(f"  (each encoder level ends with MaxPool(2x2); each decoder level starts with Upsample(x2) and glues on the encoder's output)")
        return "UNet(\n" + "\n".join(lines) + f"\n)  {self.num_params():,} params"

def build_baseline(rng, num_classes, width=16, kernel=3):
    # the first model: small encoder-decoder with no skip connections and no batch norm; kept to compare against
    c = width
    return Sequential([
        Conv(rng, kernel, 3, c), ReLU(), MaxPool(2, 2), # H -> H/2
        Conv(rng, kernel, c, 2*c), ReLU(), MaxPool(2, 2), # H/2 -> H/4
        Conv(rng, 3, 2*c, 2*c), ReLU(),
        Upsample(4), # H/4 -> H
        Conv(rng, 3, 2*c, c), ReLU(),
        Conv(rng, 1, c, num_classes), # per-pixel class scores
    ])

def build_tiny(rng, num_classes, width=4, kernel=3):
    # for tests and quick local runs; tile height and width must be divisible by 2
    c = width
    return Sequential([
        Conv(rng, kernel, 3, c), ReLU(), MaxPool(2, 2),
        Conv(rng, 3, c, c), ReLU(),
        Upsample(2),
        Conv(rng, 1, c, num_classes),
    ])

def build_backbone(arch, rng, num_outputs, width, kernel, depth):
    if arch == 'unet':
        return UNet(rng, num_outputs, width, depth, kernel)
    if arch == 'baseline':
        return build_baseline(rng, num_outputs, width, kernel)
    if arch == 'tiny':
        return build_tiny(rng, num_outputs, width, kernel)
    raise ValueError(f"unknown arch {arch}; choose unet, baseline or tiny")

def build_model(config, rng):
    # config is the dict train.py saves as config.json, so evaluate.py rebuilds exactly the model that was trained
    # head 'softmax': the backbone outputs one score per class
    # head 'proto': the backbone outputs an embedding per pixel and classes are scored by similarity to class prototypes (fewshot.py)
    head = config.get('head', 'softmax')
    depth = config.get('depth', 4)
    if head == 'softmax':
        return build_backbone(config['arch'], rng, config['num_classes'], config['width'], config['kernel'], depth)
    if head == 'proto':
        from fewshot import ProtoNet # imported here because fewshot.py imports this file
        backbone = build_backbone(config['arch'], rng, config['embed_dim'], config['width'], config['kernel'], depth)
        return ProtoNet(backbone, config['num_classes'], config['embed_dim'], config['proto_scale'])
    raise ValueError(f"unknown head {head}; choose softmax or proto")
