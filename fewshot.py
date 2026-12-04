import numpy as np
from model import Network
from data import make_labels

# the few-shot version of model B: a prototypical network (Snell et al. 2017), the usual successor of siamese networks
#
# instead of a final layer with one learned weight vector per class, the network maps every pixel to an embedding
# (a unit-length vector), and a class is represented by its prototype: the average embedding of that class's pixels
# in a few example tiles (the "support" tiles). A pixel's score for a class is its cosine similarity to that class's prototype.
# Like a siamese network, support and query tiles go through the same weights and are compared by similarity.
#
# why this might help the rare classes (Bin, Pile Canal, Mix):
#   a softmax layer learns a class's weights only from the gradient of that class's pixels, so a class with 0.2% of the pixels
#   barely shapes them. Here every training step builds a prototype for every class from one support tile per class,
#   so every step teaches the embedding to separate all 9 classes, rare or not.
#
# one training step (an "episode"):
#   1. pick `shots` training tiles containing each class (the support set) on top of the usual batch (the query set)
#   2. run all of them through the backbone and normalize every pixel's embedding to unit length
#   3. prototypes = normalized average embedding of each class's pixels in the support tiles
#   4. score every pixel of every tile against the prototypes, and apply the same loss as model B
#      the gradient flows into the pixels' embeddings and, through the prototypes, into the support tiles' embeddings
# for dev, test and inference the prototypes are fixed: averaged over a bank of up to bank_size training tiles per class,
# recomputed after every epoch and saved with the weights, so forward() needs no support tiles

def normalize_forward(Z):
    # unit length along the last axis
    norms = np.sqrt((Z * Z).sum(axis=-1, keepdims=True) + 1e-12)
    E = Z / norms
    return E, (E, norms)

def normalize_backward(dE, cache):
    E, norms = cache
    # only the part of dE that changes the direction of Z matters; the part along E would only change the length
    return (dE - E * (dE * E).sum(axis=-1, keepdims=True)) / norms

def prototypes_forward(E, y, valid, num_classes):
    # E (m, H, W, D) unit embeddings; returns P (num_classes, D) unit prototypes, all zeros for a class with no pixels here
    D = E.shape[-1]
    E_2d = E.reshape(-1, D)
    onehot = (np.eye(num_classes, dtype=E.dtype)[y] * valid[..., None]).reshape(-1, num_classes) # (pixels, classes)
    counts = onehot.sum(axis=0) # pixels of each class
    sums = onehot.T @ E_2d # (classes, D)
    means = sums / np.maximum(counts, 1)[:, None]
    P, norm_cache = normalize_forward(means)
    P[counts == 0] = 0
    return P, (onehot, counts, norm_cache, E.shape)

def prototypes_backward(dP, cache):
    onehot, counts, norm_cache, shape = cache
    dP = dP.copy()
    dP[counts == 0] = 0 # absent classes had a constant zero prototype
    d_means = normalize_backward(dP, norm_cache)
    d_sums = d_means / np.maximum(counts, 1)[:, None]
    return (onehot @ d_sums).reshape(shape) # every pixel of class c gets d_sums[c]

class ProtoNet(Network):
    def __init__(self, backbone, num_classes, embed_dim, scale):
        self.backbone = backbone # any model from model.py, built with embed_dim outputs instead of num_classes
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.scale = scale # cosine similarity is between -1 and 1; scaling it up lets the softmax become confident
        self.prototypes = np.zeros((num_classes, embed_dim), dtype=np.float32) # set by compute_bank_prototypes

    def named_layers(self):
        return self.backbone.named_layers()

    def state_dict(self):
        state = self.backbone.state_dict()
        state['prototypes'] = self.prototypes
        return state

    def load_state_dict(self, state):
        self.backbone.load_state_dict(state)
        self.prototypes[...] = state['prototypes']

    def embed(self, X):
        return normalize_forward(self.backbone.forward(X))[0]

    def forward(self, X):
        # scores against the saved prototypes; used for dev, test and inference
        E = self.embed(X)
        return float(self.scale) * (E @ self.prototypes.T)

    def backward(self, dout):
        raise RuntimeError("train a ProtoNet with episode_step, which also sends gradients through the prototypes")

    def __repr__(self):
        return (f"ProtoNet: per-pixel embedding of size {self.embed_dim}, score = {self.scale} x cosine similarity to each of "
                f"{self.num_classes} class prototypes\nbackbone: {self.backbone}")

def episode_step(model, X, y, valid, num_support, loss_fn, mask=None):
    # X, y, valid hold the query tiles followed by num_support support tiles; leaves the gradients in the backbone's layers
    # mask (raw mask values) is passed on to loss_fn, which works out the boundary weights from it
    # the prototypes themselves are plain averages of the support pixels, edge or not
    Z = model.backbone.forward(X)
    E, norm_cache = normalize_forward(Z)
    P, proto_cache = prototypes_forward(E[-num_support:], y[-num_support:], valid[-num_support:], model.num_classes)
    scale = float(model.scale)
    logits = scale * (E @ P.T)
    loss, dlogits = loss_fn(logits, y, valid, mask)
    dE = scale * (dlogits @ P) # through the similarity, to every pixel's embedding
    dP = scale * (dlogits.reshape(-1, model.num_classes).T @ E.reshape(-1, model.embed_dim)) # and to the prototypes
    dE[-num_support:] += prototypes_backward(dP, proto_cache) # the prototypes came from the support tiles' embeddings
    model.backbone.backward(normalize_backward(dE, norm_cache))
    return loss, logits

class SupportSampler:
    # picks support tiles: training tiles where a class covers at least min_class_fraction of the valid pixels,
    # the same rule preprocessing.py used to stratify the splits
    def __init__(self, splits, shots):
        self.shots = shots
        self.train_b = splits['train_b']
        class_pxs = splits['train_b_class_pxs']
        valid_pxs = np.maximum(splits['train_b_valid_pxs'], 1)
        self.tiles_with_class = []
        for c in range(class_pxs.shape[1]):
            fraction = class_pxs[:, c] / valid_pxs
            candidates = np.nonzero(fraction >= float(splits['min_class_fraction']))[0]
            if len(candidates) == 0:
                candidates = np.nonzero(class_pxs[:, c] > 0)[0] # fall back to any tile with the class at all
            assert len(candidates) > 0, f"no training tile contains class {splits['b_names'][c]}"
            self.tiles_with_class.append(candidates)

    def sample(self, rng):
        tiles = []
        for c in range(len(self.tiles_with_class)):
            candidates = self.tiles_with_class[c]
            picks = rng.choice(len(candidates), size=self.shots, replace=len(candidates) < self.shots)
            for pick in picks:
                tiles.append(self.train_b[candidates[pick]])
        return tiles

    def bank(self, bank_size, seed):
        # a fixed set of up to bank_size tiles per class for the prototypes used at dev and test time
        rng = np.random.default_rng(seed)
        chosen = set()
        for c in range(len(self.tiles_with_class)):
            candidates = self.tiles_with_class[c]
            picks = rng.choice(len(candidates), size=min(bank_size, len(candidates)), replace=False)
            for pick in picks:
                chosen.add(int(candidates[pick]))
        tiles = []
        for index in sorted(chosen):
            tiles.append(self.train_b[index])
        return tiles

def compute_bank_prototypes(model, reader, splits, bank_tiles, batch_size):
    # average unit embedding of each class over the bank tiles (no augmentation, batch norm in inference mode), then normalized
    model.set_training(False)
    sums = np.zeros((model.num_classes, model.embed_dim), dtype=np.float64)
    counts = np.zeros(model.num_classes, dtype=np.int64)
    for start in range(0, len(bank_tiles), batch_size):
        X, mask, valid = reader.batch(bank_tiles[start:start+batch_size])
        y, valid = make_labels(mask, valid, 'b', splits)
        E = model.embed(X)
        onehot = (np.eye(model.num_classes)[y] * valid[..., None]).reshape(-1, model.num_classes)
        sums += onehot.T @ E.reshape(-1, model.embed_dim).astype(np.float64)
        counts += onehot.sum(axis=0).astype(np.int64)
    means = sums / np.maximum(counts, 1)[:, None]
    P = normalize_forward(means)[0]
    P[counts == 0] = 0
    model.prototypes[...] = P
    model.set_training(True)
    return counts
