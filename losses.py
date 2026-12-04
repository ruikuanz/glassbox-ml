import math
import numpy as np

# a loss takes logits (m, H, W, K), integer labels y (m, H, W) and a boolean valid mask (m, H, W),
# and returns (loss, dlogits); pixels where valid is False contribute nothing
# pixel_weights (m, H, W), optional, makes some valid pixels count more than others; boundary_weights below makes them
# from the distance to the nearest label edge. Left out, every valid pixel counts the same, as before
# scalars are turned into Python floats before dividing, because a numpy float64 scalar would turn float32 arrays into float64

def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True) # subtract the max for numerical stability
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs

def weighted_pixel_ce(logits, y, valid, class_weights, pixel_weights=None):
    # cross-entropy averaged over valid pixels, where a pixel of true class c counts class_weights[c] times
    # (times its pixel weight, if given)
    num_classes = logits.shape[-1]
    probs = softmax(logits)
    w = class_weights[y] * valid # weight of every pixel; 0 where not valid
    if pixel_weights is not None:
        w = w * pixel_weights
    w = w.astype(logits.dtype)
    total_weight = max(float(w.sum()), 1e-12)
    p_true = np.take_along_axis(probs, y[..., None], axis=-1)[..., 0] # predicted probability of the true class
    loss = -float((w * np.log(p_true + 1e-12)).sum()) / total_weight
    onehot = np.eye(num_classes, dtype=logits.dtype)[y]
    dlogits = (probs - onehot) * w[..., None] / total_weight
    return loss, dlogits

def class_weights_from_counts(pixel_counts, power):
    # weight of class c is proportional to (fraction of training pixels in class c) ** -power
    # power 0 = unweighted, 0.5 = inverse square root of frequency, 1 = inverse frequency
    assert np.all(pixel_counts > 0), f"some classes have no training pixels: {pixel_counts}"
    freq = pixel_counts / pixel_counts.sum()
    weights = freq ** -power
    weights = weights / (weights * freq).sum() # average weight over training pixels is 1, so the loss keeps its usual scale
    return weights.astype(np.float32)

def soft_dice(logits, y, valid, classes, smooth=1.0, pixel_weights=None):
    # 1 - average soft Dice over the given classes that occur in this batch's valid pixels
    # Dice of class c = 2 * overlap / (predicted amount + true amount), using probabilities instead of hard predictions,
    # which makes it smooth enough to train on; it is the per-class F1 score, so every class counts equally however few pixels it has
    # the baseline trains its UNet++ on 0.5 x weighted cross-entropy + 0.5 x Dice; classes are the ones the macro F1 is taken over
    # with pixel_weights, every amount is a weighted sum: a pixel of weight 0.3 adds 0.3 of its probability instead of all of it
    num_classes = logits.shape[-1]
    probs = softmax(logits)
    v = valid.astype(logits.dtype) # (m, H, W); how much each pixel counts, 0 where not valid
    if pixel_weights is not None:
        v = v * pixel_weights.astype(logits.dtype)
    v = v[..., None] # (m, H, W, 1)
    g = np.eye(num_classes, dtype=logits.dtype)[y] # one-hot true class, before weighting
    onehot = g * v # zero where not valid
    p = probs * v
    overlap = (p * g).sum(axis=(0, 1, 2)) # per class; p already carries v, so g, not onehot, or the weight would count twice
    predicted = p.sum(axis=(0, 1, 2))
    true = onehot.sum(axis=(0, 1, 2))
    present = []
    for c in classes:
        if true[c] > 0:
            present.append(c)
    if len(present) == 0:
        return 0.0, np.zeros_like(logits)
    loss = 0.0
    dp = np.zeros_like(logits) # gradient with respect to the probabilities
    for c in present:
        denominator = float(predicted[c] + true[c]) + smooth
        dice = (2 * float(overlap[c]) + smooth) / denominator
        loss += (1.0 - dice) / len(present)
        # overlap, predicted and true amounts are sums of v * (...), so each pixel's derivative carries its own v once:
        # d dice / d p = v * (2 * g * denominator - (2 * overlap + smooth)) / denominator^2
        d_dice = (2 * g[..., c] * denominator - (2 * float(overlap[c]) + smooth)) / denominator**2
        dp[..., c] = -d_dice * v[..., 0] / len(present)
    # through the softmax: dlogit_k = p_k * (dp_k - sum_j p_j dp_j)
    dlogits = probs * (dp - (probs * dp).sum(axis=-1, keepdims=True))
    return loss, dlogits.astype(logits.dtype)

def combined_loss(logits, y, valid, class_weights, dice_classes, ce_weight, dice_weight, pixel_weights=None):
    # ce_weight * class-weighted cross-entropy + dice_weight * soft Dice; pixel_weights, if given, applies to both
    loss_ce, d_ce = weighted_pixel_ce(logits, y, valid, class_weights, pixel_weights)
    loss = ce_weight * loss_ce
    dlogits = ce_weight * d_ce
    if dice_weight > 0:
        loss_dice, d_dice = soft_dice(logits, y, valid, dice_classes, pixel_weights=pixel_weights)
        loss += dice_weight * loss_dice
        dlogits += dice_weight * d_dice
    return loss, dlogits

# boundary-aware weighting: how much a pixel counts depends on how far it is from the nearest edge between two labels
# the annotators outlined objects by hand, and how tightly seems to differ by site (Makassar's outlines look tighter than the
# Kenyan sites'), so the labels of pixels on and next to an outline are the least certain. Turning their weight down
# trains the model to find and name objects rather than to copy one site's way of drawing outlines.

def edge_distance(labels, max_distance):
    # distance from every pixel to the nearest label edge, in steps to any of the 8 neighbours, capped at max_distance
    # labels (m, H, W) integers; a pixel is on an edge (distance 0) if a pixel above, below, left or right of it has a
    # different label, so both sides of an edge count. The edge of the tile itself is not an edge: whatever lies beyond it is unknown
    on_edge = np.zeros(labels.shape, dtype=bool)
    differs = labels[:, 1:, :] != labels[:, :-1, :] # pixel and the one above it
    on_edge[:, 1:, :] |= differs
    on_edge[:, :-1, :] |= differs
    differs = labels[:, :, 1:] != labels[:, :, :-1] # pixel and the one to its left
    on_edge[:, :, 1:] |= differs
    on_edge[:, :, :-1] |= differs
    distance = np.full(labels.shape, max_distance, dtype=np.int32) # pixels never reached keep the cap
    distance[on_edge] = 0
    reached = on_edge
    for d in range(1, max_distance):
        # grow the reached region by one pixel in all 8 directions: first up and down, then left and right of that,
        # which together cover the 3 x 3 square around every reached pixel
        grown = reached.copy()
        grown[:, 1:, :] |= reached[:, :-1, :]
        grown[:, :-1, :] |= reached[:, 1:, :]
        grown_rows = grown.copy()
        grown[:, :, 1:] |= grown_rows[:, :, :-1]
        grown[:, :, :-1] |= grown_rows[:, :, 1:]
        distance[grown & ~reached] = d
        reached = grown
    return distance

def boundary_weights(labels, edge_weight, sigma):
    # weight of a pixel at distance d from the nearest label edge: 1 - (1 - edge_weight) * exp(-d^2 / (2 sigma^2))
    # so a pixel on an edge counts edge_weight, and the weight rises smoothly back to 1 over a few sigma
    #   edge_weight < 1: pixels near outlines count less (boundary-tolerant; the uncertain labels matter less)
    #   edge_weight > 1: they count more (boundary-emphasizing, like the border weights of the original U-Net paper)
    #   edge_weight = 1: every pixel counts the same, i.e. no boundary weighting
    # keep edge_weight above 0: an object only a few pixels wide is all edge, and weight 0 would remove it from training
    # beyond 3 sigma the weight is within 1.2% of 1, so distances are only worked out that far
    max_distance = max(1, math.ceil(3 * sigma))
    d = edge_distance(labels, max_distance).astype(np.float32)
    weights = 1.0 - (1.0 - edge_weight) * np.exp(-d**2 / (2 * sigma**2))
    return weights.astype(np.float32)
