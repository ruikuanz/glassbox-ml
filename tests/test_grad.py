import numpy as np
import cnn
import cnn_reference
from layers import Conv, ReLU, MaxPool, Upsample, BatchNorm
from model import Sequential, UNet, build_backbone, build_model
from losses import weighted_pixel_ce, class_weights_from_counts, soft_dice, combined_loss, edge_distance, boundary_weights
from optim import Adam, learning_rate, clip_gradients
from metrics import confusion_matrix, macro_f1, binary_scores
from data import random_orientation, random_color, make_labels
from fewshot import ProtoNet, episode_step

# checks the hand-written math; run from the repo root before submitting jobs:
#   python -m tests.test_grad
# gradients are compared against numerical (finite difference) gradients in float64

TOL = 1e-6

def relative_error(a, b):
    return float(np.max(np.abs(a - b)) / max(1e-8, np.max(np.abs(a) + np.abs(b))))

def numerical_gradient(f, x, eps=1e-6):
    # derivative of the scalar f() with respect to every entry of x, nudging x in place
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        old = x[index]
        x[index] = old + eps
        f_plus = f()
        x[index] = old - eps
        f_minus = f()
        x[index] = old
        grad[index] = (f_plus - f_minus) / (2 * eps)
    return grad

def check_layer(layer, X, rng):
    out = layer.forward(X)
    G = rng.normal(size=out.shape) # random upstream gradient; the scalar being differentiated is sum(out * G)
    dX = layer.backward(G)
    analytic = {}
    for key in layer.grads:
        analytic[key] = layer.grads[key].copy()

    def f():
        return float(np.sum(layer.forward(X) * G))

    error = relative_error(dX, numerical_gradient(f, X))
    assert error < TOL, f"{layer}: dX off by {error:.2e}"
    for key in layer.params:
        error = relative_error(analytic[key], numerical_gradient(f, layer.params[key]))
        assert error < TOL, f"{layer}: d{key} off by {error:.2e}"

def check_loss(class_weights, rng):
    num_classes = len(class_weights)
    logits = rng.normal(size=(2, 5, 6, num_classes))
    y = rng.integers(0, num_classes, size=(2, 5, 6))
    valid = rng.random((2, 5, 6)) > 0.2
    loss, dlogits = weighted_pixel_ce(logits, y, valid, class_weights)

    def f():
        return weighted_pixel_ce(logits, y, valid, class_weights)[0]

    error = relative_error(dlogits, numerical_gradient(f, logits))
    assert error < TOL, f"loss gradient off by {error:.2e}"
    assert np.all(dlogits[~valid] == 0), "pixels that aren't valid must get no gradient"

def fake_splits():
    # the part of splits.npz that make_labels reads; model B classes are mask values 1..9, and 10 (Tire) is background
    # for training but not scored, as in preprocessing.py
    return {'b_values': np.arange(1, 10), 'void_values': np.array([10])}

def to_float64(model):
    # gradient checks need float64; replacing the arrays is fine before an optimizer holds on to them
    for name, layer, key in model.param_names():
        layer.params[key] = layer.params[key].astype(np.float64)
    for name, layer, key in model.buffer_names():
        layer.buffers[key] = layer.buffers[key].astype(np.float64)
    return model

def check_model_weights(model, loss_of_model, run_backward):
    # every weight's analytic gradient against the numerical one; run_backward() must fill the layers' grads
    run_backward()
    analytic = {}
    for name, layer, key in model.param_names():
        analytic[name] = layer.grads[key].copy()
    for name, layer, key in model.param_names():
        numerical = numerical_gradient(loss_of_model, layer.params[key])
        error = relative_error(analytic[name], numerical)
        # a conv bias right before batch norm has a true gradient of exactly 0 (batch norm subtracts any constant shift),
        # and the numerical one is then rounding noise around 1e-10, so the relative error means nothing there
        tiny = np.max(np.abs(analytic[name] - numerical)) < 1e-8
        assert error < TOL or tiny, f"weight {name} off by {error:.2e}"

# fast cnn.py against the loop version

def test_conv_matches_reference():
    rng = np.random.default_rng(0)
    for stride, pad, f in [(1, 1, 3), (2, 1, 3), (1, 3, 7), (2, 0, 2)]:
        A = rng.normal(size=(2, 9, 10, 3))
        W = rng.normal(size=(f, f, 3, 4))
        b = rng.normal(size=(1, 1, 1, 4))
        Z_ref, cache_ref = cnn_reference.conv_forward(A, W, b, stride, pad)
        Z, cache = cnn.conv_forward(A, W, b, stride, pad)
        assert np.allclose(Z_ref, Z)
        dZ = rng.normal(size=Z.shape)
        grads_ref = cnn_reference.conv_backward(dZ, cache_ref)
        grads = cnn.conv_backward(dZ, cache)
        for g_ref, g in zip(grads_ref, grads):
            assert np.allclose(g_ref, g)

def test_maxpool_matches_reference():
    rng = np.random.default_rng(0)
    for stride, f in [(2, 2), (1, 3), (2, 3)]:
        A = rng.normal(size=(2, 10, 10, 3))
        P_ref, cache_ref = cnn_reference.maxpool_forward(A, stride, f)
        P, cache = cnn.maxpool_forward(A, stride, f)
        assert np.allclose(P_ref, P)
        dP = rng.normal(size=P.shape)
        assert np.allclose(cnn_reference.maxpool_backward(dP, cache_ref), cnn.maxpool_backward(dP, cache))
    A = np.zeros((1, 4, 4, 1)) # all ties: the gradient should go to the first max only, as in the reference
    P_ref, cache_ref = cnn_reference.maxpool_forward(A, 2, 2)
    P, cache = cnn.maxpool_forward(A, 2, 2)
    assert np.allclose(cnn_reference.maxpool_backward(np.ones_like(P_ref), cache_ref), cnn.maxpool_backward(np.ones_like(P), cache))

# numerical gradient checks

def test_conv_gradient():
    rng = np.random.default_rng(1)
    check_layer(Conv(rng, 3, 3, 4, dtype=np.float64), rng.normal(size=(2, 6, 7, 3)), rng)
    check_layer(Conv(rng, 3, 2, 3, stride=2, dtype=np.float64), rng.normal(size=(2, 7, 7, 2)), rng)
    # the first layer skips the image's gradient but must still get its own weights' gradients right
    first = Conv(rng, 3, 3, 4, dtype=np.float64, input_grad=False)
    full = Conv(rng, 3, 3, 4, dtype=np.float64)
    full.params['W'][...] = first.params['W']
    X = rng.normal(size=(2, 6, 7, 3))
    G = rng.normal(size=(2, 6, 7, 4))
    first.forward(X)
    full.forward(X)
    assert first.backward(G) is None
    full.backward(G)
    assert np.allclose(first.grads['W'], full.grads['W']) and np.allclose(first.grads['b'], full.grads['b'])

def test_batchnorm_gradient():
    rng = np.random.default_rng(11)
    check_layer(BatchNorm(3, dtype=np.float64), rng.normal(2.0, 3.0, size=(2, 4, 5, 3)), rng)

def test_batchnorm_inference_mode():
    rng = np.random.default_rng(12)
    layer = BatchNorm(2, momentum=0.5)
    X = rng.normal(5.0, 2.0, size=(4, 6, 6, 2)).astype(np.float32)
    out = layer.forward(X)
    assert np.allclose(out.mean(axis=(0, 1, 2)), 0, atol=1e-5) and np.allclose(out.std(axis=(0, 1, 2)), 1, atol=1e-3)
    for _ in range(30): # running averages converge to the data's mean and variance
        layer.forward(X)
    layer.training = False
    out = layer.forward(X[:1]) # one example alone gets the same normalization as in a batch
    assert np.allclose(layer.buffers['running_mean'], X.mean(axis=(0, 1, 2)), rtol=1e-3)
    assert np.allclose(out, (X[:1] - X.mean(axis=(0, 1, 2))) / np.sqrt(X.var(axis=(0, 1, 2)) + 1e-5), atol=1e-3)

def test_maxpool_gradient():
    rng = np.random.default_rng(2)
    check_layer(MaxPool(2, 2), rng.normal(size=(2, 6, 6, 3)), rng)
    check_layer(MaxPool(3, 1), rng.normal(size=(2, 6, 6, 3)), rng)

def test_upsample_gradient():
    rng = np.random.default_rng(3)
    check_layer(Upsample(2), rng.normal(size=(2, 3, 4, 3)), rng)

def test_relu_gradient():
    rng = np.random.default_rng(4)
    check_layer(ReLU(), rng.normal(size=(2, 4, 4, 3)), rng)

def test_loss_gradient():
    rng = np.random.default_rng(5)
    check_loss(np.array([1.0, 1.0]), rng) # model A, unweighted
    check_loss(np.array([0.3, 4.0]), rng) # model A, weighted
    check_loss(rng.uniform(0.2, 5.0, size=9), rng) # model B

def test_dice_gradient():
    rng = np.random.default_rng(13)
    for num_classes, classes in [(2, [1]), (9, list(range(9)))]:
        logits = rng.normal(size=(2, 5, 6, num_classes))
        y = rng.integers(0, num_classes, size=(2, 5, 6))
        valid = rng.random((2, 5, 6)) > 0.2
        loss, dlogits = soft_dice(logits, y, valid, classes)
        error = relative_error(dlogits, numerical_gradient(lambda: soft_dice(logits, y, valid, classes)[0], logits))
        assert error < TOL, f"Dice gradient off by {error:.2e}"
        assert np.all(dlogits[~valid] == 0), "pixels that aren't valid must get no gradient"
        weights = rng.uniform(0.2, 5.0, size=num_classes)
        loss, dlogits = combined_loss(logits, y, valid, weights, classes, 0.5, 0.5)
        error = relative_error(dlogits, numerical_gradient(lambda: combined_loss(logits, y, valid, weights, classes, 0.5, 0.5)[0], logits))
        assert error < TOL, f"combined loss gradient off by {error:.2e}"
    # a perfect prediction has Dice loss near 0
    y = rng.integers(0, 3, size=(1, 4, 4))
    perfect = 50.0 * np.eye(3)[y]
    assert soft_dice(perfect, y, np.ones(y.shape, dtype=bool), [0, 1, 2])[0] < 0.05

def test_boundary_loss_gradient():
    # cross-entropy, Dice and their sum with a different weight on every pixel, as the boundary-aware loss uses them
    rng = np.random.default_rng(18)
    for num_classes, classes in [(2, [1]), (9, list(range(9)))]:
        logits = rng.normal(size=(2, 5, 6, num_classes))
        y = rng.integers(0, num_classes, size=(2, 5, 6))
        valid = rng.random((2, 5, 6)) > 0.2
        pixel_weights = rng.uniform(0.1, 2.0, size=(2, 5, 6))
        class_weights = rng.uniform(0.2, 5.0, size=num_classes)
        for name, loss_of in [
            ('cross-entropy', lambda: weighted_pixel_ce(logits, y, valid, class_weights, pixel_weights)),
            ('Dice', lambda: soft_dice(logits, y, valid, classes, pixel_weights=pixel_weights)),
            ('combined', lambda: combined_loss(logits, y, valid, class_weights, classes, 0.5, 0.5, pixel_weights)),
        ]:
            loss, dlogits = loss_of()
            error = relative_error(dlogits, numerical_gradient(lambda: loss_of()[0], logits))
            assert error < TOL, f"boundary-weighted {name} gradient off by {error:.2e}"
            assert np.all(dlogits[~valid] == 0), "pixels that aren't valid must get no gradient, whatever their pixel weight"
        # all pixel weights 1 is the same as no pixel weights
        ones = np.ones(y.shape)
        plain = combined_loss(logits, y, valid, class_weights, classes, 0.5, 0.5)
        weighted = combined_loss(logits, y, valid, class_weights, classes, 0.5, 0.5, ones)
        assert np.isclose(plain[0], weighted[0]) and np.allclose(plain[1], weighted[1])

def test_edge_distance():
    # against the definition, worked out the slow way: steps to the nearest edge pixel when a step can go to any of the 8 neighbours
    rng = np.random.default_rng(19)
    labels = rng.integers(0, 3, size=(2, 6, 7)).repeat(3, axis=1).repeat(3, axis=2) # blocks of 3 x 3, so edges are lines
    labels[1] = 0
    labels[1, 8:12, 9:11] = 2 # a single small object, so most of tile 1 is far from any edge
    max_distance = 5
    distance = edge_distance(labels, max_distance)
    m, H, W = labels.shape
    for t in range(m):
        edge_pixels = []
        for i in range(H):
            for j in range(W):
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    if 0 <= i + di < H and 0 <= j + dj < W and labels[t, i + di, j + dj] != labels[t, i, j]:
                        edge_pixels.append((i, j))
                        break
        for i in range(H):
            for j in range(W):
                expected = max_distance
                for ei, ej in edge_pixels:
                    expected = min(expected, max(abs(i - ei), abs(j - ej)))
                assert distance[t, i, j] == expected, f"tile {t} pixel ({i}, {j}): {distance[t, i, j]}, expected {expected}"
    # a tile with one label has no edges at all, not even at the tile border
    assert np.all(edge_distance(np.zeros((1, 8, 8), dtype=int), 4) == 4)
    # the weights: edge pixels get edge_weight, far pixels nearly 1, and edge_weight 1 turns the weighting off
    weights = boundary_weights(labels, 0.3, 1.5)
    assert weights.dtype == np.float32
    assert np.allclose(weights[distance == 0], 0.3)
    assert np.all(weights[distance == max_distance] > 0.98)
    assert np.all(np.diff(np.sort(np.unique(weights))) > 0) and weights.min() >= 0.3 and weights.max() <= 1.0
    assert np.all(boundary_weights(labels, 1.0, 3.0) == 1.0)

def test_unet_gradient():
    # every weight of a small U-Net: conv, batch norm, ReLU, max pool, upsample and the skip connections
    rng = np.random.default_rng(14)
    model = to_float64(UNet(rng, 3, width=2, depth=2))
    X = rng.normal(size=(2, 8, 8, 3))
    y = rng.integers(0, 3, size=(2, 8, 8))
    valid = np.ones((2, 8, 8), dtype=bool)
    weights = np.array([0.5, 1.0, 2.0])

    def loss_of_model():
        return combined_loss(model.forward(X), y, valid, weights, [0, 1, 2], 0.5, 0.5)[0]

    def run_backward():
        loss, dlogits = combined_loss(model.forward(X), y, valid, weights, [0, 1, 2], 0.5, 0.5)
        model.backward(dlogits)

    check_model_weights(model, loss_of_model, run_backward)

def test_proto_episode_gradient():
    # the few-shot model B: gradients through the embeddings, their normalization, the prototypes and the support tiles
    rng = np.random.default_rng(15)
    backbone = to_float64(build_backbone('tiny', rng, 4, 3, 3, 0))
    model = ProtoNet(backbone, 3, 4, 5.0)
    X = rng.normal(size=(3, 6, 6, 3)) # 2 query tiles and 1 support tile
    y = rng.integers(0, 3, size=(3, 6, 6))
    y[2, :2] = 2 # make sure the support tile has every class
    y[2, 2:4] = 1
    y[2, 4:] = 0
    valid = rng.random((3, 6, 6)) > 0.1
    weights = np.array([0.5, 1.0, 2.0])

    def loss_fn(logits, y, valid, mask=None):
        return combined_loss(logits, y, valid, weights, [0, 1, 2], 0.5, 0.5)

    def loss_of_model():
        return episode_step(model, X, y, valid, 1, loss_fn)[0]

    check_model_weights(model, loss_of_model, loss_of_model)

def test_model_gradient():
    # every weight of a small network, through all layer types and the loss
    rng = np.random.default_rng(6)
    model = Sequential([Conv(rng, 3, 3, 2, dtype=np.float64), ReLU(), MaxPool(2, 2),
                        Conv(rng, 3, 2, 2, dtype=np.float64), ReLU(), Upsample(2),
                        Conv(rng, 1, 2, 3, dtype=np.float64)])
    X = rng.normal(size=(2, 4, 4, 3))
    y = rng.integers(0, 3, size=(2, 4, 4))
    valid = np.ones((2, 4, 4), dtype=bool)
    class_weights = np.array([0.5, 1.0, 2.0])
    loss, dlogits = weighted_pixel_ce(model.forward(X), y, valid, class_weights)
    model.backward(dlogits)
    analytic = {}
    for name, layer, key in model.param_names():
        analytic[name] = layer.grads[key].copy()

    def f():
        return weighted_pixel_ce(model.forward(X), y, valid, class_weights)[0]

    for name, layer, key in model.param_names():
        error = relative_error(analytic[name], numerical_gradient(f, layer.params[key]))
        assert error < TOL, f"weight {name} off by {error:.2e}"

# everything else

def test_class_weights():
    counts = np.array([900, 90, 10])
    weights = class_weights_from_counts(counts, 0.5)
    assert weights[0] < weights[1] < weights[2]
    assert abs(float((weights * counts).sum() / counts.sum()) - 1) < 1e-6 # average weight over training pixels is 1
    assert np.allclose(class_weights_from_counts(counts, 0.0), 1.0)

def test_macro_f1():
    y = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3])
    pred = np.array([0, 0, 0, 1, 1, 1, 2, 0, 0])
    valid = np.ones(9, dtype=bool)
    confusion = confusion_matrix(pred, y, valid, 5) # class 4 is never true, so it has no F1; class 3 is true but never found: F1 0
    assert confusion[0, 1] == 1 and confusion[2, 0] == 1
    f1_per_class = [2*3 / (2*3 + 1 + 2), 2*2 / (2*2 + 1 + 0), 2*1 / (2*1 + 0 + 1), 0.0]
    assert abs(macro_f1(confusion) - np.mean(f1_per_class)) < 1e-12
    assert abs(macro_f1(confusion, skip_background=True) - np.mean(f1_per_class[1:])) < 1e-12 # the baseline's headline metric
    pred[0] = 4 # predicting a class that never occurs costs background's precision, but class 4 still isn't averaged in
    confusion = confusion_matrix(pred, y, valid, 5)
    f1_per_class[0] = 2*2 / (2*2 + 1 + 3)
    assert abs(macro_f1(confusion) - np.mean(f1_per_class)) < 1e-12
    valid[3] = False # the pixel predicted 1 but truly 0 no longer counts
    assert confusion_matrix(pred, y, valid, 5)[0, 1] == 0

def test_binary_scores():
    # trash vs background: trash called the wrong trash class still counts as found
    confusion = np.array([[90, 5, 5],
                          [10, 20, 10],
                          [0, 0, 0]])
    scores = binary_scores(confusion)
    tp, fp, fn = 30, 10, 10
    assert abs(scores['precision'] - tp / (tp + fp)) < 1e-12 and abs(scores['recall'] - tp / (tp + fn)) < 1e-12
    assert abs(scores['f1'] - 2*tp / (2*tp + fp + fn)) < 1e-12

def test_learning_rate_and_clipping():
    assert abs(learning_rate(1.0, 0.0, 0.1) - 0.1) < 1e-12 # warmup starts at 10%
    assert abs(learning_rate(1.0, 0.1, 0.1) - 1.0) < 1e-12 # peak right after warmup
    assert abs(learning_rate(1.0, 1.0, 0.1) - 0.01) < 1e-12 # ends at 1%
    assert learning_rate(1.0, 0.3, 0.1) > learning_rate(1.0, 0.6, 0.1) # decays
    rng = np.random.default_rng(16)
    model = Sequential([Conv(rng, 3, 3, 4)])
    model.layers[0].grads = {'W': np.full((3, 3, 3, 4), 3.0, dtype=np.float32), 'b': np.zeros((1, 1, 1, 4), dtype=np.float32)}
    norm = clip_gradients(model, 1.0)
    assert abs(norm - 3.0 * np.sqrt(3*3*3*4)) < 1e-3
    assert abs(np.sqrt((model.layers[0].grads['W'] ** 2).sum()) - 1.0) < 1e-5

def test_random_orientation_keeps_pixels_aligned():
    rng = np.random.default_rng(7)
    mask_tile = rng.integers(0, 11, size=(8, 8)).astype(np.uint8)
    rgb = np.stack([mask_tile, mask_tile, mask_tile], axis=-1) # image that equals the mask, so any misalignment shows
    valid = mask_tile != 3
    seen = set()
    for _ in range(100):
        rgb_out, mask_out, valid_out = random_orientation(rgb, mask_tile, valid, rng)
        assert np.array_equal(rgb_out[..., 0], mask_out)
        assert np.array_equal(valid_out, mask_out != 3)
        seen.add(mask_out.tobytes())
    assert len(seen) == 8, f"expected all 8 orientations, saw {len(seen)}"
    colored = random_color(rgb, valid, rng)
    assert colored.shape == rgb.shape and colored.min() >= 0 and colored.max() <= 255

def test_make_labels():
    splits = fake_splits()
    mask = np.array([[0, 1, 9, 10]])
    valid = np.array([[True, True, True, True]])
    y, v = make_labels(mask, valid, 'a', splits)
    assert y.tolist() == [[0, 1, 1, 0]] and v.tolist() == [[True, True, True, True]] # tire is background and counts
    y, v = make_labels(mask, valid, 'b', splits)
    assert y[0, 1] == 0 and y[0, 2] == 8 and v.tolist() == [[False, True, True, False]] # only foreground counts for B, so tire doesn't
    y, v = make_labels(mask, valid, 'pipeline', splits)
    assert y.tolist() == [[0, 1, 9, 0]] and v.tolist() == [[True, True, True, True]] # tire is background here too
    for task in ['a', 'b', 'pipeline']: # scoring follows the baseline: tire pixels don't count at all
        y, v = make_labels(mask, valid, task, splits, score=True)
        assert not v[0, 3]
    valid[0, 1] = False # nodata never counts, for any task
    for task in ['a', 'b', 'pipeline']:
        y, v = make_labels(mask, valid, task, splits)
        assert not v[0, 1]

def test_float32_stays_float32():
    rng = np.random.default_rng(8)
    weights = class_weights_from_counts(np.arange(1, 10), 0.5)
    for arch in ['baseline', 'unet']:
        config = {'arch': arch, 'num_classes': 9, 'width': 4, 'kernel': 3, 'depth': 2}
        model = build_model(config, rng)
        X = rng.normal(size=(2, 16, 16, 3)).astype(np.float32)
        y = rng.integers(0, 9, size=(2, 16, 16))
        valid = np.ones((2, 16, 16), dtype=bool)
        logits = model.forward(X)
        assert logits.shape == (2, 16, 16, 9) and logits.dtype == np.float32
        loss, dlogits = combined_loss(logits, y, valid, weights, list(range(9)), 0.5, 0.5)
        assert dlogits.dtype == np.float32
        model.backward(dlogits)
        clip_gradients(model, 1.0)
        Adam(model, lr=1e-3, weight_decay=1e-4).step()
        for name, layer, key in model.param_names():
            assert layer.params[key].dtype == np.float32 and layer.grads[key].dtype == np.float32, f"{arch} {name}"
        for name, layer, key in model.buffer_names():
            assert layer.buffers[key].dtype == np.float32, f"{arch} {name}"

def test_state_dict_round_trip():
    # a checkpoint must bring back the weights, batch norm's running averages and the few-shot prototypes
    rng = np.random.default_rng(17)
    config = {'arch': 'unet', 'num_classes': 9, 'width': 4, 'kernel': 3, 'depth': 2, 'head': 'proto', 'embed_dim': 6, 'proto_scale': 10.0}
    model = build_model(config, rng)
    X = rng.normal(size=(2, 8, 8, 3)).astype(np.float32)
    model.backbone.forward(X) # moves the running averages away from their starting values
    model.prototypes[...] = rng.normal(size=model.prototypes.shape)
    model.set_training(False)
    expected = model.forward(X)
    copy = build_model(config, np.random.default_rng(99))
    copy.load_state_dict(model.state_dict())
    copy.set_training(False)
    assert np.allclose(copy.forward(X), expected)

def test_overfit_one_batch():
    # blocky fake labels the tiny model can represent; the loss has to drop a lot, or the training step is wired wrong
    rng = np.random.default_rng(9)
    y = rng.integers(0, 4, size=(4, 8, 8)).repeat(2, axis=1).repeat(2, axis=2)
    colors = rng.normal(size=(4, 3))
    X = (colors[y] + 0.1 * rng.normal(size=(4, 16, 16, 3))).astype(np.float32)
    valid = rng.random(y.shape) > 0.1
    model = build_backbone('tiny', rng, 4, 8, 3, 0)
    optimizer = Adam(model, lr=1e-2)
    class_weights = np.ones(4, dtype=np.float32)
    losses = []
    for _ in range(150):
        loss, dlogits = weighted_pixel_ce(model.forward(X), y, valid, class_weights)
        model.backward(dlogits)
        optimizer.step()
        losses.append(loss)
    assert losses[-1] < 0.3 * losses[0], f"did not overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"

def test_overfit_one_batch_unet_and_proto():
    # the same for the U-Net with the training loss, and for the few-shot model with episode steps
    rng = np.random.default_rng(10)
    y = rng.integers(0, 4, size=(4, 4, 4)).repeat(4, axis=1).repeat(4, axis=2)
    colors = rng.normal(size=(4, 3))
    X = (colors[y] + 0.1 * rng.normal(size=(4, 16, 16, 3))).astype(np.float32)
    valid = np.ones(y.shape, dtype=bool)
    weights = np.ones(4, dtype=np.float32)

    def loss_fn(logits, y, valid, mask=None):
        return combined_loss(logits, y, valid, weights, [0, 1, 2, 3], 0.5, 0.5)

    model = UNet(rng, 4, width=4, depth=2)
    optimizer = Adam(model, lr=1e-2)
    losses = []
    for _ in range(80):
        loss, dlogits = loss_fn(model.forward(X), y, valid)
        model.backward(dlogits)
        optimizer.step()
        losses.append(loss)
    assert losses[-1] < 0.3 * losses[0], f"U-Net did not overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"

    model = ProtoNet(UNet(rng, 8, width=4, depth=2), 4, 8, 10.0)
    optimizer = Adam(model, lr=1e-2)
    losses = []
    for _ in range(80):
        loss, logits = episode_step(model, X, y, valid, 2, loss_fn) # the last 2 tiles are the support set
        optimizer.step()
        losses.append(loss)
    assert losses[-1] < 0.3 * losses[0], f"few-shot model did not overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"

if __name__ == '__main__':
    tests = []
    for name in sorted(globals()):
        if name.startswith('test_'):
            tests.append(name)
    for name in tests:
        globals()[name]()
        print(f"ok  {name}")
    print(f"all {len(tests)} tests passed")
