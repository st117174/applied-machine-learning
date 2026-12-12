"""Supervised updates of the last two Bonsai blocks, including attention."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask

RANK = 24


class Projection(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        outputs, packed = base.weight.shape
        self.a = mx.random.normal((packed * 16, RANK)) * 0.01
        self.b = mx.zeros((RANK, outputs))

    def __call__(self, x):
        u = (x @ self.a.astype(x.dtype)) @ self.b.astype(x.dtype)
        return self.base(x) + u.astype(x.dtype)


def attach(engine, path=None):
    """The two sides of each update are stored as float32. Leave the pack frozen."""
    layers = engine.model.layers
    for target, names in [
        (layers[-2].mlp, "gate up down"),
        (layers[-1].mlp, "gate up down"),
        (layers[-1].self_attn, "q k v o"),
    ]:
        for name in names.split():
            key = name + "_proj"
            setattr(target, key, Projection(getattr(target, key)))
    params = dict(tree_flatten(engine.model.trainable_parameters()))
    assert len(params) == 20
    if path is not None:
        w = mx.load(str(path))
        assert w.keys() == params.keys()
        assert all(w[k].shape == v.shape for k, v in params.items())
        engine.model.load_weights(list(w.items()), strict=False)
    mx.eval(engine.model.parameters())
    return sum(v.size for v in params.values())


def front(model, tokens):
    """Stop after the frozen recurrent sublayer of block 23."""
    x = model.embed_tokens(tokens)
    causal = create_attention_mask(x, None)
    for layer in model.layers[:-2]:
        x = layer(x, mask=None if layer.is_linear else causal)
    pre = model.layers[-2]
    return x + pre.linear_attn(pre.input_layernorm(x))


def back(model, x):
    pre = model.layers[-2]
    h = x + pre.mlp(pre.post_attention_layernorm(x))
    return model.norm(model.layers[-1](h, mask=create_attention_mask(h, None)))


def loss(model, x, row, pos, label, factor, weight=None):
    h = back(model.model, x)[row, pos]
    logits = model.model.embed_tokens.as_linear(h) if weight is None else h @ weight.T
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), label)
    return (ce * factor).sum() / factor.sum()
