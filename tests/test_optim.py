import math

import torch as t

from pico_llm.optim import AdamW, clip_gradient, cosine_annealing


def test_adamw_matches_torch():
    w0 = t.randn(5, 4, dtype=t.float64)
    ours, ref = t.nn.Parameter(w0.clone()), t.nn.Parameter(w0.clone())
    opt_ours = AdamW([ours], lr=1e-2, beta=0.9, gamma=0.98, lamda=0.1, eps=1e-8)
    opt_ref = t.optim.AdamW([ref], lr=1e-2, betas=(0.9, 0.98), weight_decay=0.1, eps=1e-8)
    for _ in range(5):
        g = t.randn_like(w0)
        ours.grad, ref.grad = g.clone(), g.clone()
        opt_ours.step()
        opt_ref.step()
    assert t.allclose(ours, ref, atol=1e-10)


def test_cosine_schedule():
    kw = dict(lr_max=1.0, lr_min=0.1, wup_step=10, max_step=110)
    assert cosine_annealing(0, **kw) == 0
    assert math.isclose(cosine_annealing(5, **kw), 0.5)
    assert math.isclose(cosine_annealing(10, **kw), 1.0)
    assert math.isclose(cosine_annealing(60, **kw), 0.55)
    assert math.isclose(cosine_annealing(110, **kw), 0.1)
    assert cosine_annealing(500, **kw) == 0.1


def test_clip_gradient():
    a, b = t.nn.Parameter(t.zeros(3)), t.nn.Parameter(t.zeros(4))
    a.grad, b.grad = t.full((3,), 3.0), t.full((4,), 4.0)
    clip_gradient([a, b], max_norm=1.0)
    total = t.sqrt(a.grad.pow(2).sum() + b.grad.pow(2).sum())
    assert math.isclose(total.item(), 1.0, rel_tol=1e-4)
    a.grad = t.full((3,), 0.1)
    b.grad = t.zeros(4)
    clip_gradient([a, b], max_norm=1.0)
    assert t.equal(a.grad, t.full((3,), 0.1))  # under the limit: unchanged
