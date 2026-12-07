"""AdamW, parameter groups, LR schedule and gradient clipping."""

import math

import torch as t


def cosine_annealing(step, lr_max, lr_min, wup_step, max_step):
    """Linear warmup from 0 to lr_max over wup_step steps, cosine decay to lr_min at max_step, then flat."""
    lr = (step/wup_step) * lr_max
    if step >= wup_step and step <= max_step:
        lr = lr_min + 0.5 * (1 + math.cos(((step - wup_step)/(max_step - wup_step)) * math.pi)) * (lr_max - lr_min)
    elif step > max_step:
        lr = lr_min
    return lr


def clip_gradient(params, max_norm, eps=1e-6):
    """Scale all grads in place so their total L2 norm is at most max_norm."""
    grads = [param.grad for param in params]
    n = t.sqrt(sum((g.detach() ** 2).sum() for g in grads))
    if n > max_norm:
        clip = max_norm/(n + eps)
        with t.no_grad():
            for g in grads:
                g.mul_(clip)
    return params


class AdamW(t.optim.Optimizer):
    """AdamW with in-place ops to prevent additional tensor mem at each step.
    beta / gamma are the usual beta1 / beta2, lamda is the weight decay."""

    def __init__(self, params, lr=1e-3, beta=0.9, gamma=0.999, lamda=0.01, eps=1e-8):
        assert lr > 0
        assert 0 <= beta < 1 and 0 <= gamma < 1
        assert eps > 0 or lamda > 0
        super().__init__(params, dict(lr=lr, beta=beta, gamma=gamma, lamda=lamda, eps=eps))

    @t.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with t.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, beta, gamma = group["lr"], group["beta"], group["gamma"]
            lamda, eps = group["lamda"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = t.zeros_like(p)
                    state["v"] = t.zeros_like(p)
                m, v = state["m"], state["v"]
                state["step"] += 1
                k = state["step"]

                m.mul_(beta).add_(p.grad, alpha=1 - beta)
                v.mul_(gamma).addcmul_(p.grad, p.grad, value=1 - gamma)
                m_hat = m / (1 - beta ** k)
                v_hat = v / (1 - gamma ** k)

                p.mul_(1 - lr * lamda)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss


def param_groups(model, weight_decay):
    """Weight decay only on matrices (Linear / attention / embedding weights).
    1-D params (LayerNorm gain `std` and shift `mn`, biases) get no decay: shrinking a gain toward 0
    or a shift/bias toward 0 is not regularization, it just fights the normalization."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "lamda": weight_decay},
        {"params": no_decay, "lamda": 0.0},
    ]
