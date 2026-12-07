import torch as t
import torch.nn.functional as F

from pico_llm.losses import llm_cross_entropy


def test_matches_torch_cross_entropy():
    logits = t.randn(3, 7, 13) * 5
    y = t.randint(0, 13, (3, 7))
    ref = F.cross_entropy(logits.reshape(-1, 13), y.reshape(-1))
    assert t.allclose(llm_cross_entropy(logits, y), ref, atol=1e-5)
