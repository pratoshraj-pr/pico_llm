import torch as t

from pico_llm.model import LLM, LayerNorm, Softmax


def tiny_llm(vocab=11, seq_len=12):
    return LLM(N=2, d_model=16, vocab_size=vocab, seq_len=seq_len, n_heads=4, d_ff=32)


def test_output_shape():
    model = tiny_llm()
    x = t.randint(0, 11, (3, 12))
    assert model(x).shape == (3, 12, 11)


def test_causal():
    """Changing token j must not change the logits at positions before j."""
    model = tiny_llm().eval()
    x = t.randint(0, 11, (2, 12))
    x2 = x.clone()
    j = 7
    x2[:, j] = (x2[:, j] + 1) % 11
    with t.no_grad():
        a, b = model(x), model(x2)
    assert t.allclose(a[:, :j], b[:, :j], atol=1e-6)
    assert not t.allclose(a[:, j:], b[:, j:])


def test_dropout():
    """Identity in eval mode; in train mode it zeros about p of the inputs and keeps the mean."""
    from pico_llm.model import Dropout

    d = Dropout(0.25)
    x = t.ones(100_000)
    assert t.equal(d.eval()(x), x)
    y = d.train()(x)
    assert abs((y == 0).float().mean().item() - 0.25) < 0.01
    assert abs(y.mean().item() - 1.0) < 0.02

    model = LLM(N=2, d_model=16, vocab_size=11, seq_len=12, n_heads=4, d_ff=32, dropout=0.5)
    x = t.randint(0, 11, (2, 12))
    with t.no_grad():
        assert t.equal(model.eval()(x), model(x))
        assert not t.equal(model.train()(x), model(x))


def test_softmax_and_layernorm_match_torch():
    x = t.randn(4, 5, 8)
    assert t.allclose(Softmax()(x, dim=-1), x.softmax(-1), atol=1e-6)
    ln = LayerNorm(8, eps=0.0)
    ref = t.nn.functional.layer_norm(x, (8,), eps=0.0)
    assert t.allclose(ln(x), ref, atol=1e-5)
