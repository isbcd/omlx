"""LoRA adapters: PEFT and mlx formats, refusals, compatibility and merging."""

import json
import logging

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omlx.cache.paged_ssd_cache import numerics_revision_for_model  # noqa: E402
from omlx.lora_adapters import (  # noqa: E402
    AdapterError,
    InklingLoRASegment,
    LoRALinear,
    MultiLoRALinear,
    _encode,
    _merge_kind,
    _weight_values,
    adapter_info,
    apply_adapter,
    apply_adapter_set,
    compatibility_problem,
    set_adapter,
)
from omlx.patches.inkling2.model import Inkling2Attention, TextArgs  # noqa: E402

DIMS, HIDDEN, RANK = 64, 128, 4


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(DIMS, DIMS, bias=False)


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.QuantizedLinear(HIDDEN, DIMS, bias=False)
        self.gate = nn.Linear(DIMS, 8, bias=False)  # A MoE router


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()
        self.mlp = _MLP()


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_Layer(), _Layer()]


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()
        self.set_dtype(mx.bfloat16)

    @property
    def layers(self):
        return self.model.layers


def _factors():
    mx.random.seed(0)
    return {
        "layers.1.self_attn.q_proj": (
            mx.random.normal((RANK, DIMS)) * 0.1,
            mx.random.normal((DIMS, RANK)) * 0.1,
        ),
        "layers.0.mlp.down_proj": (
            mx.random.normal((RANK, HIDDEN)) * 0.1,
            mx.random.normal((DIMS, RANK)) * 0.1,
        ),
    }


def _write(path, fmt, factors, **config):
    """Write factors given as PEFT [r, in] / [out, r] in the requested format."""
    path.mkdir()
    if fmt == "peft":
        tensors = {}
        for name, (a, b) in factors.items():
            key = f"base_model.model.model.{name}"
            tensors[f"{key}.lora_A.weight"] = a
            tensors[f"{key}.lora_B.weight"] = b
        weights = "adapter_model.safetensors"
        config = {"peft_type": "LORA", "r": RANK, "lora_alpha": 8, **config}
    else:
        tensors = {}
        for name, (a, b) in factors.items():
            tensors[f"model.{name}.lora_a"] = a.T
            tensors[f"model.{name}.lora_b"] = b.T
        weights = "adapters.safetensors"
        params = {"rank": RANK, "scale": 0.5, "dropout": 0.0}
        config = {"fine_tune_type": "lora", "lora_parameters": params, **config}
    (path / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / weights), tensors)
    return path


def _rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_adapter_adds_the_scaled_update(tmp_path, fmt):
    # PEFT: alpha / r = 2, and alpha_pattern gives down_proj 4 / r = 1.
    factors = _factors()
    path = _write(tmp_path / "a", fmt, factors, alpha_pattern={"down_proj": 4})
    scales = {"peft": (2.0, 1.0), "mlx": (0.5, 0.5)}[fmt]
    model = _Model()
    q = model.layers[1].self_attn.q_proj
    down = model.layers[0].mlp.down_proj
    x = mx.random.normal((1, 3, DIMS)).astype(mx.bfloat16)
    h = mx.random.normal((1, 3, HIDDEN)).astype(mx.bfloat16)
    (qa, qb), (da, db) = factors.values()
    want_q = q(x) + scales[0] * (x @ qa.T) @ qb.T
    want_down = down(h) + scales[1] * (h @ da.T) @ db.T

    assert apply_adapter(model, path) == 2
    assert isinstance(model.layers[1].self_attn.q_proj, LoRALinear)
    assert model.layers[1].self_attn.q_proj.lora_a.dtype == mx.bfloat16
    assert _rel(model.layers[1].self_attn.q_proj(x), want_q) < 0.02
    assert _rel(model.layers[0].mlp.down_proj(h), want_down) < 0.02
    # The SSD cache must not reuse KV computed without this adapter.
    assert numerics_revision_for_model(model).startswith("lora-")


def test_adapter_set_switches_adapters_and_leaves_out_a_refused_one(tmp_path):
    factors = _factors()
    (qa, qb), (da, db) = factors.values()
    one = str(_write(tmp_path / "one", "peft", factors))
    q_only = {"layers.1.self_attn.q_proj": (-qa, qb)}
    two = str(_write(tmp_path / "two", "peft", q_only))
    bad = _write(tmp_path / "bad", "peft", factors) / "adapter_model.safetensors"
    bad.write_bytes(bad.read_bytes()[:-8])
    bad = str(bad.parent)
    model = _Model()
    x = mx.random.normal((1, 3, DIMS)).astype(mx.bfloat16)
    h = mx.random.normal((1, 3, HIDDEN)).astype(mx.bfloat16)
    q_plain = model.layers[1].self_attn.q_proj(x)
    down_plain = model.layers[0].mlp.down_proj(h)

    wrappers, errors = apply_adapter_set(model, [None, bad, one, two])
    assert list(errors) == [bad] and "Cannot read" in errors[bad]
    q, down = model.layers[1].self_attn.q_proj, model.layers[0].mlp.down_proj
    assert isinstance(q, MultiLoRALinear) and set(q.adapters) == {one, two}
    revision = numerics_revision_for_model(model)
    assert revision.startswith("lora-")
    for adapter, q_scale, down_scale in ((one, 2, 2), (two, -2, 0), (None, 0, 0)):
        set_adapter(wrappers, adapter)
        assert _rel(q(x), q_plain + q_scale * (x @ qa.T) @ qb.T) < 0.02
        assert _rel(down(h), down_plain + down_scale * (h @ da.T) @ db.T) < 0.02
        assert numerics_revision_for_model(model) == revision
    with pytest.raises(AdapterError, match="not loaded"):
        set_adapter(wrappers, bad)


def test_refused_adapter_leaves_the_model_unchanged(tmp_path):
    factors = _factors()
    a, b = factors["layers.0.mlp.down_proj"]
    factors["layers.0.mlp.down_proj"] = (a[:, :96], b)
    model = _Model()

    with pytest.raises(AdapterError, match=r"layers.0.mlp.down_proj is 128 -> 64"):
        apply_adapter(model, _write(tmp_path / "a", "peft", factors))
    # Decode paths read router weights directly, so a wrapper would break them.
    router = {"layers.0.mlp.gate": (a[:, :DIMS], b[:8])}
    with pytest.raises(AdapterError, match="MoE router"):
        apply_adapter(model, _write(tmp_path / "b", "peft", router))
    assert isinstance(model.layers[1].self_attn.q_proj, nn.Linear)
    assert numerics_revision_for_model(model) is None


def test_adapter_info_and_compatibility(tmp_path):
    info = adapter_info(
        _write(tmp_path / "a", "peft", _factors(), base_model_name_or_path="org/base")
    )
    assert (info.format, info.base_model, info.rank, info.num_layers) == (
        "peft",
        "org/base",
        RANK,
        2,
    )
    assert info.targets == ("down_proj", "q_proj")
    assert info.resident_bytes == 2 * RANK * (2 * DIMS + HIDDEN + DIMS)
    assert info.problem is None
    assert (
        compatibility_problem(info, {"num_hidden_layers": 2, "hidden_size": DIMS})
        is None
    )
    assert "has 1" in compatibility_problem(
        info, {"text_config": {"num_hidden_layers": 1, "hidden_size": DIMS}}
    )
    assert "width 32" in compatibility_problem(
        info, {"num_hidden_layers": 2, "hidden_size": 32}
    )
    assert "does not describe" in compatibility_problem(info, {})
    # A malformed header is a problem to show, not an error for the listing.
    header = b'["not", "a", "dict"]'
    (tmp_path / "a" / "adapter_model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header
    )
    assert "malformed" in adapter_info(tmp_path / "a").problem


@pytest.mark.parametrize(
    "config, extra, problem",
    [
        ({"use_dora": True}, None, "DoRA"),
        ({"modules_to_save": ["lm_head"]}, None, "modules_to_save"),
        ({"init_lora_weights": "pissa_niter_4"}, None, "residual base"),
        ({"loftq_config": {"loftq_bits": 4}}, None, "LoftQ"),
        ({}, "embed_tokens", "decoder layers"),
        ({}, "visual.layers.0.qkv", "decoder layers"),
    ],
)
def test_unsupported_adapters_report_why(tmp_path, config, extra, problem):
    factors = _factors()
    if extra:
        factors = {extra: factors["layers.1.self_attn.q_proj"]}
    info = adapter_info(_write(tmp_path / "a", "peft", factors, **config))
    assert problem in info.problem
    with pytest.raises(AdapterError):
        apply_adapter(_Model(), tmp_path / "a")


def test_lm_head_adapters_apply_only_to_qwen4(tmp_path):
    a = mx.random.normal((RANK, DIMS)) * 0.1
    b = mx.random.normal((HIDDEN, RANK)) * 0.1
    tmp_path.joinpath("adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": RANK, "lora_alpha": 8})
    )
    mx.save_safetensors(
        str(tmp_path / "adapter_model.safetensors"),
        {
            "base_model.model.lm_head.lora_A.weight": a,
            "base_model.model.lm_head.lora_B.weight": b,
        },
    )
    info = adapter_info(tmp_path)
    config = {"model_type": "qwen4_moe", "num_hidden_layers": 2, "hidden_size": DIMS}
    model = _Model()
    model.lm_head = nn.Linear(DIMS, HIDDEN, bias=False)
    x = mx.random.normal((1, 3, DIMS))
    want = model.lm_head(x) + 2.0 * (x @ a.T) @ b.T

    assert compatibility_problem(info, config) is None
    tied = {**config, "tie_word_embeddings": True}
    assert "embeddings" in compatibility_problem(info, tied)
    assert "LM head" in compatibility_problem(info, {**config, "model_type": "llama"})
    with pytest.raises(AdapterError, match="LM head"):
        apply_adapter(model, tmp_path)
    model.model_type = "qwen4_moe_text"
    assert apply_adapter(model, tmp_path) == 1
    assert _rel(model.lm_head(x), want) < 0.02
    assert numerics_revision_for_model(model) is None


def _quantized(weight, mode, bits, group):
    """A projection holding mx.quantize's codes for weight [out, in]."""
    out_dims, in_dims = weight.shape
    layer = nn.QuantizedLinear(
        in_dims, out_dims, bias=False, group_size=group, bits=bits, mode=mode
    )
    parts = mx.quantize(weight, group_size=group, bits=bits, mode=mode)
    layer.weight, layer.scales = parts[0], parts[1]
    if len(parts) == 3:
        layer.biases = parts[2]
    return layer


@pytest.mark.parametrize(
    "mode, bits, group",
    [
        ("affine", 2, 32),
        ("affine", 4, 64),
        ("affine", 8, 64),
        ("affine", 8, 128),
        ("mxfp8", 8, 32),
    ],
)
def test_merge_encoder_gives_back_the_stored_codes(mode, bits, group):
    # A merge re-encodes every value, so values the update leaves alone must
    # come back as the codes they were stored with.
    mx.random.seed(0)
    weight = (mx.random.normal((32, 256)) * 0.05).astype(mx.bfloat16)
    layer = _quantized(weight, mode, bits, group)
    kind, reason = _merge_kind(layer)
    assert reason is None
    codes, clipped = _encode(_weight_values(layer), layer, kind)
    assert mx.array_equal(codes, layer.weight).item()
    assert clipped.item() == 0


def _update(a, b, scale, dtype):
    """B @ A as apply_adapter forms it: both factors cast to the activation dtype."""
    a = a.astype(dtype).astype(mx.float32)
    b = (b.T * scale).astype(dtype).astype(mx.float32)
    return b.T @ a


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_merge_folds_the_update_into_the_weights(tmp_path, fmt):
    factors = _factors()
    path = _write(tmp_path / "a", fmt, factors, alpha_pattern={"down_proj": 4})
    scales = {"peft": (2.0, 1.0), "mlx": (0.5, 0.5)}[fmt]
    model = _Model()
    q = model.layers[1].self_attn.q_proj
    down = model.layers[0].mlp.down_proj
    (qa, qb), (da, db) = factors.values()
    want_q = q.weight.astype(mx.float32) + _update(qa, qb, scales[0], mx.bfloat16)
    want_q = want_q.astype(mx.bfloat16)
    # The nearest value on down_proj's own grid: its scales and biases stay.
    step = down.scales.astype(mx.float32)[..., None]
    zero = down.biases.astype(mx.float32)[..., None]
    target = _weight_values(down) + _update(da, db, scales[1], mx.bfloat16)
    target = target.reshape(DIMS, -1, down.group_size)
    codes = mx.clip(mx.round((target - zero) / step), 0, 2**down.bits - 1)
    want_down = (codes * step + zero).reshape(DIMS, HIDDEN)
    stored = (down.weight, down.scales, down.biases)

    assert apply_adapter(model, path, merge=True) == 2
    merged_q = model.layers[1].self_attn.q_proj
    merged_down = model.layers[0].mlp.down_proj
    # Same module types: decode paths that only accept them stay on.
    assert type(merged_q) is nn.Linear and type(merged_down) is nn.QuantizedLinear
    assert mx.array_equal(merged_q.weight, want_q).item()
    assert not mx.array_equal(merged_down.weight, stored[0]).item()
    assert mx.array_equal(merged_down.scales, stored[1]).item()
    assert mx.array_equal(merged_down.biases, stored[2]).item()
    # MLX's dequantize rounds code * scale + bias a hair differently; a wrong
    # code would be off by a whole step. (Affine scales can be negative.)
    off = mx.abs(_weight_values(merged_down) - want_down).reshape(target.shape)
    assert (off <= mx.abs(step) / 1000).all().item()

    # The SSD cache must keep KV from merged and wrapped weights apart.
    wrapped = _Model()
    apply_adapter(wrapped, path)
    assert numerics_revision_for_model(model).endswith("-merged")
    assert numerics_revision_for_model(model) != numerics_revision_for_model(wrapped)


def test_merge_wraps_formats_it_cannot_encode(tmp_path, caplog):
    model = _Model()
    model.layers[0].mlp.down_proj = nn.QuantizedLinear(HIDDEN, DIMS, bias=False, bits=3)
    path = _write(tmp_path / "a", "peft", _factors())

    with caplog.at_level(logging.INFO, logger="omlx.lora_adapters"):
        assert apply_adapter(model, path, merge=True) == 2
    assert type(model.layers[1].self_attn.q_proj) is nn.Linear
    assert isinstance(model.layers[0].mlp.down_proj, LoRALinear)
    assert "merged 1 of 2" in caplog.text
    assert "no encoder for mode affine with 3 bits" in caplog.text


def test_merge_wraps_projections_with_an_output_scale(tmp_path, caplog):
    # ModelOpt Qwen3.8 layers scale x @ W.T per output channel, so a change to
    # W alone would not give the adapter's update.
    from omlx.patches.qwen38_modelopt_mixed import ScaledQuantizedLinear

    model = _Model()
    down = ScaledQuantizedLinear.from_linear(
        nn.Linear(HIDDEN, DIMS, bias=False), "scaled_mxfp8_channel"
    )
    weight = mx.random.normal((DIMS, HIDDEN)) * 0.05
    down.weight, down.scales = mx.quantize(
        weight, group_size=32, bits=8, mode="mxfp8"
    )[:2]
    down.global_scale = mx.full((DIMS,), 0.01)
    model.layers[0].mlp.down_proj = down
    path = _write(tmp_path / "a", "peft", _factors())

    with caplog.at_level(logging.INFO, logger="omlx.lora_adapters"):
        assert apply_adapter(model, path, merge=True) == 2
    assert type(model.layers[1].self_attn.q_proj) is nn.Linear
    assert isinstance(model.layers[0].mlp.down_proj, LoRALinear)
    assert "ScaledQuantizedLinear is not a plain projection" in caplog.text


def test_merge_wraps_projections_replaced_after_load(tmp_path, caplog):
    # The VLM engine's Qwen3.5 4-bit repack swaps such modules for new ones,
    # which would take the merged SSD cache signature with them.
    path = _write(tmp_path / "a", "peft", _factors())
    model = _Model()

    with caplog.at_level(logging.INFO, logger="omlx.lora_adapters"):
        assert (
            apply_adapter(model, path, True, lambda m: type(m) is nn.QuantizedLinear)
            == 2
        )
    assert type(model.layers[1].self_attn.q_proj) is nn.Linear
    assert isinstance(model.layers[0].mlp.down_proj, LoRALinear)
    assert "the engine replaces it after load" in caplog.text
    revision = numerics_revision_for_model(model)
    assert "-merged" in revision and revision.count("lora-") == 2

    # Engines that replace nothing pass no predicate, and the target merges.
    plain = _Model()
    assert apply_adapter(plain, path, merge=True) == 2
    assert type(plain.layers[0].mlp.down_proj) is nn.QuantizedLinear


def test_merge_folds_into_deepseek_quantized_projections(tmp_path):
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    model = _Model()
    weight = mx.random.normal((DIMS, HIDDEN)) * 0.05
    codes, scales = mx.quantize(weight, group_size=32, bits=8, mode="mxfp8")[:2]
    model.layers[0].mlp.down_proj = QuantizedProjection(codes, scales, 8, "mxfp8")
    path = _write(tmp_path / "a", "peft", _factors())

    assert apply_adapter(model, path, merge=True) == 2
    down = model.layers[0].mlp.down_proj
    assert type(down) is QuantizedProjection
    assert not mx.array_equal(down.weight, codes).item()
    assert mx.array_equal(down.scales, scales).item()
    assert numerics_revision_for_model(model).endswith("-merged")


def test_merge_wraps_subclasses_of_plain_projections(tmp_path, caplog):
    class _PrefillLinear(nn.QuantizedLinear):
        pass

    model = _Model()
    model.layers[0].mlp.down_proj = _PrefillLinear(HIDDEN, DIMS, bias=False)
    path = _write(tmp_path / "a", "peft", _factors())

    with caplog.at_level(logging.INFO, logger="omlx.lora_adapters"):
        assert apply_adapter(model, path, merge=True) == 2
    assert isinstance(model.layers[0].mlp.down_proj, LoRALinear)
    assert "_PrefillLinear is not a plain projection" in caplog.text


def test_merged_lm_head_keeps_the_base_cache(tmp_path):
    a = mx.random.normal((RANK, DIMS)) * 0.1
    b = mx.random.normal((HIDDEN, RANK)) * 0.1
    tmp_path.joinpath("adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": RANK, "lora_alpha": 8})
    )
    mx.save_safetensors(
        str(tmp_path / "adapter_model.safetensors"),
        {
            "base_model.model.lm_head.lora_A.weight": a,
            "base_model.model.lm_head.lora_B.weight": b,
        },
    )
    model = _Model()
    model.model_type = "qwen4_moe_text"
    model.lm_head = nn.Linear(DIMS, HIDDEN, bias=False)
    x = mx.random.normal((1, 3, DIMS))
    want = model.lm_head(x) + 2.0 * (x @ a.T) @ b.T

    assert apply_adapter(model, tmp_path, merge=True) == 1
    assert type(model.lm_head) is nn.Linear
    assert _rel(model.lm_head(x), want) < 0.02
    # The head does not change the KV, so the base model's cache still applies.
    assert numerics_revision_for_model(model) is None


_INKLING_ARGS = TextArgs(
    hidden_size=32,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    swa_num_attention_heads=2,
    swa_num_key_value_heads=1,
    swa_head_dim=32,
    d_rel=2,
    sconv_kernel_size=2,
)


class _InklingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Module(), nn.Module()]
        self.layers[0].attn = Inkling2Attention(_INKLING_ARGS, 0)
        self.layers[1].attn = Inkling2Attention(_INKLING_ARGS, 5)


def _project(attn, xq, xk=None, xv=None):
    state = mx.zeros((1, 1, attn.dkv))
    return attn.project(xq, xk, xv, state, state, None)


def _inkling_key(layer, segment):
    return f"language_model.layers.{layer}.self_attn.{segment}.linear"


def test_inkling_adapter_matches_merged_weights(tmp_path):
    mx.random.seed(1)
    shapes = {"q_proj": (32, 64), "k_proj": (32, 32), "v_proj": (32, 32)}
    shapes["o_proj"] = (64, 32)
    factors = {
        (layer, segment): (
            mx.random.normal((RANK, in_dims)) * 0.1,
            mx.random.normal((out_dims, RANK)) * 0.1,
        )
        for layer in (0, 1)
        for segment, (in_dims, out_dims) in shapes.items()
    }
    model = _InklingModel()
    merged = _InklingModel()
    merged.update(model.parameters())
    rows = {"q_proj": 0, "k_proj": 64, "v_proj": 96}
    for (layer, segment), (a, b) in factors.items():
        attn = merged.layers[layer].attn
        if segment == "o_proj":
            linear, start = attn.o_proj, 0
        elif attn.sliding:
            linear, start = attn.in_proj, rows[segment]
        else:
            linear, start = getattr(attn, segment), 0
        end = start + b.shape[0]
        w = linear.weight
        linear.weight = mx.concatenate([w[:start], w[start:end] + 2 * b @ a, w[end:]])
    path = _write(
        tmp_path / "a",
        "peft",
        {_inkling_key(*target): pair for target, pair in factors.items()},
    )

    assert adapter_info(path).targets == ("k_proj", "o_proj", "q_proj", "v_proj")
    assert apply_adapter(model, path) == 8
    xq, xk, xv = (mx.random.normal((1, 3, 32)) for _ in range(3))
    heads = mx.random.normal((1, 3, 64))
    for layer, inputs in (
        (0, (xq,)),
        (0, (xq, xk, xv)),
        (1, (xq, xk, xv)),
    ):
        got = _project(model.layers[layer].attn, *inputs)
        want = _project(merged.layers[layer].attn, *inputs)
        for g, w in zip(got, want, strict=True):
            assert mx.allclose(g, w, atol=1e-4)
        assert mx.allclose(
            model.layers[layer].attn.o_proj(heads),
            merged.layers[layer].attn.o_proj(heads),
            atol=1e-4,
        )


def test_inkling_adapter_on_quantized_fused_projection(tmp_path):
    model = _InklingModel()
    attn = model.layers[0].attn
    nn.quantize(attn, group_size=32, bits=4)
    x = mx.random.normal((1, 3, 32))
    before = _project(attn, x)
    factors = {_inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK)))}

    assert apply_adapter(model, _write(tmp_path / "a", "peft", factors)) == 1
    after = _project(attn, x)
    assert not mx.allclose(after[1], before[1])
    for index in (0, 2, 3, 4, 5):
        assert mx.array_equal(after[index], before[index])
    assert numerics_revision_for_model(model).startswith("lora-")


def test_inkling_sidecar_applies_beside_another_adapters_in_proj(tmp_path):
    model = _InklingModel()
    static = _InklingModel()
    static.update(model.parameters())
    attn = model.layers[0].attn
    width = attn.in_proj.weight.shape[0]
    fused = {
        "language_model.layers.0.attn.in_proj": (
            mx.ones((RANK, 32)),
            mx.ones((width, RANK)),
        )
    }
    segment = {_inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK)))}
    path = str(_write(tmp_path / "segment", "peft", segment))
    apply_adapter(static, path)
    other = str(_write(tmp_path / "fused", "peft", fused))
    wrappers, _ = apply_adapter_set(model, [other, path])
    set_adapter(wrappers, path)

    x = mx.ones((1, 3, 32))
    expected = _project(static.layers[0].attn, x, 2 * x, 3 * x)[1]
    assert mx.allclose(_project(attn, x, 2 * x, 3 * x)[1], expected, atol=1e-4)


def test_refused_inkling_adapter_leaves_the_model_unchanged(tmp_path):
    model = _InklingModel()
    attn = model.layers[0].attn
    x = mx.random.normal((1, 3, 32))
    before = _project(attn, x)
    wide = {_inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((33, RANK)))}

    with pytest.raises(AdapterError, match="is 32 -> 32; the adapter expects 32 -> 33"):
        apply_adapter(model, _write(tmp_path / "a", "peft", wide))
    width = attn.in_proj.weight.shape[0]
    mixed = {
        _inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK))),
        "language_model.layers.0.attn.in_proj": (
            mx.ones((RANK, 32)),
            mx.ones((width, RANK)),
        ),
    }
    with pytest.raises(AdapterError, match="cannot combine"):
        apply_adapter(model, _write(tmp_path / "b", "peft", mixed))
    assert isinstance(attn.in_proj, nn.Linear)
    assert numerics_revision_for_model(model) is None
    for got, want in zip(_project(attn, x), before, strict=True):
        assert mx.array_equal(got, want)


def test_inkling_merge_keeps_sidecars_separate(tmp_path, caplog):
    mx.random.seed(2)
    shapes = {"q_proj": (32, 64), "k_proj": (32, 32), "v_proj": (32, 32)}
    shapes["o_proj"] = (64, 32)
    factors = {
        _inkling_key(layer, segment): (
            mx.random.normal((RANK, in_dims)) * 0.1,
            mx.random.normal((out_dims, RANK)) * 0.1,
        )
        for layer in (0, 1)
        for segment, (in_dims, out_dims) in shapes.items()
    }
    path = _write(tmp_path / "a", "peft", factors)
    merged, wrapped = _InklingModel(), _InklingModel()
    wrapped.update(merged.parameters())

    with caplog.at_level(logging.INFO, logger="omlx.lora_adapters"):
        assert apply_adapter(merged, path, merge=True) == 8
    assert apply_adapter(wrapped, path) == 8
    assert "merged 2 of 2" in caplog.text
    assert "6 attention sidecars kept separate" in caplog.text
    assert numerics_revision_for_model(merged).endswith("-merged")
    xq, xk, xv = (mx.random.normal((1, 3, 32)) for _ in range(3))
    heads = mx.random.normal((1, 3, 64))
    for layer in (0, 1):
        attn = merged.layers[layer].attn
        assert type(attn.o_proj) is nn.Linear
        for segment in ("q_proj", "k_proj", "v_proj"):
            assert isinstance(getattr(attn, "lora_" + segment), InklingLoRASegment)
        got = _project(attn, xq, xk, xv)
        want = _project(wrapped.layers[layer].attn, xq, xk, xv)
        for g, w in zip(got, want, strict=True):
            assert mx.allclose(g, w, atol=1e-4)
        assert mx.allclose(
            attn.o_proj(heads), wrapped.layers[layer].attn.o_proj(heads), atol=1e-3
        )
