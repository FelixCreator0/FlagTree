import re

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton._common_ir import ENABLED
from triton.compiler.compiler import make_backend

pytestmark = pytest.mark.skipif(
    not ENABLED or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().backend != "cuda",
    reason="requires the NVIDIA backend with CommonIR enabled",
)


@triton.jit
def _copy(src, dst, size, BLOCK: tl.constexpr, LOAD_VARIANT: tl.constexpr):
    offset = tl.arange(0, BLOCK)
    if LOAD_VARIANT == "unmasked":
        value = tl.load(src + offset)
    elif LOAD_VARIANT == "volatile":
        value = tl.load(src + offset, mask=offset < size, other=-7.0, volatile=True)
    elif LOAD_VARIANT == "cache":
        value = tl.load(src + offset, mask=offset < size, other=-7.0, cache_modifier=".cg")
    else:
        value = tl.load(src + offset, mask=offset < size, other=-7.0, eviction_policy="evict_last")
    tl.store(dst + offset, value)


@triton.jit
def _copy_strided(src, dst, cols):
    row = tl.arange(0, 4)[:, None]
    col = tl.arange(0, 64)[None, :]
    value = tl.load(src + row * 71 + col, mask=col < cols, other=-7.0)
    tl.store(dst + row * 64 + col, value)


def _ttgir_without_locations(ir):
    ir = re.sub(r"(?m)^#loc\w* = .*\n", "", ir)
    return re.sub(r" loc\([^\n]*\)", "", ir).strip()


def _check_both_paths(monkeypatch, tmp_path, kernel, src, expected, *args, **options):
    monkeypatch.setattr(knobs.compilation, "always_compile", True)
    out = torch.empty_like(expected).fill_(float("nan"))
    compiled = kernel[(1,)](src, out, *args, **options)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    warp_ir = compiled.asm["warpir"]
    assert '"warp.load"' in warp_ir
    assert "#warp.distributed" in warp_ir
    path = tmp_path / "load.warpir"
    path.write_text(warp_ir, encoding="utf-8")
    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    assert '"warp.load"' in str(ir.parse_mlir_module(str(path), context))

    def bypass_warpir(backend, stages, compiler_options, language, capability):
        del stages["warpir"]

    monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", bypass_warpir)
    baseline_out = torch.empty_like(expected).fill_(float("nan"))
    baseline = kernel[(1,)](src, baseline_out, *args, **options)
    torch.testing.assert_close(baseline_out, expected, rtol=0, atol=0)
    assert "warp.load" not in compiled.asm["ttgir"]
    assert "tt.load" in compiled.asm["ttgir"]
    assert _ttgir_without_locations(compiled.asm["ttgir"]) == _ttgir_without_locations(baseline.asm["ttgir"])


@pytest.mark.parametrize("block,size,num_warps,num_ctas,load_variant", [
    (32, 32, 1, 1, "unmasked"),
    (32, 19, 1, 1, "volatile"),
    (128, 101, 4, 1, "cache"),
    (128, 101, 4, 2, "eviction"),
])
def test_warpir_load(monkeypatch, tmp_path, block, size, num_warps, num_ctas, load_variant):
    if num_ctas > 1 and torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("multiple CTAs require Hopper or newer")
    src = torch.arange(size, device="cuda", dtype=torch.float32) + 100
    expected = torch.full((block,), -7.0, device="cuda")
    expected[:size] = src
    _check_both_paths(monkeypatch, tmp_path, _copy, src, expected, size, BLOCK=block,
                      LOAD_VARIANT=load_variant, num_warps=num_warps, num_ctas=num_ctas)


def test_warpir_load_strided(monkeypatch, tmp_path):
    src = torch.arange(4 * 71, device="cuda", dtype=torch.float32).reshape(4, 71)
    expected = torch.full((4, 64), -7.0, device="cuda")
    expected[:, :47] = src[:, :47]
    _check_both_paths(monkeypatch, tmp_path, _copy_strided, src, expected, 47, num_warps=4)
