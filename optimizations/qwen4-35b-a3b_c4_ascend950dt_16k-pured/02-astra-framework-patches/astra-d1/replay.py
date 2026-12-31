import os
import statistics
import sys
import torch
import torch_npu as npu

torch.npu.set_device(int(sys.argv[1]))
torch.npu.config.allow_internal_format = True
torch.manual_seed(29)

def compare(fn, a, b):
    def raw(t):
        return t.cpu().contiguous().view(torch.uint8)
    for x, y in zip(fn(a), fn(b), strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(raw(x), raw(y)):
            raise RuntimeError("byte mismatch")
    def timing(arg):
        for _ in range(5):
            fn(arg)
        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(50):
            fn(arg)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / 50
    pairs = [(timing(a), timing(b)) if i % 2 == 0 else (timing(b), timing(a))[::-1] for i in range(8)]
    print("byte_equal baseline/candidate us", *map(statistics.median, zip(*pairs)), pairs, flush=True)

if len(sys.argv) == 2:
    from vllm_ascend.ops.triton.qwen4_exp import mxfp4 as mx
    import inspect
    if "Q4_D_PACK4" not in inspect.getsource(mx.quantize_qsa_mxfp4):
        raise RuntimeError(mx.__file__)
    print(mx.__file__)
    for m in (112, 336):
        x = torch.randn(m, 16, 256, dtype=torch.bfloat16, device="npu")
        x[0].zero_()
        def pack(flag):
            os.environ["Q4_D_PACK4"] = flag
            return mx.quantize_qsa_mxfp4(x)
        print("pack", m)
        compare(pack, "0", "1")
else:
    # CPU snapshot from the active projection, [vocab, hidden] and [M, hidden].
    w, x = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
    if w.dtype != torch.bfloat16 or x.dtype != w.dtype or x.size(0) not in (112, 336):
        raise ValueError((w.dtype, x.dtype, x.shape))
    w, x = w.contiguous().npu(), x.npu()
    z = npu.npu_format_cast(w, 29)
    if "NZ" not in str(npu.get_npu_format(z)):
        raise RuntimeError("NZ disabled")
    print("lm", w.shape, x.shape)
    compare(lambda weight: (torch.nn.functional.linear(x, weight),), w, z)
