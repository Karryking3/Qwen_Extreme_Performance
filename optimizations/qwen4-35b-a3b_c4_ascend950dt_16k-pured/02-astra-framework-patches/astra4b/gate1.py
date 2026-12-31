import os
import sys
import statistics
import torch
import torch_npu
from types import SimpleNamespace
from vllm_ascend import d8_nz as d

assert os.getenv("A10_DRAFT_LMHEAD_MXFP8") == "1"
print(d.__file__, flush=True)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
torch.manual_seed(166)
dev = "npu:0"
M = torch.nn.Module

def capture(fn):
    for _ in range(4):
        fn()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        y = fn()
    return g, y

def timing(g):
    a,b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*50

with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
    target, draft, h = M(), M(), M()
    target.lm_head = draft.lm_head = h
    h.tp_size = 1
    target.logits_processor, draft.logits_processor = M(), M()
    target.logits_processor.projection_hook = draft.logits_processor.projection_hook = None
    if len(sys.argv)>1:
        data = torch.load(sys.argv[1],map_location="cpu",weights_only=True)
        w,x = data["weight"].to(dev),data["x112"].to(dev)
    else:
        print("synthetic BF16",flush=True)
        w,x = [torch.randn(shape,device=dev,dtype=torch.bfloat16) for shape in ((248320,2048),(112,2048))]
    assert w.shape==(248320,2048) and x.shape==(112,2048) and x.dtype==w.dtype==torch.bfloat16
    h.weight = w
    ref = torch.nn.functional.linear(x,d._cast(w))
    d.install(SimpleNamespace(model=target,speculator=SimpleNamespace(model=draft)),"head")
    assert target.logits_processor.projection_hook is None and h.projection_hook is d._project
    assert torch.equal(ref.cpu(),h.projection_hook(h,x,None).cpu())
    ga,a = capture(lambda:h.projection_hook(h,x,None))
    gb,b = capture(lambda:draft.logits_processor.projection_hook(h,x,None))
    for _ in range(2):
        ga.replay()
        gb.replay()
        aa,bb = a.cpu(),b.cpu()
        assert torch.equal(aa,torch.nn.functional.linear(x,h._d8_nz).cpu())
        assert aa.shape==bb.shape==(112,248320) and aa.dtype==bb.dtype==torch.bfloat16
        aa,bb = aa.float(),bb.float()
        assert torch.isfinite(bb).all()
        print("cosine",torch.nn.functional.cosine_similarity(aa,bb).mean().item(),"top1", (aa.argmax(1)==bb.argmax(1)).float().mean().item(),flush=True)
        x.neg_()
    pairs=[(timing(ga),timing(gb)) if i%2==0 else (timing(gb),timing(ga))[::-1] for i in range(10)]
    old,new=map(statistics.median,zip(*pairs))
    print("pairs_us",pairs,"D5_NZ",old,"MXFP8",new,"delta_us",old-new,"vs_428.09",428.09-new,flush=True)
    assert new<old and new<428.09
