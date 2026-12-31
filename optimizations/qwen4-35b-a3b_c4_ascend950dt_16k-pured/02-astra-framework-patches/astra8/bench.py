"""One mode per process: bench.py DEVICE resample|head|out|pair [snapshot.pt]."""
import os
import statistics
import sys
from types import SimpleNamespace
import torch
import torch_npu
import torch.nn.functional as F

device = torch.device("npu", int(sys.argv[1]))
torch.npu.set_device(device)
torch.manual_seed(166)
mode = sys.argv[2]
data = torch.load(sys.argv[3], map_location="cpu", weights_only=True) if len(sys.argv)>3 else {}
print(mode, "snapshot" if data else "synthetic", device, flush=True)


def tensor(key, shape, dtype=torch.bfloat16):
    if data:
        x = data[key]
        assert tuple(x.shape)==shape and x.dtype==dtype
        return x.to(device)
    return torch.randn(shape,device=device,dtype=dtype)


def capture(fn):
    for _ in range(4):
        fn()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        outputs = fn()
    return g, outputs


def compare(label, a, b, exact, mutate=None):
    ga, ref = capture(a)
    gb, out = capture(b)
    for trial in range(2 if mutate else 1):
        if trial:
            mutate()
        ga.replay()
        gb.replay()
        for j,(x,y) in enumerate(zip(ref,out,strict=True)):
            assert x.shape==y.shape and x.dtype==y.dtype
            x,y=x.cpu(),y.cpu()
            diff=(x.contiguous().view(torch.uint8)!=y.contiguous().view(torch.uint8)).sum().item()
            print(label,trial,j,"byte_diff",diff,flush=True)
            if exact and diff:
                raise RuntimeError("exact comparison failed")
            if x.is_floating_point():
                x,y=x.float(),y.float()
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                print("max_abs", (x-y).abs().max().item(),"cos",F.cosine_similarity(x.flatten(),y.flatten(),dim=0).item(),
                      "argmax_match", (x.argmax(-1)==y.argmax(-1)).float().mean().item(),flush=True)
    def time(g):
        start,end=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(20):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)*50
    pairs=[(time(ga),time(gb)) if i%2==0 else (time(gb),time(ga))[::-1] for i in range(10)]
    print(label,"P50 us baseline/candidate",*map(statistics.median,zip(*pairs)),pairs,flush=True)


def run():
    if mode=="resample":
        from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as rs
        assert rs._FIXED_BPS==7177
        n=112
        ids=torch.arange(n,device=device,dtype=torch.int32)
        pos=torch.arange(n*3,device=device,dtype=torch.int32)
        expanded_ids=pos//3
        local_pos=pos%3
        cu=torch.arange(n+1,device=device,dtype=torch.int32)*3
        logits=tensor("target",(336,248320))
        temp=torch.ones(n,device=device)
        temp[::4]=0
        draft=torch.randint(0,248320,(n,3),device=device,dtype=torch.int64)
        draft[::11,1]=-1
        draft[::7,2]=-1
        phase=rs._fixed_phase(device,n)
        for cached in (False,True):
            cache=tensor("draft",(112,2,248320)) if cached else None
            def sample(flag):
                rs._D5_FUSED=flag
                return rs.rejection_sample(logits,cache,draft.flatten(),cu,pos,ids,expanded_ids,local_pos,temp,
                                            ids.long()+11,2,use_entropy_verify=False)
            ga,ref=capture(lambda:sample(False))
            gb,out=capture(lambda:sample(True))
            for i in range(32):
                phase.fill_((i*14354)%10000)
                ga.replay()
                phase.fill_((i*14354)%10000)
                gb.replay()
                x,y=ref[1].cpu(),out[1].cpu()
                assert torch.equal(x,y) and ((x>=1)&(x<=3)).all()
                valid=torch.arange(3)[None,:]<x[:,None]
                a,b=ref[0].cpu(),out[0].cpu()
                bad=((a!=b)&valid).nonzero()
                if bad.numel():
                    r,k=bad[0].tolist()
                    raise AssertionError((cached,i,r,k,x[r].item(),a[r].tolist(),b[r].tolist()))
                pos.add_(3)
            def timing(g):
                phase.zero_()
                a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(64):
                    g.replay()
                b.record()
                b.synchronize()
                return a.elapsed_time(b)*1000/64
            samples=[(timing(ga),timing(gb)) if i%2==0 else (timing(gb),timing(ga))[::-1] for i in range(8)]
            print("32 replay exact, draft cache",cached,"median us",*map(statistics.median,zip(*samples)),flush=True)
        return
    if mode=="pair":
        from vllm_ascend import d5_pair
        x=tensor("x",(336,2048))
        r=tensor("router",(256,2048))
        s=tensor("shared",(1,2048))
        joint=d5_pair.pack(r,s)
        def pipeline(pair):
            scores,gate=pair
            weights,ids,_=torch_npu.npu_moe_gating_top_k(scores,k=8,k_group=1,group_count=1,
                group_select_mode=1,renorm=1,norm_type=0,out_flag=False,routed_scaling_factor=1.0,eps=1e-20)
            return scores,gate,weights,ids
        scores,gate=d5_pair.project(x,joint)
        assert scores.untyped_storage().data_ptr()==gate.untyped_storage().data_ptr()
        return compare(mode,lambda:pipeline((F.linear(x,r),F.linear(x,s))),lambda:pipeline(d5_pair.project(x,joint)),True,
                       lambda:x.neg_())
    if mode not in ("head","out"):
        raise ValueError(mode)
    torch.npu.config.allow_internal_format=True
    shape=(248320,2048) if mode=="head" else (2048,4096)
    w=tensor("weight",shape)
    z=torch_npu.npu_format_cast(w,29)
    assert "NZ" in str(torch_npu.get_npu_format(z))
    assert torch.equal(torch_npu.npu_format_cast(z,2).cpu().view(torch.uint8),w.cpu().view(torch.uint8))
    for m in ((112,336) if mode=="head" else (336,)):
        x=tensor("x"+str(m),(m,shape[1]))
        compare((mode,m),lambda:(F.linear(x,w),),lambda:(F.linear(x,z),),True,lambda:x.neg_())


with torch.inference_mode(),torch.npu.stream(torch.npu.Stream()):
    run()
