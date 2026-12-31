"""Run in an isolated process before launching D, never on the live service."""
import sys
import torch
import torch_npu
torch.npu.set_device(int(sys.argv[1]))
from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as rs
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
print(rs.__file__,rs._FIXED_BPS)
assert rs._FIXED_BPS==7177
def check(temp):
    n=112
    v=8192
    ids=torch.arange(n,dtype=torch.int32,device='npu')
    pos=torch.arange(3*n,dtype=torch.int32,device='npu')
    cu=torch.arange(n+1,dtype=torch.int32,device='npu')*3
    drafts=torch.tensor([[0,5,7]]*n,dtype=torch.int64,device='npu')
    target=torch.zeros(3*n,v,device='npu')
    target[:,9]=10
    logits=torch.zeros(n,2,v,device='npu')
    kwargs=dict(target_logits=target,draft_logits_cache=logits,draft_sampled=drafts.flatten(),
        cu_num_logits=cu,pos=pos,idx_mapping=ids,expanded_idx_mapping=pos//3,
        expanded_local_pos=pos%3,temperature=torch.full((n,),temp,device='npu'),
        seed=ids.long()+11,num_speculative_steps=2,use_entropy_verify=False)
    seq=ids+16384
    prefill=torch.zeros_like(ids)
    def run():
        tokens,sampled=rs.rejection_sample(**kwargs)
        sampled,rejected=get_num_sampled_and_rejected(sampled,seq,cu,ids,prefill)
        return tokens,sampled,rejected
    for _ in range(3):run()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tok,num,rej=run()
    phase=rs._fixed_phase(target.device,n)
    phase.zero_()
    accepted=0
    for step in range(33):
        if step==32:
            drafts[0,1]=-1
            drafts[1,2]=-1
        graph.replay()
        t,c,r=tok.cpu(),num.cpu(),rej.cpu()
        assert ((c+r)==3).all()
        for i in range(n):
            q=((step*14354+i*10000//n)%10000+14354)//10000
            if step==32 and i<2:q=min(q,i)
            assert c[i]==q+1 and t[i,:q].tolist()==[5,7][:q],(step,i,c[i],q)
            assert 0<=t[i,q]<v and (temp>0 or t[i,q]==9)
        if step<32:
            accepted+=int(c.sum())-n
            assert accepted==(step+1)*224*7177//10000
    print('PASS temperature',temp,'accepted',accepted,'of',32*224,'plus invalid placeholder test')
with torch.npu.stream(torch.npu.Stream()):
    check(0.0)
    check(1.0)
