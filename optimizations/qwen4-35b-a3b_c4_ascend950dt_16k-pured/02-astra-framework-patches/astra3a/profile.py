"""Report physical launches and elapsed gaps from a D-only op_summary."""
import csv,sys,statistics
from decimal import Decimal
from collections import Counter, defaultdict
streams=defaultdict(list)
ops=Counter()
mms=Counter()
with open(sys.argv[1],encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if int(row['Device_id'])!=3:
            continue
        name=row['OP Type']
        ops[name]+=1
        if name in ('MatMulV3','QuantBatchMatmulV3'):
            mms[name,row['Input Shapes'].strip('"'),row['Input Data Types']]+=1
        streams[row['Stream ID']].append((Decimal(row['Task Start Time(us)']),name,Decimal(row['Task Duration(us)'])))
steps=int(sys.argv[2])
assert steps>0 and ops['gdn_recoverssm_verify_chunked_kernel']==30*steps
print('steps',steps,'calls/step',sum(ops.values())/steps)
for key,n in sorted(mms.items()):
    if any(s in key[1] for s in ('248320','257,2048','256,2048',';1,2048','256,256')):
        print(n/steps,key)
for key in ('_qkv_cast','Cast','TensorMove','SearchSorted','_token_request_mapping_kernel','_build_qsa_metadata_kernel','_prepare_qsa_lengths_kernel'):
    print(key,ops[key]/steps)
for stream,a in streams.items():
    a.sort(key=lambda t:t[0])
    ends=[i for i,t in enumerate(a) if t[1]=='_prepare_qsa_lengths_kernel']
    if not ends: continue
    rows=[]
    prev=-1
    for j in ends:
        starts=[i for i in range(prev+1,j) if a[i][1] in ('_token_request_mapping_kernel','_build_qsa_metadata_kernel')]
        prev=j
        if len(starts)!=2:continue
        i=starts[0]
        busy=sum(x[2] for x in a[i:j])
        elapsed=a[j][0]-a[i][0]
        rows.append((j-i,busy,elapsed,elapsed-busy))
    print(stream,'matched intervals',len(rows),'of',len(ends),'median calls/busy_us/elapsed_us/gap_us',*map(statistics.median,zip(*rows)))
events=sorted((start,start+dt,op,s) for s,rows in streams.items() for start,op,dt in rows)
end=events[0][0]
gaps=defaultdict(list)
last='start'
for start,finish,op,s in events:
    if start>end:
        gaps[last,op,s].append(start-end)
    if finish>end:
        end,last=finish,op
print('largest gaps with no recorded op across all streams, count median_us sum_us/step')
for k,v in sorted(gaps.items(),key=lambda kv:sum(kv[1]),reverse=True)[:8]:
    print(k,len(v),statistics.median(v),round(sum(v)/steps,3))
