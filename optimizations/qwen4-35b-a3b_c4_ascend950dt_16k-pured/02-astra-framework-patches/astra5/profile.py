import csv,sys,tarfile,io,hashlib
from collections import Counter
from pathlib import Path

def parse(path,steps):
    p=Path(path)
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
    with tarfile.open(p) as t:
        def read(name):
            f,=[m for m in t if m.name.endswith('/'+name+'.csv')]
            return csv.DictReader(io.TextIOWrapper(t.extractfile(f),encoding='utf-8-sig'))
        count=Counter()
        for r in read('op_statistic'):
            assert int(r['Device_id'])==3
            count[r['OP Type']]+=int(r['Count'])
        by=Counter()
        cost=Counter()
        actual=Counter()
        for r in read('kernel_details'):
            assert int(r['Device_id'])==3
            name=r['Type']
            actual[name]+=1
            if name=='MatMulV3':
                shape=r['Input Shapes'].strip('"')
                if not shape.startswith(('336,2048;','112,2048;','336,4096;')):continue
                key=shape+' '+r['Input Formats']
            elif name in ('Cast','SearchSorted','Range','AxpyV2','_token_request_mapping_kernel','_d5_slots','_d5_counts','TensorMove','_get_num_sampled_and_rejected_kernel','_prepare_qsa_lengths_kernel'):key=name
            else:continue
            by[key]+=1
            cost[key]+=float(r['Duration(us)'])
        assert actual==count,(actual-count,count-actual)
        assert count['MoeInitRoutingV3']==42*steps
        print('calls/step',sum(count.values())/steps)
        for k in sorted(by): print(k,by[k]/steps,round(cost[k]/steps,3),'us/step')
        return sum(count.values())/steps
base=parse(sys.argv[1],int(sys.argv[2]))
if len(sys.argv)>3: print('net saved',base-parse(sys.argv[3],int(sys.argv[4])))
