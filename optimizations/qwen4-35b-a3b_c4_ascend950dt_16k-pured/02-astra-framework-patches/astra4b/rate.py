"""Compare two matched real-sampling runs. Counts must cover the same 448 prompts."""
import json,sys
from fractions import Fraction
def read(path):
    d=json.load(open(path))
    assert d['completed']==448 and d['failed']==0 and d['fixed_rate'] is None
    assert 0<=d['accepted']<=d['verified'] and d['verified']>0
    return d['case_sha256'],Fraction(int(d['accepted']),int(d['verified']))
a,b=map(read,sys.argv[1:])
assert a[0] and a[0]==b[0]
gap=100*(a[1]-b[1])
print('base_pct',float(100*a[1]),'candidate_pct',float(100*b[1]),'drop_pp',float(gap))
if gap>=Fraction(1,5):raise SystemExit(1)
