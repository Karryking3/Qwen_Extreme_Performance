import re
import sys
from collections import Counter

rows = re.findall(r"W1C (\d+) (w13_weight|w2_weight) (\d+) (check|1) NZ", open(sys.argv[1]).read())
pid, = {r[0] for r in rows}
counts = Counter(r[1] for r in rows)
if counts != {"w13_weight":41,"w2_weight":41} or len({r[2] for r in rows}) != 82 or {r[3] for r in rows} != {sys.argv[2]}:
    raise SystemExit(f"invalid W1C records {counts}")
print(pid, counts, sys.argv[2])
