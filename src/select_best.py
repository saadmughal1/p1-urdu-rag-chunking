"""Pick the best config per chunker family on the tuning split (criterion: ev_hit@200w),
and write them (plus the simple default fixed(size=3)) as the test-set config list."""
import json, sys
from pathlib import Path
model = sys.argv[1]
root = Path(__file__).resolve().parent.parent
rows = [json.loads(l) for l in open(root / f"results/{model}_tune.jsonl", encoding="utf-8")]
best = {}
for r in rows:
    fam = r["cfg_chunker"]
    if fam not in best or r["ev_hit@200w"] > best[fam]["ev_hit@200w"]:
        best[fam] = r
cfgs = [{k[4:]: v for k, v in r.items() if k.startswith("cfg_")} for r in best.values()]
default = {"chunker": "fixed", "size": 3, "overlap": 0}
if default not in cfgs:
    cfgs.append(default)
(root / f"results/best_{model}.json").write_text(json.dumps(cfgs, indent=1))
for r in best.values():
    print(f"{model}: best {r['cfg_chunker']:<10} {r['config']:<45} ev_hit@200w={r['ev_hit@200w']}")
