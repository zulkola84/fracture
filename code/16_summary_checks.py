"""Step 16: the two delayed-healing values missing from the summary table of checks (Table 4)."""
from pathlib import Path
import json
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
src = open(HERE/"14_predicted_growth_runs.py").read(); a = src.index("HC = dict("); exec(src[:a])
pl = PRED["grade 4 plate"]; REF_ = "working length 100 mm"; o = {}
o["predicted_with_error_delayed"] = prob(pl,sd,design=REF_,t50f=2.); o["predicted_with_error_normal"] = prob(pl,sd,design=REF_)
rng = np.random.default_rng(7)
def holes(m, **kw):
    P = []
    for k in range(16): d = draw(k); d["a0"] = .05*10**rng.random((2**13,m)).max(1); P.append((run_design(d,REF_,**kw)[0]<=52).mean())
    return ci(P)
o["all_holes_normal"] = holes(5); o["all_holes_delayed"] = holes(5,t50f=2.)
json.dump(o,open(RES/"summary_checks.json","w"),indent=1); print(o)
