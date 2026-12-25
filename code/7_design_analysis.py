"""Step 7: crack growth with the plate stress of the femur-plate model, for the reference and the design variants (about 3 min)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, json
exec(open(HERE/"healing_model.py").read()); exec(open(HERE/"design_model.py").read())
from scipy.stats import qmc
_k = np.load(RES/"K_table_6mm.npz"); P6 = Plate(_k["FT"], float(_k["alim"]))
def draw(s, n=2**13): return sample_inputs(qmc.Sobol(len(NAMES),seed=100+s).random(n))
def prob(name, reps=16, **kw):
    p = []; st = []
    for s in range(reps): r = run_design(draw(s), name, plate=P6 if "6 mm" in name else None, **kw); p.append([(r[0]<=w).mean() for w in (13,26,52)]); st.append([(r[3]==k).mean() for k in range(4)])
    p = np.array(p); h = stats.t.ppf(.975,reps-1)*p.std(0,ddof=1)/np.sqrt(reps); return dict(p=p.mean(0).round(4).tolist(), half=h.round(4).tolist(), state=np.mean(st,0).round(4).tolist())
OUT = {}
for n in TABS:
    if n == "clamped support": continue
    OUT[n] = dict(normal=prob(n), delayed=prob(n,t50f=2.)); print(n, "normal", OUT[n]["normal"]["p"], OUT[n]["normal"]["half"], "delayed", OUT[n]["delayed"]["p"], OUT[n]["delayed"]["half"], flush=True)
OUT[REF]["none"] = prob(REF,floor=1.); print("no healing", OUT[REF]["none"]["p"])
q = [1,.5,.25,.1]; OUT["share"] = dict(telemetry=q, modulus=[float(np.exp(modulus(x))) for x in q], **{n: dict(stress=[float(np.interp(x,SG,TABS[n][0])) for x in q], axial=[float(np.interp(x,SG,TABS[n][1])) for x in q]) for n in TABS})
print({k: np.round(OUT["share"][k],3).tolist() if k in ("telemetry","modulus") else {a: np.round(b,3).tolist() for a,b in OUT["share"][k].items()} for k in OUT["share"]})
json.dump(OUT, open(RES/"design_probabilities.json","w"), indent=1)
# change of the healing half-time that brings each design back to the reference probability
D4 = [draw(k) for k in range(4)]; pf = lambda n, f: np.mean([(run_design(d,n,t50f=f)[0]<=52).mean() for d in D4]); base = pf(REF,1.); BE = {}
for n, lo, hi in (("working length 133 mm",1.,2.),("plate 4 mm from bone",1.,2.),("working length 67 mm",.3,1.),("working length 33 mm",.3,1.),("gap 12 mm",.3,1.)):
    for _ in range(9): m = (lo+hi)/2; lo, hi = (m,hi) if pf(n,m) < base else (lo,m)
    BE[n] = round((lo+hi)/2,3)
print("half-time factor that restores the reference probability", BE); json.dump(dict(reference=float(base),factor=BE), open(RES/"design_break_even.json","w"), indent=1)
