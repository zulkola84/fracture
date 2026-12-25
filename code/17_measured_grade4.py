"""Step 17: prediction for grade 4 titanium against the curve measured by Fintova et al. 2017 (R = 0.1, dK up to about 10 MPa sqrt(m)), and the healing model run with the measured curves (about 2 min)."""
from pathlib import Path
import json
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
src = open(HERE/"14_predicted_growth_runs.py").read(); exec(src[:src.index("HC = dict(")])
MEAS = dict(coarse=(3e-12,4,4.7,758), fine=(1e-11,4,2.5,951))                       # A, n, threshold, tensile strength
law_m = lambda q, k: q[0]*np.maximum(np.asarray(k,float)**q[1]-q[2]**q[1],1e-30)
def pred(su, k):                                                                     # interpolate the simulated tables between tensile strengths
    a = [(700,"grade 4 annealed"),(870,"grade 4 cold-worked"),(900,"grade 4 plate")]; k = np.asarray(k,float)
    y = np.array([np.log(rate_fe(T[n],*MAT[n][:2],rho,k)) for _,n in a]); s = [q[0] for q in a]
    return np.exp(np.array([np.polyval(np.polyfit(s,y[:,i],1),su) for i in range(len(k))]))
k = [8,10,12,15,20]; o = dict(dK=k)
for n,q in MEAS.items(): o[n] = dict(measured=law_m(q,k).tolist(), predicted_same_strength=pred(q[3],k).tolist(), ratio=(pred(q[3],k)/law_m(q,k)).round(2).tolist())
o["plate_900_predicted"] = rate_fe(T["grade 4 plate"],*MAT["grade 4 plate"][:2],rho,k).tolist()
HC = dict(normal={}, delayed=dict(t50f=2.), stalled=dict(floor=.5), none=dict(floor=1.)); WL = [f"working length {w} mm" for w in (33,67,100,133)]
_s = sample_inputs
for n,q in MEAS.items():
    def sample_inputs(u, q=q): d = _s(u); d["th"] = np.full(len(u),q[2]); return d
    c = law_m(q,KG); o[n]["P52"] = {h: prob(c,**kw) for h,kw in HC.items()}; o[n]["designs"] = {w: prob(c,design=w) for w in WL}; o[n]["design_100_delayed"] = prob(c,design=WL[2],t50f=2.)
json.dump(o,open(RES/"measured_grade4.json","w"),indent=1); print("RESULT",json.dumps(o))
