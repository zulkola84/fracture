"""Step 11: starting stress checked against plate loads measured in patients (about 2 min).
Measured: 10 kg (100 N) on the leg gave a median plate moment of 1.57 Nm, quartiles 0.43 and 3.91 Nm, 2 weeks after surgery, 17 patients (Karakaya 2012);
raising the straight leg in prone position 11.54 Nm (4.39 to 17.98), same study; walking within 4 weeks 20 Nm in a femoral nail plate (Brown 1982)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, json
src = open(HERE/"9_review_checks.py").read(); part = src.split("# ---------- ")
exec(part[0]); exec("# "+[q for q in part if q.startswith("C.")][0].split("C = {}\n")[0])
c = CV[REF]
def peak(d, t50f=1.):
    so = TABS[REF][0]; m = 0
    for t in np.arange(0,52.01,.5): m = np.maximum(m, S100*d["bm"]/100*d["ks"]*weight(t,d["tf"])*np.interp(share(t,d["t50"]*t50f),SG,so))
    return m
G = 9.81; PER = 857.8/(1200/2*38/1000)                      # MPa at the hole per Nm of plate moment, from the bench test
M78 = S100*.78/PER                                           # model: plate moment of a 78 kg patient at full weight, no callus
s2 = float(np.mean([np.mean(share(2.,draw(k)["t50"])) for k in range(4)]))      # mean load share left at week 2 in the model
q = np.array([.43,1.57,3.91])*78*G/100/s2                    # measured moment scaled to full body weight and to the start
OUT2 = dict(MPa_per_Nm=PER, model_moment_78kg=M78, share_week2=s2, measured_scaled=q.tolist(), walking=20., factors=dict(q1=q[0]/M78, median=q[1]/M78, q3=q[2]/M78, walking=20/M78))
print(OUT2)
def case(mod, kw, n=REF, reps=4):
    P = []; Y = []; med = []
    for k in range(reps):
        d = draw(k); mod(d,k); r = run_design(d,n,**kw)[0]; P.append((r<=52).mean()); med.append(np.median(r[np.isfinite(r)])); Y.append((peak(d,kw.get("t50f",1.))>900).mean() if "floor" not in kw else np.nan)
    return dict(P52=ci(P), median_week=round(float(np.mean(med)),1), above_900MPa=None if np.isnan(Y).any() else ci(Y))
def const(f):
    def m(d,k): d["ks"] = d["ks"]*f
    return m
H = dict(normal={}, delayed=dict(t50f=2.), none=dict(floor=1.)); R2 = {}
for lab, m in (("measured median",const(q[1]/M78)),("reference",const(1.)),("walking 20 Nm",const(20/M78)),("measured upper quartile",const(q[2]/M78))):
    R2[lab] = {h: case(m,kw) for h,kw in H.items()}; R2[lab]["designs"] = {n: case(m,{},n)["P52"] for n in WL}; print(lab,R2[lab],flush=True)
OUT2["runs"] = R2
T2 = {}
for lab,f in (("measured median",q[1]/M78),("walking 20 Nm",20/M78)):
    for kd in (1.,1.22): T2[f"{lab}|{kd}"] = two_stage(kd,f,H["none"]); print("two-stage, no healing",lab,kd,T2[f"{lab}|{kd}"],flush=True)
OUT2["two_stage_none"] = T2
json.dump(OUT2,open(RES/"measured_load_check.json","w"),indent=1); print("DONE")
