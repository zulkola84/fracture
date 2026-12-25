"""Step 12: draw Figure S4, plate bending moment in the first weeks: patients against the model."""
from pathlib import Path
import json, numpy as np, matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
M = json.load(open(RES/"measured_load_check.json")); A = json.load(open(RES/"review_checks.json"))["A_start_stress"]; q = M["measured_scaled"]; m = M["model_moment_78kg"]
plt.rcParams.update({"font.size":8,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":400,"savefig.bbox":"tight"})
BL, OR, GY = "#08306B", "#B2560D", "#6B6B6B"
fig, x = plt.subplots(figsize=(6.2,2.9), layout="constrained")
rows = [("Leg load scaled to 78 kg, week 2",q[1],q[0],q[2]),("Straight leg raise, prone, week 2",11.54,4.39,17.98),("Walking, first 4 weeks",20.,None,None)]
y = [6,5,4]
for (l,v,a,b),k in zip(rows,y):
    if a: x.plot([a,b],[k,k],color=BL,lw=2.4,solid_capstyle="butt",label="middle half of the patients" if k==6 else None)
    x.plot(v,k,"o",color=BL,ms=6.5,label="measured in patients" if k==6 else None)
mod = [("Model, reference",1.),("Model, 811.7 MPa at 3 MPa callus",A["3.0"]["stress_factor"]),("Model, 811.7 MPa at 5 MPa callus",A["5.0"]["stress_factor"]),("Model, 811.7 MPa at 11 MPa callus",A["11.17"]["stress_factor"])]
for (l,g),k in zip(mod,(3,2,1,0)): x.plot(m*g,k,"D" if g==1 else "s",color=OR if g==1 else GY,ms=6.5,label={3:"model, reference",2:"model, other starting stress"}.get(k))
x.axvspan(q[1],20,color="#DCE6F0",lw=0,zorder=0)
x.set_yticks([6,5,4,3,2,1,0],[r[0] for r in rows]+[r[0] for r in mod]); x.set(xlabel="Bending moment in the plate (Nm)",xlim=(0,54),ylim=(-.6,6.6)); x.tick_params(axis="y",length=0); x.axhline(3.5,color="#BBBBBB",lw=.6)
fig.legend(loc="outside lower center",ncols=2,handlelength=1.8)
# Shows: Early plate bending moment: dot plot, moment across, three patient measurements and four model settings down. The model reference lies between the scaled leg load and the walking measurement.
# Methods:
# 1. The moment measured under 10 kg on the leg, two weeks after surgery in 17 patients, was scaled to 78 kg and to the start of healing.
# 2. The leg raise is from the same patients; the walking value is from femoral nail plates in the first four weeks.
# 3. Lines show the first to third quartile; walking has no published spread here.
# 4. The model moment is the starting stress divided by the hole stress per unit moment in the bench test.
fig.savefig(FIG/"Figure_S4.png")
print({l: round(m*g,1) for l,g in mod}, [round(v,1) for v in q])
