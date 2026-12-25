"""Step 22: draw Figure 11, equivalent cycles against the constant-load life."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
import json, numpy as np, matplotlib.pyplot as plt
O = json.load(open(RES/"growth_number.json")); p = O["patient"]
plt.rcParams.update({"font.size":8,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":7.5,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":400,"savefig.bbox":"tight"})
fig,(x,y) = plt.subplots(1,2,figsize=(6.6,3.5),layout="constrained"); T = np.array(p["half_time"]); N = np.array(p["Neq"]); k = (T >= 8)&(T <= 26)
x.plot(T[k],N[k],color="#B2560D",lw=2,label="equivalent cycles in 52 weeks"); cl = ["#08306B","#2171B5","#4A90C2","#2A7F62"]; ls = ["-","--","-.",":"]
for a,nf,t,c,l,off in zip(p["flaw"],p["Nf"],p["limit_half_time_simulation"],cl,ls,(1,1,1,1)):
    x.plot([8,30],[nf,nf],color=c,ls=l,lw=1.3); x.text(30.3,nf,f"{a:g} mm",va="center",fontsize=7.5,color=c); x.plot(t,nf,"D",color="black",ms=4,mfc="white",label="limit in the full simulation" if a == .05 else None)
x.text(30.3,37500,"initial\ncrack",va="center",fontsize=7.5); x.text(9.1,31900,"lives at constant full load",fontsize=7.5,color="#08306B")
x.set(xlim=(8,30),ylim=(0,46000),xlabel="Healing half-time (weeks)",ylabel="Load cycles"); x.set_yticks(range(0,45001,10000)); x.set_yticklabels(["0","10,000","20,000","30,000","40,000"]); x.set_title("(a) One patient of 78 kg",loc="left",fontsize=9)
cases = [("normal","normal healing","o","#08306B"),("delayed","delayed healing","s","#B2560D"),("stalled","stalled healing","^","#2A7F62"),("working length 33 mm","working length 33 mm","D","#6B6B6B"),("working length 67 mm","working length 67 mm","v","#8C6BB1"),("working length 133 mm","working length 133 mm","P","#4A90C2")]
for n,l,m,c in cases: q = np.array(O[n]["curve"]); y.plot(q[:,0],q[:,2],m,color=c,ms=4.5,mfc="none",mew=1,label=l)
y.axvline(1,color="black",ls="--",lw=1); y.text(.93,50,"arrest",ha="right",va="center",fontsize=8); y.text(1.9,50,"fracture",ha="left",va="center",fontsize=8)
y.set(xscale="log",xlim=(.05,20),ylim=(-3,104),xlabel="Equivalent cycles / constant-load life",ylabel="Plates fractured within 52 weeks (%)"); y.set_xticks([.1,.2,.5,1,2,5,10]); y.set_xticklabels(["0.1","0.2","0.5","1","2","5","10"]); y.minorticks_off(); y.set_title("(b) All virtual patients",loc="left",fontsize=9)
x.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncols=1); y.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncols=2,columnspacing=1)
# Shows: Equivalent cycles: left, line plot of equivalent cycles against healing half-time for one patient, with the constant-load life of four crack sizes. Right, points of fractured share against the ratio of the two for six cases; no plate below a ratio of 1 fractured.
# Methods:
# 1. The falling load of each patient was reduced to the number of full-load cycles that would grow a crack by the same amount.
# 2. The life of the same crack at constant full load was integrated from the stress intensity table.
# 3. The full crack growth simulation was run for the same patients and the fractured share was taken in 26 classes of the ratio; classes with fewer than 200 plates were left out.
# 4. In the left panel the diamonds are the limits found with the full simulation by bisection.
fig.savefig(FIG/"Figure_11.png"); plt.close(fig)
