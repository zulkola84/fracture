"""Step 20: draw Figure 10, healing that responds to movement, and its effect on plate fracture."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
import json, numpy as np, matplotlib.pyplot as plt
_s = open(HERE/"19_movement_healing.py").read(); exec(_s[:_s.index("if __name__")].replace("Path(__file__)","Path(HERE/'x')"))
O = json.load(open(RES/"movement_healing.json")); WLs = (33,67,100,133); D = [f"working length {w} mm" for w in WLs]
plt.rcParams.update({"font.size":8,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":7.5,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":400,"savefig.bbox":"tight"})
C = dict(same="#6B6B6B",slows="#B2560D",moderate="#08306B",helps="#2A7F62"); LS = dict(same=":",slows="-",moderate="--",helps="-."); MK = dict(same="o",slows="s",moderate="^",helps="D")
LB = dict(same="same healing for all designs",slows="movement slows healing (sheep tests)",moderate="moderate movement is best",helps="movement speeds healing (bounding case)")
fig,(x,y) = plt.subplots(1,2,figsize=(6.6,3.6),layout="constrained"); e = np.linspace(0,.55,300)
x.axvspan(7,31,color="#EFEFEF",lw=0); x.text(19,2.68,"range of the\nsheep tests",ha="center",va="top",fontsize=7.5,color="#555555")
for r in ("slows","moderate"):
    x.plot(e*100,T(e,r),color=C[r],ls=LS[r],lw=1.8)
    for n,w in zip(D,WLs): s = O["strain_78kg"][n]; x.plot(s*100,T(s,r),MK[r],color=C[r],ms=5)
for n,w in zip(D,WLs): s = O["strain_78kg"][n]; x.annotate(f"{w}",(s*100,T(s,"slows")),(0,7),textcoords="offset points",ha="center",fontsize=7.5)
x.set(xlim=(0,55),ylim=(.8,2.75),xlabel="Movement in the first week (% of the gap)",ylabel="Relative healing time"); x.set_title("(a) Movement and healing time",loc="left",fontsize=9)
for r in ("same","slows","moderate","helps"): y.plot(WLs,[O[r][n]["normal"][0] for n in D],color=C[r],ls=LS[r],marker=MK[r],lw=1.8,ms=5,label=LB[r])
y.set(xlim=(25,141),ylim=(0,80),xlabel="Working length (mm)",ylabel="Fracture within 52 weeks (%)"); y.set_xticks(WLs); y.set_title("(b) Plate fracture, normal healing",loc="left",fontsize=9)
h,l = y.get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=2,handlelength=3)
# Shows: Movement and healing: two line plots. Left, relative healing time against gap movement for two published rules, with four working lengths. Right, fracture within 52 weeks against working length for four healing rules; from 33 to 133 mm it falls from 22 to 15% if movement slows healing.
# Methods:
# 1. The femur model gave the movement at the fracture for each working length, for a 78 kg patient at 30% weight bearing and soft callus.
# 2. Published sheep tests and simulations turned that movement into a relative healing time.
# 3. Each virtual patient's healing time was multiplied by the value of the design relative to the 100 mm design.
# 4. The crack growth model was run again; points are the share of plates broken within 52 weeks.
fig.savefig(FIG/"Figure_10.png"); plt.close(fig)
