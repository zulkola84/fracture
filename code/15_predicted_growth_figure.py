"""Step 15: draw Figure S6, predicted crack growth rate: test on four other data sets and prediction for grade 4 titanium."""
from pathlib import Path
import json, numpy as np, matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
exec(open(HERE/"13_crack_speed_simulation.py").read().split('if __name__')[0])
z = np.load(RES/"crack_tip_tables.npz"); T = dict(zip(z["names"],z["T"])); P = json.load(open(RES/"predicted_growth.json")); L = P["leave_one_out"]
plt.rcParams.update({"font.size":8,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":7.5,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":400,"savefig.bbox":"tight"})
BL, OR, GY = "#08306B", "#B2560D", "#6B6B6B"; fig, (x,y) = plt.subplots(1,2,figsize=(6.6,4.0),layout="constrained"); k = np.geomspace(8,30,30)
for (n,v),c,ls,l in zip(L.items(),(BL,OR,"#2A7F62","#7A4FA3"),("-","--","-.",":"),("Ti-6Al-4V, Okazaki","Ti-6Al-4V, Ritchie","Ti-15Zr-4Nb-4Ta, Okazaki","Grade 2, Baptista")):
    x.plot(k,rate_fe(T[n],*MAT[n][:2],v["rho_um"]*1e-6,k)/MAT[n][2](k),color=c,ls=ls,lw=1.8,label=l)
f = P["factor_1sd"]; x.axhspan(1/f,f,color="#E4E4E4",lw=0,zorder=0); x.axhline(1,color="#444444",lw=.8); x.set(xscale="log",yscale="log",ylim=(.05,20),xlim=(8,30),xlabel="Stress intensity range (MPa\u221am)",ylabel="Predicted / measured growth rate")
x.set_yticks([.1,.3,1,3,10],["0.1","0.3","1","3","10"]); x.set_title("(a) Test on other titanium",loc="left",fontsize=9)
g = np.geomspace(6,30,40); c0 = np.interp(np.log(g),np.log(P["curve"]["dK"]),np.log(P["curve"]["plate"])); c0 = np.exp(c0)
y.fill_between(g,c0/f,c0*f,color="#F3D9C4",lw=0,label="typical error of the test"); y.plot(g,c0,color=OR,lw=2.4,label="predicted, grade 4 plate")
y.plot(g,8.14e-11*g**2.84,color=BL,lw=1.2,ls=":",label="measured, grade 2, Baptista"); y.plot(g,3.07e-11*g**3,color=BL,lw=1.2,label="measured, Ti-6Al-4V, Okazaki"); y.plot(g,5.2e-12*g**2.5*(g/.9)**.67,color=BL,lw=1.2,ls="--",label="measured, Ti-6Al-4V, Ritchie")
for A,th,top,c,l in ((3e-12,4.7,11,"#2A7F62","measured, grade 4 coarse, Fintova"),(1e-11,2.5,9,"#7A4FA3","measured, grade 4 ultrafine, Fintova")):
    r = A*(g**4-th**4); y.plot(g,r,color=c,lw=.8); y.plot(g[g<=top],r[g<=top],color=c,lw=2.6,label=l.replace("Fintova","Fintov\u00e1"))
y.set(xscale="log",yscale="log",xlim=(6,30),ylim=(5e-10,1e-5),xlabel="Stress intensity range (MPa\u221am)",ylabel="Growth rate (m per cycle)"); y.set_title("(b) Prediction for grade 4",loc="left",fontsize=9)
from matplotlib.ticker import NullFormatter
for a,t in ((x,[8,10,15,20,30]),(y,[6,10,15,20,30])): a.set_xticks(t,[str(i) for i in t]); a.xaxis.set_minor_formatter(NullFormatter()); a.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncols=1,handlelength=2.6)
x.yaxis.set_minor_formatter(NullFormatter())
# Shows: Predicted crack growth: two line plots against stress intensity range. Left, predicted over measured rate for four titanium data sets, each left out of the fit. Right, the grade 4 prediction with its error band against measured laws of grade 4 and other titanium.
# Methods:
# 1. A finite element model of the crack tip gave the stress and strain that the metal sees in each load cycle.
# 2. The fatigue properties were estimated from the tensile strength alone.
# 3. The size of the process zone was fitted on the other data sets, never on the one being tested.
# 4. Thin parts of the grade 4 lines extend the published equation beyond the tests.
# 5. The band is the root-mean-square mean error of the four tests, as a factor up and down.
fig.savefig(FIG/"Figure_S6.png")
