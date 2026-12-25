"""Step 10: draw Figure S5 from the checks of step 9."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
src = open(HERE/"9_review_checks.py").read(); part = src.split("# ---------- ")            # reuse the set-up and the initiation functions of step 9
exec(part[0]); exec("# "+[q for q in part if q.startswith("C.")][0].split("C = {}\n")[0])
import matplotlib.pyplot as plt, csv
R_ = json.load(open(RES/"review_checks.json"))
plt.rcParams.update({"font.size":8,"axes.labelsize":9,"axes.titlesize":9,"legend.fontsize":8,"xtick.labelsize":8,"ytick.labelsize":8,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":400,"savefig.bbox":"tight"})
BL = ["#6BAED6","#2171B5","#08306B"]; OR = "#B2560D"; GY = "#6B6B6B"
# fracture weeks without healing: flaw at surgery, and crack started by fatigue on a damaged surface
def weeks(kd):
    q = []
    for k in range(4):
        d = draw(k)
        if kd: ti = initiation(d,kd,floor=1.); d["a0"] = np.full(len(ti),.1); d["t0"] = np.where(np.isfinite(ti),ti,1e9)
        r = run_design(d,tend=104.,floor=1.)[0]; q.append(r[r<=104])
    return np.concatenate(q)
grid = np.arange(0,105,1); CUR = {n: np.array([(w<=g).mean()*100 for g in grid]) for n,w in (("flaw at surgery",weeks(0)),("1.5",weeks(1.5)),("1.22",weeks(1.22)),("1.0",weeks(1.)))}
with open(RES/"fracture_timing.csv","w",newline="") as f: w = csv.writer(f); w.writerow(["week",*CUR]); w.writerows([[int(g),*(round(float(CUR[n][a]),2) for n in CUR)] for a,g in enumerate(grid)])
print({n: round(float(v[26]),1) for n,v in CUR.items()}, "retrieved", round(100*12/49,1))
fig, ax = plt.subplots(1,3,figsize=(7.2,3.3),layout="constrained")
x = ax[0]; LB = {"flaw at surgery":("flaw present at surgery",OR,"-"),"1.5":("damage factor 1.5",BL[0],"-."),"1.22":("damage factor 1.22",BL[1],"--"),"1.0":("no surface damage",BL[2],"-")}
for n,(l,c_,s_) in LB.items(): x.plot(grid,CUR[n],s_,color=c_,lw=1.6,label=l)
x.plot([26],[100*12/49],"D",color="k",ms=6,mfc="w",mew=1.4,label="retrieved plates",zorder=5)
x.set(xlabel="Week after surgery",ylabel="Fractures so far (%)",xlim=(0,104),ylim=(0,103)); x.set_xticks([0,26,52,78,104])
x = ax[1]; b = R_["B_healing_spread"]; cv = np.array([float(q)*100 for q in b])
for key,l,c_,m_,s_ in (("healing","healing half-time",BL[1],"o","-"),("growth","four growth properties",OR,"s","--")):
    v = np.array([b[q][key] for q in b]); x.errorbar(cv,v[:,0],[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt=m_+s_,color=c_,ms=4.5,lw=1.5,capsize=2,label=l)
x.set(xlabel="Spread in healing half-time (CV, %)",ylabel="Total Sobol index",xlim=(5,60),ylim=(0,.9)); x.set_xticks([10,20,30,40,55])
x = ax[2]; w = [33,67,100,133]
S = (("starting stress × 2.96",[R_["A_start_stress"]["11.17"]["designs"][n][0] for n in WL],GY,"^",":"),("flaws at all empty holes",[R_["D_all_holes"][n]["all"][0] for n in WL],BL[0],"s","-."),("reference",[R_["D_all_holes"][n]["one"][0] for n in WL],BL[2],"o","-"),("crack starts later, factor 2",[R_["C_designs_kd2"][n]["P52"][0] for n in WL],OR,"D","--"))
for l,v,c_,m_,s_ in S: x.plot(w,v,m_+s_,color=c_,ms=4.5,lw=1.5,label=l)
x.set(xlabel="Working length (mm)",ylabel="Fracture by week 52 (%)",xlim=(25,141),ylim=(0,103)); x.set_xticks(w)
for q,l in zip(ax,"abc"): q.text(-.33,1.06,l,transform=q.transAxes,weight="bold",fontsize=10); q.legend(loc="upper center",bbox_to_anchor=(.45,-.27),handlelength=2.6)
# Shows: Checks of the assumptions: three line plots. Fracture timing without healing, total Sobol index against healing spread, fracture against working length. The longest working length has the lowest fracture probability under all four assumptions.
# Changed: shorter axis labels, more room for the legends.
# Methods:
# 1. Fracture weeks come from 32,768 virtual patients per curve without healing, counted up to week 104; each curve is a share of its own fractures.
# 2. Later crack starts use a damage sum with the published fatigue-life slope of the plate; the damage factor multiplies the stress.
# 3. The retrieval point is the share of 49 retrieved plates that had not passed six months.
# 4. Sobol indices use the telemetry curve; bars are 95% bootstrap intervals.
# 5. Working lengths are compared for normal healing with the femur model stresses.
fig.savefig(FIG/"Figure_S5.png")
