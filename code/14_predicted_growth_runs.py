"""Step 14: process zone fitted on four other titanium data sets, leave-one-out test, prediction for grade 4, and the healing model rerun with it (about 5 min)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, json, csv
exec(open(HERE/"13_crack_speed_simulation.py").read().split('if __name__')[0])
from scipy.optimize import minimize_scalar
z = np.load(RES/"crack_tip_tables.npz"); T = dict(zip(z["names"],z["T"])); KK = np.geomspace(8,30,12); TEST = [n for n in MAT if MAT[n][2]]
lr = lambda n, rho, k=KK: np.log10(rate_fe(T[n],*MAT[n][:2],rho,k)/MAT[n][2](k))
def fit(ns): return 10**minimize_scalar(lambda x: np.mean([lr(n,10**x)**2 for n in ns]),bounds=(-6,-4),method="bounded").x
OUT = {}; rho = fit(TEST); OUT["rho_um"] = rho*1e6; loo = {}
for n in TEST:
    r = fit([m for m in TEST if m != n]); e = lr(n,r); loo[n] = dict(rho_um=r*1e6, mean_ratio=float(10**e.mean()), min_ratio=float(10**e.min()), max_ratio=float(10**e.max()), rms_factor=float(10**np.sqrt((e**2).mean())))
OUT["leave_one_out"] = loo; sd = float(np.sqrt(np.mean([np.log10(v["mean_ratio"])**2 for v in loo.values()]))); OUT["sd_log10"] = sd; OUT["factor_1sd"] = 10**sd
OUT["rms_factor_all"] = float(10**np.sqrt(np.mean([np.log10(v["rms_factor"])**2 for v in loo.values()])))
kf = np.geomspace(6,30,30); G4 = {}
for n in ("grade 4 annealed","grade 4 cold-worked","grade 4 plate"):
    y = rate_fe(T[n],*MAT[n][:2],rho,kf); m, c = np.polyfit(np.log10(kf/10),np.log10(y),1); G4[n] = dict(rate10=float(rate_fe(T[n],*MAT[n][:2],rho,10.)[0]), rate20=float(rate_fe(T[n],*MAT[n][:2],rho,20.)[0]), fit_rate10=float(10**c), fit_m=float(m))
OUT["grade4"] = G4; print(json.dumps(OUT,indent=1))
if (RES/"crack_tip_tables_fine.npz").exists():
    f = np.load(RES/"crack_tip_tables_fine.npz"); OUT["mesh_check"] = {n: [float(x) for x in rate_fe(t,*MAT[n][:2],rho,[6,10,20,30.])/rate_fe(T[n],*MAT[n][:2],rho,[6,10,20,30.])] for n,t in zip(f["names"],f["T"])}; print(OUT["mesh_check"])
# ---------- healing model with the predicted curve; the error factor is lognormal with the leave-one-out standard deviation
src = open(HERE/"healing_model.py").read()+"\n"+open(HERE/"design_model.py").read(); old = 'C[i][:,None]*k**d["m"][i][:,None]'; assert src.count(old) == 2
CUR = None; KG = np.geomspace(1.5,75,300)
def GROW(k, i, d, C):
    if CUR is None: return C[i][:,None]*k**d["m"][i][:,None]
    return np.exp(np.interp(np.log(np.maximum(k,1.5)),np.log(KG),np.log(CUR)))*1e3*d["fac"][i][:,None]          # mm/cycle
exec(src.replace(old,"GROW(k,i,d,C)"))
from scipy.stats import qmc
PRED = {n: rate_fe(T[n],*MAT[n][:2],rho,np.minimum(KG,35)) for n in G4}; PRED = {n: v*np.where(KG>35,(KG/35)**2.5,1) for n,v in PRED.items()}
def draw(s, n=2**13): return sample_inputs(qmc.Sobol(len(NAMES),seed=100+s).random(n))
def ci(x): x = np.asarray(x); return [round(100*float(x.mean()),2), round(100*float(stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))),2)]
def prob(curve, spread=0., shift=1., reps=4, design=None, law_=None, **kw):
    global CUR
    CUR = curve; P = []
    for k in range(reps):
        d = draw(k)
        if law_: d["r10"] = np.full(2**13,law_[0]*10**law_[1]); d["m"] = np.full(2**13,law_[1])
        u = (d["r10"]/8e-9); u = np.log(u)/np.log(7) if not law_ else np.full(2**13,.5)                       # the growth-rate coordinate now carries the model error
        d["fac"] = shift*10**(spread*stats.norm.ppf(np.clip(u,1e-6,1-1e-6))); r = run(d,**kw) if design is None else run_design(d,design,**kw); P.append((r[0]<=52).mean())
    CUR = None; return ci(P)
HC = dict(normal={}, delayed=dict(t50f=2.), stalled=dict(floor=.5), none=dict(floor=1.)); pl = PRED["grade 4 plate"]; f1 = 10**sd; R = {}
for h,kw in HC.items():
    R[h] = dict(published_range=prob(None,**kw), predicted=prob(pl,**kw), predicted_with_error=prob(pl,sd,**kw), low=prob(pl,0,1/f1,**kw), high=prob(pl,0,f1,**kw), annealed=prob(PRED["grade 4 annealed"],**kw),
                law_4p31em11_3p5=prob(None,law_=(4.31e-11,3.5),**kw), law_4p2em15_6p8=prob(None,law_=(4.2e-15,6.8),**kw)); print(h,R[h],flush=True)
OUT["P52_telemetry_curve"] = R
WL = [f"working length {w} mm" for w in (33,67,100,133)]
OUT["P52_designs"] = {lab: {n: prob(pl,s,g,design=n) for n in WL} for lab,s,g in (("predicted",0.,1.),("with_error",sd,1.),("low",0.,1/f1),("high",0.,f1))}; print(OUT["P52_designs"],flush=True)
def ST(N=2**15):                                        # total Sobol indices of healing and of the growth properties with the predicted law and its error
    global CUR
    CUR = pl; U = qmc.Sobol(22,seed=5).random(N); X_,Y_ = U[:,:11],U[:,11:]; o = {}
    def f(u): d = sample_inputs(u); d["fac"] = 10**(sd*stats.norm.ppf(np.clip(u[:,5],1e-6,1-1e-6))); return (run(d)[0]<=52).astype(float)
    y = f(X_); rg = np.random.default_rng(0)
    for lab,g in (("healing",[0]),("growth",[5,7,10])):
        C_ = X_.copy(); C_[:,g] = Y_[:,g]; q = (y-f(C_))**2; bs = [.5*q[i].mean()/y[i].var() for i in (rg.integers(0,N,N) for _ in range(300))]; o[lab] = [round(float(.5*q.mean()/y.var()),3),*np.percentile(bs,[2.5,97.5]).round(3).tolist()]
    CUR = None; return o
OUT["sobol_total"] = ST(); print(OUT["sobol_total"]); OUT["curve"] = dict(dK=KG.tolist(),plate=pl.tolist())
json.dump(OUT,open(RES/"predicted_growth.json","w"),indent=1); print("DONE")
