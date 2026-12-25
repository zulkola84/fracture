"""Step 9: checks of the main assumptions (about 5 min).
A starting stress, B spread in healing, C crack initiation, D flaws at every empty hole, E load rise after healing."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, json
exec(open(HERE/"healing_model.py").read()); exec(open(HERE/"design_model.py").read())
from scipy.stats import qmc
draw = lambda s, n=2**13: sample_inputs(qmc.Sobol(len(NAMES),seed=100+s).random(n))
def ci(x): x = np.asarray(x); return [round(100*float(x.mean()),2), round(100*float(stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))),2)]
OUT = {}; WL = [f"working length {w} mm" for w in (33,67,100,133)]
# ---------- A. callus modulus at which the published 811.7 MPa applies
c = CV[REF]; fac = lambda E: float(c["out"][0]/np.exp(PI(c["lE"],np.log(c["out"]))(np.log(E))))
wk = np.arange(0,52.01,.5)
def peak(d, f=1., t50f=1.):                     # largest elastic hole stress of each patient, reference construct
    so = TABS[REF][0]; m = 0
    for t in wk: m = np.maximum(m, S100*d["bm"]/100*d["ks"]*f*weight(t,d["tf"])*np.interp(share(t,d["t50"]*t50f),SG,so))
    return m
A = {}
for E in (1.,3.,5.,11.17):
    f = fac(E); r = {}
    for h, tf_ in (("normal",1.),("delayed",2.)):
        P = []; Y = []; med = []
        for k in range(4):
            d = draw(k); d["ks"] = d["ks"]*f; q = run_design(d,t50f=tf_)[0]; P.append((q<=52).mean()); med.append(np.median(q[np.isfinite(q)])); Y.append((peak(d,1.,tf_)>900).mean())
        r[h] = dict(P52=ci(P), median_week=round(float(np.mean(med)),1), above_900MPa=ci(Y))
    if E in (1.,11.17):
        r["designs"] = {}
        for n in WL:
            P = []
            for k in range(4): d = draw(k); d["ks"] = d["ks"]*f; P.append((run_design(d,n)[0]<=52).mean())
            r["designs"][n] = ci(P)
    A[str(E)] = dict(stress_factor=round(f,3), **r); print("A",E,A[str(E)],flush=True)
OUT["A_start_stress"] = A
# ---------- B. total Sobol index of healing and of the four growth properties for a narrower spread in healing
def ST(cv, N=2**15):
    U = qmc.Sobol(22,seed=5).random(N); X,Y = U[:,:11],U[:,11:]
    def f(u): d = sample_inputs(u); m,s = ln_par(10.26,10.26*cv); d["t50"] = np.exp(m+s*stats.norm.ppf(np.clip(u[:,0],1e-9,1-1e-9))); return (run(d)[0]<=52).astype(float)
    y = f(X); o = []; rg = np.random.default_rng(0)
    for g in ([0],[5,6,7,10]):
        C = X.copy(); C[:,g] = Y[:,g]; z = (y-f(C))**2; bs = []
        for _ in range(300): i = rg.integers(0,N,N); bs.append(.5*z[i].mean()/y[i].var())
        o.append([round(float(.5*z.mean()/y.var()),3), *np.percentile(bs,[2.5,97.5]).round(3).tolist()])
    return dict(P52=round(100*float(y.mean()),2), healing=o[0], growth=o[1])
OUT["B_healing_spread"] = {}
for cv in (5.68/10.26,.4,.3,.2,.1): OUT["B_healing_spread"][f"{cv:.2f}"] = ST(cv); print("B",cv,OUT["B_healing_spread"][f"{cv:.2f}"],flush=True)
# ---------- C. initiation stage: Miner sum with the Basquin slope of the same plate (Bologna 2023), anchored at the survived bench test
B_GOOD, B_GERB = .088, .059; DS0, N0_ = RUN, 1e6; tg = np.arange(0,104.01,.25)
def initiation(d, kd, f=1., t50f=1., floor=0., b=B_GOOD):
    """Week in which the damage sum reaches 1. kd multiplies the stress for surface damage; f is the starting stress factor of part A."""
    so = TABS[REF][0] if "name" not in d else TABS[d["name"]][0]; D = np.zeros(len(d["bm"])); ti = np.full(len(D),np.inf)
    for t in tg[:-1]+.125:
        s = kd*f*S100*d["bm"]/100*d["ks"]*weight(t,d["tf"])*np.interp(share(t,d["t50"]*t50f,floor),SG,so)
        D += steps(t)*d["act"]/2*7*.25*(s/DS0)**(1/b)/N0_; ti[(D>=1)&~np.isfinite(ti)] = t
    return ti
HC = dict(normal={}, delayed=dict(t50f=2.), stalled=dict(floor=.5), none=dict(floor=1.))
def two_stage(kd, f, kw, ai=.1, b=B_GOOD, name=REF, reps=4):
    P52=[]; P104=[]; I=[]; late=[]; med=[]
    for k in range(reps):
        d = draw(k); d["name"] = name; ti = initiation(d,kd,f,b=b,**kw); d.pop("name"); d["ks"] = d["ks"]*f; d["a0"] = np.full(len(ti),ai); d["t0"] = np.where(np.isfinite(ti),ti,1e9)
        q = run_design(d,name,tend=104.,**kw)[0]; q = np.where(q>104,np.inf,q); I.append((ti<=52).mean()); P52.append((q<=52).mean()); P104.append((q<=104).mean()); g = q[np.isfinite(q)]
        late.append((g>26).mean() if len(g)>=20 else np.nan); med.append(np.median(g) if len(g)>=20 else np.nan)
    n = lambda x: None if np.isnan(x).any() else round(float(np.mean(x)),3)
    return dict(started52=ci(I), P52=ci(P52), P104=ci(P104), late_share=n(late), median_week=n(med))
C = {}
for lab, f in (("start",1.),("callus 11 MPa",fac(11.17))):
    for kd in (1.,1.22,1.5,2.):
        for h, kw in HC.items(): C[f"{lab}|{kd}|{h}"] = two_stage(kd,f,kw); print("C",lab,kd,h,C[f"{lab}|{kd}|{h}"],flush=True)
OUT["C_initiation"] = C
OUT["C_designs_kd2"] = {n: two_stage(2.,1.,{},name=n) for n in WL}; print("C designs",OUT["C_designs_kd2"],flush=True)
OUT["C_variants_kd2_delayed"] = dict(crack_005=two_stage(2.,1.,HC["delayed"],ai=.05), crack_02=two_stage(2.,1.,HC["delayed"],ai=.2), gerber=two_stage(2.,1.,HC["delayed"],b=B_GERB)); print("C var",OUT["C_variants_kd2_delayed"],flush=True)
# ---------- D. independent flaws at every empty hole of the bridge (uniform bridge moment, largest flaw decides)
rng = np.random.default_rng(7); Dd = {}
for n, m in zip(WL,(1,3,5,7)):
    one, al_ = [], []
    for k in range(16):
        d = draw(k); one.append((run_design(d,n)[0]<=52).mean()); d["a0"] = .05*10**rng.random((2**13,m)).max(1); al_.append((run_design(d,n)[0]<=52).mean())
    Dd[n] = dict(empty_holes=m, one=ci(one), all=ci(al_)); print("D",n,Dd[n],flush=True)
OUT["D_all_holes"] = Dd
# ---------- E. load rise of 57% from week 26 (105 to 165 N in Wan 2022, load case C)
w0 = weight; E_ = {}
for h in ("normal","delayed"):
    a = []; b_ = []; re = []
    for k in range(4):
        d = draw(k); r0 = run_design(d,**HC[h]); weight = lambda t, tf: w0(t,tf)*np.where(np.asarray(t)>=26,165/105,1.); r1 = run_design(d,**HC[h]); weight = w0
        arr = (r0[3]==1)&(r0[4]<26); a.append((r0[0]<=52).mean()); b_.append((r1[0]<=52).mean()); re.append((r1[4][arr]>26.2).mean())
    E_[h] = dict(P52=ci(a), P52_rise=ci(b_), arrested_by_26_that_restart=ci(re)); print("E",h,E_[h],flush=True)
OUT["E_load_rise"] = E_
json.dump(OUT,open(RES/"review_checks.json","w"),indent=1); print("DONE")
