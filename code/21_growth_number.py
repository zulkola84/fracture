"""Step 21: equivalent cycles, a general criterion for a crack under a falling load (about 1 min).
Without a threshold the Paris law separates into a load part and a crack part.
Neq = integral of (w s)^m dN over 52 weeks: number of cycles at the full early load that would grow the crack as much as the real, falling load does.
Nf = integral of da / (C (k S0)^m) from a0 to the critical size: life of the same crack at the constant full early load.
The plate is expected to fracture if Neq/Nf > 1 and the crack to arrest if Neq/Nf < 1. Nf assumes that the crack stays quarter-circular.
The ratio is compared with the full simulation (two crack tips, threshold, toughness) for the same virtual patients."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, json
exec(open(HERE/"healing_model.py").read()); exec(open(HERE/"design_model.py").read())
from scipy.stats import qmc
AG = np.geomspace(.05,3.9,240); TG = np.linspace(0,52,1041)
def resistance(a0, m, phi, tip="max"):
    """F in cycles x MPa^m, per patient; tip: which crack tip sets the growth."""
    n = len(a0); out = np.zeros(n); K1 = np.stack([K(np.full(n,a),np.full(n,a),phi) for a in AG],1)     # n x grid x tip
    k = K1.max(2) if tip == "max" else K1[:,:,1] if tip == "surface" else K1.mean(2)
    f = k**(-m[:,None]); seg = (f[:,1:]+f[:,:-1])/2*np.diff(AG); cum = np.c_[np.zeros(n),np.cumsum(seg,1)]
    i0 = np.array([np.interp(np.log(x),np.log(AG),cum[j]) for j,x in enumerate(a0)]); return cum[:,-1]-i0
def demand(d, rel=lambda s: s, t50f=1., floor=0.):
    x = np.array([rel(share(t,d["t50"]*t50f,floor))*weight(t,d["tf"]) for t in TG]); dN = np.array([steps(t) for t in TG])[:,None]*d["act"]/2*7
    C = d["r10"]*1e3/10**d["m"]; S0 = S100*d["bm"]/100*d["ks"]; y = x**d["m"]*dN; return C*S0**d["m"]*((y[1:]+y[:-1])/2*(TG[1]-TG[0])).sum(0)
def draw(s, n=2**13): return sample_inputs(qmc.Sobol(len(NAMES),seed=100+s).random(n))
def compare(G, fr): 
    s = G > 1; return dict(P_model=round(100*fr.mean(),2), P_number=round(100*s.mean(),2), agree=round(100*(s==fr).mean(),2), missed=round(100*(fr&~s).mean(),2), false_alarm=round(100*(s&~fr).mean(),2), fracture_if_below_1=round(100*fr[~s].mean(),2))
def curve(r, fr, e=np.geomspace(.05,20,27)):
    j = np.digitize(r,e)-1; return [[float(np.sqrt(e[b]*e[b+1])),int((j==b).sum()),round(100*float(fr[j==b].mean()),2)] for b in range(len(e)-1) if (j==b).sum() >= 200]
if __name__ == "__main__":
    D = [draw(k) for k in range(4)]; cat = {k: np.concatenate([d[k] for d in D]) for k in D[0]}; n = len(cat["a0"]); O = {}; R = {t: resistance(cat["a0"],cat["m"],cat["phi"],t) for t in ("surface","max","mean")}; keep = {}
    def add(nm, q, fr):
        O[nm] = {t: compare(q/R[t],fr) for t in R}; g = q/R["surface"]; O[nm]["counts"] = dict(n=n,fractured=int(fr.sum()),fractured_below_1=int((fr&(g<=1)).sum()),fractured_below_1_max_tip=int((fr&(q/R["max"]<=1)).sum()),lowest_ratio_of_a_fractured_plate=round(float(g[fr].min()),3),highest_ratio_of_a_surviving_plate=round(float(g[~fr].max()),3))
        O[nm]["curve"] = curve(g,fr); keep[nm] = g; keep[nm+" fractured"] = fr; print(nm,O[nm]["surface"],O[nm]["max"],O[nm]["counts"],flush=True)
    for nm,kw in {"normal":{},"delayed":dict(t50f=2.),"stalled":dict(floor=.5),"none":dict(floor=1.)}.items(): add(nm,demand(cat,**kw),np.isfinite(run(cat,**kw)[0])); O[nm]["P_model_without_threshold"] = round(100*np.isfinite(run(dict(cat,th=np.full(n,1e-6)),**kw)[0]).mean(),2); print(O[nm]["P_model_without_threshold"])
    for w in (33,67,133):
        nm = f"working length {w} mm"; add(nm,demand(cat,rel=lambda s: np.interp(s,SG,TABS[nm][0])),np.isfinite(run_design(cat,nm)[0]))
    # one patient of 78 kg, mid-range material, full weight bearing at week 10
    T = np.arange(4,40.01,.5); one = lambda t50, **kw: dict(dict(t50=np.atleast_1d(t50).astype(float)), **{k: np.full(np.size(t50),v) for k,v in dict(bm=78.,act=1.,tf=10.,r10=2.1e-8,m=3.,th=3.6,phi=.15,ks=1.,kic=60.,a0=.2,**{}).items()} | {k: np.full(np.size(t50),v) for k,v in kw.items()})
    C0 = 2.1e-8*1e3/10**3*(S100*.78)**3; Neq = demand(one(T))/C0; AA = np.array([.05,.1,.2,.5]); Nf = resistance(AA,np.full(4,3.),np.full(4,.15),"surface")/C0
    tc = [float(np.interp(x,Neq,T)) for x in Nf]; sim = []
    for a in AA:
        lo,hi = 4.,60.
        for _ in range(12):
            mid = (lo+hi)/2; f = np.isfinite(run(one(mid,a0=a))[0][0]); lo,hi = (lo,mid) if f else (mid,hi)
        sim.append(hi)
    O["patient"] = dict(half_time=T.tolist(),Neq=Neq.round(0).tolist(),flaw=AA.tolist(),Nf=Nf.round(0).tolist(),limit_half_time_criterion=np.round(tc,2).tolist(),limit_half_time_simulation=np.round(sim,2).tolist(),Neq_constant=float(demand(one(10.),floor=1.)[0]/C0),Neq_6_10_16_24=[float(np.interp(x,T,Neq)) for x in (6,10,16,24)])
    print({k:v for k,v in O["patient"].items() if k not in ("half_time","Neq")})
    json.dump(O,open(RES/"growth_number.json","w"),indent=1); np.savez_compressed(RES/"growth_number_patients.npz",t50=cat["t50"],a0=cat["a0"],**keep)
