"""Step 2: fracture probabilities, scenarios, Sobol indices, arrest limits and risk map (about 5 min)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
import numpy as np
exec(open(HERE/"healing_model.py").read())

import json, csv
from scipy.stats import qmc
OUT={}; W=(13,26,52); N0=2**13
def draw(s,n=N0): return sample_inputs(qmc.Sobol(len(NAMES),seed=100+s).random(n))
def prob(mod=None,reps=16,n=N0,**kw):
    P=[]; S=[]
    for s in range(reps):
        d=draw(s,n)
        if mod: mod(d)
        r=run(d,**kw); P.append([(r[0]<=w).mean() for w in W]); S.append([(r[3]==k).mean() for k in range(4)])
    P=np.array(P); h=stats.t.ppf(.975,reps-1)*P.std(0,ddof=1)/np.sqrt(reps)
    return dict(p=P.mean(0).round(4).tolist(),half=h.round(4).tolist(),state=np.mean(S,0).round(4).tolist())
def st(**v):
    def f(d):
        for a,b in v.items(): d[a]=b(d[a]) if callable(b) else np.full(len(d["a0"]),float(b))
    return f
fl=lambda lo: (lambda x: lo*2**(np.log(x/.05)/np.log(10)))
for k,kw in dict(healing={},delayed=dict(t50f=2.),nonunion=dict(floor=1.),plateau50=dict(floor=.5)).items(): OUT[k]=prob(**kw); print(k,OUT[k])
SC={"flaw 0.05-0.1 mm":st(a0=fl(.05)),"flaw 0.1-0.2 mm":st(a0=fl(.1)),"flaw 0.25-0.5 mm":st(a0=fl(.25)),
 "threshold 4.7":st(th=4.7),"threshold 2.5":st(th=2.5),"slowest growth law":st(r10=8.0e-9),"fastest growth law":st(r10=5.6e-8),
 "stress -20%":st(ks=lambda x:.8*x),"stress +20%":st(ks=lambda x:1.2*x),
 "full weight at 6 weeks":st(tf=6),"full weight at 14 weeks":st(tf=14),"no axial share":st(phi=0),"axial share 0.3":st(phi=.3)}
OUT["scen"]={k:prob(m,4) for k,m in SC.items()}; OUT["scen"]["no short-crack correction"]=prob(None,4,short=False)
for nm,sh in (("healing shape 1.2",1.2),("healing shape 2.0",2.0)): SH=sh; OUT["scen"][nm]=prob(None,4)
SH=1.5
for nm,w0 in (("initial load 10%",.1),("initial load 50%",.5)): W0=w0; OUT["scen"][nm]=prob(None,4)
W0=.3; sv=STEP_T,STEP_V; STEP_T,STEP_V=[0,6,13,26],[498,1576,4164,5734]; OUT["scen"]["ankle-fracture step counts"]=prob(None,4); OUT["nonunion_ankle"]=prob(None,4,floor=1.); STEP_T,STEP_V=sv
for k,v in OUT["scen"].items(): print(k,v["p"],v["half"])
json.dump(OUT,open(RES/"probabilities.json","w"),indent=1)
from SALib.sample import sobol as ss; from SALib.analyze import sobol as sa
rows=[]
for lab,kw in (("healing",{}),("delayed",dict(t50f=2.))):
    pr=dict(num_vars=len(NAMES),names=NAMES,bounds=[[0,1]]*len(NAMES)); U_=ss.sample(pr,2**13,calc_second_order=False,seed=3); y=(run(sample_inputs(U_),**kw)[0]<=52).astype(float)
    s=sa.analyze(pr,y,calc_second_order=False,seed=3); print(lab,"var",y.var())
    for i,nm in enumerate(NAMES): rows.append([lab,nm,*(round(float(s[k][i]),4) for k in("S1","S1_conf","ST","ST_conf"))]); print("  ",rows[-1])
    print("   sum S1",sum(s["S1"]))
    # grouped total: material = growth_rate,m,dKth,KIc -> closed first-order by pick-freeze
    g=[NAMES.index(x) for x in ("growth_rate","m","dKth","KIc")]; q=qmc.Sobol(2*len(NAMES),seed=9).random(2**15); A,B=q[:,:11],q[:,11:]; f=lambda u:(run(sample_inputs(u),**kw)[0]<=52).astype(float)
    ya=f(A); 
    for nm,gg in (("healing t50",[0]),("material group",g)):
        AB=A.copy(); AB[:,gg]=B[:,gg]; BA=B.copy(); BA[:,gg]=A[:,gg]; yab=f(AB); yba=f(BA); V=ya.var(); r_=dict(closed=(ya*yba).mean()-ya.mean()*yba.mean(),total=.5*((ya-yab)**2).mean())
        bs=[]; rg_=np.random.default_rng(0)
        for _ in range(300): i=rg_.integers(0,len(ya),len(ya)); v=ya[i].var(); bs.append([((ya[i]*yba[i]).mean()-ya[i].mean()*yba[i].mean())/v,.5*((ya[i]-yab[i])**2).mean()/v])
        ci=np.percentile(bs,[2.5,97.5],0).round(3).tolist(); print("   group",nm,round(r_["closed"]/V,3),round(r_["total"]/V,3),ci); OUT.setdefault("groups",{})[lab+"|"+nm]=dict(S=r_["closed"]/V,T=r_["total"]/V,ci=ci)
with open(RES/"sobol_fracture.csv","w",newline="") as f_: w=csv.writer(f_); w.writerow(["case","input","S1","S1_ci","ST","ST_ci"]); w.writerows(rows)
# required load share for arrest, full weight, mid-range material (dKth 3.6), quarter-circular crack
def need(a,bm,th=3.6,phi=.15):
    a=np.atleast_1d(np.asarray(a,float)); l0=(th/(Y0*RUN))**2/np.pi*1e3; return th*np.sqrt(a/(a+l0))/(K(a,a,np.full(len(a),phi)).max(1)*S100*bm/100)
print("required share",{(a,b):need(a,b)[0].round(3) for a in(.05,.1,.2,.5,1,2) for b in(60,78,100)})
print("range th",[ (th,need(.2,78,th)[0].round(3)) for th in(2.5,4.7)])
tarr=lambda e,t50: TAU(t50)*(-np.log(e))**(1/SH); print("week when share reached, .2mm 78kg",[(t,tarr(need(.2,78)[0],t).round(1)) for t in(6,10,16,24)])
# risk map: t50 x week of full weight
T5=np.array([4,6,8,10,12,14,16,18,20,24,28,32]); TF=np.array([2,4,6,8,10,12,14,16,20,24]); M=np.zeros((len(TF),len(T5)))
d0=draw(0)
for i,tf_ in enumerate(TF):
    for j,t5 in enumerate(T5): d=dict(d0); d["tf"]=np.full(N0,float(tf_)); d["t50"]=np.full(N0,float(t5)); M[i,j]=(run(d)[0]<=52).mean()
print(M.round(2)); np.savez(RES/"risk_map.npz",T5=T5,TF=TF,M=M)
A0=np.array([.05,.07,.1,.14,.2,.28,.4,.5]); Mf=np.zeros((4,len(A0)))
for i,(kw) in enumerate((dict(),dict(t50f=2.),dict(floor=.5),dict(floor=1.))):
    for j,a in enumerate(A0): d=dict(d0); d["a0"]=np.full(N0,a); Mf[i,j]=(run(d,**kw)[0]<=52).mean()
print(Mf.round(3)); np.savez(RES/"flaw_curves.npz",A0=A0,M=Mf)
print("step size",[(g_,[(run(d0,grow=g_,dtmax=x)[0]<=w).mean().round(4) for w in W]) for g_,x in((.05,.1),(.02,.05),(.01,.02))])
r=run(d0); g=(r[3]==1); print("arrested: week median, IQR",np.percentile(r[4][g],[25,50,75]).round(1),"final c",np.percentile(r[2][g],[25,50,75]).round(2)); f=r[0][np.isfinite(r[0])]; print("fracture week",np.percentile(f,[5,25,50,75,95]).round(1)); r=run(d0,floor=1.); print("nonunion fracture wk",np.percentile(r[0],[5,25,50,75,95]).round(1))
json.dump(OUT,open(RES/"probabilities.json","w"),indent=1)