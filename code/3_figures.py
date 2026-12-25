"""Step 3: draw Figures 1, 4 to 8, S1, S2 and S3 from the results of steps 1 and 2."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
import matplotlib.pyplot as plt, matplotlib.tri as mt, pandas as pd, numpy as np
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
exec(open(HERE/"crack3d.py").read()); HOLE_R=R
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

plt.rcParams.update({"font.size":8,"axes.labelsize":9,"axes.titlesize":9,"legend.fontsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":400,"savefig.bbox":"tight"}); FD=str(FIG)+"/"
def panel_letter(ax,l,dx=-.18,dy=1.04): ax.text(dx-(.05 if l!="a" else 0),dy,l,transform=ax.transAxes,weight="bold",fontsize=10)
B=["#9ECAE1","#4292C6","#2166AC","#08306B"]; OR="#B2560D"
fmt=FuncFormatter(lambda v,_:f"{v:g}")
def save(fig,n,w=0): fig.savefig(FD+n); plt.close(fig)
# ---------- Fig 4 stress intensity
def NRf(a,c,t,b,phi):
    r=a/c; Q=1+1.464*r**1.65; M1=1.13-.09*r; M2=-.54+.89/(.2+r); M3=.5-1/(.65+r)+14*(1-r)**24
    s=np.sin(phi); g=1+(.1+.35*(a/t)**2)*(1-s)**2; f=(r*r*np.cos(phi)**2+s*s)**.25; fw=np.sqrt(1/np.cos(np.pi*c/2/b*np.sqrt(a/t)))
    F=(M1+M2*(a/t)**2+M3*(a/t)**4)*f*g*fw; p=.2+r+.6*a/t; H1=1-.34*a/t-.11*r*a/t; H2=1+(-1.22-.12*r)*a/t+(.55-1.05*r**.75+.47*r**1.5)*(a/t)**2
    k=np.sqrt(np.pi*a*1e-3/Q)*F; return k,k*(H1+(H2-H1)*s**p)
ver=[]
for a,c in ((.5,.5),(1.,1.),(1.,2.),(1.5,2.),(2.,2.5),(2.,4.),(2.5,5.)):
    k=solve(a,c,hole=False,w=15.,f=.5); n_=np.array([NRf(a,c,T,15.,np.pi/2),NRf(a,c,T,15.,0.)]); ver+= [[a,c,l,ld,k[i,j],n_[i,j],k[i,j]/n_[i,j]-1] for i,l in enumerate(("depth","surface")) for j,ld in enumerate(("tension","bending"))]
ver=pd.DataFrame(ver,columns=["a_mm","c_mm","tip","load","K_FE","K_NewmanRaju","difference"]); ver.to_csv(RES/"verification_newman_raju.csv",index=False); print(ver.difference.describe(),"RMS",np.sqrt((ver.difference**2).mean()))
out,X,el,U,G=solve(1.2,1.8,f=.7,full=True)
u=U[:,1].reshape(-1,3); sx=np.zeros(len(X)); ct=np.zeros(len(X)); P4=np.array([[0,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
for j in range(4):
    d=dshape(P4[j]); Xe=X[el]; J=np.einsum("ki,ekj->eij",d,Xe); dx=np.einsum("eij,kj->eki",np.linalg.inv(J),d); gu=np.einsum("eki,ekj->eij",u[el],dx); s_=gu[:,[0,1,2],[0,1,2]]@D[0,:3]; np.add.at(sx,el[:,j],s_); np.add.at(ct,el[:,j],1)
sx/=np.maximum(ct,1)
from itertools import combinations
f3=np.vstack([el[:,list(q)] for q in combinations(range(4),3)]); on=(abs(X[f3,0])<1e-8).all(1); tr=f3[on]; tr=np.unique(np.sort(tr,1),axis=0)
def need(a,bm,th=3.6,phi=.15):
    a=np.atleast_1d(np.asarray(a,float)); l0=(th/(Y0*RUN))**2/np.pi*1e3; return th*np.sqrt(a/(a+l0))/(K(a,a,np.full(len(a),phi)).max(1)*S100*bm/100)
tarr=lambda e,t50: TAU(t50)*(-np.log(e))**(1/SH)
z_=np.load(RES/"risk_map.npz"); T5,TF,M=z_["T5"],z_["TF"],z_["M"]
import json
fig=plt.figure(figsize=(7.1,4.7)); x=fig.add_axes([0.005,0.01,.99,.98]); x.set_xlim(0,100); x.set_ylim(0,62); x.axis("off"); gc="#6B6B6B"; ar=dict(arrowstyle="-|>",color=gc,lw=1)
def box(a,b_,w,h,t,m,fc="white",ec=B[2],dy=2.4): x.add_patch(FancyBboxPatch((a,b_),w,h,boxstyle="round,pad=0.2",fc=fc,ec=ec,lw=.9)); x.text(a+w/2,b_+h-dy,t,ha="center",va="center",fontsize=7.6,weight="bold"); x.text(a+w/2,b_+(h-dy-1.4)/2,m,ha="center",va="center",fontsize=7,linespacing=1.25)
X4=(1,26.2,51.4,76.6); W4=22.3; mid=[a+W4/2 for a in X4]
for a,t,m in zip(X4,("Plate","Crack","Titanium","Patients"),("stress in implanted plate;\n1200 N bench test","3D finite element model;\nstress intensity table","published growth rate\nand threshold","load share (telemetry);\nstep counts")): box(a,51,W4,9.5,t,m,"#EAF2F9")
for a in mid: x.plot([a,a],[50.7,48.8],color=gc,lw=1)
x.plot([mid[0],mid[3]],[48.8]*2,color=gc,lw=1); x.annotate("",(50,46.4),(50,48.8),arrowprops=ar)
box(20,37.5,60,8.6,"Crack growth model, step by step","plate load falls as the bone heals; weight and steps rise with recovery")
x.plot([50,50],[37.2,35],color=gc,lw=1); x.plot([mid[0],mid[3]],[35]*2,color=gc,lw=1)
for a in mid: x.annotate("",(a,32.4),(a,35),arrowprops=ar)
for a,t,m in zip(X4,("Question 1","Question 2","Question 3","Question 4"),("When does a crack stop?\n\nload share at the threshold;\nequivalent cycles","Does delayed healing\nraise the risk?\n\n131,072 virtual patients\nper healing case","Healing or metal?\n\nSobol indices, for wide and\nnarrow healing spread","Does the design matter?\n\nfemur, plate and callus\nmodel; break-even")): box(a,14.5,W4,17.6,t,m,ec=OR)
for a in mid: x.plot([a,a],[14.2,12.4],color=gc,lw=1)
x.plot([mid[0],mid[3]],[12.4]*2,color=gc,lw=1); x.annotate("",(50,9.9),(50,12.4),arrowprops=ar)
box(9,1,82,8.6,"Do the findings hold?","load measured in patients; crack initiation; flaws at all holes; load rise; predicted growth rate; single settings",fc="#F4F4F4",ec=gc)
# Shows: Study workflow: block diagram. Four published inputs feed one crack growth model, which answers four research questions, followed by a check of the assumptions.
# Methods:
# 1. Drawn by hand from the study plan; it shows no data.
save(fig,"Figure_1.png")
fig,ax=plt.subplots(1,3,figsize=(7.2,3.0)); fig.subplots_adjust(left=.07,right=.99,bottom=.16,top=.86,wspace=.58)
x=ax[0]; Tt=mt.Triangulation(X[:,1],X[:,2],tr); th=np.linspace(0,np.pi/2,50); cf=x.tricontourf(Tt,sx,levels=np.linspace(-3,6,19),cmap="RdBu_r",extend="both"); x.triplot(Tt,lw=.2,color="#555555"); x.plot(HOLE_R+1.8*np.cos(th),1.2*np.sin(th),color="k",lw=1.6)
x.set_aspect("equal"); x.set_xlim(HOLE_R-.1,HW+.1); x.set_ylim(5.25,-.15); x.set_xlabel("From hole centre (mm)"); x.set_ylabel("Depth (mm)"); cb=fig.colorbar(cf,ax=x,orientation="vertical",shrink=.75,pad=.04,ticks=[-3,0,3,6]); cb.set_label("Axial / nominal bending stress",fontsize=7.5); x.text(0,1.06,"a",transform=x.transAxes,weight="bold",fontsize=10)
x=ax[1]
for (l,ld),m,co in zip((("depth","tension"),("depth","bending"),("surface","tension"),("surface","bending")),"osD^",(B[3],B[1],OR,"#E6A15C")): q=ver[(ver.tip==l)&(ver.load==ld)]; x.plot(q.K_NewmanRaju*1e3,q.K_FE*1e3,m,ms=4.5,color=co,label=f"{l}, {ld}",mec="k",mew=.3)
x.plot([0,200],[0,200],color=gc,lw=.8); x.set_xlim(0,130); x.set_ylim(0,200); x.set_xlabel("Newman–Raju K (10⁻³ √m)"); x.set_ylabel("Finite element K (10⁻³ √m)"); x.legend(loc="upper left",handletextpad=.3); x.text(0,1.06,"b",transform=x.transAxes,weight="bold",fontsize=10)
x=ax[2]
for q,s_ in ((1.,"-"),(.6,"--")):
    cc=np.geomspace(.05,3.4,60); o=np.ones(60); k=K(cc*q,cc,0*o)*1e3; x.plot(cc,k[:,0],s_,color=B[2],label=f"depth tip, a/c = {q:g}"); x.plot(cc,k[:,1],s_,color=OR,label=f"surface tip, a/c = {q:g}")
x.set_xlabel("Surface crack length c (mm)"); x.set_ylabel("K / peak hole stress (10⁻³ √m)"); x.set_ylim(0,110); x.set_xlim(0,3.5); x.legend(loc="upper left",handlelength=2); x.text(0,1.06,"c",transform=x.transAxes,weight="bold",fontsize=10)
save(fig,"Figure_S1.png")
t=np.linspace(0,40,300); T4=(6,10,16,24); d0=draw(0); LS=["-","--","-.",":"]
S_=np.array([share(q,d0["t50"]) for q in t])*100
fig,ax=plt.subplots(1,2,figsize=(7.0,2.9),layout="constrained"); x=ax[0]
x.fill_between(t,*np.percentile(S_,[25,75],1),color="#CFE1F0",lw=0,label="middle half of virtual patients")
x.plot(t,share(t,10.26)*100,color=B[2],label="fitted curve, mean patient"); x.plot([10.26,16.52,22.87],[50,25,10],"o",color=OR,ms=5,label="telemetry, mean times"); x.set_ylim(0,105); x.set_xlim(0,40); x.set_xlabel("Week after surgery"); x.set_ylabel("Plate load share (%)"); x.legend(loc="upper center",bbox_to_anchor=(.45,-.24)); panel_letter(x,"a",dx=-.17)
x=ax[1]
for q,co,s_ in zip(T4,B,LS): x.plot(t,8.117*78*weight(t,10.)*share(t,q),s_,color=co,label=f"half-time {q} weeks")
x.plot(t,8.117*78*weight(t,10.),color=OR,lw=1,label="no healing"); x.set_ylim(0,700); x.set_xlim(0,40); x.set_xlabel("Week after surgery"); x.set_ylabel("Peak stress at the hole (MPa)"); x.legend(loc="upper center",bbox_to_anchor=(.45,-.24),ncols=2); panel_letter(x,"b",dx=-.17)
save(fig,"Figure_4.png")
fig,ax=plt.subplots(1,2,figsize=(7.0,3.0),layout="constrained")
for q,co,s_ in zip(T4,B,LS):
    d=dict(t50=np.array([float(q)]),bm=np.array([78.]),act=np.ones(1),tf=np.array([10.]),a0=np.array([.2]),r10=np.array([np.sqrt(8e-9*5.6e-8)]),m=np.array([3.]),th=np.array([3.6]),phi=np.array([.15]),ks=np.ones(1),kic=np.array([60.]))
    r=run(d,trace=True,dtmax=.05); H=r[5]; ax[0].plot(H[:,0],H[:,2],s_,color=co,label=f"half-time {q} weeks"); ax[1].plot(H[:,0],H[:,4:6].max(1),s_,color=co)
    if np.isfinite(r[0][0]): ax[0].plot(H[-1,0],H[-1,2],"x",color="k",ms=6,mew=1.5,label="fracture"); ax[1].plot(H[-1,0],H[-1,4:6].max(),"x",color="k",ms=6,mew=1.5)
ax[1].axhline(3.6*np.sqrt(.2/(.2+(3.6/(Y0*RUN))**2/np.pi*1e3)),color=OR,lw=1,label="growth threshold, 0.2 mm crack")
ax[0].set_yscale("log"); ax[0].set_ylim(.15,5); ax[0].yaxis.set_major_locator(FixedLocator([.2,.5,1,2,4])); ax[0].yaxis.set_minor_locator(NullLocator()); ax[0].yaxis.set_major_formatter(fmt); ax[0].set_ylabel("Surface crack length (mm)"); ax[1].set_ylim(0,30); ax[1].set_ylabel("Stress intensity range (MPa√m)")
ax[0].legend(loc="upper center",bbox_to_anchor=(.45,-.22),ncols=2); ax[1].legend(loc="upper right")
for x,l in zip(ax,"ab"): x.set_xlim(0,40); x.set_xlabel("Week after surgery"); panel_letter(x,l,dx=-.17)
save(fig,"Figure_6.png")
# ---------- Fig 7
P=json.load(open(RES/"probabilities.json")); wk=np.linspace(0,52,157); lab=["Normal healing","Delayed (half-time ×2)","Stalled at 50% share","No healing"]; kws=[{},dict(t50f=2.),dict(floor=.5),dict(floor=1.)]; keys=["healing","delayed","plateau50","nonunion"]; cl=[B[1],B[2],B[3],OR]
fig,ax=plt.subplots(1,2,figsize=(7.0,2.9),layout="constrained"); x=ax[0]; cum=[]
for l,kw,co,s_ in zip(lab,kws,cl,LS):
    F=np.concatenate([run(draw(s),**kw)[0] for s in range(4)]); y=np.array([(F<=w).mean() for w in wk]); cum.append(y); x.plot(wk,y*100,s_,color=co,label=l)
x.set_xlabel("Week after surgery"); x.set_ylabel("Fractured plates (%)"); x.set_ylim(0,102); x.set_xlim(0,52); x.set_xticks([0,13,26,39,52]); x.legend(loc="upper center",bbox_to_anchor=(.45,-.24),ncols=2); panel_letter(x,"a",dx=-.17)
pd.DataFrame(np.c_[wk,np.array(cum).T],columns=["week"]+keys).to_csv(RES/"fracture_by_week.csv",index=False)
x=ax[1]; left=np.zeros(4); St=np.array([P[k]["state"] for k in keys])[:,[0,1,2,3]]*100; St=np.c_[St[:,0],St[:,1],St[:,2],St[:,3]]
for j,(n,co,h) in enumerate(zip(("No growth","Growth, then arrest","Still growing","Fracture"),("#D9D9D9","#9ECAE1","#2166AC",OR),("","//","xx",""))): x.barh(range(4),St[:,j],left=left,color=co,label=n,edgecolor="white",lw=.6,hatch=h); left+=St[:,j]
x.set_yticks(range(4),["Normal","Delayed","Stalled","None"]); x.set_ylabel("Healing"); x.invert_yaxis(); x.set_xlim(0,100); x.set_xlabel("Virtual patients at 52 weeks (%)"); x.legend(loc="upper center",bbox_to_anchor=(.45,-.24),ncols=2); panel_letter(x,"b",dx=-.25)
save(fig,"Figure_7.png")
# ---------- Fig 8
Q=pd.read_csv(RES/"sobol_fracture.csv"); nm=dict(t50="Healing half-time",body_mass="Body mass",activity="Activity level",t_fwb="Week of full weight",a0="Initial flaw size",growth_rate="Crack growth rate",m="Growth exponent",dKth="Growth threshold",axial_share="Axial stress share",stress_factor="Plate stress factor",KIc="Fracture toughness")
od=Q[Q.case=="healing"].sort_values("ST").input.tolist(); fig,ax=plt.subplots(1,2,figsize=(6.8,3.2),layout="constrained",sharey=True)
for x,c_,tt,l in zip(ax,("healing","delayed"),("Normal healing","Delayed healing"),"ab"):
    q=Q[Q.case==c_].set_index("input").loc[od]; y=np.arange(len(od)); x.errorbar(q.ST,y+.12,xerr=q.ST_ci,fmt="o",color=B[2],ms=4.5,lw=1,label="total"); x.errorbar(q.S1,y-.12,xerr=q.S1_ci,fmt="D",color=OR,ms=3.8,lw=1,mfc="white",label="first-order"); x.set_yticks(y,[nm[i] for i in od]); x.set_xlim(-.05,.95); x.set_xlabel("Sobol index of fracture by 52 weeks"); x.set_title(tt); x.grid(axis="y",color="#E8E8E8",lw=.6); x.set_axisbelow(True); panel_letter(x,l,dx=-.05 if l=="b" else -.12)
ax[0].legend(loc="lower right"); save(fig,"Figure_8.png")
# ---------- Fig 9
fig,ax=plt.subplots(1,2,figsize=(6.6,2.9),layout="constrained"); a=np.geomspace(.05,2.5,80); x=ax[0]
for bm,co,s_ in zip((60,78,100),(B[0],B[2],OR),LS): x.plot(a,need(a,bm)*100,s_,color=co,label=f"{bm} kg")
x.fill_between(a,need(a,78,2.5)*100,need(a,78,4.7)*100,color=B[2],alpha=.13,lw=0,label="78 kg, threshold 2.5–4.7"); x.set_xscale("log"); x.xaxis.set_major_locator(FixedLocator([.05,.1,.2,.5,1,2])); x.xaxis.set_minor_locator(NullLocator()); x.xaxis.set_major_formatter(fmt); x.set_ylim(0,100); x.set_xlabel("Crack size (mm)"); x.set_ylabel("Load share needed for arrest (%)"); x.legend(loc="upper right"); panel_letter(x,"a",dx=-.17)
x=ax[1]; q=np.linspace(4,30,60)
for s0,co,s_ in zip((.1,.2,.5,1.),B,LS): x.plot(q,tarr(need(s0,78)[0],q),s_,color=co,label=f"{s0:g} mm crack")
x.set_xlabel("Healing half-time (weeks)"); x.set_ylabel("Week when arrest is reached"); x.set_ylim(0,70); x.set_xlim(4,30); x.legend(loc="upper left"); panel_letter(x,"b",dx=-.17); save(fig,"Figure_5.png")
# ---------- Fig 10
fig,x=plt.subplots(figsize=(4.4,3.2),layout="constrained"); lv=[0,1,5,10,25,50,75,100]; from matplotlib.colors import BoundaryNorm
cm_=plt.get_cmap("YlOrRd"); cf=x.contourf(T5,TF,M*100,levels=lv,cmap=cm_,norm=BoundaryNorm(lv,256)); c1=x.contour(T5,TF,M*100,levels=[5,10,25,50],colors="k",linewidths=.8); x.clabel(c1,fmt=lambda v:f"{v:g}%",fontsize=7.5); x.set_xlabel("Healing half-time (weeks)"); x.set_ylabel("Week of full weight bearing"); cb=fig.colorbar(cf,ax=x,ticks=lv); cb.set_label("Fracture within 52 weeks (%)")
save(fig,"Figure_S2.png",4.4)
# ---------- Fig 12
sc=P["scen"]; prs=[("Crack growth law","slowest growth law","fastest growth law","slowest / fastest"),("Plate stress","stress -20%","stress +20%","−20% / +20%"),("Step counts",None,"ankle-fracture step counts","— / ankle-fracture series"),("Week of full weight","full weight at 14 weeks","full weight at 6 weeks","14 / 6"),("Initial flaw (mm)","flaw 0.05-0.1 mm","flaw 0.25-0.5 mm","0.05–0.1 / 0.25–0.5"),("Initial load","initial load 10%","initial load 50%","10% / 50%"),("Axial stress share","no axial share","axial share 0.3","0 / 0.3"),("Healing curve shape","healing shape 1.2","healing shape 2.0","1.2 / 2.0"),("Growth threshold","threshold 4.7","threshold 2.5","4.7 / 2.5"),("Short-crack correction","no short-crack correction",None,"off / —")]
bs=P["healing"]["p"][2]*100; fig,x=plt.subplots(figsize=(6.4,3.2),layout="constrained")
for i,(n,lo,hi,t_) in enumerate(prs):
    v=[sc[k]["p"][2]*100 if k else bs for k in (lo,hi)]; x.plot(v,[i,i],color="#9A9A9A",lw=5,solid_capstyle="butt",alpha=.5); x.plot(v[0],i,"o",color=B[1],ms=5); x.plot(v[1],i,"s",color=OR,ms=5)
x.axvline(bs,color="k",lw=.8); x.set_yticks(range(len(prs)),[f"{n}: {t_}" for n,_,_,t_ in prs]); x.invert_yaxis(); x.set_xlim(0,35); x.set_xlabel("Fracture within 52 weeks, normal healing (%)"); x.plot([],[],"o",color=B[1],label="first setting"); x.plot([],[],"s",color=OR,label="second setting"); x.legend(loc="lower right")
save(fig,"Figure_S3.png",6.5)
