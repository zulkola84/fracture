"""Step 8: draw Figure 3 (femur-plate model) and Figure 9 (effect of the design)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle, Circle
exec(open(HERE/"femur_plate.py").read().split("class Construct")[0]); exec(open(HERE/"healing_model.py").read()); exec(open(HERE/"design_model.py").read())
plt.rcParams.update({"font.size":8,"axes.labelsize":8.5,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7.5,"legend.frameon":False,"savefig.dpi":400,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})
BL,OR,GR="#2166AC","#B2560D","#6B6B6B"
z=np.load(RES/"femur_plate_mesh.npz"); w=np.load(RES/"femur_plate_field.npz"); Xb,eb,ep=z["Xb"],z["eb"],z["ep"]; Y=z["Xp"]; x0=float(w["x0"]); Xq=np.c_[x0-Y[:,2],1+Y[:,1],ZF+Y[:,0]]; vm=w["vm"]; pts=w["pts"]
def skin(el):
    f=np.vstack([el[:,list(q)] for q in ((0,2,1),(0,1,3),(0,3,2),(1,2,3))]); own=np.tile(np.arange(len(el)),4); _,i,n=np.unique(np.sort(f,1),axis=0,return_index=True,return_counts=True); return f[i[n==1]],own[i[n==1]]
def draw(ax,parts,v,**k):
    v=un(np.array(v,float)); r=un(np.cross(-v,[0,0,1.])); u=np.cross(r,-v); P=[];C=[];D=[];E=[]
    for X,f,own,el,col,edge in parts:
        T=X[f]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); c=T.mean(1); cc=X[el[own][:,:4]].mean(1); n*=np.sign((n*(c-cc)).sum(1))[:,None]; n/=np.linalg.norm(n,axis=1)[:,None]; m=n@v>0
        sh=(.62+.38*np.clip(n@un(v+.6*u-.3*r),0,1))[:,None]; q=np.asarray(col) if np.ndim(col)==2 else np.tile(col,(len(f),1)); P.append(np.stack([T@r,T@u],-1)[m]); C.append(np.clip(q*sh,0,1)[m]); D.append((c@v)[m]); E+= [edge]*m.sum()
    P,C,D=np.concatenate(P),np.concatenate(C),np.concatenate(D); o=np.argsort(D); ax.add_collection(PolyCollection(P[o],facecolors=C[o],edgecolors=[E[i] for i in o],linewidths=.12)); return lambda p:(np.atleast_2d(p)@np.c_[r,u])
fb,ob=skin(eb); fp,op_=skin(ep); BONE=np.array([.93,.89,.80]); CAL=np.array([.87,.50,.20]); PLT=np.array([.62,.74,.86])
cb=np.where((abs(Xb[eb[ob][:,:4]].mean(1)[:,2]-ZF)<GAP/2)[:,None],CAL,BONE)
fig=plt.figure(figsize=(7.2,5.0)); v1=(-.80,.60,0)
x=fig.add_axes([0,.0,.40,.95]); pj=draw(x,[(Xb,fb,ob,eb,cb,"#8C8370"),(Xq,fp,op_,ep,PLT,"#3D5A78")],v1); x.set_aspect("equal"); x.axis("off"); x.set_xlim(-128,95); x.set_ylim(-432,112)
def arrow(p,d,t,off,L=62,c=OR): a=pj(np.array(p)-un(np.array(d,float))*L)[0]; b=pj(p)[0]; x.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color=c,lw=1.5,mutation_scale=9,shrinkA=0,shrinkB=0),zorder=9); x.text(a[0]+off[0],a[1]+off[1],t,color=c,fontsize=7.5,ha="center",va="center")
def pull(p,d,t,off,L=48,c=BL): a=pj(p)[0]; b=pj(np.array(p)+un(np.array(d,float))*L)[0]; x.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color=c,lw=1.5,mutation_scale=9,shrinkA=0,shrinkB=0),zorder=9); x.text(b[0]+off[0],b[1]+off[1],t,color=c,fontsize=7.5,ha="center",va="center")
arrow(HEAD+np.array([8,0,20]),[-54,-32.8,-229.2],"hip contact force\n2.38 body weights",(-58,-4)); pull(GT,[64.7,15.2,80.7],"abductors",(10,8)); lat=np.array([-13,2,-36]); pull(lat+np.array([-4,0,0]),[-.9,18.5,-92.9],"vastus\nlateralis",(40,38))
def note(p,t,xy,c="k"): x.annotate(t,pj(p)[0],xy,fontsize=7.5,color=c,ha="center",va="center",arrowprops=dict(arrowstyle="-",color=GR,lw=.6))
note([14,0,ZF],"callus in the\n6 mm gap",(-84,ZF+4),OR); note([x0-5,1,-262],"plate",(62,-270)); 
kz=Xb[:,2].min()+25; kn=pj([4,-8,kz])[0]; x.plot(*kn,marker="^",ms=9,color="k",zorder=10); x.text(kn[0]-2,-424,"knee centre held",fontsize=7.5,ha="center"); h=pj(HEAD)[0]; x.text(-104,12,"head guided\nalong the shaft",fontsize=7.5,ha="center",va="center"); x.annotate("",h,(-66,12),arrowprops=dict(arrowstyle="-",color=GR,lw=.6))
fig.text(.01,.965,"a",weight="bold",fontsize=10); fig.text(.04,.965,"Loads and supports",fontsize=8.5)
# b: plate stress
x=fig.add_axes([.42,.04,.27,.89]); el4=vm[fp[:,:3]].mean(1); cm=plt.get_cmap("YlOrRd"); cp=cm(np.clip(el4/800,0,1))[:,:3]; near=lambda X,f:abs(X[f].mean(1)[:,2]-ZF)<82
kb,kp=near(Xb,fb),near(Xq,fp); pj2=draw(x,[(Xb,fb[kb],ob[kb],eb,cb[kb],"#A39A86"),(Xq,fp[kp],op_[kp],ep,cp[kp],"none")],(-.93,.37,0)); x.set_aspect("equal"); x.axis("off"); x.set_xlim(-24,22); x.set_ylim(ZF-82,ZF+82)
fig.text(.44,.965,"b",weight="bold",fontsize=10); fig.text(.47,.965,"Plate stress, 12 MPa callus",fontsize=8.5)
ca=fig.add_axes([.49,-.005,.13,.014]); cbx=fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0,800),cm),cax=ca,orientation="horizontal",ticks=[0,400,800],extend="max"); cbx.set_label("Von Mises stress (MPa)",fontsize=7.5)
# c: screw layouts
x=fig.add_axes([.74,.03,.26,.89]); x.set_xlim(-2,46); x.set_ylim(-122,132); x.axis("off")
for k,(wl,h0) in enumerate(((33,1),(67,2),(100,3),(133,4))):
    cx=5+k*11.5; x.add_patch(Rectangle((cx-3.6,-108),7.2,216,fc="#DCE6EF",ec="k",lw=.8)); x.plot([cx-4.6,cx+4.6],[0,0],color=CAL,lw=3,zorder=0)
    for i in range(-6,7): s_=abs(i) in (h0,h0+1,h0+2); x.scatter(cx,i*PITCH,s=30,fc=BL if s_ else "white",ec="k",lw=.7,zorder=3)
    x.text(cx,113,f"{wl}",ha="center",fontsize=8,weight="bold" if wl==100 else None)
x.text(22,124,"Working length (mm)",ha="center",fontsize=8); x.text(22,-117,"filled: screw; bold: reference",ha="center",fontsize=7.5); fig.text(.735,.965,"c",weight="bold",fontsize=10); fig.text(.765,.965,"Screw layouts",fontsize=8.5)
fig.savefig(FIG/"Figure_3.png"); plt.close(fig)
# Figure 9
D=json.load(open(RES/"design_probabilities.json")); fig,ax=plt.subplots(1,3,figsize=(7.3,3.5),layout="constrained",width_ratios=[1,1,1.12]); LS=["-","--","-.",":",(0,(5,1,1,1,1,1))]
x=ax[0]; sel=(("working length 33 mm","33 mm"),("working length 67 mm","67 mm"),(REF,"100 mm (reference)"),("working length 133 mm","133 mm"),("gap 12 mm","100 mm, 12 mm gap")); g=np.linspace(0,np.log(17000),300)
for (n,l),co,s_ in zip(sel,("#9ECAE1","#4292C6","#08306B","#4D4D4D",OR),LS): c=CV[n]; x.plot(np.exp(g),100*np.exp(PI(c["lE"],np.log(c["out"]))(g))/_R["out"][0],ls=s_,color=co,label=l)
x.set_xscale("log"); x.set_yscale("log"); x.set_ylim(3,150); x.set_xlim(1,17000); x.set_yticks([5,10,20,50,100],["5","10","20","50","100"]); x.minorticks_off(); x.set_xlabel("Callus modulus (MPa)"); x.set_ylabel("Peak stress (% of reference start)"); x.legend(loc="upper center",bbox_to_anchor=(.5,-.2),title="Working length",title_fontsize=7.5)
x=ax[1]; q=np.linspace(.04,1,200); x.plot([0,100],[0,100],color=GR,lw=.8,label="equal"); x.plot(q*100,100*np.interp(q,SG,TABS[REF][0]),color="#08306B",label="peak stress"); cl=TABS["clamped support"][0]; x.plot(q*100,100*np.interp(q,SG,cl)/cl[-1],"--",color="#4292C6",label="peak stress, clamped femur"); x.plot(q*100,100*np.interp(q,SG,TABS[REF][1]),":",color=OR,label="axial part of the peak stress")
x.set_xlim(100,0); x.set_ylim(0,100); x.set_xlabel("Telemetry load share (%)"); x.set_ylabel("Model value (%)"); x.legend(loc="upper center",bbox_to_anchor=(.5,-.2))
x=ax[2]; nm=[("working length 33 mm","Working length 33 mm"),("working length 67 mm","Working length 67 mm"),(REF,"Reference (100 mm)"),("working length 133 mm","Working length 133 mm"),("gap 12 mm","Gap 12 mm"),("plate 4 mm from bone","Plate 4 mm from bone"),("plate 6 mm thick","Plate 6 mm thick")]
for i,(n,l) in enumerate(nm):
    for k,co,dy,h in (("normal","#4292C6",-.2,""),("delayed","#08306B",.2,"//")): p=D[n][k]["p"][2]*100; x.barh(i+dy,p,.38,color=co,hatch=h,edgecolor="white",lw=0,label=f"{k} healing" if i==0 else None); x.text(p+1.5,i+dy,f"{p:.0f}",va="center",fontsize=7)
x.set_yticks(range(len(nm)),[l for _,l in nm]); x.invert_yaxis(); x.set_xlim(0,100); x.set_xlabel("Fracture within 52 weeks (%)"); x.legend(loc="upper center",bbox_to_anchor=(.35,-.2))
for x,l,dx in zip(ax,"abc",(-.22,-.2,-.62)): x.text(dx,1.03,l,transform=x.transAxes,weight="bold",fontsize=10)
fig.savefig(FIG/"Figure_9.png"); plt.close(fig)
c=CV[REF]; print("callus modulus at which the reference plate reaches 811.7 MPa for 981 N:",float(np.exp(np.interp(-np.log(811.7),-np.log(c["out"]*.981),c["lE"]))))
