"""Step 1: verify the crack model against the Newman-Raju equations and build the stress intensity table (about 1 min)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"; FIG = HERE.parent/"figures"
import numpy as np, pandas as pd
exec(open(HERE/"crack3d.py").read())
def NR(a,c,t,b,phi):
    r=a/c; Q=1+1.464*r**1.65; M1=1.13-.09*r; M2=-.54+.89/(.2+r); M3=.5-1/(.65+r)+14*(1-r)**24
    s=np.sin(phi); g=1+(.1+.35*(a/t)**2)*(1-s)**2; f=(r*r*np.cos(phi)**2+s*s)**.25; fw=np.sqrt(1/np.cos(np.pi*c/2/b*np.sqrt(a/t)))
    F=(M1+M2*(a/t)**2+M3*(a/t)**4)*f*g*fw; p=.2+r+.6*a/t; H1=1-.34*a/t-.11*r*a/t; H2=1+(-1.22-.12*r)*a/t+(.55-1.05*r**.75+.47*r**1.5)*(a/t)**2
    H=H1+(H2-H1)*s**p; k=np.sqrt(np.pi*a*1e-3/Q)*F; return k,k*H
ver = []
for a,c in ((.5,.5),(1.,1.),(1.,2.),(1.5,2.),(2.,2.5),(2.,4.),(2.5,5.)):
    k = solve(a,c,hole=False,w=15.,f=.5); n_ = np.array([NR(a,c,T,15.,np.pi/2),NR(a,c,T,15.,0.)])
    ver += [[a,c,l,ld,k[i,j],n_[i,j],k[i,j]/n_[i,j]-1] for i,l in enumerate(("depth","surface")) for j,ld in enumerate(("tension","bending"))]
ver = pd.DataFrame(ver,columns=["a_mm","c_mm","tip","load","K_FE","K_NewmanRaju","difference"]); ver.to_csv(RES/"verification_newman_raju.csv",index=False)
print("RMS difference",np.sqrt((ver.difference**2).mean()),"largest",ver.difference.abs().max())
import numpy as np, pandas as pd
cg=np.array([.05,.1,.2,.4,.7,1.1,1.6,2.2,2.8,3.4,3.9]); rg=np.array([.25,.4,.6,.85,1.15,1.6,2.3])
tab=np.full((len(cg),len(rg),2,2),np.nan); rows=[]; fails=[]
for i,c in enumerate(cg):
    for j,q in enumerate(rg):
        a=c*q
        if a>4.4: continue
        try: tab[i,j]=solve(a,c,f=.7)
        except Exception as e: 
            try: tab[i,j]=solve(a,c*1.0005,f=.62)
            except Exception as e2: fails.append((a,c,str(e2)[:60])); continue
        rows.append([a,c,*tab[i,j].ravel()])
df=pd.DataFrame(rows,columns=["depth_a_mm","surface_c_mm","Ka_tension","Ka_bending","Kc_tension","Kc_bending"]); df.to_csv(RES/"stress_intensity_table.csv",index=False)
np.savez(RES/"K_table.npz",cg=cg,rg=rg,tab=tab)
print(len(df),"runs; fails",fails)
A,C=np.meshgrid(rg,cg); 
for k,n in ((0,"Ka_T"),(1,"Ka_B"),(2,"Kc_T"),(3,"Kc_B")): print(n); print((tab.reshape(len(cg),len(rg),4)[:,:,k]/np.sqrt(np.pi*(np.minimum(A*C,C))*1e-3)).round(2))