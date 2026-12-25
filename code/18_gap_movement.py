"""Step 18: movement and callus strain in the fracture gap for the working lengths and the design variants (about 10 min).
Same model, mesh and callus moduli as step 6. Values are for 1000 N body weight at the walking peak; the model is linear, so they scale with load."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
exec(open(HERE/"femur_plate.py").read())
gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal",0)
z=np.load(RES/"femur_plate_mesh.npz"); Xb,eb,Xp,ep=z["Xb"],z["eb"],z["Xp"],z["ep"]
ES=[1.,2.,3.5,6.,12.,30.,100.,500.,17000.]; rows=[]; FLD={}; S=lambda a:[a,a+1,a+2,-a,-a-1,-a-2]
def gap_strain(C,u):
    ge=np.where(C.gapgp.any(1))[0]; ub=u[:3*len(C.Xb)].reshape(-1,3); ue=ub[C.eb[ge]].reshape(len(ge),30); E=[];W=[];P=[]
    for g,p in enumerate(GPT):
        B,det=bmat(C.Xb,C.eb[ge],p); E.append(np.einsum("eij,ej->ei",B,ue)); W.append(det/24); P.append(np.einsum("k,ekj->ej",shp(p),C.Xb[C.eb[ge]]))
    return np.concatenate(E),np.concatenate(W),np.concatenate(P)
def faces(C,u):
    """Mean movement of the upper relative to the lower bone end: nodes shared by gap and bone elements."""
    ge=C.gapgp.any(1); n=np.intersect1d(np.unique(C.eb[ge]),np.unique(C.eb[~ge])); X=C.Xb[n]; up=X[:,2]>C.zf; ub=u[:3*len(C.Xb)].reshape(-1,3)[n]; o={}
    fit=lambda m:np.linalg.lstsq(np.c_[np.ones(m.sum()),X[m,:2]],ub[m],rcond=None)[0]                    # movement as a plane over the section
    d=fit(up)-fit(~up); c=X[:,:2].mean(0); xf=X[:,0].max()
    ctr=d[0]+c@d[1:]; far=d[0]+np.array([xf,c[1]])@d[1:]; near=d[0]+np.array([X[:,0].min(),c[1]])@d[1:]
    return dict(ax_centre=ctr[2],ax_far=far[2],ax_near=near[2],shear_x=ctr[0],shear_y=ctr[1],shear=np.hypot(ctr[0],ctr[1]))
def sweep(name,C,holes):
    C.screws(holes)
    for Ec in ES:
        r=C.solve(Ec); e,w,p=gap_strain(C,C.u_full if hasattr(C,"u_full") else C.u); FLD[f"{name}|{Ec:g}"]=e.astype("f4"); FLD[f"{name}|w"]=w.astype("f4"); FLD[f"{name}|x"]=p.astype("f4")
        rows.append(dict(design=name,Ec=Ec,gap=C.gap,My=r["moment"][1],ifm_far=r["ifm_far"][2],**faces(C,C.u)))
    pd.DataFrame(rows).to_csv(RES/"gap_movement.csv",index=False); np.savez_compressed(RES/"gap_strain.npz",**FLD); print(name,"done",flush=True)
C=Construct(Xb,eb,Xp,ep)
for wl,h in ((100,3),(33,1),(67,2),(133,4)): sweep(f"working length {wl} mm",C,S(h))
C=Construct(Xb,eb,Xp,ep,gap=12.); sweep("gap 12 mm",C,S(3))
C=Construct(Xb,eb,Xp,ep,off=4.); sweep("plate 4 mm from bone",C,S(3))
C=Construct(Xb,eb,Xp,ep,tp=6/5.12); sweep("plate 6 mm thick",C,S(3))
