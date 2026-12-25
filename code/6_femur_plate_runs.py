"""Step 6: healing curves of the femur-plate model for the reference construct and the design variants (about 10 min)."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
exec(open(HERE/"femur_plate.py").read())
gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal",0)
Xb,eb=mesh_bone(); Xp,ep=mesh_plate(); np.savez(RES/"femur_plate_mesh.npz",Xb=Xb,eb=eb,Xp=Xp,ep=ep); print("bone",len(Xb),len(eb),"plate",len(Xp),len(ep),flush=True)
ES=[1.,2.,3.5,6.,12.,30.,100.,500.,17000.]; rows=[]; S=lambda a:[a,a+1,a+2,-a,-a-1,-a-2]
def sweep(name,C,holes,kind="physio"):
    C.screws(holes,kind=kind)
    for Ec in ES:
        r=C.solve(Ec); F,M=r["force"],r["moment"]
        rows.append(dict(design=name,Ec=Ec,F=F[2],My=M[1],Mx=M[0],**{q:r[q] for q in ("outer_post","outer_ant","inner_post","inner_ant","vm_hole")},ifm_far=r["ifm_far"][2],ifm_near=r["ifm_near"][2]))
    pd.DataFrame(rows).to_csv(RES/"femur_plate_sweep.csv",index=False); print(name,"done",flush=True)
C=Construct(Xb,eb,Xp,ep)
sweep("working length 100 mm",C,S(3)); C.solve(12.); np.savez(RES/"femur_plate_field.npz",u=C.u,vm=C.vm,op=C.op,os=C.os,pts=C.pts,x0=C.x0)
for wl,h in ((33,1),(67,2),(133,4)): sweep(f"working length {wl} mm",C,S(h))
sweep("clamped support",C,S(3),kind="clamped")
C=Construct(Xb,eb,Xp,ep,gap=12.); sweep("gap 12 mm",C,S(3))
C=Construct(Xb,eb,Xp,ep,off=4.); sweep("plate 4 mm from bone",C,S(3))
C=Construct(Xb,eb,Xp,ep,tp=6/5.12); sweep("plate 6 mm thick",C,S(3))
