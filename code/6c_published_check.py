"""Step 6c: comparison with a published distal femur model (steel plate, 4 mm gap, 1634 N along the bone), on two fine meshes (about 5 min)."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
exec(open(HERE/"femur_plate.py").read())
gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal",0); z=np.load(RES/"femur_plate_mesh.npz"); out=[]
for hg in (1.3,.95):
    Xb,eb=mesh_bone(hg=hg); C=Construct(Xb,eb,z["Xp"],z["ep"],gap=4.,Ep=193e3); C.screws([3,4,5,-3,-4,-5])
    for Ec in (1.,10.,100.): r=C.solve(Ec,load="axial",bw=1634.); out.append(dict(gap_element_mm=hg,Ec=Ec,vm=round(float(r["vm_hole"]),1),ifm_far=round(float(r["ifm_far"][2]),2))); print(out[-1],flush=True)
    pd.DataFrame(out).to_csv(RES/"check_steel_plate_4mm_gap.csv",index=False)
