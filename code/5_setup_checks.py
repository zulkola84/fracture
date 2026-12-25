"""Step 5: check that the stress intensity does not depend on the model length or on the integration domain."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, pandas as pd
src=open(HERE/"crack3d.py").read(); exec(src)
g={}; exec(src.replace("ro = 0.55*min(a,c)","ro = RO*min(a,c)"),g); rows=[]
for a,c in ((.2,.2),(1.,1.),(1.2,1.8),(2.,2.)):
    b=solve(a,c,f=.7)
    for ln in (30.,60.,80.): rows.append(["half length (mm)",ln,a,c,*(100*(solve(a,c,ln=ln,f=.7)/b-1)).ravel()])
    for ro in (.35,.45,.75): g["RO"]=ro; rows.append(["domain radius / min(a,c)",ro,a,c,*(100*(g["solve"](a,c,f=.7)/b-1)).ravel()])
d=pd.DataFrame(rows,columns=["setting","value","a_mm","c_mm","Ka_tension_change_%","Ka_bending_change_%","Kc_tension_change_%","Kc_bending_change_%"]).round(3); d.to_csv(RES/"setup_checks.csv",index=False)
print(d.set_index("setting").iloc[:,3:].abs().max(axis=1).groupby(level=0).max())
