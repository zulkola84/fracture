"""Stress intensity table for a 6 mm thick plate (about 20 s)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np
exec(open(HERE/"crack3d.py").read()); exec(open(HERE/"healing_model.py").read().split("def K(")[0]); k0 = np.array([KTT,KTB])
t6 = 6.; cg, rg = np.exp(CG), np.exp(RG); lim = round(4.4*t6/5.12,2); F6 = np.full((len(cg),len(rg),2,2),np.nan)
for i,cc in enumerate(cg):
    for j,q in enumerate(rg):
        if cc*q > lim: continue
        try: k = solve(cc*q,cc,t=t6,f=.7)
        except Exception: k = solve(cc*q,cc*1.0005,t=t6,f=.62)
        F6[i,j] = k/np.sqrt(np.pi*min(cc*q,cc)*1e-3)
    ok = np.where(~np.isnan(F6[i,:,0,0]))[0]
    for j in range(len(rg)):
        if np.isnan(F6[i,j,0,0]): F6[i,j] = F6[i,ok[-1]]
r = (F6[0,3]/(FT[0,3]*k0)).mean(0); F6 /= k0*r; print("peak stress factors", k0*r); np.savez(RES/"K_table_6mm.npz",FT=F6,alim=lim)
