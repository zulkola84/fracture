"""Step 19: healing that responds to the movement of each design (about 10 min).
The initial interfragmentary strain of each patient and design comes from step 18 (callus 1 MPa, partial weight bearing). A published relation turns it into a
relative healing time T. The healing half-time of a patient with design d is t50*T(strain_d)/T(strain_reference), so the reference construct keeps the telemetry data.
Rules: "slows"    movement slows healing: 7 to 31% strain took 1.86 times as long (sheep tests of Claes 1997 as simulated by Morgan 2024, gaps 1 and 2 mm); constant below 7%, linear above
       "moderate" moderate movement is best: Steiner 2014, 3 mm gap, axial stiffness turned into strain with 840 N
       "helps"    opposite sign of the first rule (bounding case)"""
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
import numpy as np, json, pandas as pd, sys
exec(open(HERE/"healing_model.py").read()); exec(open(HERE/"design_model.py").read())
from scipy.stats import qmc
_k = np.load(RES/"K_table_6mm.npz"); P6 = Plate(_k["FT"], float(_k["alim"]))
G = pd.read_csv(RES/"gap_movement.csv"); G = G[G.Ec==1].set_index("design")
EPS = (-G.ax_centre/G.gap).to_dict(); EPSF = (-G.ax_far/G.gap).to_dict()                    # strain per 1000 N body weight, centre and far cortex
strain = lambda n, bm, w0=W0, tab=EPS: tab[n]*bm*9.81/1000*w0
SL = ((102/55+136/73)/2-1)/(.31-.07)
def T(e, rule, m=1.):
    if rule == "same": return np.ones_like(e)
    if rule == "moderate": return np.interp(e,[0,.09,.11,.28,.42,.98,1.4],[1.5,1.5,1,1,1.5,2,2])
    t = 1+m*SL*np.maximum(np.asarray(e)-.07,0); return t if rule == "slows" else 1/t
def factor(n, bm, rule, **k): m = k.pop("m",1.); return T(strain(n,bm,**k),rule,m)/T(strain(REF,bm,**k),rule,m)
def draw(s, n=2**13): return sample_inputs(qmc.Sobol(len(NAMES),seed=100+s).random(n))
def runs(name, rule, reps=16, t50f=1., **k):
    p = []
    for s in range(reps): d = draw(s); d["t50"] = d["t50"]*factor(name,d["bm"],rule,**dict(k)); p.append((run_design(d,name,t50f=t50f,plate=P6 if "6 mm thick" in name else None)[0] <= 52).mean())
    return np.array(p)*100
def ci(x): return [round(float(x.mean()),2), round(float(stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))),2)]
if __name__ == "__main__":
    WL = [f"working length {w} mm" for w in (33,67,100,133)]; DS = WL+["plate 4 mm from bone","plate 6 mm thick"]; O = dict(slope_per_unit_strain=SL, strain_78kg={n: float(strain(n,78.)) for n in DS}, strain_far_78kg={n: float(strain(n,78.,tab=EPSF)) for n in DS},
        shear_over_axial={n: float(G.shear[n]/-G.ax_centre[n]) for n in DS}, factor_78kg={r: {n: float(factor(n,78.,r)) for n in DS} for r in ("slows","moderate","helps")}); RAW = {}
    print(json.dumps(O),flush=True)
    for r in ("same","slows","moderate","helps"):
        O[r] = {}
        for n in DS:
            if r != "same" and n == REF: O[r][n] = O["same"][n]; RAW[f"{r}|{n}|1"] = RAW[f"same|{n}|1"]; RAW[f"{r}|{n}|2"] = RAW[f"same|{n}|2"]; continue
            a, b = runs(n,r), runs(n,r,t50f=2.); RAW[f"{r}|{n}|1"], RAW[f"{r}|{n}|2"] = a, b; O[r][n] = dict(normal=ci(a), delayed=ci(b))
        print(r,{n: (v["normal"],v["delayed"]) for n,v in O[r].items()},flush=True)
        O[r]["133 minus 100"] = dict(normal=ci(RAW[f"{r}|{WL[3]}|1"]-RAW[f"{r}|{REF}|1"]), delayed=ci(RAW[f"{r}|{WL[3]}|2"]-RAW[f"{r}|{REF}|2"]))
    # sensitivity of the first rule: initial load, place where movement is read, strength of the effect (four sequences)
    S = {}; base = runs(REF,"same",4).mean(); S["reference"] = float(base)
    for l,k in (("initial load 20%",dict(w0=.2)),("initial load 50%",dict(w0=.5)),("movement at the far cortex",dict(tab=EPSF)),("half the effect",dict(m=.5)),("double the effect",dict(m=2.)),("four times the effect",dict(m=4.))): S[l] = {n: round(float(runs(n,"slows",4,**k).mean()),2) for n in WL if n != REF}
    print(S,flush=True); O["sensitivity"] = S
    B = {}
    for n in (WL[3],WL[1],WL[0]):                                                            # strength of the effect at which the design equals the reference
        lo, hi = 0., 30.; sg = np.sign(runs(n,"slows",4,m=0.).mean()-base)
        if np.sign(runs(n,"slows",4,m=hi).mean()-base) == sg: B[n] = None; continue
        for _ in range(9): q = (lo+hi)/2; lo, hi = (q,hi) if np.sign(runs(n,"slows",4,m=q).mean()-base) == sg else (lo,q)
        B[n] = round((lo+hi)/2,2)
    O["effect_multiplier_at_equality"] = B; print(B); json.dump(O,open(RES/"movement_healing.json","w"),indent=1); np.savez(RES/"movement_healing_runs.npz",**RAW)
