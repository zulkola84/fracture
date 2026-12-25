"""Crack growth with the plate stress taken from the femur-plate-callus model (femur_plate_sweep.csv).
Telemetry gives the plate bending share over time. The reference construct turns it into a callus modulus,
and every design is then loaded through the same callus history. Needs healing_model.py in the same namespace."""
import pandas as pd
SW = pd.read_csv(Path(__file__).resolve().parent.parent/"results"/"femur_plate_sweep.csv")
REF = "working length 100 mm"
def curves(name):
    d = SW[SW.design==name].sort_values("Ec"); o = d[["outer_post","outer_ant"]].values; w = o.argmax(1); r = np.arange(len(d))
    top = o[r,w]; bot = d[["inner_post","inner_ant"]].values[r,w]
    return dict(lE=np.log(d.Ec.values), out=top, ax=(top+bot)/2, My=d.My.values, ifm=d.ifm_far.values)
CV = {n: curves(n) for n in SW.design.unique()}; _R = CV[REF]
_g = np.linspace(_R["lE"][0], _R["lE"][-1], 2000)
from scipy.interpolate import PchipInterpolator as PI
_m = PI(_R["lE"], np.log(_R["My"]))(_g); _s = np.exp(_m-_m[0])                # bending share against log modulus
def modulus(s): return np.interp(-np.asarray(s), -_s, _g)                      # log callus modulus that gives share s
SG = np.linspace(0, 1, 4001)
def tables(name):
    c = CV[name]; e = modulus(SG); o = PI(c["lE"], np.log(c["out"]))(e)
    return np.exp(o)/_R["out"][0], PI(c["lE"], c["ax"]/c["out"])(e)            # stress relative to the reference start, axial fraction
TABS = {n: tables(n) for n in CV}
class Plate:
    """Swap the stress intensity table and depth limit for another plate thickness."""
    def __init__(s, FTn, alim): s.F, s.alim = FTn, alim
# d["t0"], if given, is the week in which the crack starts (initiation stage of 9_review_checks.py)
def run_design(d, name=REF, tend=52., floor=0., t50f=1., grow=0.05, dtmax=0.1, plate=None, trace=False):
    global FT
    so, ph = TABS[name]; keep = FT; alim = 4.4
    if plate is not None: FT = plate.F; alim = plate.alim
    n = len(d["a0"]); a = d["a0"].copy(); c = a.copy(); t = np.array(d.get("t0",np.zeros(n)),float); tf = np.full(n,np.inf); T50 = d["t50"]*t50f
    l0 = (d["th"]/(Y0*RUN))**2/np.pi*1e3; act = np.where(t < tend)[0]; last = np.zeros(n); H = []; C = d["r10"]*1e3/10**d["m"]
    while len(act):
        i = act; x = share(t[i],T50[i],floor)*4000; j0 = np.minimum(x.astype(int),3999); w = x-j0
        rel = so[j0]*(1-w)+so[j0+1]*w; phi = ph[j0]*(1-w)+ph[j0+1]*w
        s = S100*d["bm"][i]/100*d["ks"][i]*weight(t[i],d["tf"][i])*rel
        k = K(a[i],c[i],phi)*s[:,None]; mn = np.minimum(a[i],c[i]); th = d["th"][i]*np.sqrt(mn/(mn+l0[i]))
        v = np.where(k > th[:,None], C[i][:,None]*k**d["m"][i][:,None], 0.)*(steps(t[i])*d["act"][i]/2*7)[:,None]
        br = (k.max(1) >= d["kic"][i]) | (c[i] >= 3.9) | (a[i] >= alim); tf[i[br]] = t[i[br]]
        if trace: H.append([t[0],a[0],c[0],s[0],k[0,0],k[0,1],th[0]])
        dt = np.minimum(dtmax, grow/np.maximum(np.maximum(v[:,0]/a[i],v[:,1]/c[i]),1e-12)); last[i[v.max(1) > 0]] = t[i[v.max(1) > 0]]
        go = ~br; j = i[go]; a[j] += v[go,0]*dt[go]; c[j] += v[go,1]*dt[go]; t[j] += dt[go]; act = j[t[j] < tend]
    FT = keep; st = np.where(np.isfinite(tf),3,np.where(np.maximum(a,c) <= d["a0"]*1.0001,0,np.where(last > tend-.25,2,1)))
    return (tf,a,c,st,last,np.array(H)) if trace else (tf,a,c,st,last)
