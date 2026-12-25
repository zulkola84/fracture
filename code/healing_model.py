"""Healing-coupled probabilistic crack growth at the hole of a titanium femoral locking plate.
Needs K_table.npz (from crack3d.py). Lengths mm, stress MPa, K MPa sqrt(m), time weeks. ASSUMED inputs are marked."""
import numpy as np
from scipy import stats
from pathlib import Path
_z = np.load(Path(__file__).resolve().parent.parent/"results"/"K_table.npz")
CG, RG, TAB = np.log(_z["cg"]), np.log(_z["rg"]), _z["tab"].copy()
KTT, KTB = 3.816, 2.699                  # uncracked peak / gross nominal stress, tension and bending (crack3d.py)
_c, _r = np.exp(CG)[:,None], np.exp(RG)[None,:]
FT = TAB/np.sqrt(np.pi*np.minimum(_c*_r,_c)*1e-3)[:,:,None,None]
for i in range(len(CG)):                 # depths beyond 4.4 mm: hold the last computed ratio
    ok = np.where(~np.isnan(FT[i,:,0,0]))[0]
    for j in range(len(RG)):
        if np.isnan(FT[i,j,0,0]): FT[i,j] = FT[i,ok[-1]]
FT[...,0] /= KTT; FT[...,1] /= KTB       # K per unit PEAK hole-edge stress

def K(a, c, phi):
    """K per MPa of uncracked peak stress at (depth tip, surface tip); phi = axial share of the peak stress."""
    x = np.clip(np.log(c),CG[0],CG[-1]); y = np.clip(np.log(a/c),RG[0],RG[-1])
    i = np.clip(np.searchsorted(CG,x)-1,0,len(CG)-2); j = np.clip(np.searchsorted(RG,y)-1,0,len(RG)-2)
    u = ((x-CG[i])/(CG[i+1]-CG[i]))[:,None]; v = ((y-RG[j])/(RG[j+1]-RG[j]))[:,None]
    P = phi[:,None]
    g = lambda i,j: FT[i,j,:,0]*P+FT[i,j,:,1]*(1-P)
    f = (1-u)*(1-v)*g(i,j)+u*(1-v)*g(i+1,j)+(1-u)*v*g(i,j+1)+u*v*g(i+1,j+1)
    return np.maximum(f,0)*np.sqrt(np.pi*np.minimum(a,c)*1e-3)[:,None]

S100 = 811.7                             # peak stress of the implanted plate at 100 kg (Bologna 2023, FE)
RUN = 0.9*857.8                          # stress range at the hole in the survived 1200 N, R = 0.1, 1e6-cycle test
Y0 = float(np.mean(K(np.array([.05]),np.array([.05]),np.array([0.])))/np.sqrt(np.pi*5e-5))
SH = 1.5; TAU = lambda t50: t50/np.log(2)**(1/SH)
share = lambda t, t50, floor=0.: floor+(1-floor)*np.exp(-(t/TAU(t50))**SH)       # plate load share
STEP_T, STEP_V = [2,26], [687,2430]       # steps/day, 107 lower-extremity fractures incl. femur (Brodke 2025); constant outside
steps = lambda t: np.interp(t,STEP_T,STEP_V)
W0 = 0.3                                 # ASSUMED initial load fraction
weight = lambda t, tf: np.clip(W0+(1-W0)*t/tf,0,1)

def ln_par(m, s): v = np.log(1+(s/m)**2); return np.log(m)-v/2, np.sqrt(v)
NAMES = ["t50","body_mass","activity","t_fwb","a0","growth_rate","m","dKth","axial_share","stress_factor","KIc"]
def sample_inputs(u):
    q = stats.norm.ppf(np.clip(u,1e-9,1-1e-9)); U = lambda i,a,b: a+(b-a)*u[:,i]; lu = lambda i,a,b: a*(b/a)**u[:,i]
    m1,s1 = ln_par(10.26,5.68); m2,s2 = ln_par(1.,2185/5734); m3,s3 = ln_par(1.,.10)
    return dict(t50=np.exp(m1+s1*q[:,0]), bm=stats.truncnorm.ppf(u[:,1].clip(1e-9,1-1e-9),(50-78)/15,(120-78)/15,78,15),   # body mass ASSUMED
        act=np.exp(m2+s2*q[:,2]), tf=U(3,6,14), a0=lu(4,.05,.5), r10=lu(5,8.0e-9,5.6e-8), m=U(6,2.84,3.17), th=U(7,2.5,4.7),   # t_fwb, a0 ASSUMED
        phi=U(8,0,.3), ks=np.exp(m3+s3*q[:,9]), kic=U(10,50,70))                                                          # ASSUMED

def run(d, tend=52., floor=0., t50f=1., short=True, sym=1., grow=0.05, dtmax=0.1, trace=False):
    """Returns fracture week (inf if none), final depth and length, state 0 no growth / 1 arrested / 2 growing at the end / 3 fractured."""
    n = len(d["a0"]); a = d["a0"].copy(); c = a.copy(); t = np.zeros(n); tf = np.full(n,np.inf); T50 = d["t50"]*t50f
    l0 = (d["th"]/(Y0*RUN))**2/np.pi*1e3 if short else np.zeros(n); act = np.arange(n); last = np.zeros(n); H = []
    C = d["r10"]*1e3/10**d["m"]
    while len(act):
        i = act; s = S100*d["bm"][i]/100*d["ks"][i]*weight(t[i],d["tf"][i])*share(t[i],T50[i],floor)
        k = K(a[i],c[i],d["phi"][i])*s[:,None]; mn = np.minimum(a[i],c[i])
        th = d["th"][i]*np.sqrt(mn/(mn+l0[i]))
        v = np.where(k > th[:,None], C[i][:,None]*k**d["m"][i][:,None], 0.)*(steps(t[i])*d["act"][i]/2*7)[:,None]     # mm/week
        br = (k.max(1) >= d["kic"][i]) | (c[i] >= 3.9) | (a[i] >= 4.4); tf[i[br]] = t[i[br]]
        if trace: H.append([t[0],a[0],c[0],s[0],k[0,0],k[0,1],th[0]])
        dt = np.minimum(dtmax, grow/np.maximum(np.maximum(v[:,0]/a[i],v[:,1]/c[i]),1e-12)); last[i[v.max(1) > 0]] = t[i[v.max(1) > 0]]
        go = ~br; j = i[go]; a[j] += v[go,0]*dt[go]; c[j] += v[go,1]*dt[go]; t[j] += dt[go]; act = j[t[j] < tend]
    st = np.where(np.isfinite(tf),3,np.where(np.maximum(a,c) <= d["a0"]*1.0001,0,np.where(last > tend-.25,2,1)))
    return (tf,a,c,st,last,np.array(H)) if trace else (tf,a,c,st,last)
