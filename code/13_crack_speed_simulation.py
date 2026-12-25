"""Step 13: crack growth rate predicted from tensile strength, without crack growth data (about 4 min).
Cyclic elastic-plastic finite element model of the crack tip (plane strain, small-scale yielding, multilayer kinematic hardening).
The strain range and peak stress averaged over a process zone rho give the cycles to break that zone (Smith-Watson-Topper); da/dN = rho/N."""
from pathlib import Path
import os; os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import brentq
HERE = Path(__file__).resolve().parent; RES = HERE.parent/"results"
NU = .34; PSI = 1.633
def law(su):   # Baeumel-Seeger uniform material law for aluminium and titanium alloys
    return dict(sf=1.67*su, b=-.095, ef=.35, c=-.69, Kp=1.61*su, n=.11)
def cycles(p, smax, ea, E):
    """cycles that break the process zone; SWT parameter smax*ea against the strain-life curve"""
    f = lambda x: np.log(p["sf"]**2/E*np.exp(2*p["b"]*x)+p["sf"]*p["ef"]*np.exp((p["b"]+p["c"])*x))-np.log(smax*ea)
    return np.exp(brentq(f,-12,80))/2
def rate_neuber(su, E, rho, dK, R=.1):
    p = law(su); k = PSI/np.sqrt(2*np.pi*rho); g = lambda s: s/E+(s/p["Kp"])**(1/p["n"])
    sm = brentq(lambda s: s*g(s)-(k*dK/(1-R))**2/E,1e-6,1e5); sa = brentq(lambda s: s*g(s)-(k*dK/2)**2/E,1e-6,1e5)
    return rho/cycles(p,sm,g(sa),E)
# ---------- finite element model: upper half, crack along theta = 180 deg, ligament at theta = 0
NT, NR0 = int(os.environ.get("CT_NT",24)), int(os.environ.get("CT_NR",16))                                     # sectors, elements per process zone
def mesh(nt=NT, r0=1/NR0, n0=3*NR0, rout=4000., g=1.18):
    r = [i*r0 for i in range(n0+1)]                 # uniform rings to 3 rho, then graded; lengths in units of rho
    while r[-1] < rout: r.append(r[-1]+(r[-1]-r[-2])*g)
    r = np.array(r); th = np.linspace(0,np.pi,nt+1); X = [[0,0]]; idx = np.zeros((len(r),nt+1),int)
    for i in range(1,len(r)):
        for j in range(nt+1): idx[i,j] = len(X); X.append([r[i]*np.cos(th[j]),r[i]*np.sin(th[j])])
    el = [[idx[i,j],idx[i+1,j],idx[i+1,j+1],idx[i,j+1]] for i in range(len(r)-1) for j in range(nt)]
    return np.array(X), np.array(el), idx, r
X, EL, IDX, RR = mesh(); ND = 2*len(X); GP = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])/np.sqrt(3)
def bmats():
    P = X[EL]; B = np.zeros((len(EL),4,4,8)); W = np.zeros((len(EL),4)); D = np.zeros((len(EL),4,4,2)); XY = np.zeros((len(EL),4,2))
    for q,(s,t) in enumerate(GP):
        N = .25*np.array([(1-s)*(1-t),(1+s)*(1-t),(1+s)*(1+t),(1-s)*(1+t)]); d = .25*np.array([[-(1-t),-(1-s)],[1-t,-(1+s)],[1+t,1+s],[-(1+t),1-s]])
        J = np.einsum("ena,nb->eba",P,d); W[:,q] = np.linalg.det(J); D[:,q] = np.einsum("nb,ebc->enc",d,np.linalg.inv(J).transpose(0,2,1)); XY[:,q] = np.einsum("n,ena->ea",N,P)
    vol = np.einsum("eqnc,eq->enc",D,W)/W.sum(1)[:,None,None]                      # B-bar: mean dilatation
    for q in range(4):
        for n in range(4):
            dx,dy = D[:,q,n].T; mx,my = vol[:,n].T; u = (mx-dx)/3; v = (my-dy)/3
            B[:,q,0,2*n] = dx+u; B[:,q,0,2*n+1] = v; B[:,q,1,2*n] = u; B[:,q,1,2*n+1] = dy+v; B[:,q,2,2*n] = u; B[:,q,2,2*n+1] = v; B[:,q,3,2*n] = dy; B[:,q,3,2*n+1] = dx
    return B, W, XY
B, W, XY = bmats(); DOF = np.stack([2*EL,2*EL+1],2).reshape(len(EL),8); I_ = np.repeat(DOF,8,1).ravel(); J_ = np.tile(DOF,(1,8)).ravel()
def layers(p, E, m=14):
    s = np.concatenate([[.45*p["Kp"]*.002**p["n"]], np.linspace(.6,2.2,m-1)*p["Kp"]*.002**p["n"]]); e = s/E+(s/p["Kp"])**(1/p["n"]); e = e-(e[0]-s[0]/E)*np.r_[1,np.zeros(m-1)]
    Et = np.r_[np.diff(s)/np.diff(e),0.]; w = []
    for k in range(m): w.append((E-Et[k])/(E-(1-2*NU)/3*Et[k])-sum(w))
    return np.array(w), (3*E*e-(1-2*NU)*s)/(2*(1+NU))
ONE = np.array([1,1,1,0.]); PD = np.diag([1,1,1,.5])-np.outer(ONE,ONE)/3
def solve(su, E, levels, nstep=14, ncyc=2):
    """levels: K/sqrt(rho) at [Kmax, Kmin] in MPa; returns ligament stress and strain averaged over the process zone at each turning point"""
    p = law(su); w, sy = layers(p,E); G = E/2/(1+NU); kb = E/3/(1-2*NU); m = len(w); ne = len(EL)
    ep = np.zeros((m,ne,4,4)); u = np.zeros(ND); nr = IDX[-1]; th = np.linspace(0,np.pi,len(nr)); ro = RR[-1]
    f = np.sqrt(ro/2/np.pi)/2/G*(3-4*NU-np.cos(th)); up = np.zeros(ND); up[2*nr] = f*np.cos(th/2); up[2*nr+1] = f*np.sin(th/2)
    fix = np.unique(np.r_[2*nr,2*nr+1,2*IDX[1:,0]+1,1]); free = np.setdiff1d(np.arange(ND),fix); up[2*IDX[1:,0]+1] = 0; up[1] = 0
    turns = [0,levels[0]]+[levels[1],levels[0]]*ncyc; out = []
    sel = np.arange(NR0)*NT; ww = (W/np.hypot(XY[...,0],XY[...,1]))[sel][:,[0,1]]   # line average along the ligament
    def stress(u, ep):
        e = np.einsum("eqij,ej->eqi",B,u[DOF]); tr = e[...,:3].sum(-1); S = kb*tr[...,None]*ONE; C = np.zeros((ne,4,4,4))+kb*np.outer(ONE,ONE); new = ep.copy()
        dev = e@PD.T
        for k in range(m):
            s = 2*G*(dev-ep[k]); q = np.sqrt(1.5*((s[...,:3]**2).sum(-1)+2*s[...,3]**2)); r = np.minimum(1,sy[k]/np.maximum(q,1e-12)); y = r < 1
            S += w[k]*r[...,None]*s; new[k] = dev-r[...,None]*s/2/G
            nn = s/np.maximum(q,1e-12)[...,None]; C += w[k]*(2*G*r[...,None,None]*PD-np.where(y,3*G*r,0)[...,None,None]*nn[...,:,None]*nn[...,None,:])
        return S, C, new, e
    lam = 0.
    for a,b_ in zip(turns[:-1],turns[1:]):
        h = (b_-a)/nstep
        while abs(b_-lam) > 1e-9*abs(levels[0]):
            h = np.sign(h)*min(abs(h),abs(b_-lam)); v = u.copy(); ok = False
            for it in range(16):
                S, C, new, e = stress(v,ep); fi = np.bincount(DOF.ravel(),np.einsum("eqij,eqi,eq->ej",B,S,W).ravel(),ND); err = np.linalg.norm(fi[free])/(np.linalg.norm(fi[fix])+1e-12)
                if it and err < 1e-6: ok = True; break
                if it > 3 and not err < 1e3: break
                Ke = np.einsum("eqia,eqij,eqjb,eq->eab",B,C,B,W,optimize=True); KK = sp.csc_matrix((Ke.ravel(),(I_,J_)),(ND,ND)); d = np.zeros(ND); d[fix] = (lam+h)*up[fix]-v[fix]
                d[free] = splu(KK[free][:,free]).solve(-fi[free]-KK[free][:,fix]@d[fix]); v = v+d
            if ok: u = v; ep = new; lam += h; h *= 1.25
            else:                                              # cut the load step and try again; stop with an error rather than use a bad state
                h /= 2
                if abs(h) < 1e-4*abs(levels[0]): raise RuntimeError(f"no convergence at {lam}")
        av = lambda q: float((q[sel][:,[0,1]]*ww).sum()/ww.sum())
        out.append((av(S[...,1]),av(e[...,1]),lam))
    return np.array(out)
LEV = np.geomspace(500,12000,11)                    # Kmax/sqrt(rho), MPa
def table(su, E, R=.1, **kw):
    """stress and strain amplitude in the process zone against Kmax/sqrt(rho); one table serves every rho and load"""
    return np.array([[o[-1,0],abs(o[-1,1]-o[-2,1])/2] for o in (solve(su,E,(k,R*k),**kw) for k in LEV)])
def rate_fe(T, su, E, rho, dK, R=.1):
    k = np.log(np.asarray(dK)/(1-R)/np.sqrt(rho)); s = np.exp(np.interp(k,np.log(LEV),np.log(T[:,0]))); e = np.exp(np.interp(k,np.log(LEV),np.log(T[:,1])))
    return np.array([rho/cycles(law(su),a,b,E) for a,b in zip(np.atleast_1d(s),np.atleast_1d(e))])
# tensile strength (MPa), modulus (MPa), measured da/dN in m/cycle at R = 0.1; the measured rates are used for comparison only
MAT = {"Ti-6Al-4V, Okazaki": (934,114e3,lambda k: 3.07e-11*k**3.0), "Ti-6Al-4V, Ritchie": (978,114e3,lambda k: 5.2e-12*k**2.5*(k/.9)**.67),
       "Ti-15Zr-4Nb-4Ta, Okazaki": (915,100e3,lambda k: 3.44e-11*k**3.48), "grade 2, Baptista": (488,103e3,lambda k: 8.14e-11*k**2.84),
       "grade 4 annealed": (700,105e3,None), "grade 4 cold-worked": (870,105e3,None),
       "grade 4 plate": (900,105e3,None)}
if __name__ == "__main__":
    from multiprocessing import Pool
    n = list(MAT); fine = "CT_NR" in os.environ
    if fine: n = ["grade 4 plate","grade 2, Baptista"]                       # mesh check: CT_NT=32 CT_NR=24
    with Pool(2) as p: T = p.starmap(table,[MAT[m][:2] for m in n])
    np.savez(RES/("crack_tip_tables_fine.npz" if fine else "crack_tip_tables.npz"),LEV=LEV,names=n,T=np.array(T)); print("DONE")
