"""3D linear-elastic FE of quarter-elliptical corner cracks at the hole of a bone plate (quarter model, two symmetric cracks).
10-node tetrahedra, direct solve, stress intensity from the equivalent domain J-integral at both ends of the crack front.
Plane x = 0 holds the crack; it is a symmetry plane outside the crack. z = 0 is the tension face in bending.
Units mm, N, MPa; K in MPa sqrt(m). Loads: unit axial stress and unit nominal (gross, uncracked) bending stress."""
import numpy as np, gmsh, scipy.sparse as sp, pypardiso
E, NU = 105e3, 0.33                       # E from Bologna 2023; NU assumed
T, HW, R, L = 5.12, 16.365/2, 3.9, 40.0   # thickness, half width (calibrated in earlier work), hole radius, half length
_a, _b = 0.5854101966249685, 0.1381966011250105
GP = np.array([[_b,_b,_b],[_a,_b,_b],[_b,_a,_b],[_b,_b,_a]]); GW = 1/24
lam, mu = E*NU/((1+NU)*(1-2*NU)), E/(2*(1+NU))
D = np.diag([2*mu]*3+[mu]*3); D[:3,:3] += lam
EDGE = [(0,1),(1,2),(2,0),(3,0),(3,2),(3,1)]                 # gmsh order: 4..9 = 01,12,20,30,32,31

def dshape(p):
    l = np.array([1-p.sum(), *p]); g = np.array([[-1,-1,-1],[1,0,0],[0,1,0],[0,0,1]], float)
    return np.vstack([(4*l[:,None]-1)*g, [4*(l[i]*g[j]+l[j]*g[i]) for i,j in EDGE]])

def mesh(a, c, hole=True, t=T, w=HW, ln=L, f=1.0):
    r = R if hole else 0.0
    gmsh.clear(); gmsh.model.add("p"); o = gmsh.model.occ
    v = [(3, o.addBox(0,0,0,ln,w,t))]
    if hole: v, _ = o.cut(v, [(3, o.addCylinder(0,0,-1,0,0,t+2,r))])
    p0, p1, p2 = o.addPoint(0,r,0), o.addPoint(0,r+c,0), o.addPoint(0,r,a)
    if abs(a-c) < 1e-9: arc = o.addCircleArc(p1,p0,p2)
    else: arc = o.addEllipseArc(p1,p0,p1 if c > a else p2,p2)
    fc = o.addPlaneSurface([o.addCurveLoop([o.addLine(p0,p1), arc, o.addLine(p2,p0)])])
    _, m = o.fragment(v, [(2,fc)]); o.synchronize(); crack = [x[1] for x in m[1]]
    fr = [cv for _,cv in gmsh.model.getBoundary([(2,s) for s in crack], oriented=False)
          if all(abs(np.linalg.norm([(q[1]-r)/c, q[2]/a])-1) < 1e-6 for q in [gmsh.model.getValue(1,cv,[u]) for u in np.linspace(*[b[0] for b in gmsh.model.getParametrizationBounds(1,cv)],7)])]
    assert len(fr) == 1
    F = gmsh.model.mesh.field; h0 = min(a,c)/9*f
    d = F.add("Distance"); F.setNumbers(d,"CurvesList",fr); F.setNumber(d,"Sampling",200)
    q = F.add("MathEval"); F.setString(q,"F",f"{h0}+0.33*F{d}")
    k = F.add("MathEval"); F.setString(k,"F","2.6"); mm = F.add("Min"); F.setNumbers(mm,"FieldsList",[q,k]); F.setAsBackgroundMesh(mm)
    for s in ("ExtendFromBoundary","FromPoints","FromCurvature"): gmsh.option.setNumber("Mesh.MeshSize"+s,0)
    gmsh.model.mesh.generate(3); gmsh.model.mesh.optimize("Netgen"); gmsh.model.mesh.setOrder(2)
    tag, X, _ = gmsh.model.mesh.getNodes(); X = X.reshape(-1,3); mp = np.zeros(int(tag.max())+1,int); mp[tag.astype(int)] = np.arange(len(tag))
    _, en = gmsh.model.mesh.getElementsByType(11); el = mp[en.astype(int)].reshape(-1,10)
    used, inv = np.unique(el, return_inverse=True); X = X[used]; el = inv.reshape(-1,10)
    return X, el

def solve(a, c, hole=True, t=T, w=HW, ln=L, f=1.0, crack=True, full=False):
    """K per unit stress: array [[Ka_tension, Ka_bending], [Kc_tension, Kc_bending]]; a = depth tip, c = surface tip."""
    r = R if hole else 0.0; X, el = mesh(a,c,hole,t,w,ln,f); n = len(X); Xe = X[el]
    I = (el[:,:,None]*3+np.arange(3)).reshape(len(el),30); Ke = np.zeros((len(el),30,30)); G = []
    for p in GP:
        d = dshape(p); J = np.einsum("ki,ekj->eij",d,Xe); det = np.linalg.det(J); dx = np.einsum("eij,kj->eki",np.linalg.inv(J),d)
        assert det.min() > 0
        B = np.zeros((len(el),6,30)); 
        for i in range(3): B[:,i,i::3] = dx[:,:,i]
        for s,(i,j) in enumerate(((0,1),(1,2),(0,2))): B[:,3+s,i::3] = dx[:,:,j]; B[:,3+s,j::3] = dx[:,:,i]
        Ke += (B.transpose(0,2,1)@(D@B))*(det*GW)[:,None,None]; G.append((dx,det,B))
    K = sp.csr_matrix((Ke.ravel(),(np.repeat(I,30,1).ravel(),np.tile(I,(1,30)).ravel())),(3*n,3*n))
    # end-face traction by 6-node triangles
    FACES = [(0,1,2,4,5,6),(0,1,3,4,9,7),(0,2,3,6,8,7),(1,2,3,5,8,9)]; P = np.zeros((3*n,2))
    tq = np.array([[1/6,1/6],[2/3,1/6],[1/6,2/3]])
    for fc in FACES:
        e = el[:,fc]; e = e[(abs(X[e[:,:3],0]-ln) < 1e-7).all(1)]
        if not len(e): continue
        x = X[e]; A = np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)/2
        for q in tq:
            l = [1-q.sum(),q[0],q[1]]; N = np.array([l[0]*(2*l[0]-1),l[1]*(2*l[1]-1),l[2]*(2*l[2]-1),4*l[0]*l[1],4*l[1]*l[2],4*l[2]*l[0]])
            z = x[:,:,2]@N
            for k,s in enumerate((np.ones(len(e)),1-2*z/t)): np.add.at(P[:,k],3*e,(s*A/3)[:,None]*N)
    ell = np.sqrt(((X[:,1]-r)/c)**2+(X[:,2]/a)**2); x0 = abs(X[:,0]) < 1e-8
    held = x0 & ~((ell < 1-1e-6) & (X[:,1] >= r-1e-6)) if crack else x0
    fix = np.r_[3*np.where(held)[0], 3*np.where(abs(X[:,1]) < 1e-8)[0]+1, 3*np.argmin(np.linalg.norm(X-[ln,0,t/2],axis=1))+2]
    fr = np.setdiff1d(np.arange(3*n),fix); U = np.zeros((3*n,2)); U[fr] = pypardiso.spsolve(K[fr][:,fr].tocsr(),P[fr])
    # domain integral: q = (normal in crack plane) x hat(angle) x ramp(distance to front)
    th = np.linspace(0,np.pi/2,721); C = np.c_[r+c*np.cos(th),a*np.sin(th)]; seg = np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]
    from scipy.spatial import cKDTree
    dd, ii = cKDTree(C).query(X[:,1:]); dist = np.hypot(X[:,0],dd); s = seg[ii]; ro = 0.55*min(a,c); ramp = np.clip((ro-dist)/(ro*0.6),0,1)
    nv = np.c_[np.cos(th)/c,np.sin(th)/a]; nv /= np.linalg.norm(nv,axis=1)[:,None]; Ls = seg[-1]; W = 0.16*Ls; out = np.zeros((2,2))
    for tip,s0 in ((1,0.0),(0,Ls)):
        hat = np.clip(1-abs(s-s0)/W,0,1); q = np.zeros((n,3)); q[:,1:] = nv[ii]*(hat*ramp)[:,None]; qe = q[el]
        for k in range(2):
            u = U[:,k].reshape(-1,3)[el]; J = 0
            for dx,det,B in G:
                gu = np.einsum("eki,ekj->eij",u,dx); sv = np.einsum("eij,ej->ei",B,u.reshape(len(el),30))@D
                S = np.empty((len(el),3,3)); S[:,0,0],S[:,1,1],S[:,2,2] = sv[:,0],sv[:,1],sv[:,2]; S[:,0,1]=S[:,1,0]=sv[:,3]; S[:,1,2]=S[:,2,1]=sv[:,4]; S[:,0,2]=S[:,2,0]=sv[:,5]
                We = .5*np.einsum("eij,eij->e",S,gu); gq = np.einsum("eki,ekj->eij",qe,dx)
                J += ((np.einsum("eij,eil,elj->e",S,gu,gq)-We*np.trace(gq,axis1=1,axis2=2))*det*GW).sum()
            J = 2*J/(W/2)                      # two halves about x = 0; hat area = W/2
            out[tip,k] = np.sign(J)*np.sqrt(abs(J)*E/(1-NU**2)*1e-3)
    if full: return out,X,el,U,G
    return out
gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal",0)
