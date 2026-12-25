"""Femur, locking plate, screws and callus: three-dimensional linear elastic model (mm, N, MPa).
Femur: Muscle Standardised Femur (Viceconti 2017, CC BY 4.0), outer and endosteal surfaces.
Frame: +z along the shaft (proximal), +x medial, +y anterior; origin on the shaft axis at the neck base.
Bone and plate: ten-node tetrahedra. Screws: beam elements tied to the bone and to the wall of the plate hole.
The gap is filled with callus of modulus Ec, so one mesh serves every healing stage."""
from pathlib import Path
import numpy as np, gmsh, scipy.sparse as sp, pypardiso, tempfile, os
from scipy.spatial import cKDTree
DATA=Path(__file__).resolve().parent.parent/"data" if "__file__" in globals() else Path("data")
LM=dict(sd=[74.05,70.30,-337.23],sp=[72.69,68.24,-157.50],H=[30.96,67.62,-22.66],B=[71.86,66.98,-46.81],G=[87.29,69.16,-20.84],cm=[53.61,110.85,-423.22],cl=[93.26,110.75,-421.45])
LM={k:np.array(v,float) for k,v in LM.items()}; un=lambda v:v/np.linalg.norm(v)
ez=un(LM["sp"]-LM["sd"]); _r=LM["cm"]-LM["cl"]; ex=un(_r-(_r@ez)*ez); ROT=np.vstack([ex,np.cross(ez,ex),ez]); ORG=LM["sd"]+(LM["B"]-LM["sd"])@ez*ez
al=lambda p:(np.atleast_2d(p)-ORG)@ROT.T
HEAD,GT=al(LM["H"])[0],al(LM["G"])[0]
EC,ET,EM,NUB=17000.,800.,10.,.3                    # cortical, trabecular, marrow: assumed, typical values
EP,NUP,TP,WP,RH=105e3,.33,5.12,16.365,3.9         # plate, as in the crack model
PITCH=50/3; NH=6; LPL=2*(NH*PITCH)+16             # 13 holes, one at the fracture
ZF,GAP=-180.,6.                                    # fracture level (mid-shaft) and gap (Bologna 2023)
SD=5.0                                             # screw diameter, assumed

def read_stl(p):
    b=open(p,"rb").read(); n=int.from_bytes(b[80:84],"little"); a=np.frombuffer(b[84:84+50*n],dtype=np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")])); return a["v"].astype(float)

def tets():
    _,X,_=gmsh.model.mesh.getNodes(); X=X.reshape(-1,3); tg=gmsh.model.mesh.getNodes()[0].astype(int); mp=np.zeros(tg.max()+1,int); mp[tg]=np.arange(len(tg))
    _,en=gmsh.model.mesh.getElementsByType(11); el=mp[en.astype(int)].reshape(-1,10); used,inv=np.unique(el,return_inverse=True); return X[used],inv.reshape(-1,10)

def mesh_bone(h=5.0,hg=2.0,zf=ZF):
    V=al(read_stl(DATA/"standard_femur.stl").reshape(-1,3)); gmsh.clear()
    f=tempfile.mktemp(suffix=".stl"); T=V.reshape(-1,3,3); rec=np.zeros(len(T),dtype=np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")])); rec["v"]=T
    open(f,"wb").write(b"\0"*80+len(T).to_bytes(4,"little")+rec.tobytes()); gmsh.merge(f); os.remove(f)
    gmsh.model.mesh.classifySurfaces(np.radians(40),True,True,np.radians(180)); gmsh.model.mesh.createGeometry()
    gmsh.model.geo.addVolume([gmsh.model.geo.addSurfaceLoop([s[1] for s in gmsh.model.getEntities(2)])]); gmsh.model.geo.synchronize()
    q=gmsh.model.mesh.field.add("MathEval"); gmsh.model.mesh.field.setString(q,"F",f"min({h},{hg}+0.18*max(0,abs(z-({zf}))-7.5))".replace("min","Min").replace("max","Max")); gmsh.model.mesh.field.setAsBackgroundMesh(q)
    for s in ("ExtendFromBoundary","FromPoints","FromCurvature"): gmsh.option.setNumber("Mesh.MeshSize"+s,0)
    gmsh.option.setNumber("Mesh.SecondOrderLinear",1); gmsh.model.mesh.generate(3); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.SecondOrderLinear",0); X,el=tets()
    for j,(a,b) in enumerate(((0,1),(1,2),(2,0),(3,0),(3,2),(3,1))): X[el[:,4+j]]=(X[el[:,a]]+X[el[:,b]])/2      # straight edges
    return X,el

def mesh_plate(h=3.0,hh=1.2):
    """Plate in its own frame: s along the plate, y across, n through the thickness (0 = bone side)."""
    gmsh.clear(); gmsh.model.add("pl"); o=gmsh.model.occ; b=o.addBox(-LPL/2,-WP/2,0,LPL,WP,TP)
    c=[(3,o.addCylinder(i*PITCH,0,-1,0,0,TP+2,RH)) for i in range(-NH,NH+1)]; o.cut([(3,b)],c); o.synchronize()
    d=gmsh.model.mesh.field.add("MathEval"); e=f"{hh}+0.25*Abs(Sqrt((x-{PITCH}*Floor(x/{PITCH}+0.5))^2+y^2)-{RH})"; gmsh.model.mesh.field.setString(d,"F",f"Min({h},{e})"); gmsh.model.mesh.field.setAsBackgroundMesh(d)
    for s in ("ExtendFromBoundary","FromPoints","FromCurvature"): gmsh.option.setNumber("Mesh.MeshSize"+s,0)
    gmsh.model.mesh.generate(3); gmsh.model.mesh.setOrder(2); return tets()
_a,_b=.5854101966249685,.1381966011250105; GPT=np.array([[_b,_b,_b],[_a,_b,_b],[_b,_a,_b],[_b,_b,_a]])
EDGE=[(0,1),(1,2),(2,0),(3,0),(3,2),(3,1)]
def shp(p): l=np.array([1-p.sum(),*p]); return np.r_[l*(2*l-1),[4*l[i]*l[j] for i,j in EDGE]]
def dshp(p):
    l=np.array([1-p.sum(),*p]); g=np.array([[-1,-1,-1],[1,0,0],[0,1,0],[0,0,1]],float); return np.vstack([(4*l[:,None]-1)*g,[4*(l[i]*g[j]+l[j]*g[i]) for i,j in EDGE]])
def dunit(nu):
    D=np.diag([1/(1+nu)]*3+[.5/(1+nu)]*3); D[:3,:3]+=nu/((1+nu)*(1-2*nu)); return D
def bmat(X,el,p):
    d=dshp(p); J=np.einsum("ki,ekj->eij",d,X[el]); det=np.linalg.det(J); dx=np.einsum("eij,kj->eki",np.linalg.inv(J),d); B=np.zeros((len(el),6,30))
    for i in range(3): B[:,i,i::3]=dx[:,:,i]
    for s,(i,j) in enumerate(((0,1),(1,2),(0,2))): B[:,3+s,i::3]=dx[:,:,j]; B[:,3+s,j::3]=dx[:,:,i]
    return B,det
def stiff(X,el,Egp,nu):
    """Egp: modulus at the four integration points of each element."""
    D=dunit(nu); I=(el[:,:,None]*3+np.arange(3)).reshape(len(el),30); K=np.zeros((len(el),30,30))
    for g,p in enumerate(GPT):
        B,det=bmat(X,el,p); assert det.min()>0; K+=(B.transpose(0,2,1)@(D@B))*(det*Egp[:,g]/24)[:,None,None]
    n=3*len(X); return sp.csr_matrix((K.ravel(),(np.repeat(I,30,1).ravel(),np.tile(I,(1,30)).ravel())),(n,n))
def beam(p,q,E,d):
    """12 x 12 Euler-Bernoulli beam between points p and q."""
    L=np.linalg.norm(q-p); t=(q-p)/L; a=np.array([0,0,1.]) if abs(t[2])<.9 else np.array([0,1.,0]); v=un(np.cross(a,t)); w=np.cross(t,v); R=np.vstack([t,v,w])
    A=np.pi*d*d/4; I=np.pi*d**4/64; G=E/2/(1+.33); k=np.zeros((12,12)); 
    for i,j,c in ((0,6,E*A/L),(3,9,G*2*I/L)): k[i,i]+=c; k[j,j]+=c; k[i,j]-=c; k[j,i]-=c
    for (u1,r1,u2,r2,s) in ((1,5,7,11,1),(2,4,8,10,-1)):
        m=E*I/L**3*np.array([[12,6*L*s,-12,6*L*s],[6*L*s,4*L*L,-6*L*s,2*L*L],[-12,-6*L*s,12,-6*L*s],[6*L*s,2*L*L,-6*L*s,4*L*L]]); ix=[u1,r1,u2,r2]; k[np.ix_(ix,ix)]+=m
    Q=np.kron(np.eye(4),R); return Q.T@k@Q

class Construct:
    """Reusable model: set the screws once, then solve for any callus modulus and load."""
    def __init__(s,Xb,eb,Xp,ep,yp=1.0,off=1.5,zf=ZF,gap=GAP,tp=1.0,Ep=EP):
        s.Xb,s.eb,s.ep,s.zf,s.gap,s.Ep=Xb,eb,ep,zf,gap,Ep
        o=al(read_stl(DATA/"standard_femur.stl").reshape(-1,3)); inn=read_stl(DATA/"standard_femur_inner.stl"); s.outer=o
        w=(abs(o[:,2]-zf)<LPL/2)&(abs(o[:,1]-yp)<WP/2); s.x0=o[w,0].min()-off; s.yp=yp
        Y=Xp.copy(); Y[:,2]*=tp; s.tp=TP*tp; s.Xs=Y; s.Xp=np.c_[s.x0-Y[:,2],yp+Y[:,1],zf+Y[:,0]]
        c=al(inn.mean(1)); nn=np.cross(inn[:,1]-inn[:,0],inn[:,2]-inn[:,0])@ROT.T; vol=np.einsum("ij,ij->i",inn[:,0]-inn.mean((0,1)),np.cross(inn[:,1]-inn[:,0],inn[:,2]-inn[:,0])).sum(); nn*=np.sign(vol); tr=cKDTree(c)
        G=np.stack([np.einsum("k,ekj->ej",shp(p),Xb[eb]) for p in GPT],1); d,i=tr.query(G.reshape(-1,3)); q=G.reshape(-1,3)-c[i]; ins=((q*nn[i]).sum(1)<0).reshape(-1,4)
        E=np.where(ins,ET,EC); E[ins&(G[:,:,2]<-60)&(G[:,:,2]>-320)]=EM; g=np.repeat(abs(Xb[eb[:,:4]].mean(1)[:,2:]-zf)<gap/2,4,1); s.gapgp=g   # whole elements, so no bone bridges the gap
        s.K0=stiff(Xb,eb,np.where(g,0.,E),NUB); ge=g.any(1); s.Kg=stiff(Xb,eb[ge],g[ge]*1.,NUB); s.Kp=stiff(s.Xp,ep,np.full((len(ep),4),Ep),NUP)
        nz=np.unique(eb[ge]); s.fix=np.where(Xb[:,2]<Xb[:,2].min()+35)[0]; s.tree=cKDTree(Xb[eb[:,:4]].mean(1)); s.F=s.loads()
    def loads(s):
        X=s.Xb; F={}
        def spread(nodes,f): v=np.zeros(3*len(X)); [np.add.at(v,3*nodes+k,f[k]/len(nodes)) for k in range(3)]; return v
        hd=np.where(np.linalg.norm(X-HEAD,axis=1)<9)[0]; gt=np.where(np.linalg.norm(X-GT,axis=1)<13)[0]; lat=np.where((X[:,2]<-20)&(X[:,2]>-50)&(X[:,0]<-9)&(abs(X[:,1])<10))[0]; assert min(len(hd),len(gt),len(lat))>3
        F["walk"]=spread(hd,np.array([-54.0,-32.8,-229.2])/100)+spread(gt,np.array([58.0+7.2-.5,4.3+11.6-.7,86.5+13.2-19.0])/100)+spread(lat,np.array([-.9,18.5,-92.9])/100)
        F["axial"]=spread(hd,np.array([0,0,-1.])); return F
    def locate(s,p):
        for e in s.tree.query(p,k=60)[1]:
            v=s.Xb[s.eb[e,:4]]; l=np.linalg.solve((v[1:]-v[0]).T,p-v[0])
            if min(l.min(),1-l.sum())>-1e-3: return s.eb[e],shp(l)
        return None,None
    def supports(s,kind):
        """clamped: distal end fixed. physio: knee centre pinned, head guided along the shaft, one epicondyle node held front to back (Speirs 2007)."""
        X=s.Xb; s.kind=kind; dof=lambda n,ks:[3*n+k for k in ks]
        if kind=="clamped": n=np.where(X[:,2]<X[:,2].min()+35)[0]; return (3*n[:,None]+np.arange(3)).ravel()
        near=lambda p:int(np.linalg.norm(X-p,axis=1).argmin()); zk=X[:,2].min()+25; b=X[abs(X[:,2]-zk)<4]; k=np.array([(b[:,0].min()+b[:,0].max())/2,(b[:,1].min()+b[:,1].max())/2,zk]); l=b[b[:,0].argmin()]
        kn=np.where(np.linalg.norm(X-k,axis=1)<4)[0]; s.knee=k; return np.array(dof(near(k),(0,1,2))+dof(near(HEAD),(0,1))+dof(near(l),(1,)))
    def screws(s,holes,ds=SD,kind="physio"):
        """holes: signed hole numbers that carry a locking screw."""
        nb,npn=len(s.Xb),len(s.Xp); pts=[];elems=[];tie=[]; wall=np.hypot(s.Xs[:,0]-PITCH*np.round(s.Xs[:,0]/PITCH),s.Xs[:,1])<RH+1e-3; hid=np.round(s.Xs[:,0]/PITCH).astype(int); s.holes=holes
        for h in holes:
            z=s.zf+h*PITCH; o=s.outer[(abs(s.outer[:,2]-z)<1.5)&(abs(s.outer[:,1]-s.yp)<2)]; xa,xb=o[:,0].min(),o[:,0].max(); xs=np.r_[s.x0-s.tp/2,s.x0,np.linspace(xa+.3,xb-.3,13)]
            i0=len(pts); pts+=[np.array([x,s.yp,z]) for x in xs]; elems+=[(i0+k,i0+k+1) for k in range(len(xs)-1)]; tie+=[(i0+k,)+s.locate(np.array([x,s.yp,z])) for k,x in enumerate(xs) if k>1]
        s.pts=np.array(pts); m=len(pts); N=3*nb+3*npn+6*m; ob,op,os_=0,3*nb,3*nb+3*npn; s.N,s.op,s.os=N,op,os_
        R=[];C=[];V=[]
        for p,q in elems:
            k=beam(s.pts[p],s.pts[q],EP,ds); ix=np.r_[os_+6*p+np.arange(6),os_+6*q+np.arange(6)]; R+=np.repeat(ix,12).tolist(); C+=np.tile(ix,12).tolist(); V+=k.ravel().tolist()
        s.Ks=sp.csr_matrix((V,(R,C)),(N,N)); slave=np.zeros(N,bool); r=[];co=[];v=[]
        for i,e,n in tie:
            if e is None: continue
            for d in range(3): slave[os_+6*i+d]=1; r+=[os_+6*i+d]*10; co+=(3*e+d).tolist(); v+=n.tolist()
        for a,h in enumerate(holes):
            i=a*15; c=s.pts[i]
            for n in np.where(wall&(hid==h))[0]:
                q=s.Xp[n]-c; W=np.array([[0,q[2],-q[1]],[-q[2],0,q[0]],[q[1],-q[0],0]])
                for d in range(3):
                    slave[op+3*n+d]=1; r+=[op+3*n+d]*4; co+=[os_+6*i+d]+[os_+6*i+3+b for b in range(3)]; v+=[1.]+W[d].tolist()
        fx=np.zeros(N,bool); fx[s.supports(kind)]=1; m0=np.where(~slave&~fx)[0]; id_=-np.ones(N,int); id_[m0]=np.arange(len(m0))
        r=np.array(r);co=np.array(co);v=np.array(v); ok=id_[co]>=0; assert not slave[co].any()
        s.T=sp.csr_matrix((np.r_[np.ones(len(m0)),v[ok]],(np.r_[m0,r[ok]],np.r_[id_[m0],id_[co[ok]]])),(N,len(m0)))
        pad=lambda K,o:sp.block_diag([sp.csr_matrix((o,o)),K,sp.csr_matrix((N-o-K.shape[0],N-o-K.shape[0]))]).tocsr()
        s.KR=(s.T.T@(pad(s.K0,0)+pad(s.Kp,op)+s.Ks)@s.T).tocsr(); s.KRg=(s.T.T@pad(s.Kg,0)@s.T).tocsr(); return s
    def solve(s,Ec,load="walk",bw=1000.):
        f=s.T[:3*len(s.Xb)].T@(s.F[load]*bw); u=s.T@pypardiso.spsolve((s.KR+Ec*s.KRg).tocsr(),f); s.u=u; return s.post(u)
    def post(s,u):
        up=u[s.op:s.os].reshape(-1,3); X,el=s.Xp,s.ep; D=dunit(NUP)*s.Ep
        # section forces 8.3 mm (half a pitch) from the fracture level, from nodal forces of the plate part beyond it, and at the hole by integration of the stress
        out={}; f=(s.Kp@u[s.op:s.os]).reshape(-1,3); c=np.array([s.x0-s.tp/2,s.yp,s.zf])
        up_=X[:,2]>s.zf+1e-6; e=el; ce=X[el[:,:4]].mean(1); side=ce[:,2]>s.zf
        K=stiff(X,el[side],np.full((side.sum(),4),s.Ep),NUP); fi=(K@u[s.op:s.os]).reshape(-1,3); fr=np.zeros_like(fi)
        for h in s.holes:                                     # remove the screw forces: they act on the hole walls
            if h>0:
                a=s.holes.index(h); w=np.hypot(X[:,2]-s.zf-h*PITCH,X[:,1]-s.yp)<RH+1e-3; fi[w]=0
        P=fi.sum(0); M=np.cross(X-c,fi).sum(0); out["force"]=-P; out["moment"]=-M
        s.sig=np.zeros((len(X),6)); ct=np.zeros(len(X)); v=np.array([[0,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
        ue=up[el].reshape(len(el),30)
        for j in range(4): B,_=bmat(X,el,v[j]); sg=np.einsum("eij,ej->ei",B,ue)@D; np.add.at(s.sig,el[:,j],sg); np.add.at(ct,el[:,j],1)
        for j,(a,b) in enumerate(EDGE): B,_=bmat(X,el,(v[a]+v[b])/2); sg=np.einsum("eij,ej->ei",B,ue)@D; np.add.at(s.sig,el[:,4+j],sg); np.add.at(ct,el[:,4+j],1)
        s.sig/=ct[:,None]; q=s.sig; s.vm=np.sqrt(.5*((q[:,0]-q[:,1])**2+(q[:,1]-q[:,2])**2+(q[:,2]-q[:,0])**2)+3*(q[:,3:]**2).sum(1))
        w=(np.hypot(X[:,2]-s.zf,X[:,1]-s.yp)<RH+.05); n=(s.x0-X[:,0])/s.tp
        for nm,m in (("inner",n<.02),("outer",n>.98)):
            for sd,t in (("post",X[:,1]<s.yp-RH*.97),("ant",X[:,1]>s.yp+RH*.97)): out[nm+"_"+sd]=q[w&m&t,2].mean()
        far=abs(X[:,2]-s.zf)<PITCH/2; out["vm_hole"]=s.vm[far].max(); 
        ub=u[:3*len(s.Xb)].reshape(-1,3); 
        def ifm(x,y): 
            a=[];
            for z in (s.zf+s.gap/2+.6,s.zf-s.gap/2-.6): e_,n_=s.locate(np.array([x,y,z])); a.append(n_@ub[e_])
            return a[0]-a[1]
        out["ifm_far"],out["ifm_near"]=ifm(10.5,1.),ifm(-10.5,1.); out["head"]=ub[np.linalg.norm(s.Xb-HEAD,axis=1)<9].mean(0); return out
