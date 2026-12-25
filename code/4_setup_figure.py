"""Step 4: draw Figure 2, the plate design and the simulation setup, from the crack model itself."""
from pathlib import Path
HERE = Path(__file__).resolve().parent; FIG = HERE.parent/"figures"
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.tri as mt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle, Circle, Ellipse, Polygon
exec(open(HERE/"crack3d.py").read())
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"savefig.dpi":400,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})
BL,OR,GR,PL="#2166AC","#B2560D","#6B6B6B","#DCE6EF"; A_,C_=1.2,1.8
fig=plt.figure(figsize=(7.2,6.5))
def dim(ax,p,q,t,off=(0,0),ha="center",va="center",**k):
    ax.annotate("",p,q,arrowprops=dict(arrowstyle="<|-|>",color=GR,lw=.7,mutation_scale=6,shrinkA=0,shrinkB=0)); ax.text((p[0]+q[0])/2+off[0],(p[1]+q[1])/2+off[1],t,ha=ha,va=va,fontsize=7.5,**k)
def head(y,l,t): fig.text(.02,y,l,weight="bold",fontsize=10,va="baseline"); fig.text(.05,y,t,fontsize=8.5,va="baseline")
# a: bench test, side view
x=fig.add_axes([.02,.77,.96,.20]); x.set_xlim(-98,142); x.set_ylim(-26,22); x.set_aspect("equal",anchor="W"); x.axis("off")
x.add_patch(Rectangle((-90,-T/2),180,T,fc=PL,ec="k",lw=.9)); x.add_patch(Rectangle((-R,-T/2),2*R,T,fc="white",ec="k",lw=.8,ls=(0,(3,2))))
for s in (-1,1):
    x.add_patch(Circle((s*40,T/2+3.2),3.2,fc="#BDBDBD",ec="k",lw=.8)); x.add_patch(Circle((s*78,-T/2-3.2),3.2,fc="#BDBDBD",ec="k",lw=.8))
    x.annotate("",(s*40,T/2+6.6),(s*40,T/2+17),arrowprops=dict(arrowstyle="-|>",color=OR,lw=1.6)); x.text(s*40+3,T/2+13,"F/2",color=OR,fontsize=8,va="center")
    x.plot([s*78]*2,[-10,-20],color=GR,lw=.5); x.plot([s*40]*2,[-T/2-1,-20],color=GR,lw=.5)
dim(x,(-40,-18),(40,-18),"80 mm, constant bending moment",(0,-4)); dim(x,(-78,-18),(-40,-18),"38 mm",(0,-4)); dim(x,(40,-18),(78,-18),"38 mm",(0,-4))
x.plot([-40,-40,40,40],[-T/2-2,-T/2-3.6,-T/2-3.6,-T/2-2],color=BL,lw=1.2); x.text(0,-T/2-4.6,"part of the plate in the crack model",ha="center",va="top",color=BL,fontsize=7.5)
x.annotate("tension face",(59,-T/2),(59,-9.5),fontsize=7.5,ha="center",va="center",arrowprops=dict(arrowstyle="-",color=GR,lw=.6)); x.text(96,0,"F = 1200 N\nstress ratio 0.1\n10\u2076 cycles",ha="left",va="center",fontsize=7.5)
head(.985,"a","Bench test that sets the material resistance (side view)")
# b: plate plan view
x=fig.add_axes([.02,.52,.96,.205]); x.set_xlim(-49,49); x.set_ylim(-15.5,12.5); x.set_aspect("equal",anchor="W"); x.axis("off")
x.add_patch(Rectangle((-40,-HW),80,2*HW,fc=PL,ec="k",lw=.9)); x.add_patch(Rectangle((0,0),40,HW,fc="#9DBFDD",ec=BL,lw=1.3)); x.add_patch(Circle((0,0),R,fc="white",ec="k",lw=.9))
x.plot([-43,43],[0,0],color=GR,lw=.6,ls=(0,(8,2,2,2))); x.plot([0,0],[-10,10],color=GR,lw=.6,ls=(0,(8,2,2,2)))
for s in (-1,1): x.plot([0,0],[s*R,s*(R+C_)],color=OR,lw=2.6,solid_capstyle="butt")
x.text(21,HW/2,"quarter that was meshed",ha="center",va="center",fontsize=7.5)
x.annotate("crack, length c",(0,-R-1),(-15,-5.9),color=OR,fontsize=7.5,ha="center",va="center",arrowprops=dict(arrowstyle="-",color=OR,lw=.7)); x.annotate("hole, 7.8 mm",(-R*.72,R*.72),(-15,5.4),fontsize=7.5,ha="center",va="center",arrowprops=dict(arrowstyle="-",color=GR,lw=.6))
dim(x,(-40,-11.2),(40,-11.2),"80 mm",(0,-2.2)); dim(x,(-43.5,-HW),(-43.5,HW),"16.365 mm",(-1.6,0),rotation=90); x.text(41,-HW,"thickness\n5.12 mm",fontsize=7.5,va="bottom")
head(.725,"b","Plate segment seen from the tension face")
# c: mesh with boundary conditions
X,el=mesh(A_,C_,f=.7); x=fig.add_axes([.02,.03,.60,.42]); x.set_aspect("equal"); x.axis("off")
fc=np.vstack([el[:,list(q)] for q in ((0,2,1),(0,1,3),(0,3,2),(1,2,3))]); key=np.sort(fc,1); _,i,n=np.unique(key,axis=0,return_index=True,return_counts=True); fc=fc[i[n==1]]
az,ev=np.radians(33),np.radians(27); e1=np.array([np.cos(az),-np.sin(az),0]); back=np.array([np.sin(az)*np.cos(ev),np.cos(az)*np.cos(ev),-np.sin(ev)]); up=np.cross(e1,back); up=up if up[2]>0 else -up
Pj=lambda p:(np.atleast_2d(p)*[1,1,-1])@np.c_[e1,up]
V=X[fc]*[1,1,-1]; nn=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]); cen=V.mean(1); own=np.array([X[e[:4]].mean(0) for e in el])*[1,1,-1]; own=np.vstack([own]*4)[i[n==1]]; nn*=np.sign((nn*(cen-own)).sum(1))[:,None]
vis=nn@back<-1e-9; o=np.argsort(-(cen[vis]@back)); Q=(V[vis]@np.c_[e1,up])[o]; nu=(nn[vis]/np.linalg.norm(nn[vis],axis=1)[:,None])[o]; ce=X[fc].mean(1)[vis][o]
on=(abs(ce[:,0])<1e-6)&(((ce[:,1]-R)/C_)**2+(ce[:,2]/A_)**2<1); sh=.80+.2*nu[:,2]-.10*(nu[:,0]<-.5); col=np.clip(np.outer(sh,[.86,.92,.97]),0,1); col[on]=[.87,.50,.20]
x.add_collection(PolyCollection(Q,facecolors=col,edgecolors="#30455C",linewidths=.18)); x.autoscale_view()
def arr(p,d,c=BL,w=1.2): a,b=Pj(p)[0],Pj(np.array(p,float)+d)[0]; x.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color=c,lw=w,mutation_scale=8,shrinkA=0,shrinkB=0),annotation_clip=False)
for yy in (.8,4.1,7.4): arr((40.3,yy,.3),(6.0,0,0),OR); arr((40.3,yy,1.5),(2.7,0,0),OR)
def lab(p,t,xy,c="k",**k): x.annotate(t,Pj(p)[0],xy,fontsize=7.5,color=c,ha="center",va="center",arrowprops=dict(arrowstyle="-",color=c if c!="k" else GR,lw=.7),annotation_clip=False,**k)
lo,hi=Q.reshape(-1,2).min(0),Q.reshape(-1,2).max(0); x.set_xlim(lo[0]-4,hi[0]+7); x.set_ylim(lo[1]-7.5,hi[1]+4)
lab((0,6.9,3.6),"held plane x = 0\nu$_x$ = 0 outside the crack",(lo[0]+5,lo[1]-3.4),BL); lab((0,R+.7,.5),"crack faces free",(lo[0]+3.5,hi[1]-1.2),OR); lab((24,0,3.0),"symmetry plane\ny = 0, u$_y$ = 0",(Pj((24,0,3))[0][0]-4,lo[1]-1.2),BL)
x.text(hi[0]-3.0,lo[1]+3.2,"stress on the end face",fontsize=7.5,color=OR,ha="center",va="center")
for k,(bx,nm) in enumerate(((hi[0]-10.5,"tension"),(hi[0]-.5,"bending"))):
    y0,y1=lo[1]-5.2,lo[1]+.8; x.plot([bx,bx],[y0,y1],color="k",lw=.9)
    for s_ in np.linspace(0,1,6):
        v=3.6 if k==0 else 3.6*(2*s_-1)
        if abs(v)>.1: x.annotate("",(bx+v,y0+s_*(y1-y0)),(bx,y0+s_*(y1-y0)),arrowprops=dict(arrowstyle="-|>",color=OR,lw=.8,mutation_scale=5,shrinkA=0,shrinkB=0))
    x.text(bx+(1.6 if k==0 else 0),y0-1.4,nm,fontsize=7.5,color=OR,ha="center",va="center")
lab((20,4.5,0),"tension face z = 0, free",(Pj((20,4.5,0))[0][0]+3,hi[1]+1.0))
ax0=np.array([lo[0]-1,lo[1]+17.5]) 
head(.47,"c","Quarter model: mesh and boundary conditions")
# d: mesh on the cracked plane
x=fig.add_axes([.68,.075,.30,.355]); f=el; from itertools import combinations
tri=np.vstack([el[:,list(q)] for q in combinations(range(4),3)]); tri=tri[(abs(X[tri,0])<1e-8).all(1)]; tri=np.unique(np.sort(tri,1),axis=0); c0=X[tri].mean(1); inn=((c0[:,1]-R)/C_)**2+(c0[:,2]/A_)**2<1
P2=X[tri][:,:,1:]; P2=P2-[R,0]
x.add_collection(PolyCollection(P2,facecolors=[("#F3D3BC" if q else PL) for q in inn],edgecolors="#30455C",linewidths=.35)); th=np.linspace(0,np.pi/2,80); x.plot(C_*np.cos(th),A_*np.sin(th),color=OR,lw=1.8)
x.set_xlim(-.05,HW-R+.05); x.set_ylim(T+.05,-.05); x.set_aspect("equal"); x.set_xlabel("Distance from hole edge (mm)"); x.set_ylabel("Depth from tension face (mm)")
x.spines["bottom"].set_position(("outward",3)); x.spines["left"].set_position(("outward",3))
bb=dict(fc="white",ec="none",pad=1.2,alpha=.92); x.text(.62,.45,"free",fontsize=7.5,color=OR,ha="center",va="center",bbox=bb); x.text(2.6,3.4,"u$_x$ = 0",fontsize=8,color=BL,ha="center",va="center",bbox=bb)
x.annotate("depth tip, a = 1.2 mm",(0.02,A_),(1.75,2.05),fontsize=7.5,va="center",ha="center",bbox=bb,arrowprops=dict(arrowstyle="-",color="k",lw=.7)); x.annotate("surface tip,\nc = 1.8 mm",(C_,.02),(3.3,.62),fontsize=7.5,va="center",ha="center",bbox=bb,arrowprops=dict(arrowstyle="-",color="k",lw=.7))
fig.text(.675,.47,"d",weight="bold",fontsize=10); fig.text(.705,.47,"Cracked section, x = 0",fontsize=8.5)
fig.savefig(FIG/"Figure_2.png"); plt.close(fig)
print("Figure 2 mesh:",len(X),"nodes,",len(el),"elements")
