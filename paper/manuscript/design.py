"""Methods illustrations for the classifier and learned controller."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .figures import TEAL,INK,finish


def identities():
    from teach.render import _draw, outline
    from teach.manifest import C, IDS
    fig = plt.figure(figsize=(7.3,1.15))
    for i in range(2):
        scene = _draw("dev",C["panel"],2*i)
        assert np.all(scene["ids"][16:19]==IDS["dev"][2,i])
        left = .007+.51*i
        fig.text(left+.231,.87,"House "+("A" if i==0 else "B"),weight="bold",
                 color=TEAL,ha="center",fontsize=9)
        for j in range(4):
            ax = fig.add_axes([left+.119*j,.016,.107,.68])
            ax.axis("off")
            if j==0:
                pts = outline(IDS["dev"][2,i])
                ax.fill(*pts.T,color="#dcece9",ec=TEAL,lw=1.4)
                ax.set(xlim=(-15,15),ylim=(15,-15),aspect="equal")
            else:
                ax.imshow(scene["random"][15+j],interpolation="nearest")
    finish(fig,"identities")


def diagram(height):
    fig = plt.figure(figsize=(7.3,height/100))
    ax = fig.add_axes([0,0,1,1],xlim=(0,730),ylim=(height,0))
    ax.axis("off")

    def box(x,y,w,h,label,active=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=5",
                                    lw=1,ec=TEAL if active else "#aec4cb",
                                    fc="#e2f4ef" if active else "#eff4f7"))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=9,
                color=TEAL if active else INK,weight="bold" if active else "normal")
    def arrow(x,y,u,v,color=INK):
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",lw=1.25,
                    shrinkA=1,shrinkB=1,color=color,mutation_scale=10))
    return fig,ax,box,arrow


def stage():
    fig,ax,box,arrow = diagram(66)
    for x,w,label in [(4,132,"3 × 3 convolution\nwithout bias"),(166,122,"Add scaled bias"),
                      (318,140,"GroupNorm\n4 groups"),(488,84,"ReLU"),(602,124,"2 × 2 max pool")]:
        box(x,9,w,48,label,x==166)
        if x>4:
            arrow(x-30,33,x,33)
    finish(fig,"stage")


def paths():
    fig,ax,box,arrow = diagram(182)
    box(5,12,117,48,"First filters\n$z = Wx$")
    box(165,12,125,48,"Group centering\nand log RMS")
    box(332,12,158,48,"Controller\n8 tanh units",True)
    box(532,12,193,48,"Sigmoid multipliers\n16 + 32 + 64",True)
    for a,b in [(122,165),(290,332),(490,532)]:
        arrow(a,36,b,36,TEAL)
    ax.text(370,74,"Trainable during fitting",color=TEAL,fontsize=8.4,ha="center",va="center")
    ax.plot([629,629,200],[60,87,87],color=TEAL,lw=1.25)
    for x,n in [(200,16),(365,32),(530,64)]:
        arrow(x,87,x,125,TEAL)
        ax.text(x+7,110,str(n),fontsize=9,color=TEAL)
    ax.plot([63,63],[60,149],lw=1.25,color=INK)
    arrow(63,149,130,149)
    ax.text(76,137,"$z$",fontsize=11)
    for x,n,t in [(130,140,"Stage 1\nfrom bias addition"),(302,126,"Stage 2"),(467,126,"Stage 3"),
                  (625,100,"Pool and\nclassify")]:
        box(x,125,n,48,t)
        if x!=130:
            arrow({302:270,467:428,625:593}[x],149,x,149)
    ax.text(651,107,"Frozen classifier",color=INK,fontsize=8.4,ha="center",va="center")
    finish(fig,"paths")


if __name__=="__main__":
    identities()
    stage()
    paths()
