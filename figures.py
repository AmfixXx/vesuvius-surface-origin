"""Make a side-by-side scientific figure from numeric TIFF data. No interpolation or per-panel scaling."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import tifffile


def plot(src, dst, level, language="en"):
    pl = language == "pl"
    def L(en, po):
        return po if pl else en
    fmt = lambda x:f"{x:,}".replace(",", " ") if pl else f"{x:,}"
    W,H=1832,1344
    fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor="#f9f8f4")
    ink="#112a35"; faded="#425c65"; accent="#006b63"
    def label(x,y,s,size=15,c=ink,bold=False,align="left",font="DejaVu Sans"):
        fig.text(x/W,1-y/H,s,fontsize=size,color=c,fontweight="bold" if bold else "normal",
                 fontfamily=font,ha=align,va="center")
    def rect(x,y,w,h,color):
        fig.add_artist(plt.Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,
                                    facecolor=color,edgecolor="none"))
    def matrix(x,y,a,m,cmap):
        ax=fig.add_axes((x/W,1-(y+256)/H,256/W,256/H))
        ax.imshow(np.ma.array(a,mask=~m),interpolation="nearest",cmap=cmap,vmin=0,vmax=255)
        ax.set_axis_off()
    def scale(x,y,length,cmap):
        ax=fig.add_axes((x/W,1-(y+14)/H,length/W,14/H))
        ax.imshow(np.arange(256)[None,:],aspect="auto",cmap=cmap,interpolation="nearest",vmin=0,vmax=255)
        ax.set_axis_off()
        label(x-8,y+7,"0",12,align="right");label(x+length+8,y+7,"255",12)
    cmap=plt.get_cmap("gray").copy()
    err=LinearSegmentedColormap.from_list("intensity_error",["#101d2e","#883047","#ec552e","#ffae51","#fff3bb"])
    for cm in [cmap,err]:cm.set_bad("#52deda")
    rect(0,0,W,9,accent)
    label(52,54,L("SURFACE ORIGIN    /    VC3D    /    LEVEL ","SURFACE ORIGIN    /    VC3D    /    POZIOM ")+str(level),15,accent,True)
    label(52,108,L("Sampling the same curved sheet","Próbkowanie tej samej powierzchni"),30,ink,True)
    label(52,159,L("Surface predictions at the centres of 64 × 64 mesh cells. The reference uses direct trilinear interpolation.",
                    "Predykcje powierzchni w środkach 64 × 64 komórek siatki. Wzorzec obliczony interpolacją trójliniową."),16,faded)
    label(W-58,54,L("Public Vesuvius Challenge data","Publiczne dane Vesuvius Challenge"),15,faded,align="right")
    X=[334,620,906,1234,1520]
    headers=[L("Published","Oryginał"),L("Verified view","Po weryfikacji"),L("Reference","Wzorzec"),
             L("Error before","Błąd przed"),L("Error after","Błąd po")]
    for x,head in zip(X,headers):label(x+128,222,head,17,ink,True,"center")
    rect(52,190,W-108,2,"#b8c5c6")
    force=0
    for i,(tag,title,sub) in enumerate([("211","PHerc. 211","M7   /   L0"),("139","PHerc. 139","M7   /   L0"),
                                        ("139max","PHerc. 139","recto-090")]):
        f=src/tag/f"L{level}"
        y=248+i*294
        if i:rect(52,y-20,W-108,1,"#d1dada")
        m=tifffile.imread(f.parent/"mask.tif")>0
        ref=tifffile.imread(f/"reference.tif")
        a=tifffile.imread(f/"published2/00.tif");b=tifffile.imread(f/"view2/00.tif")
        da=np.abs(a.astype(np.int16)-ref);db=np.abs(b.astype(np.int16)-ref)
        before=int(np.sum(da[m]>1));after=int(np.sum(db[m]>1))
        if i==2:
            force=int(np.sum(np.abs(tifffile.imread(f/"forced2/00.tif").astype(int)-ref)[m]>1))
        label(52,y+26,title,20,ink,True)
        label(52,y+64,sub,16,faded)
        label(52,y+108,L("Block maximum","Maksimum bloku") if i==2 else L("First voxel","Pierwszy woksel"),15,accent,True)
        label(52,y+169,L("Errors > 1","Błędy > 1"),14,faded)
        label(52,y+205,f"{fmt(before)} → {fmt(after)}",21,ink,True)
        label(52,y+239,fmt(int(m.sum()))+L(" valid cells"," ważnych komórek"),13,faded)
        for j,arr in enumerate((a,b,ref,da,db)):matrix(X[j],y,arr,m,cmap if j<3 else err)
    rect(52,1118,W-108,2,"#b8c5c6")
    label(52,1161,L("Predicted value","Wartość mapy"),14,ink,True);scale(287,1154,230,cmap)
    label(641,1161,L("Absolute error","Błąd bezwzględny"),14,ink,True);scale(905,1154,230,err)
    rect(1271,1151,19,19,"#52deda");label(1301,1161,L("Missing mesh support","Brak pełnej komórki"),14,faded)
    label(52,1224,L(f"Negative control   ·   Forcing zero translation on recto-090 would give {fmt(force)} errors over one intensity unit.",
                    f"Kontrola ujemna   ·   Wymuszenie przesunięcia zero na recto-090 dałoby {fmt(force)} błędów powyżej jednostki jasności."),16,ink,True)
    label(52,1270,L("These values describe surface predictions. The test measures grid placement, without identifying ink or reading letters.",
                    "Wartości opisują predykcję powierzchni. Test mierzy położenie siatki. Nie identyfikuje atramentu ani liter."),14,faded)
    label(52,1310,L("Data from Vesuvius Challenge  ·  PHerc. 211 mesh by Priyank Aranke  ·  CC BY-NC 4.0  ·  Resampled views and error calculations",
                   "Dane Vesuvius Challenge  ·  Siatka PHerc. 211, Priyank Aranke  ·  CC BY-NC 4.0  ·  Przeliczone widoki i mapy błędów"),13,faded)
    fig.savefig(dst,format="png",dpi=100,metadata={"Software":None})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--language",choices=["pl","en"],default="en")
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    for i in [2,3]:
        plot(args.input,args.output/f"level-{i}.png",i,args.language)
