import sys,os
from PIL import Image,ImageDraw,ImageFont
import matplotlib.font_manager as fm
def font(sz,bold=False):
    for n in("Inter","DejaVu Sans"):
        try:
            return ImageFont.truetype(fm.findfont(fm.FontProperties(family=n,weight="bold" if bold else "normal"),fallback_to_default=True),sz)
        except Exception: pass
    return ImageFont.load_default()
def fit(im,w): return im.resize((w,int(im.height*w/im.width)),Image.LANCZOS)
def trim(im,pad=20):
    g=im.convert("L");import numpy as np
    a=np.array(g)<248;ys=np.where(a.any(1))[0];xs=np.where(a.any(0))[0]
    return im.crop((max(xs[0]-pad,0),max(ys[0]-pad,0),min(xs[-1]+pad,im.width),min(ys[-1]+pad,im.height)))
def compose(post_dir,full_dir,out_a,out_b,month_label,sub="r/Neurath"):
    W=2400;gap=40;M=60;bg=(255,255,255)
    inq=Image.open(f"{post_dir}/2 inequality.png").convert("RGB")
    dec=Image.open(f"{post_dir}/3 decay.png").convert("RGB")
    fl=Image.open(f"{full_dir}/Neurath first look.png").convert("RGB");H=fl.height
    crop=lambda a,b:trim(fl.crop((0,int(H*a),fl.width,int(H*b))))
    up=crop(0.062,0.405);rh=crop(0.405,0.69);th=crop(0.69,0.915)
    half=(W-2*M-gap)//2
    rows=[[fit(inq,W-2*M)],[fit(dec,half),fit(rh,half)],[fit(up,half),fit(th,half)]]
    top=150
    Hh=top+sum(max(i.height for i in r)+gap for r in rows)+M
    A=Image.new("RGB",(W,Hh),bg);d=ImageDraw.Draw(A)
    d.text((M,40),f"{sub}, {month_label}: распределения и время",font=font(54,True),fill=(20,20,20))
    d.text((M,108),"неравенство · хвосты · затухание обсуждений · суточный ритм · флейры",font=font(26),fill=(110,110,110))
    y=top
    for r in rows:
        x=M if len(r)==2 else M
        h=max(i.height for i in r)
        for k,i in enumerate(r):
            A.paste(i,(M+k*(half+gap) if len(r)==2 else M,y))
        y+=h+gap
    A.save(out_a)
    net=Image.open(f"{post_dir}/1 network{'' if not os.path.exists(f'{post_dir}/1 network named.png') else ' named'}.png").convert("RGB")
    hm=Image.open(f"{post_dir}/4 heatmap.png").convert("RGB")
    nw=fit(net,int((W-2*M)*0.58));hw=fit(trim(hm),W-2*M)
    Hb=top+nw.height+gap+hw.height+M
    B=Image.new("RGB",(W,Hb),bg);d=ImageDraw.Draw(B)
    d.text((M,40),f"{sub}, {month_label}: люди и когда они пишут",font=font(54,True),fill=(20,20,20))
    d.text((M,108),"кто кому отвечает · день недели × час",font=font(26),fill=(110,110,110))
    import json,io
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    S=json.load(open(f"{post_dir}/post_stats.json")); fam="Inter" if any("Inter" in f.name for f in fm.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams["font.family"]=fam
    pw=W-2*M-nw.width-gap; fig=plt.figure(figsize=(pw/200,nw.height/200),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.text(0.0,0.975,"Топ-10 комментаторов",fontsize=12,fontweight="bold",va="top")
    y=0.92
    for r in S["top_authors"]:
        ax.text(0.0,y,f"{r['rank']}",fontsize=10,color="#555",va="top"); ax.text(0.09,y,r["label"],fontsize=10,va="top")
        ax.text(0.62,y,f"{r['comments']:,}".replace(","," "),fontsize=10,va="top",ha="right"); ax.text(0.99,y,f"{r['share']*100:.1f}%".replace(".",","),fontsize=10,va="top",ha="right",color="#555"); y-=0.04
    y-=0.03; ax.text(0.0,y,"Больше всего ответов от активных (PageRank)",fontsize=12,fontweight="bold",va="top"); y-=0.055
    for k,t in enumerate(S["network"]["top_pagerank"][:5],1):
        ax.text(0.0,y,str(k),fontsize=10,color="#555",va="top"); ax.text(0.09,y,t[0],fontsize=10,va="top"); ax.text(0.99,y,f"{t[1]:.3f}".replace(".",","),fontsize=10,va="top",ha="right",color="#555"); y-=0.04
    ax.text(0.0,0.02,"Число комментариев и кто кому отвечал — публичные данные. Апвоуты — по счёту через время второго снимка архива.",fontsize=7.5,color="#777",va="bottom",wrap=True)
    buf=io.BytesIO(); fig.savefig(buf,format="png",facecolor="white"); plt.close(fig); buf.seek(0); tp=Image.open(buf).convert("RGB")
    import textwrap
    import re as _re
    _clean=lambda t:_re.sub(r"[\U00010000-\U0010ffff]","(эмодзи)",t.strip())
    n=len(S["top_posts"]); rows=[textwrap.wrap(_clean(r["title"]),105) or [""] for r in S["top_posts"]]
    lines=sum(len(x) for x in rows)
    hh=(1.0+0.28*lines+0.1*n)
    fig=plt.figure(figsize=((W-2*M)/200,hh),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,hh)
    y=hh-0.1; ax.text(0,y,"Самые популярные посты месяца",fontsize=13,fontweight="bold",va="top"); y-=0.45
    for h_,x_ in(("апвоутов",0.0),("комм.",0.075),("флейр",0.135),("заголовок",0.27)): ax.text(x_,y,h_,fontsize=9,color="#555",va="top")
    y-=0.3
    for r,w in zip(S["top_posts"],rows):
        ax.text(0.0,y,str(r["score"]),fontsize=10.5,va="top"); ax.text(0.075,y,str(r["comments"]),fontsize=10.5,va="top"); ax.text(0.135,y,r["flair"].strip(),fontsize=10.5,va="top")
        for j,ln in enumerate(w): ax.text(0.27,y-j*0.26,ln,fontsize=10.5,va="top")
        y-=0.26*len(w)+0.12
    buf2=io.BytesIO(); fig.savefig(buf2,format="png",facecolor="white"); plt.close(fig); buf2.seek(0); pt=Image.open(buf2).convert("RGB")
    B2=Image.new("RGB",(W,Hb+pt.height+gap),bg); B2.paste(B,(0,0))
    B=B2
    B.paste(nw,(M,top)); B.paste(tp,(M+nw.width+gap,top)); B.paste(hw,(M,top+nw.height+gap)); B.paste(pt,(M,Hb)); B.save(out_b)
if __name__=="__main__": compose(*sys.argv[1:6])
