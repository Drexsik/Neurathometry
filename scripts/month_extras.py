import json,sys,collections as C,datetime as D,statistics as st,random
random.seed(3)
def load(p): return [json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
def run(posts,comments,label):
    P=load(posts);M=load(comments)
    ok=lambda x:x.get("author") not in("AutoModerator","[deleted]",None)
    byid={c["id"]:c for c in M}
    depth={}
    def dep(c):
        # длина цепочки от поста; обрыв, если родитель вне выгрузки
        chain=[];cur=c;d=None
        while True:
            if cur["id"] in depth: d=depth[cur["id"]];break
            pid=cur.get("parent_id","")
            if pid.startswith("t3_"): d=1;break
            par=byid.get(pid[3:])
            if par is None: d=None;break   # родитель не скачан
            chain.append(cur);cur=par
        if d is None:
            return None
        depth[cur["id"]]=d if cur["id"] not in depth else depth[cur["id"]]
        base=depth[cur["id"]]
        for i,x in enumerate(reversed(chain)): depth[x["id"]]=base+i+1
        return depth.get(c["id"],base)
    unk=0
    for c in M:
        if dep(c) is None: unk+=1
    cnt=C.Counter(depth[c["id"]] for c in M if c["id"] in depth)
    tot=sum(cnt.values())
    levels={k:cnt[k] for k in range(1,9)}
    ratios={k:cnt[k+1]/cnt[k] for k in range(1,7) if cnt[k]}
    res=dict(label=label,n_comments=len(M),unknown_parent=unk,depth_known=tot,max_depth=max(cnt),levels=levels,
             ratio_levels={k:round(v,3) for k,v in ratios.items()},share_depth1=cnt[1]/tot,share_depth_ge4=sum(v for k,v in cnt.items() if k>=4)/tot,share_depth_ge8=sum(v for k,v in cnt.items() if k>=8)/tot)
    # самая длинная цепочка
    deepest=max(depth,key=depth.get);res["deepest"]=(depth[deepest],byid[deepest]["link_id"])
    # авторы
    au=C.Counter(c["author"] for c in M if ok(c))
    json.dump(res,open(f"extras_{label}.json","w"),ensure_ascii=False,indent=1)
    json.dump(sorted(au),open(f"authors_{label}.json","w"))
    # рекорды по постам
    dt=lambda x:D.datetime.fromtimestamp(int(x["created_utc"]),D.timezone.utc)
    pm={p["id"]:p for p in P}
    first={}
    for c in M:
        if not ok(c) : continue
        pid=c.get("link_id","")[3:]
        if pid in pm and c.get("parent_id","").startswith("t3_"):
            d=(c["created_utc"]-pm[pid]["created_utc"])/60
            if pid not in first or d<first[pid]: first[pid]=d
    fd=sorted(first.values());res2=dict(median_first_top_level_min=st.median(fd),share_first_within_5min=sum(x<=5 for x in fd)/len(fd),n_posts_with_comment=len(fd),
        share_posts_no_comments=1-len(fd)/len([p for p in P if ok(p)]))
    top=sorted(P,key=lambda p:-p["num_comments"])[:3]
    res2["top_commented"]=[(p["num_comments"],p["score"],p.get("link_flair_text")) for p in top]
    json.dump(res2,open(f"records_{label}.json","w"),ensure_ascii=False,indent=1)
    print(label,json.dumps(res,ensure_ascii=False)); print(json.dumps(res2,ensure_ascii=False))
if __name__=="__main__":
    import sys
    # python month_extras.py posts.jsonl comments.jsonl метка
    run(sys.argv[1],sys.argv[2],sys.argv[3])
