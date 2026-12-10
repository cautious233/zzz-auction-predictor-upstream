"""Helpers for conditioning hidden inventory hypotheses on a partially observed board."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=120)
def rectangle_masks(area):
    masks=[]
    for h in range(1,11):
        w,r=divmod(area,h)
        if r or w>12:continue
        rect=sum(((1<<w)-1)<<(12*y) for y in range(h))
        masks.extend(rect<<(12*y+x) for y in range(11-h) for x in range(13-w))
    return tuple(masks)


def packing_checker(blocked,areas):
    free={a:tuple(mask for mask in rectangle_masks(a) if not mask&blocked) for a in areas if a>1}
    @lru_cache(maxsize=256)
    def pack(sizes):
        if sum(sizes)>120-blocked.bit_count():return False
        items=sorted((a for a in sizes if a>1),key=lambda a:(len(free[a]),-a))
        remaining=320
        def place(i,occupied):
            nonlocal remaining
            if i==len(items):return True
            if remaining==0:return False
            remaining-=1
            for mask in free[items[i]]:
                if not mask&occupied and place(i+1,occupied|mask):return True
                if not remaining:break
            return False
        return place(0,blocked)
    return pack


def profile_weights(profiles, seen, totals, ceiling):
    # Visible cells are censored observations: a historical board can contain more.
    gap=np.maximum(seen-profiles,0)
    for i,target in totals.items():gap[:,i]=abs(profiles[:,i]-target)
    gap[:,ceiling+1:]=profiles[:,ceiling+1:]
    tolerance=np.maximum(3,np.std(profiles,axis=0)*.6)
    logp=-.5*np.square(gap/tolerance).sum(axis=1)
    return np.exp(logp-logp.max())


def ranked_scenarios(values, weights, layouts):
    """Aggregate all price draws of the same mutually exclusive hidden-grade scenario."""
    result=[]
    values=np.asarray(values)
    layouts=np.asarray(layouts)
    order=np.argsort(values)
    for grade,label in [(-1,'暗区为空'),(0,'暗区最高 C 级'),(1,'暗区最高 B 级'),
                        (2,'暗区最高 A 级'),(3,'暗区最高 S 级'),(4,'暗区含 Z 级')]:
        members=order[layouts[order,0]==grade]
        if not len(members):continue
        cdf=np.cumsum(weights[members])
        if cdf[-1]<=0:continue
        indices=members[np.searchsorted(cdf,cdf[-1]*np.array([.25,.5,.75]))]
        lo,mid,hi=np.rint(values[indices]).astype(int)
        sample=layouts[indices[1]]
        result.append(dict(label=label,probability=float(cdf[-1]),box_median=int(mid),
                           core=[int(lo),int(hi)],example_items=int(sample[1]),example_cells=int(sample[2])))
    return sorted(result,key=lambda d:-d['probability'])

def assign_categories(rng, known, allowed, count_rules):
    """Sample a categorical assignment conditional on each observed count domain."""
    cat=known.copy()
    choices=allowed.copy()
    log_probability=0.
    for k,counts in count_rules.items():
        active=np.flatnonzero((cat<0)&choices[:,k])
        fixed=int(np.sum(cat==k))
        if not len(active):
            if fixed not in counts:return None,0.
            continue
        p=1/choices[active].sum(axis=1)
        n=len(active)
        dp=np.zeros((n+1,n+1));dp[0,0]=1
        for i,chance in enumerate(p):
            dp[i+1,:i+1]=dp[i,:i+1]*(1-chance)
            dp[i+1,1:i+2]+=dp[i,:i+1]*chance
        permitted=np.array([i+fixed in counts for i in range(n+1)])
        mass=dp[-1]*permitted
        total=mass.sum()
        if not total:return None,0.
        log_probability+=np.log(total)
        need=min(n,int(np.searchsorted(mass.cumsum(),rng.random()*total,side='right')))
        for i in range(n-1,-1,-1):
            if not need:break
            if rng.random()*dp[i+1,need]<dp[i,need-1]*p[i]:
                cat[active[i]]=k
                need-=1
        choices[:,k]=False
    free=np.flatnonzero(cat<0)
    if len(free):
        options=choices[free]
        if not np.all(options.any(axis=1)):return None,0.
        cat[free]=np.argmax(np.where(options,rng.random(options.shape),-1),axis=1)
    return cat,log_probability


def price_bins(draws):
    """Fix the denomination before ranking prices so a rare expensive draw cannot set the peak."""
    low,high=int(draws.min()),int(draws.max())
    if low==high:return [len(draws)],[low,high],low
    step=250000
    while (high-low)//step>512:step*=2
    edges=np.arange(low//step*step,(high//step+2)*step,step)
    hist=np.histogram(draws,edges)[0]
    i=int(np.argmax(hist))
    peak_draws=draws[(draws>=edges[i])&(draws<edges[i+1])]
    return hist.tolist(),edges.tolist(),round(float(np.median(peak_draws)))
