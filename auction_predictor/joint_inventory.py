"""Inventory posterior built from local settlement profiles and pre-bid observations."""
from collections import Counter
from functools import lru_cache
import math
import re

import numpy as np

from .hidden_scenarios import assign_categories, packing_checker, price_bins, profile_weights, ranked_scenarios
from .cell_extent import feasible_counts
from .reveal_info import CATEGORIES, GRADES, reveal


@lru_cache(maxsize=8)
def partitions(weights):
    # z[n,t] sums the probabilities of n item areas adding up to t cells.
    z = np.zeros((121, 121))
    z[0, 0] = 1
    for n in range(1, 121):
        for size, p in enumerate(weights, 1):
            if p:
                z[n, size:] += p * z[n-1, :-size]
    return z


def choose(rng, weights):
    sums = np.cumsum(weights)
    return min(len(sums)-1, int(np.searchsorted(sums, rng.random()*sums[-1], side="right")))


def split_cells(rng, budget, count, weights, z):
    sizes = []
    while count:
        allowed = np.arange(1, min(budget-count+1, len(weights))+1)
        probabilities = weights[:len(allowed)] * z[count-1, budget-allowed]
        size = choose(rng, probabilities)+1
        sizes.append(size)
        count -= 1
        budget -= size
    return sizes


def facts(clues):
    stats, excluded, notes = {}, set(), []
    ceiling = len(GRADES)-1
    for c in clues:
        text = c['文本']
        group = ('全仓','') if c.get('范围')=='全仓' else (c.get('分组'),c.get('对象'))
        if c.get('指标') and group[0]:
            k = (*group, {'总数':'总数量','平均价值':'平均单件价值'}.get(c['指标'],c['指标']))
            stats.setdefault(k,set()).add(float(c['数值']))
        info = reveal(text)
        if info and info[2] and '轮廓' in info[1]:
            excluded.update(info[0])
        match = re.fullmatch(r'(?:显示|已揭示)所有([CBASZ])级藏品',text)
        if match:
            excluded.update((cat,match[1]) for cat in CATEGORIES)
        match = re.search(r'最高品质为([CBASZ])(?:级)?',text)
        if match:
            ceiling = min(ceiling, GRADES.index(match[1]))
        if not c.get('指标') and not c.get('单件实价') and not match and not (info and info[2]):
            notes.append(text)
    conflicts = [str(k) for k,vs in stats.items() if len(vs)>1]
    return {k:next(iter(vs)) for k,vs in stats.items() if len(vs)==1}, excluded, ceiling, notes, conflicts


def simulate(bounds, colors, clues, pieces, item_prices, categories, unlocated, extra, cfg, final, occupied_cells=(), inverse_domains=None):
    from .estimate import sampled_forecast, price_floor, minimum_count
    from decimal import Decimal
    from dataclasses import replace
    rng = np.random.default_rng(270401)
    stats, excluded, ceiling, notes, conflicts = facts(clues)
    if conflicts:
        return None, '同组数值冲突'
    if any(k[2] in ('总数量','总占格数') and (v!=int(v) or not 0<=v<=120) for k,v in stats.items()):
        return None, '数量或占格超界'
    maxima={m[1] for c in clues if (m:=re.search(r"最高品质为([CBASZ])",c['文本']))}
    if len(maxima)>1:return None,'最高品质线索冲突'
    prices = np.array(cfg['rates'])
    profiles = np.asarray(cfg['profiles'])
    weights = np.array(cfg['sizes'])
    z = partitions(tuple(weights))
    boxes = list(dict.fromkeys(tuple(p) for p in pieces))
    areas = [(p[2]-p[0]+1)*(p[3]-p[1]+1) for p in boxes]
    solid = Counter()
    for p,a in zip(boxes,areas):
        solid[p[4]] += a
    residual = [max(0,colors.get(g,0)-solid[g]) for g in (*GRADES,'outline')]
    seen_cells = sum(areas)+sum(residual)
    allowed,_,_ = feasible_counts(colors,pieces,clues,extra_occupied=extra)
    possible = np.array(sorted(n for n in allowed if n>=seen_cells+extra))
    if not len(possible):return None,'占格与可见面积冲突'
    allowed_cats = [[i for i,c in enumerate(CATEGORIES) if (c,g) not in excluded] for g in GRADES]
    hidden_grades = np.array([int(bool(cats) and i<=ceiling) for i,cats in enumerate(allowed_cats)])
    if not any(hidden_grades):possible=possible[possible==seen_cells]
    if not len(possible):return None,'全显与暗区冲突'
    full_count = stats.get(('全仓','','总数量'))
    targets={}
    for scope,rows in (inverse_domains or {}).items():
        lookup={}
        for count,cells,total_value in rows:
            lookup.setdefault((count,cells),[]).append(total_value)
        targets[scope]=lookup
    values, logmass, hidden_cells, hidden_prices = [], [], [], []
    floor = max(bounds[0],price_floor(clues), max((c.get('单件实价',0) for c in clues),default=0))
    rank_cap = min((c['单件实价'] for c in clues if c.get('筛选')=='最高价值' and c.get('单件实价')),default=float('inf'))
    mean_min = {}
    for c in clues:
        if c.get('分组')=='占格' and c.get('指标','').startswith('平均') and float(c['对象'])>0:
            a=int(c['对象'])
            mean_min[a]=minimum_count(Decimal(c['数值']),120//a,max(1,areas.count(a)),catalog_prices=True) or 1
    feasible_means={}
    for c in clues:
        if c.get("指标") in ("平均单件价值","平均价值","平均占格数"):
            axis,key=c.get("分组"),c.get("对象")
            if not axis:continue
            avg=Decimal(c["数值"])
            delta=Decimal(".5").scaleb(avg.as_tuple().exponent)
            unit=1 if c["指标"]=="平均占格数" else 50
            metric="平均占格数" if c["指标"]=="平均占格数" else "平均单件价值"
            feasible_means[axis,key,metric]={n for n in range(1,121) if
                math.ceil((avg-delta)*n/unit)<=math.floor((avg+delta)*n/unit)}
    rank_sizes=[]
    for c in clues:
        match=re.search(r"随机(?:显示|揭示)?1件(最高品质|占格最多|占格最少)藏品的占格数为(\d+)格",c["文本"])
        if match:
            rank_sizes.append((match[1],int(match[2])))
            if c["文本"] in notes:notes.remove(c["文本"])
    count_groups = {axis:{k:int(v) for (s,k,m),v in stats.items() if s==axis and m=='总数量'} for axis in ('品质','品类')}
    category_rules={}
    for (axis,key,metric),target in stats.items():
        if axis!='品类' or key not in CATEGORIES:continue
        k=CATEGORIES.index(key)
        counts=category_rules.setdefault(k,set(range(121)))
        if metric=='总数量':counts.intersection_update([int(target)])
        if metric in ('平均单件价值','平均占格数','总价值','总占格数') and target>0:counts.discard(0)
        if (axis,key,metric) in feasible_means:counts.intersection_update(feasible_means[axis,key,metric])
    minimum_items=max((c.get('揭示件数',0) for c in clues),default=0)
    volume = {k:int(v) for (s,k,m),v in stats.items() if s=='品质' and m=='总占格数'}
    max_structures = 112 if final else 56
    per_structure = 32
    blocked = {12*r+c for y,x,yy,xx,_ in boxes for r in range(y,yy+1) for c in range(x,xx+1)}
    blocked.update(int(i) for i in occupied_cells if 0<=i<120)
    can_pack=packing_checker(sum(1<<i for i in blocked),range(1,len(weights)+1))
    known_grades = np.array([max(colors.get(g,0),solid[g]) for g in GRADES])
    if np.any(known_grades[ceiling+1:]):
        return None,'最高品质与已见盘面冲突'
    historical=profile_weights(profiles,known_grades,{GRADES.index(g):n for g,n in volume.items() if g in GRADES},ceiling)
    venue_mix=profiles.mean(axis=0)
    layout_draws=[]
    structure_ids=[]
    survivors=0
    for attempt in range(max_structures):
        profile = profiles[choose(rng,historical)]
        total = possible[choose(rng, np.exp(-.5*((possible-profile.sum())/6)**2).clip(1e-100))]
        hidden = int(total)-seen_cells
        # A historical board with zero remaining Z cells proposes zero unforced Zs.
        mix = np.maximum(0,profile-known_grades).astype(float)
        visible_mix=(mix+.05*venue_mix)*(np.arange(5)<=ceiling)
        if not visible_mix.sum():visible_mix=(np.arange(5)<=ceiling).astype(float)
        grades = [GRADES.index(p[4]) if p[4] in tuple(GRADES) else choose(rng,visible_mix) for p in boxes]
        budgets = list(residual[:5])
        # Outlines evidence occupied space even when their quality is unknown.
        if residual[5]:budgets = (np.array(budgets)+rng.multinomial(residual[5],visible_mix/visible_mix.sum())).tolist()
        board_area=np.bincount(grades,weights=areas,minlength=5).astype(int)+budgets
        required=np.array([volume.get(g,board_area[i])-board_area[i] for i,g in enumerate(GRADES)])
        free=mix*hidden_grades*np.array([g not in volume for g in GRADES])
        if min(required)<0 or required.sum()>hidden or any((required>0)&(hidden_grades==0)):continue
        more=hidden-int(required.sum())
        if more and not free.sum():
            free=venue_mix*hidden_grades*np.array([g not in volume for g in GRADES])
            if not free.sum():continue
        unseen=required+(rng.multinomial(more,free/free.sum()) if more else 0)
        # First split visible residual cells, then hidden cells. Sample item counts
        # conditional on available area before drawing each partition.
        budgets=budgets+list(unseen)
        ranges=[np.flatnonzero(z[:,int(b)]>0) for b in budgets]
        if full_count is not None and not sum(r[0] for r in ranges)<=full_count-len(boxes)<=sum(r[-1] for r in ranges):continue
        sizes=list(areas)
        remainder=None if full_count is None else int(full_count)-len(boxes)
        ok=True
        for j,b in enumerate(budgets):
            options=ranges[j]
            if remainder is not None:
                options=options[(options>=remainder-sum(r[-1] for r in ranges[j+1:]))&(options<=remainder-sum(r[0] for r in ranges[j+1:]))]
            grade=GRADES[j%5]
            if grade in count_groups['品质']:
                missing=count_groups['品质'][grade]-grades.count(j%5)
                if j>=5:options=options[options==missing]
                else:options=options[(options>=missing-ranges[j+5][-1])&(options<=missing-ranges[j+5][0])]
            if not len(options):ok=False;break
            n=int(options[choose(rng,z[options,int(b)])])
            if remainder is not None:remainder-=n
            sizes.extend(split_cells(rng,int(b),n,weights,z))
            grades.extend([j%5]*n)
            if j==4:visible_items=len(sizes)
        if not ok or not sizes or len(sizes)<minimum_items:continue
        a=np.array(sizes); g=np.array(grades)
        if maxima and not np.any(g==ceiling):continue
        if any((a==size).sum()<n for size,n in mean_min.items()):continue
        if any((selector=="最高品质" and not np.any(a[g==g.max()]==n)) or
               (selector=="占格最多" and a.max()!=n) or
               (selector=="占格最少" and a.min()!=n) for selector,n in rank_sizes):continue
        hidden_item=np.arange(len(a))>=visible_items
        if not can_pack(tuple(sorted(a[hidden_item].tolist()))):continue
        cat=np.full(len(a),-1)
        for i,p in enumerate(boxes):
            if categories.get(p) in CATEGORIES:cat[i]=CATEGORIES.index(categories[p])
        choices=np.ones((len(a),len(CATEGORIES)),dtype=bool)
        for i in np.flatnonzero(hidden_item):
            choices[i]=False
            choices[i,allowed_cats[g[i]]]=True
        cat,category_mass=assign_categories(rng,cat,choices,category_rules)
        if cat is None:continue
        v=rng.lognormal(-.5*.65**2,.65,(per_structure,len(a))) * (a*prices[g])
        v*=rng.lognormal(-.5*cfg['scatter']**2,cfg['scatter'],(per_structure,1))
        fixed=np.zeros(len(a),dtype=bool)
        for i,p in enumerate(boxes):
            if p in item_prices and len(item_prices[p]):
                fixed[i]=True;v[:,i]=rng.choice(item_prices[p],per_structure)
        if math.isfinite(rank_cap) and not any(fixed[i] and np.all(v[:,i]==rank_cap) for i in range(len(a))):
            adjustable=np.flatnonzero(~fixed)
            if len(adjustable):
                i=adjustable[np.argmax(np.mean(v[:,adjustable],axis=0))]
                fixed[i]=True
                v[:,i]=rank_cap
        for d in unlocated:
            ix=[i for i,p in enumerate(boxes) if not fixed[i] and p[4]==d['grade'] and sorted((p[2]-p[0]+1,p[3]-p[1]+1))==list(d['size'])]
            if ix:
                i=ix[rng.integers(len(ix))];v[:,i]=np.maximum(v[:,i],d['minimum'])
        groups=[]
        reconciled=set()
        exact_masks=set()
        for (axis,key,metric),target in stats.items():
            if axis=='品质' and key in GRADES:mask=g==GRADES.index(key)
            elif axis=='品类' and key in CATEGORIES:mask=cat==CATEGORIES.index(key)
            elif axis=='占格' and key.isdigit():mask=a==int(key)
            elif axis=='全仓':mask=np.ones(len(a),dtype=bool)
            else:continue
            cnt=mask.sum();cells=a[mask].sum()
            if (axis,key,metric) in feasible_means and cnt not in feasible_means[axis,key,metric]:ok=False;break
            if metric=='平均占格数':
                if not cnt or abs(cells/cnt-target)>.5*10**(-len(str(target).split('.')[-1])):ok=False;break
            if metric in ('总数量','总占格数') and target!=(cnt if metric=='总数量' else cells):ok=False;break
            if metric in ('总价值','平均单件价值','每格的均价'):
                if not cnt and target:ok=False;break
                if not cnt:continue
                lookup=targets.get((axis,key))
                if lookup:
                    if (axis,key) in reconciled:continue
                    candidates=next((lookup[k] for k in ((cnt,cells),(None,cells),(cnt,None)) if k in lookup),())
                    if not candidates:ok=False;break
                    subtotal=candidates[rng.integers(len(candidates))] if len(candidates)>1 else candidates[0]
                    groups.append((mask,subtotal))
                    exact_masks.add((mask.tobytes(),subtotal))
                    reconciled.add((axis,key))
                else:
                    groups.append((mask,target*(cnt if metric=='平均单件价值' else cells if metric=='每格的均价' else 1)))
        if not ok:continue
        # Scaling a group to its known sum is less plausible if its proposed
        # items normally cost far more or less. Count identical constraints once.
        likelihood=np.zeros(per_structure)
        accounted=set()
        for mask,target in groups:
            token=(mask.tobytes(),target)
            if token in accounted or not np.any(mask&~fixed):continue
            accounted.add(token)
            need=target-v[:,mask&fixed].sum(axis=1)
            before=v[:,mask&~fixed].sum(axis=1)
            likelihood-=.5*(np.log(np.maximum(1,need)/np.maximum(1,before))/.85)**2
        valid=np.ones(per_structure,dtype=bool)
        for _ in range(8 if len(groups)>1 else 1):
            for mask,target in groups:
                free=mask&~fixed
                rem=target-v[:,mask&fixed].sum(axis=1)
                valid&=rem>=-1
                if any(free):
                    v[:,free]*=(np.maximum(0,rem)/np.maximum(1e-10,v[:,free].sum(axis=1)))[:,None]
        for mask,target in groups:
            tolerance=1e-5 if (mask.tobytes(),target) in exact_masks else max(1,mask.sum()*.5)
            valid &= abs(v[:,mask].sum(axis=1)-target)<=tolerance
        for d in unlocated:
            ix=[i for i,p in enumerate(boxes) if p[4]==d['grade'] and sorted((p[2]-p[0]+1,p[3]-p[1]+1))==list(d['size'])]
            if ix:valid &= v[:,ix].max(axis=1)>=d['minimum']-.5
        if math.isfinite(rank_cap):valid &= np.abs(v.max(axis=1)-rank_cap)<=.5
        totals=v.sum(axis=1)
        valid &= (totals>=max(1,floor))&(v.max(axis=1)<=rank_cap)
        if not any(valid):continue
        survivors+=1
        totals=totals[valid]
        location=cfg['reference'][0]+cfg['reference'][1]*math.log(max(1,bounds[0])/1e6)+cfg['reference'][2]*math.log(max(1,bounds[1])/1e6)
        ll=-.5*((np.log(totals/1e6)-location)/(1.35*cfg['reference_sd']))**2
        layout=(int(g[hidden_item].max()) if any(hidden_item) else -1,int(sum(hidden_item)),hidden)
        layout_draws.extend([layout]*len(totals))
        structure_ids.extend([survivors-1]*len(totals))
        values.extend(totals);logmass.extend(ll+likelihood[valid]+category_mass);hidden_cells.extend([hidden]*len(totals))
        hidden_prices.extend(v[valid][:,hidden_item].sum(axis=1))
    if not values:return None,'未采到满足全部约束的库存'
    mass=np.exp(np.array(logmass)-max(logmass))
    weights_out=mass/mass.sum()
    if survivors<3 or 1/float(weights_out@weights_out)<8:return None,'有效库存样本不足'
    indices=np.argsort(values)
    cumul=np.cumsum(weights_out[indices])
    # Scenario probabilities use the same likelihood as the total-value chart.
    # The previous estimator's calibration was fitted to a different likelihood.
    cumul[-1]=1.
    structure_mass=np.bincount(structure_ids,weights=weights_out)
    effective_layouts=1/float(structure_mass@structure_mass)
    n=3000 if final else 1024
    draws=np.asarray(values)[indices[np.searchsorted(cumul,(np.arange(n)+.5)/n)]]
    quote=sampled_forecast(np.rint(draws),'联合库存 · '+cfg['label'])
    posterior=dict(hidden_probability=round(float(weights_out@(np.array(hidden_cells)>0)),4),
                   hidden_mean=round(float(weights_out@hidden_prices)),structures=max_structures,accepted_structures=survivors,
                   accepted_draws=len(values),effective_draws=round(1/float(weights_out@weights_out)),
                   observation_only=list(dict.fromkeys(notes)))
    hist,edges,peak=price_bins(np.rint(draws))
    quote=replace(quote,bins=hist,bin_edges=edges)
    posterior['peak_value']=peak
    posterior['effective_layouts']=round(effective_layouts,1)
    posterior['scenarios']=ranked_scenarios(values,weights_out,layout_draws) if effective_layouts>=8 else []
    tail={}
    positive=np.array(hidden_cells)>0
    for mask,label in ((positive,"尾部有货"),(~positive,"尾部为空")):
        if mask.any():
            selected=indices[mask[indices]]
            cumulative=weights_out[selected].cumsum()
            if cumulative[-1]>0:
                band=np.asarray(values)[selected[np.searchsorted(cumulative,cumulative[-1]*np.array([.25,.75]))]]
                tail[label]=np.rint(band).astype(int).tolist()
    return replace(quote,posterior=posterior,tail=tail),None


@lru_cache(maxsize=12)
def profile_for(venue, algorithm):
    import json
    from pathlib import Path
    if not venue or algorithm=="原版":
        return None
    folder=Path(__file__).parent
    enabled=json.loads((folder/"inventory_defaults.json").read_bytes())
    if algorithm!="联合库存（实验）" and venue not in enabled:
        return None
    return json.loads((folder/"inventory_profiles.json").read_bytes()).get(venue)
