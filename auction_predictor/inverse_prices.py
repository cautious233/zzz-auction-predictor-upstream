"""Invert rounded game averages using integer prices and conservative board bounds."""
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from math import ceil

from .cell_extent import feasible_counts
from .reveal_info import CATEGORIES, GRADES

WHOLE=("全仓","")
PRICE="总价值"
ITEMS="总数量"
CELLS="总占格数"
UNIT="平均单件价值"
CELL="每格的均价"
AREA="平均占格数"


@lru_cache(maxsize=2048)
def amounts(mean, denominator, step=50):
    # A positive half-up display includes its lower tie and excludes its upper tie.
    value=Decimal(mean)
    half=Decimal(".5").scaleb(value.as_tuple().exponent)
    first=max(1,ceil((value-half)*denominator/step))
    end=ceil((value+half)*denominator/step)
    return tuple(range(first*step,end*step,step))


def infer_averages(clues,colors,pieces,extra=0,prices=None,categories=None,*,price_step=50):
    facts=defaultdict(dict)
    conflict=False
    for c in clues:
        metric={"平均价值":UNIT,"总数":ITEMS}.get(c.get("指标"),c.get("指标"))
        if metric not in (PRICE,ITEMS,CELLS,UNIT,CELL,AREA) or "数值" not in c:continue
        scope=WHOLE if c.get("范围")=="全仓" else (c.get("分组"),c.get("对象"))
        if scope[0] not in ("全仓","品质","品类","占格"):continue
        if scope[0]=="品类":scope=(scope[0],scope[1].replace("服饰日用","日用服饰"))
        value=Decimal(c["数值"])
        if metric in facts[scope] and value!=facts[scope][metric]:conflict=True
        facts[scope][metric]=value
    invalid={scope:() for scope,s in facts.items() if UNIT in s or CELL in s}
    if not invalid:return {}
    if conflict or any(s[k]!=int(s[k]) or not 0<=s[k]<=120 for s in facts.values() for k in (CELLS,ITEMS) if k in s):return invalid
    whole=facts[WHOLE]
    capacity=int(whole.get(CELLS,120))
    # Without a known cell count, retain all board-compatible denominators.
    whole_cells=feasible_counts(colors or {},pieces,[c for c in clues if c.get("指标")!=CELL],extra_occupied=extra)[0]
    categories=categories or {}
    prices=prices or {}
    boxes=[]
    occupied=set()
    for p in dict.fromkeys(map(tuple,pieces)):
        y,x,yy,xx,g=p
        if not (0<=y<=yy<10 and 0<=x<=xx<12):return invalid
        cells={r*12+c for r in range(y,yy+1) for c in range(x,xx+1)}
        if occupied&cells:return invalid
        occupied.update(cells)
        cat=categories.get(p)
        labels={"品质":g if g in tuple("CBASZ") else None,"品类":cat.replace("服饰日用","日用服饰") if cat else None,"占格":str(len(cells))}
        boxes.append((len(cells),labels,prices.get(p,())))
    domains={}
    for (axis,key),s in facts.items():
        if UNIT not in s and CELL not in s:continue
        inside=[b for b in boxes if axis=="全仓" or b[1].get(axis)==key]
        outside=[b for b in boxes if axis!="全仓" and b[1].get(axis) not in (None,key)]
        other_cells=sum(b[0] for b in outside)
        other_count=len(outside)
        others={}
        for area,labels,_ in outside:
            label=labels[axis]
            n,c=others.get(label,(0,0))
            others[label]=(n+1,c+area)
        if axis in ("占格","品质","品类"):
            names={k for (a,k) in facts if a==axis} | set(others)
            if axis=="品质":names.update(GRADES)
            for name in names-{key}:
                group=facts.get((axis,name),{})
                n,c=others.get(name,(0,0))
                count=max(n,int(group.get(ITEMS,0)))
                unit=int(name) if axis=="占格" and str(name).isdigit() else 1
                budget=max(c+unit*(count-n),int(group.get(CELLS,0)))
                if axis=="品质":budget=max(budget,(colors or {}).get(name,0))
                others[name]=(count,budget)
            other_count=sum(v[0] for v in others.values())
            other_cells=sum(v[1] for v in others.values())
        n_min=max(1,len(inside))
        # If all peer groups are counted, subtraction fixes the last one.
        peers=set(GRADES if axis=="品质" else CATEGORIES if axis=="品类" else ())-{key}
        for metric in (ITEMS,CELLS,PRICE):
            if peers and metric in whole and all(metric in facts.get((axis,k),{}) for k in peers):
                complement=whole[metric]-sum(facts[(axis,k)][metric] for k in peers)
                if metric in s and s[metric]!=complement:
                    domains[(axis,key)]=()
                    break
                s=dict(s,**{metric:complement})
        if (axis,key) in domains:continue
        n_max=int(whole.get(ITEMS,120))-other_count
        if n_min>n_max:
            domains[(axis,key)]=()
            continue
        c_min=max(1,sum(b[0] for b in inside),(colors or {}).get(key,0) if axis=="品质" else 0)
        c_max=capacity-other_cells
        size=int(key) if axis=="占格" and str(key).isdigit() else None
        extra_inside=sum(b[0]-1 for b in inside)
        min_price=sum(min(b[2]) for b in inside if b[2])
        max_price=whole.get(PRICE,Decimal("Infinity"))-sum(min(b[2]) for b in outside if b[2])
        offered_n=range(n_min,n_max+1) if ITEMS not in s else [int(s[ITEMS])]
        offered_c=range(c_min,c_max+1) if CELLS not in s else [int(s[CELLS])]
        consider_n=UNIT in s or ITEMS in s or AREA in s or size
        consider_c=CELL in s or CELLS in s or AREA in s or size
        known_prices=[set(b[2]) for b in inside if b[2]]
        possible_price_sums={0}
        for alternatives in known_prices:
            if len(possible_price_sums)*len(alternatives)>10000:
                possible_price_sums=None
                break
            possible_price_sums={v+price for v in possible_price_sums for price in alternatives}
        options=set()
        for n in offered_n if consider_n else [None]:
            if n is not None and not n_min<=n<=n_max:continue
            lower=max(c_min,(n or n_min)+extra_inside)
            if lower>c_max:continue
            cells=[n*size] if size else offered_c if consider_c else [None]
            unit_sums=set(amounts(str(s[UNIT]),n,price_step)) if UNIT in s else None
            for c in cells:
                if c is not None and (not lower<=c<=c_max or CELLS in s and c!=s[CELLS]):continue
                if axis=="全仓" and c is not None and c not in whole_cells:continue
                if AREA in s and c not in amounts(str(s[AREA]),n,1):continue
                sums=unit_sums
                if CELL in s:
                    per_cell=set(amounts(str(s[CELL]),c,price_step))
                    sums=per_cell if sums is None else sums & per_cell
                if PRICE in s:sums=sums & {s[PRICE]}
                for total in sums:
                    if n==len(known_prices) and possible_price_sums is not None and total not in possible_price_sums:continue
                    if min_price<=total<=max_price:options.add((n,c,int(total)))
        if not options:
            domains[(axis,key)]=()
        else:
            domains[(axis,key)]=tuple(sorted(options))
    if not all(domains.values()):return domains
    if not whole_cells:return invalid
    # Disjoint groups can account for the entire box even without a whole-box mean.
    totals=set()
    for axis in ("品质","品类","占格"):
        groups=[rows for (a,_),rows in domains.items() if a==axis]
        if not groups:continue
        sums=[{r[2] for r in rows} for rows in groups]
        if any(len(s)!=1 for s in sums):continue
        for col,metric in enumerate((ITEMS,CELLS)):
            if metric not in whole:continue
            counts=[{r[col] for r in rows} for rows in groups]
            if all(len(s)==1 and None not in s for s in counts) and sum(next(iter(s)) for s in counts)==whole[metric]:
                totals.add(sum(next(iter(s)) for s in sums))
    if totals:
        if len(totals)>1 or PRICE in whole and whole[PRICE] not in totals:return invalid
        total=totals.pop()
        if WHOLE in domains:
            domains[WHOLE]=tuple(r for r in domains[WHOLE] if r[2]==total)
        else:
            domains[WHOLE]=((int(whole[ITEMS]) if ITEMS in whole else None,int(whole[CELLS]) if CELLS in whole else None,total),)
    if WHOLE in domains and len(domains)>1:
        def compatible(box,group):
            for w,g in zip(box,group):
                if w is not None and g is not None and g>w:return False
            # Positive prices and areas imply matching totals if the group fills the box.
            if any(w is not None and w==g for w,g in zip(box,group)):
                return all(w is None or g is None or w==g for w,g in zip(box,group))
            return True
        groups=[s for s in domains if s!=WHOLE]
        domains[WHOLE]=tuple(w for w in domains[WHOLE] if all(any(compatible(w,g) for g in domains[s]) for s in groups))
        for s in groups:
            domains[s]=tuple(g for g in domains[s] if any(compatible(w,g) for w in domains[WHOLE]))
    return domains


def describe(domains,prices,pieces,categories):
    result=[]
    for (axis,key),rows in domains.items():
        label={"全仓":"全仓","品质":key+"级","占格":key+"格藏品","品类":key}[axis]
        rec={"scope":label,"candidates":len(rows)}
        for i,name in enumerate(("items","cells","total")):
            vals={r[i] for r in rows}
            if len(vals)==1 and None not in vals:rec[name]=vals.pop()
        if "items" in rec and "total" in rec:
            known=[]
            for p in set(map(tuple,pieces)):
                cat=categories.get(p)
                member=axis=="全仓" or (axis=="品质" and p[4]==key) or (axis=="占格" and str((p[2]-p[0]+1)*(p[3]-p[1]+1))==key) or (axis=="品类" and cat and cat.replace("服饰日用","日用服饰")==key)
                v=prices.get(p,())
                if member and len(set(v))==1:known.append(v[0])
            if known and len(known)+1==rec["items"] and sum(known)<rec["total"]:
                rec["remaining_price"]=rec["total"]-sum(known)
        if len(rows)<=12:rec["options"]=rows
        result.append(rec)
    return result
