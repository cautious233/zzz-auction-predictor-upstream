"""Compare the information revealed by cards at the scope of individual groups."""
import re
from functools import lru_cache
from itertools import product

CATEGORIES=("收藏纪念","日用服饰","工业物资","战术装备","珠宝饰品","音像文件")
GRADES="CBASZ"
ALL=frozenset(product(CATEGORIES,GRADES))
ATTRS=("轮廓","品质","品类","占格数","价值","完整信息")

def clean(text):
    return re.split(r"[●•]",text,1)[0].replace("服饰日用","日用服饰").replace("收藏纪念品类","收藏纪念类").replace("纪念收藏","收藏纪念").replace("品品质","品质").strip(" 。")

@lru_cache(maxsize=1024)
def reveal(text):
    text=clean(text)
    if re.search(r"均价|平均|总价|总价值|总数量|总数|总占格",text):
        return None
    cats={c for c in CATEGORIES if c in text}
    if "纪念品" in text:cats.add("收藏纪念")
    grades=set()
    for part in re.findall(r"([CBASZ](?:(?:级?[、与和及,，])[CBASZ])*)级",text):
        grades.update(re.findall("[CBASZ]",part))
    scope=frozenset(product(cats or CATEGORIES,grades or GRADES))
    suffix=text.rsplit("藏品",1)[-1] if "藏品" in text else re.sub(r"^.*?(?:纪念品|收藏纪念)", "",text)
    suffix=suffix.replace("完整信","完整信息") if suffix.endswith("完整信") else suffix
    attrs=frozenset(a for a in ATTRS if a in suffix)
    if "完整信息" in attrs:attrs=frozenset(ATTRS)
    if not attrs:return None
    draw=re.search(r"随机(?:显示|揭示)?(\d+)件",text)
    ranked=bool(re.search("最高价值|最高品质|占格最多|占格最少",text))
    # A purchased "显示X类藏品" covers the group even without the word 所有.
    broad=bool(re.search(r"全部|所有|全场|全仓",text) or
               (cats or grades) and re.search("显示|揭示|全显",text))
    if not cats and not grades and not re.search(r"(?:显示|揭示|全显)了?(?:全部|所有|全场|全仓)藏品",text):
        broad=False
    broad=broad and not re.search(r"随机|部分|其中|已知品质|已知轮廓|恰好为|\d+格的|最高|最多|最少|\d+件",text)
    return scope,attrs,broad,int(draw[1]) if draw else 0,ranked

@lru_cache(maxsize=512)
def coverage(words):
    table={}
    for word in words:
        item=reveal(word)
        if item and item[2]:
            scope,attrs=item[:2]
            for attr in attrs:table.setdefault(attr,set()).update(scope)
    return table

def marginal(text,words,base):
    target=reveal(text)
    if target is None:return None
    scope,attrs,broad,count,ranked=target
    known=coverage(tuple(words))
    missing=[a for a in ATTRS if a in attrs and not scope.issubset(known.get(a,()))]
    if not missing:
        if ranked:return 2,"可定位极值藏品"
        return 0,"重复 · 这些属性已全显"
    selection=re.search(r"随机(?:选择|显示|揭示)(\d+)种品类",text)
    if selection:
        n=min(len(CATEGORIES),int(selection[1]))
        known_groups=sum(all(all((cat,g) in known.get(a,()) for g in GRADES) for a in attrs) for cat in CATEGORIES)
        guaranteed=max(0,n-known_groups)
        if guaranteed:return 3,"至少补"+str(guaranteed)+"个品类的"+"、".join(missing)
        return 2,"可能补未全显品类的"+"、".join(missing)
    if "完整信息" in missing:
        label="完整信息" if len(missing)==len(ATTRS) else "单件明细"
    else:
        label="、".join(missing)
    if len(missing)<len(attrs):
        if ranked:return max(2,base),"可定位极值并补"+label
        value=1 if missing==["品类"] else 3 if "价值" in missing or "完整信息" in missing else 2
        return value,"只新增"+label
    if ranked:
        return (3 if "价值" in attrs else 2),"定位极值并补"+label
    if "价值" in attrs and "完整信息" not in attrs:
        return max(3,base),"取得新的单件实价"
    if broad:
        return (4 if scope==ALL and ("价值" in attrs or "完整信息" in attrs) else
                3 if scope==ALL or len(attrs)>=2 or "轮廓" in attrs else max(2,base)), "整组新增"+label
    if "完整信息" in attrs:
        return 3 if count>=2 else 2, f"补{count}件完整信息" if count else "补单件完整信息"
    if count:
        level=3 if count>=3 and "轮廓" in attrs and "品质" in attrs else 2 if count>=4 or len(attrs)>=2 else base
        if count>=2 and missing==["品类"]:level=max(1,level)
        return level,f"补{count}件"+label
    return None
