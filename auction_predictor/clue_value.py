"""Expected usefulness for pricing, before or after a clue has been bought."""
import html
import json
import re
from functools import lru_cache
from .reveal_info import clean, marginal
from pathlib import Path

COLORS=("#a0a7ad","#468fd6","#ad77db","#d69c28","#ee585c")
NAMES=("灰","蓝","紫","金","红")

def clue_type(text):
    whole=bool(re.search(r"(?:所有|全部|本场|全场|本局|盲盒内(?:所有)?)藏品",text))
    if "每格" in text and "均价" in text and whole: return "全仓格均价",4
    if "总价值" in text: return ("全仓总价",4) if whole else ("分组总价",3)
    if "平均" in text or "均价" in text: return ("全仓均价",3) if whole else ("分组均价",2)
    if "总数量" in text or "总占格" in text or "总数" in text:
        return ("全仓数量或格数",3) if whole else ("分组数量或格数",2)
    if "价值为" in text or "价值是" in text: return "单件价格",3
    if "最高价值" in text or "最高品质" in text: return "极值藏品",2
    if "完整信息" in text: return "完整物品",2
    if "全部" in text or "所有" in text or ("显示" in text and "类藏品" in text): return "整组揭示",2
    if "轮廓" in text or "品质" in text:
        draw=re.search(r"随机(?:显示|揭示)?(\d+)件",text)
        level=2 if draw and int(draw[1])>=4 else 1
        return "局部揭示",level
    return "其他或仅品类",0

@lru_cache(maxsize=1)
def evidence():
    return json.loads(Path(__file__).with_name("clue_evidence.json").read_text(encoding="utf8"))

def _rating(text,known=(),offered=False):
    text=clean(text)
    kind,level=clue_type(text)
    words=[clean(c["文本"]) for c in known]
    def measurement(t):
        # Keep the group qualifier such as 4格 or 6格. Mask only the revealed answer.
        return re.sub(r"((?:总价值|均价|平均价值|平均单件价值|总数量|总数|总占格数)(?:为|是|[:：=])?)[0-9,.?？]+",r"\1#",t).rstrip("。")
    if offered and any(measurement(t)==measurement(text) for t in words) and "随机" not in text:
        return 0,kind,"本局已读到同一条约束"
    from .estimate import clue_fields, whole_box_range
    def scope(c):
        if c.get("范围")=="全仓":return ("全仓","全仓")
        category=re.search(r"工业物资|服饰日用|日用服饰|战术装备|珠宝饰品|音像文件|收藏纪念",c.get("文本",""))
        if category and c.get("分组") in ("品类",None):
            return ("品类",category[0].replace("服饰日用","日用服饰"))
        if c.get("分组"):return (c["分组"],c["对象"])
        return None
    parsed=clue_fields(text.replace("?","1").replace("？","1"))
    clues=[clue_fields(t) for t in words if offered or t!=text]
    axis=scope(parsed)
    same=[c for c in clues if axis and scope(c)==axis]
    metric=parsed.get("指标")
    measures={c.get("指标"):c.get("数值") for c in same if c.get("指标")}
    averages={"平均单件价值","平均价值"}
    counts={"总数","总数量"}
    group="全仓" if axis==("全仓","全仓") else (axis[1]+{"品质":"级","占格":"格"}.get(axis[0],"") if axis else "")
    locked=whole_box_range(clues)
    if offered and locked and locked[1]-locked[0]<=1:
        return 0,kind,"本局总价已经确定"
    if offered and metric and (metric in measures or metric in counts and measures.keys() & counts or metric in averages and measures.keys() & averages):
        return 0,kind,group+"同项数值已知"
    if axis and axis[0]!="全仓" and any(measures.get(k)=="0" for k in counts):
        return 0,kind,group+"已知为零件"
    if axis and ((metric in averages and measures.keys() & counts) or
                 (metric in counts and measures.keys() & averages) or
                 (metric=="每格的均价" and "总占格数" in measures) or
                 (metric=="总占格数" and "每格的均价" in measures)):
        return (4 if group=="全仓" else 3),kind,"结合已知"+group+("格数" if metric=="每格的均价" else "格均价" if metric=="总占格数" else "件数" if metric in averages else "均价")+"可推总价"
    if axis and "总价值" in measures and metric in averages|counts:
        return 1,kind,group+"总价已知，只补数量结构"
    if offered and metric=="总价值" and measures.keys() & counts and measures.keys() & averages:
        return 0,kind,group+"件数与均价已能推总价"
    info=evidence().get(kind,{})
    if info.get('n',0)>=3:
        if info['fraction']>.05:level=min(4,level+1)
        if info['fraction']<-.05:level=max(0,level-1)
    reason={"全仓总价":"直接确定本局总价","全仓格均价":"可反推总格数和箱值",
            "全仓均价":"补全仓单件均价，仍需件数","分组总价":"直接确定"+group+"小计",
            "分组均价":"补"+group+"均价，仍需件数","全仓数量或格数":"约束全仓规模",
            "分组数量或格数":"补"+group+"规模约束","极值藏品":"定位高影响藏品",
            "整组揭示":"扩大该组已知范围","完整物品":"补全单件属性",
            "单件价格":"锁定一件藏品的实价","局部揭示":"增加已见轮廓或品质",
            "其他或仅品类":"只补品类，金额仍未知"}[kind]
    if metric in counts and axis and axis[0]=="品质":
        reason="确认"+group+"藏品件数"
        lower_grades={scope(c)[1] for c in clues if scope(c) and scope(c)[0]=="品质" and
                      (c.get("指标") in counts or "轮廓" in c.get("属性",()) and
                       ("所有" in c["文本"] or "全部" in c["文本"]))}
        if axis[1] in ("S","Z") and {"C","B","A"}<=lower_grades:
            level=max(3,level)
            reason="低品质已知，补"+group+"件数"
    if "最高" in text and "价值为" in text:reason="锁定"+("最高品质" if "最高品质" in text else "最高价值")+"藏品实价"
    extra=marginal(text,[t for t in words if offered or t!=text],level)
    if extra:level,reason=extra
    return level,kind,reason

@lru_cache(maxsize=1)
def _profiles():
    return json.loads(Path(__file__).with_name("inventory_profiles.json").read_bytes())


def grade_context(venue,state,known):
    from .estimate import clue_fields
    from .reveal_info import GRADES,CATEGORIES,coverage
    cfg=_profiles().get(venue) or _profiles()["大众场"]
    colors=state.get("colors") or {}
    facts=[{**clue_fields(c["文本"]),**c} for c in known]
    stats={(c.get("对象") if c.get("分组")=="品质" else "*",c.get("指标")):float(c["数值"])
           for c in facts if "数值" in c and (c.get("分组")=="品质" or c.get("范围")=="全仓")}
    covered=coverage(tuple(c["文本"] for c in facts)).get("轮廓",set())
    ceilings=[GRADES.index(m[1]) for c in facts if (m:=re.search(r"最高品质为([CBASZ])",c["文本"]))]
    value={}
    for i,g in enumerate(GRADES):
        cells=sum(p[i] for p in cfg["profiles"])/len(cfg["profiles"])
        if all((cat,g) in covered for cat in CATEGORIES):cells=colors.get(g,0)+colors.get("outline",0)/5
        cells=stats.get((g,"总占格数"),max(cells,colors.get(g,0)))
        n=stats.get((g,"总数量"),stats.get((g,"总数")))
        mean=stats.get((g,"平均单件价值"),stats.get((g,"平均价值")))
        typical_area=sum(j*p for j,p in enumerate(cfg["sizes"],1))
        estimate=mean*(n if n is not None else max(1,cells/typical_area)) if mean is not None else cells*cfg["rates"][i]
        price=stats.get((g,"总价值"),estimate)
        value[g]=0 if n==0 or ceilings and i>min(ceilings) else price
    total=sum(value.values())
    return {g:v/max(1,total) for g,v in value.items()},stats


def rating(text,known=(),offered=False,context=None):
    level,kind,reason=_rating(text,known,offered)
    if not offered or level==0:return level,kind,reason
    from .reveal_info import GRADES
    from .estimate import clue_fields
    prefix=clean(text).split("藏品",1)[0]
    match=re.search(r"([CBASZ](?:级?[、与和及,，][CBASZ])*)级",prefix)
    if not match or "最高" in prefix:return level,kind,reason
    grades=set(re.findall(r"[CBASZ]",match[1]))
    shares,stats=context if context is not None else grade_context(None,{},known)
    share=sum(shares[g] for g in grades)
    fact=clue_fields(clean(text).replace("?","1").replace("？","1"))
    metric=fact.get("指标")
    metric="总数量" if metric=="总数" else metric
    if metric in ("总数量","总占格数") and len(grades)==1:
        def measured(group):
            return (group,metric) in stats or metric=="总数量" and (group,"总数") in stats
        missing=[g for g in GRADES if g not in grades and not measured(g)]
        if measured("*") and len(missing)==1 and shares[missing[0]]>=.12:
            return max(level,3),kind,"用全仓余量反推"+missing[0]+"级"+("件数" if metric=="总数量" else "占格")
    if share<.025:
        return (0 if grades=={"C"} and not metric else min(level,1)),kind,"本局该品质估计占值不足 3%"
    if share<.10:return min(level,2),kind,"本局该品质估计占值较小"
    if share>=.25 and "总价已知" not in reason:
        return max(level,3),kind,f"预计占箱值 {share:.0%} · "+reason
    return level,kind,reason


def colored(text,known=(),offered=False,context=None):
    level,kind,reason=rating(text,known,offered,context)
    return (f'<span style="color:{COLORS[level]}" title="{html.escape(reason,quote=True)}">'
            f'● {NAMES[level]} · {html.escape(text)}</span>')
