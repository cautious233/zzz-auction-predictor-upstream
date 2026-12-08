"""12 位竞拍角色的技能档案与按回合派生的隐含约束。

这里只负责「技能在本回合确定揭示了什么」的静态推导，不负责估价。
所有推导都以「不覆盖更高置信度读数」为前提：只补充 ``exhausted_*`` 这类
语义标记，绝不凭空写入 ``count`` / ``total_value`` 之类的数字。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .models import (
    CATEGORY_NAMES,
    NAME_TO_CATEGORY,
    QUALITY_LABELS,
    AggregateClues,
    BoardItem,
)


@dataclass(frozen=True)
class HeroSkillProfile:
    """一位竞拍角色的技能档案。"""

    skill_id: str
    hero_name: str
    skill_name: str
    faction: str
    summary: str
    banner_keywords: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return self.skill_id

    @property
    def label(self) -> str:
        return f"{self.hero_name} · {self.skill_name}"


HERO_SKILLS: Tuple[HeroSkillProfile, ...] = (
    HeroSkillProfile(
        skill_id="wanzhou",
        hero_name="挽昼",
        skill_name="高阶线索",
        faction="罗斯凯利法",
        summary="个人线索选购阶段只会刷新 4 星及以上品质线索",
        banner_keywords=("高阶线索", "挽昼"),
    ),
    HeroSkillProfile(
        skill_id="remiel",
        hero_name="蕾米埃尔·丹",
        skill_name="品质全显",
        faction="达识结社",
        summary="第 4 回合开始时，显示全部藏品的品质",
        banner_keywords=("品质全显", "蕾米埃尔"),
    ),
    HeroSkillProfile(
        skill_id="miyabi",
        hero_name="星见雅",
        skill_name="逐级揭示",
        faction="对空六课",
        summary="第 1、2、3 回合开始时，依次显示全部 C 级、B 级、A 级藏品的轮廓与品质",
        banner_keywords=("逐级揭示", "星见雅"),
    ),
    HeroSkillProfile(
        skill_id="vivian",
        hero_name="薇薇安·班希",
        skill_name="线索窃取",
        faction="反舌鸟",
        summary="第 2、3 回合个人选购结束后，各随机获得一位其他玩家的一条线索结果（不含公共线索）",
        banner_keywords=("线索窃取", "薇薇安"),
    ),
    HeroSkillProfile(
        skill_id="kafka",
        hero_name="卡芙卡",
        skill_name="Z级检测",
        faction="未明界域",
        summary="第 1 回合开始时，获知 Z 级藏品的数量",
        banner_keywords=("Z级检测", "Z级", "卡芙卡"),
    ),
    HeroSkillProfile(
        skill_id="nangongyu",
        hero_name="南宫羽",
        skill_name="贵重检测",
        faction="妄想天使",
        summary="第 1 回合开始时，显示珠宝饰品类与收藏纪念类全部藏品的轮廓",
        banner_keywords=("贵重检测", "南宫羽"),
    ),
    HeroSkillProfile(
        skill_id="pelois",
        hero_name="佩洛伊斯",
        skill_name="免费线索",
        faction="法厄同",
        summary="第 1~4 回合个人线索选购阶段，本局累计可免费额外选购 3 条线索",
        banner_keywords=("免费线索", "佩洛伊斯"),
    ),
    HeroSkillProfile(
        skill_id="ellen",
        hero_name="艾莲·乔",
        skill_name="收藏揭示",
        faction="维多利亚家政",
        summary="R1 获知收藏纪念总数；R2 显示轮廓；R3 显示品质与品类；R4 随机显示该类 1/3 完整信息",
        banner_keywords=("收藏揭示", "艾莲"),
    ),
    HeroSkillProfile(
        skill_id="severian",
        hero_name="赛维里安·洛威尔",
        skill_name="额外揭示",
        faction="治安局",
        summary="每次拍得线索时，额外随机显示 2 件藏品的完整信息",
        banner_keywords=("额外揭示", "赛维里安"),
    ),
    HeroSkillProfile(
        skill_id="yeshunguang",
        hero_name="叶瞬光",
        skill_name="品类揭示",
        faction="云岿山",
        summary="第 1、2、3 回合开始时，各随机选择 1 种不重复品类，显示其全部藏品的轮廓与品质",
        banner_keywords=("品类揭示", "叶瞬光"),
    ),
    HeroSkillProfile(
        skill_id="fiona",
        hero_name="菲欧妮·蕾法爱菈",
        skill_name="额外线索",
        faction="坎卜斯黑枝",
        summary="R1 个人选购可额外购买 1 条（付费）；R2~4 成功发起抢拍额外获得 2 条随机线索",
        banner_keywords=("额外线索", "菲欧妮"),
    ),
    HeroSkillProfile(
        skill_id="nicole",
        hero_name="妮可·德玛拉",
        skill_name="轮廓透视",
        faction="狡兔屋",
        summary="R1、R2 各随机选 1 种品类显示品质与品类信息；R4 显示所有品质已知藏品的轮廓",
        banner_keywords=("轮廓透视", "妮可"),
        # OCR 常见的形近错字容忍
        aliases=("轮廓逶视", "轮廓透視"),
    ),
)

HERO_SKILL_MAP: Dict[str, HeroSkillProfile] = {p.skill_id: p for p in HERO_SKILLS}


# ---------------------------------------------------------------------------
# 文本归一化与横幅匹配
# ---------------------------------------------------------------------------

_PUNCT_CHARS = set("·•・.,:;!?()[]【】<>《》\"'“”‘’、/\\|_—–-+*#　 \t\n\r")


def _normalize_wide(text: str) -> str:
    """全角转半角，仅保留字符宽度信息，不做删改。"""
    out: List[str] = []
    for ch in text or "":
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def _normalize_for_match(text: str) -> str:
    return "".join(
        ch for ch in _normalize_wide(text).lower() if not ch.isspace() and ch not in _PUNCT_CHARS
    )


def _profile_skill_tokens(profile: HeroSkillProfile) -> Tuple[str, ...]:
    return (profile.skill_name,) + tuple(profile.aliases)


def _profile_hero_tokens(profile: HeroSkillProfile) -> Tuple[str, ...]:
    tokens: List[str] = list(profile.banner_keywords)
    tokens.append(profile.hero_name)
    for part in re.split(r"[·•・.\-]", profile.hero_name):
        part = part.strip()
        if len(part) >= 2:
            tokens.append(part)
    seen: List[str] = []
    for tok in tokens:
        if tok and tok not in seen:
            seen.append(tok)
    return tuple(seen)


def match_hero_skill_from_text(text: str) -> Optional[HeroSkillProfile]:
    """从横幅 / 日志文本推断英雄技能：先精确技能名，再角色名关键词。"""
    norm = _normalize_for_match(text)
    if not norm:
        return None
    for profile in HERO_SKILLS:
        for token in _profile_skill_tokens(profile):
            key = _normalize_for_match(token)
            if key and key in norm:
                return profile
    for profile in HERO_SKILLS:
        for token in _profile_hero_tokens(profile):
            key = _normalize_for_match(token)
            if len(key) >= 2 and key in norm:
                return profile
    return None


def get_hero_skill(skill_id: Optional[str]) -> Optional[HeroSkillProfile]:
    """按 id 取档案；也接受角色名 / 技能名，取不到返回 None。"""
    if not skill_id:
        return None
    raw = str(skill_id).strip()
    if not raw:
        return None
    direct = HERO_SKILL_MAP.get(raw.lower())
    if direct is not None:
        return direct
    return match_hero_skill_from_text(raw)


def list_hero_skills() -> List[Dict[str, str]]:
    """供前端下拉与接口返回的扁平列表。"""
    return [
        {
            "id": p.skill_id,
            "hero_name": p.hero_name,
            "skill_name": p.skill_name,
            "label": f"{p.hero_name} · {p.skill_name}",
            "summary": p.summary,
        }
        for p in HERO_SKILLS
    ]


# ---------------------------------------------------------------------------
# 隐含约束推导
# ---------------------------------------------------------------------------

def _append_unique(values: List[int], value: int) -> None:
    if value not in values:
        values.append(value)


def _normalize_round(round_num: Optional[int]) -> int:
    try:
        rnd = int(round_num or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, rnd)


_RAW_CATEGORY_MARKERS: Dict[str, "re.Pattern[str]"] = {
    "yeshunguang": re.compile(r"(已选择|已揭示|已显示|已确认|全部揭示|全部显示)"),
    "nicole": re.compile(r"(已揭示|已显示|全部揭示)"),
}


def _categories_from_raw_texts(raw_texts: Sequence[str], skill_id: str) -> List[int]:
    marker = _RAW_CATEGORY_MARKERS.get(skill_id)
    if marker is None:
        return []
    found: List[int] = []
    for raw in raw_texts or ():
        norm = _normalize_wide(raw or "")
        if not marker.search(norm):
            continue
        for name, cid in NAME_TO_CATEGORY.items():
            if name in norm and cid not in found:
                found.append(cid)
    return found


def effective_clues_with_hero_skill(
    clues: AggregateClues,
    hero_skill_id: Optional[str],
    round_num: int,
    board_items: Sequence[BoardItem] = (),
) -> AggregateClues:
    """返回叠加了英雄技能隐含约束的新 ``AggregateClues``，绝不改动入参。"""
    effective = clues.model_copy(deep=True)
    profile = get_hero_skill(hero_skill_id)
    if profile is None:
        return effective

    rnd = _normalize_round(round_num)
    sid = profile.skill_id

    if sid == "miyabi":
        # 第 1/2/3 回合起依次确定揭示 C/B/A 级：只标记已揭示，不伪造件数。
        for step_round, quality in ((1, 1), (2, 2), (3, 3)):
            if rnd >= step_round:
                _append_unique(effective.exhausted_qualities, quality)
    elif sid == "nangongyu":
        if rnd >= 1:
            for cid in (3, 5):
                _append_unique(effective.exhausted_categories, cid)
    elif sid == "ellen":
        if rnd >= 2:
            _append_unique(effective.exhausted_categories, 5)
    elif sid == "remiel":
        # R4 起全部藏品品质都已显示：黑色空白格里不可能再藏着未露面的新藏品。
        # 只在「盘面至少有一件且全部品质已知」时启用反向计数，避免把解析漏识别
        # 当成「盘面就是全部藏品」。
        if (
            rnd >= 4
            and board_items
            and all(bi.quality is not None for bi in board_items)
        ):
            if effective.total_items is None:
                effective.total_items = len(board_items)
            for q in range(1, 6):
                _append_unique(effective.exhausted_qualities, q)
            max_q = max(int(bi.quality) for bi in board_items)
            # 盘面没有 Z 级时自然锁死 highest_quality <= 4，但绝不覆盖已有读数。
            if effective.highest_quality is None and max_q >= 1:
                effective.highest_quality = max_q
    elif sid in ("yeshunguang", "nicole"):
        for cid in _categories_from_raw_texts(effective.raw_texts, sid):
            _append_unique(effective.exhausted_categories, cid)
        # 盘面上已经带品类信息的藏品不改变任何已记录状态，这里仅保持幂等。
        for item in board_items or ():
            if item.category_id in effective.exhausted_categories:
                _append_unique(effective.exhausted_categories, item.category_id)

    return effective


# ---------------------------------------------------------------------------
# 本回合已被技能白嫖覆盖的线索
# ---------------------------------------------------------------------------

_QUALITY_COUNT_METRICS = ("count", "total_cells")

# 逐级揭示 / 品质全显 等技能覆盖的品质上限（回合 -> 已揭示的最高品质）
_MIYABI_REVEALED_BY_ROUND = {1: 1, 2: 2, 3: 3}


def _quality_label(quality: Optional[int]) -> str:
    if quality is None:
        return "该品质"
    return f"{QUALITY_LABELS.get(int(quality), str(quality))} 级"


def _category_label(cid: Optional[int]) -> str:
    if cid is None:
        return "该品类"
    return CATEGORY_NAMES.get(int(cid), str(cid))


def skill_known_clue_reason(
    hero_skill_id: Optional[str],
    round_num: int,
    scope: str,
    key: Optional[int],
    metric: Optional[str],
    clues: AggregateClues,
) -> Optional[str]:
    """线索已被当前技能在本回合直接覆盖时返回中文原因，否则返回 None。"""
    profile = get_hero_skill(hero_skill_id)
    if profile is None or not scope:
        return None

    rnd = _normalize_round(round_num)
    sid = profile.skill_id
    cid = int(key) if key is not None else None

    if sid == "miyabi":
        limit = _MIYABI_REVEALED_BY_ROUND.get(min(rnd, 3), 0)
        if cid is None or not (1 <= cid <= limit):
            return None
        if scope == "quality" and metric in _QUALITY_COUNT_METRICS:
            return (
                f"「{profile.skill_name}」已在第 {cid} 回合揭示全部 {_quality_label(cid)}藏品的轮廓，"
                f"{'件数' if metric == 'count' else '占格数'}可直接从盘面统计"
            )
        if scope == "exhausted_quality" and metric in ("exhausted", None):
            return f"「{profile.skill_name}」已在本回合揭示全部 {_quality_label(cid)}藏品"
        return None

    if sid == "remiel":
        if rnd < 4:
            return None
        if scope == "highest_quality":
            return f"「{profile.skill_name}」已在本回合显示全部藏品品质，最高品质直接可见"
        if scope in ("quality", "exhausted_quality") and (
            metric in _QUALITY_COUNT_METRICS or metric in ("exhausted", None)
        ):
            return f"「{profile.skill_name}」已在本回合显示全部藏品品质，{_quality_label(cid)}信息无需再买"
        if scope == "reveal_random" and metric == "quality":
            return f"「{profile.skill_name}」已在本回合显示全部藏品品质，纯品质线索无增量"
        return None

    if sid == "kafka":
        if rnd < 1:
            return None
        if scope == "quality" and cid == 5 and metric == "count":
            return f"「{profile.skill_name}」已在本局开局获知 Z 级藏品总件数"
        return None

    if sid == "nangongyu":
        if rnd < 1 or cid not in (3, 5):
            return None
        if scope == "category" and metric in _QUALITY_COUNT_METRICS:
            return (
                f"「{profile.skill_name}」已揭示全部{_category_label(cid)}藏品的轮廓，"
                f"{'件数' if metric == 'count' else '占格数'}可从盘面统计"
            )
        if scope == "exhausted_category":
            return f"「{profile.skill_name}」已揭示全部{_category_label(cid)}藏品"
        return None

    if sid == "ellen":
        if cid != 5:
            return None
        if rnd >= 1 and scope == "category" and metric == "count":
            return f"「{profile.skill_name}」已在第 1 回合获知收藏纪念藏品总件数"
        if rnd >= 2 and scope == "category" and metric == "total_cells":
            return f"「{profile.skill_name}」已在第 2 回合显示收藏纪念藏品轮廓，占格可从盘面统计"
        if rnd >= 2 and scope == "exhausted_category":
            return f"「{profile.skill_name}」已在第 2 回合显示全部收藏纪念藏品轮廓"
        if rnd >= 3 and scope in ("category", "exhausted_category") and metric in (
            None,
            "quality",
            "category",
            "quality_category",
        ):
            return f"「{profile.skill_name}」已在第 3 回合显示收藏纪念藏品的品质与品类"
        return None

    if sid == "nicole":
        if rnd < 4:
            return None
        if scope == "reveal_random" and metric == "shape":
            return f"「{profile.skill_name}」已在第 4 回合透视所有品质已知藏品的轮廓"
        return None

    return None


# ---------------------------------------------------------------------------
# 后续回合会被技能免费揭示的信息，提前购买时打折
# ---------------------------------------------------------------------------

def _future_reason(profile: HeroSkillProfile, when: str, what: str) -> str:
    return f"{when}「{profile.skill_name}」将自动{what}，本条信息增益已按后续白嫖折算"


def skill_future_discount(
    hero_skill_id: Optional[str],
    round_num: int,
    scope: str,
    key: Optional[int],
    metric: Optional[str],
) -> Tuple[float, Optional[str]]:
    """对「下一回合或后续回合即将被技能免费揭示」的信息打折扣。

    返回 ``(乘数, 原因)``，乘数在 (0, 1] 区间；未打折时返回 ``(1.0, None)``。
    """
    profile = get_hero_skill(hero_skill_id)
    if profile is None or not scope:
        return 1.0, None

    rnd = _normalize_round(round_num)
    sid = profile.skill_id
    cid = int(key) if key is not None else None

    if sid == "miyabi":
        # 第 1 回合买 B 级只需等到下回合就被白嫖；A 级在第 3 回合揭示。
        if cid == 2 and rnd == 1 and (
            (scope == "quality" and metric in _QUALITY_COUNT_METRICS)
            or scope == "exhausted_quality"
        ):
            return 0.25, _future_reason(profile, "第 2 回合", "揭示全部 B 级藏品的轮廓与品质")
        if cid == 3 and rnd in (1, 2) and (
            (scope == "quality" and metric in _QUALITY_COUNT_METRICS)
            or scope == "exhausted_quality"
        ):
            factor = 0.30 if rnd == 1 else 0.25
            return factor, _future_reason(profile, "第 3 回合", "揭示全部 A 级藏品的轮廓与品质")
        return 1.0, None

    if sid == "remiel":
        if rnd < 1 or rnd > 3:
            return 1.0, None
        if (
            scope == "highest_quality"
            or (scope == "quality" and metric == "count")
            or (scope == "reveal_random" and metric == "quality")
        ):
            return 0.40, _future_reason(profile, "第 4 回合", "显示全部藏品的品质")
        return 1.0, None

    if sid == "ellen":
        if rnd < 1 or rnd > 2:
            return 1.0, None
        if cid != 5:
            return 1.0, None
        if rnd == 1 and (
            (scope == "category" and metric == "total_cells") or scope == "exhausted_category"
        ):
            return 0.25, _future_reason(profile, "第 2 回合", "显示全部收藏纪念藏品的轮廓")
        if metric in ("quality", "category", "quality_category"):
            return 0.40, _future_reason(profile, "第 3 回合", "显示收藏纪念藏品的品质与品类")
        return 1.0, None

    if sid == "nicole":
        if rnd < 1 or rnd > 3:
            return 1.0, None
        if scope == "reveal_random" and metric == "shape":
            return 0.35, _future_reason(profile, "第 4 回合", "透视所有品质已知藏品的轮廓")
        return 1.0, None

    return 1.0, None


__all__ = [
    "HERO_SKILLS",
    "HERO_SKILL_MAP",
    "HeroSkillProfile",
    "effective_clues_with_hero_skill",
    "get_hero_skill",
    "list_hero_skills",
    "match_hero_skill_from_text",
    "skill_future_discount",
    "skill_known_clue_reason",
]
