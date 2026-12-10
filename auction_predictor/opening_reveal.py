"""Recognize a first-round category skill from its opening board, before any bids."""
from functools import lru_cache
from pathlib import Path
import json
import cv2
from .reader import glyph_signature

@lru_cache(maxsize=1)
def templates():
    data=json.loads(Path(__file__).with_name("category_icons.json").read_bytes())
    return {k:int(v,16) for k,v in data.items()}

def category_at(image,box):
    y,x,yy,xx,_=box
    cx=round(267+(x+xx+1)*812/24)
    cy=round(237+(y+yy+1)*677/20)
    patch=image[cy-28:cy+28,cx-28:cx+28]
    blue=patch[:,:,0]
    neutral=255-cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)[:,:,1]
    signatures=[s for channel in (blue,neutral) if (s:=glyph_signature(cv2.cvtColor(channel,cv2.COLOR_GRAY2BGR)))]
    if not signatures:return None
    scores=sorted((max((s&m).bit_count()/(s|m).bit_count() for s in signatures),name) for name,m in templates().items())
    return scores[-1][1] if scores[-1][0]>=.80 and scores[-1][0]-scores[-2][0]>=.10 else None

class OpeningReveal:
    def __init__(self):
        self.reset()

    def reset(self):
        self.allowed=False
        self.evidence=""
        self.candidate=None

    def observe(self,frame,image,role):
        if frame.scene=="lobby":
            self.reset()
            self.allowed=True
        elif frame.scene=="settlement":
            self.reset()
        if role!="叶瞬光" or not self.allowed or self.evidence or frame.scene!="board":
            return
        if frame.round_no!=1 or any(owned for _,_,owned in frame.cards) or frame.clues:
            self.allowed=False
            return
        if dict(frame.raw).get("shop_phase")!="线索购买" or len(frame.cards)!=3:return
        if frame.anchors or len(frame.pieces)<2:return
        img=cv2.resize(image,(1920,1080),interpolation=cv2.INTER_AREA)
        names=[category_at(img,box) for box in frame.pieces]
        if None in names or len(set(names))!=1:
            self.candidate=None
            return
        key=names[0],tuple(map(tuple,frame.pieces))
        if self.candidate==key:
            self.evidence=f"已揭示{names[0]}品类下全部藏品的品质和轮廓"
        self.candidate=key

def skill_words(role,round_no,opening):
    if not round_no:return []
    if role=="叶瞬光":return [opening] if opening else []
    if role=="星见雅":return [f"已揭示所有{g}级藏品的品质和轮廓" for g in "CBA"[:round_no]]
    if role=="南宫羽":return ["已揭示珠宝饰品、收藏纪念品类下全部藏品的轮廓"]
    if role=="蕾米埃尔·丹" and round_no>=4:return ["已揭示所有藏品的品质"]
    if role=="艾莲·乔" and round_no>=2:
        return ["已揭示收藏纪念品类下全部藏品的"+("轮廓" if round_no==2 else "轮廓、品质与品类")]
    return []
