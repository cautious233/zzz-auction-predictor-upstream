"""Auction confirmation recognition and foreground-only rule execution."""
import base64
import ctypes
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import win32gui
from .const import SKILLS

def portrait(image,x,y):
    h,w=image.shape[:2]
    cx,cy=round(x*w),round(y*h)
    side=max(4,round(h*.030))
    if cx-side<0 or cy-side<0 or cx+side>w or cy+side>h:return None
    return cv2.resize(image[cy-side:cy+side,cx-side:cx+side],(16,16),interpolation=cv2.INTER_AREA)

def signature(pic):
    return base64.b64encode(pic.tobytes()).decode("ascii")

def identify(pic,samples):
    if pic is None or pic.std()<12:return None
    scores=[]
    for name,refs in samples.items():
        if name not in SKILLS:continue
        for ref in refs:
            try: stored=np.frombuffer(base64.b64decode(ref,validate=True),np.uint8).reshape(16,16,3)
            except (ValueError,TypeError):continue
            diff=np.mean(cv2.absdiff(pic,stored))
            scores.append((float(diff),name))
    if not scores:return None
    best,name=min(scores)
    rival=min((v for v,n in scores if n!=name),default=255)
    return name if best<13 and rival-best>5 else None

def read_layout(prefs):
    try:
        data=json.loads(prefs.value("matching/layout","{}",str))
        return data if isinstance(data,dict) else {}
    except (ValueError,TypeError):return {}


def anchor(image,x,y):
    h,w=image.shape[:2]
    left,right=round((x-.043)*w),round((x+.043)*w)
    top,bottom=round((y-.016)*h),round((y+.016)*h)
    if min(left,top)<0 or right>w or bottom>h or bottom<=top or right<=left:return None
    return cv2.resize(image[top:bottom,left:right],(36,14),interpolation=cv2.INTER_AREA)

def anchored_prompt(image,layout):
    anchors=layout.get("anchors",[])
    slots=layout.get("slots",[])
    if len(anchors)!=3 or len(slots)!=3:return None
    try:
        for x,y,ref in anchors:
            patch=anchor(image,x,y)
            stored=np.frombuffer(base64.b64decode(ref,validate=True),np.uint8).reshape(14,36,3)
            if patch is None or patch.std()<15 or np.mean(cv2.absdiff(patch,stored))>11:return None
        roles=[identify(portrait(image,x,y),layout.get("samples",{})) for x,y in slots]
        return dict(kind="confirm",roles=roles,accept=anchors[1][:2],reject=anchors[2][:2])
    except (ValueError,TypeError,IndexError):
        return None

def normalized_words(reader,image):
    # Keep OCR boxes so button clicks follow their current screen positions.
    small=cv2.resize(image,(1280,720),interpolation=cv2.INTER_AREA)
    return [(re.sub(r"\s+","",text),(b.x+b.w/2)/1280,(b.y+b.h/2)/720)
            for text,boxes in reader.ocr.run_ocr(small,threshold=.72).items() for b in boxes]

def role_text(text):
    names=[n for n in SKILLS if text in (n,n.replace("·",""),n.split("·")[0])]
    return names[0] if len(names)==1 else None

# Normalized positions of the four seats on the game's 16:9 confirmation page.
SEATS=(.306,.436,.565,.695)


def own_seat(image):
    h,w=image.shape[:2]
    hits=[]
    for i,x in enumerate(SEATS):
        crop=image[round(.532*h):round(.562*h),round((x-.031)*w):round((x-.014)*w)]
        if not crop.size:continue
        b,g,r=cv2.split(crop.astype(np.int16))
        if ((r>150)&(r>g+68)&(r>b+68)).mean()>.12:hits.append(i)
    return hits[0] if len(hits)==1 else None


class MatchReader:
    def __init__(self,folder=None):
        self.file=Path(folder)/"match_portraits.json" if folder else None
        self.samples={}
        if self.file:
            try:
                data=json.loads(self.file.read_bytes())
                self.samples={name:refs[-4:] for name,refs in data.items() if name in SKILLS and isinstance(refs,list)}
            except (OSError,ValueError,AttributeError):pass
        self.buttons=None

    def roles(self,image,layout,role):
        slots=layout.get("slots",[])
        if len(slots)==3:
            return [identify(portrait(image,x,y),layout.get("samples",{})) for x,y in slots]
        own=own_seat(image)
        if own is None:return []
        pics=[portrait(image,x,.587) for x in SEATS]
        if role in SKILLS and pics[own] is not None:
            sample=signature(pics[own])
            refs=self.samples.setdefault(role,[])
            if sample not in refs:
                refs.append(sample)
                del refs[:-4]
                if self.file:
                    temp=self.file.with_suffix(".tmp")
                    try:
                        temp.write_text(json.dumps(self.samples,ensure_ascii=False),encoding="utf8")
                        temp.replace(self.file)
                    except OSError:pass
        return [identify(pic,self.samples) for i,pic in enumerate(pics) if i!=own]

    def inspect(self,reader,image,scene,layout,role=None):
        if scene not in ("idle","lobby"):return None
        user=anchored_prompt(image,layout)
        if user:return user
        if self.buttons:
            verified=anchored_prompt(image,self.buttons)
            if verified:
                verified["roles"]=self.roles(image,layout,role)
                return verified
        title=reader.words(image,(.439,.288,.559,.356),"match_title")
        if title==["匹配成功"] and reader.words(image,(.559,.711,.617,.75),"match_yes")==["准备"] and reader.words(image,(.402,.711,.458,.75),"match_no")==["拒绝"]:
            prompt=dict(kind="confirm",roles=[],accept=(.588,.732),reject=(.430,.732))
        elif reader.words(image,(.845,.919,.963,.981),"match_start") in (["匹配"],["开始匹配"]) and reader.words(image,(.098,.029,.161,.064),"match_lobby")==["拍卖大亨"]:
            return dict(kind="queue",queue=(.901,.951)) if scene=="lobby" else None
        else:
            prompt=inspect_match(reader,image,scene,layout)
        if prompt and prompt["kind"]=="confirm" and abs(prompt['accept'][0]-.588)<.03 and abs(prompt['reject'][0]-.430)<.03 and abs(prompt['accept'][1]-.732)<.03 and abs(prompt['reject'][1]-.732)<.03:
            points=[(.50,.325),prompt["accept"],prompt["reject"]]
            patches=[anchor(image,*pt) for pt in points]
            if own_seat(image) is not None and all(p is not None and p.std()>=15 for p in patches):
                self.buttons=dict(anchors=[[*pt,signature(p)] for pt,p in zip(points,patches)],
                                  slots=[(x,.587) for x in SEATS[1:]])
                roles=self.roles(image,layout,role)
                if roles:prompt['roles']=roles
        return prompt


def inspect_match(reader,image,scene,layout):
    if scene not in ("idle","lobby"):return None
    calibrated=anchored_prompt(image,layout)
    if calibrated:return calibrated
    words=normalized_words(reader,image)
    def button(labels):
        pts=[(x,y) for t,x,y in words if t in labels and y>.48]
        return pts[0] if len(pts)==1 else None
    yes=button(("接受","确认","同意","接受匹配","确认匹配","准备"))
    no=button(("拒绝","取消","拒绝匹配","放弃匹配"))
    title=any(any(tk in t for tk in ("匹配成功","匹配确认","匹配完成","匹配到","找到对手","匹配结果","匹配就绪","对局确认")) for t,x,y in words)
    if title and yes and no:
        roles=[]
        slots=layout.get("slots",[])
        if len(slots)==3:
            for x,y in slots:
                roles.append(identify(portrait(image,x,y),layout.get("samples",{})))
        else:
            # Only explicitly labelled opponent entries can drive an automatic action.
            for t,x,y in words:
                label=re.fullmatch(r"对手[123一二三]?(?:角色)?[:：]?(.*)",t)
                if label is None:continue
                name=role_text(label[1])
                if not label[1]:
                    nearby=[role_text(v) for v,xx,yy in words if role_text(v) and 0<xx-x<.14 and abs(yy-y)<.025]
                    if len(nearby)==1:name=nearby[0]
                roles.append(name)
            if len(roles)>3:roles=[]
        return dict(kind="confirm",roles=roles,accept=yes,reject=no)
    if scene=="lobby" and not title and any(t=="拍卖大亨" for t,_,_ in words):
        start=[(x,y) for t,x,y in words if t in ("匹配","开始匹配") and x>.78 and y>.89]
        if len(start)==1 and not any("等待" in t or "取消匹配" in t for t,_,_ in words):
            return dict(kind="queue",queue=start[0])
    return None

def decide(prompt,reject,absent,queue):
    if not prompt or not (reject or absent):return None
    if prompt["kind"]=="queue":return "queue" if queue else None
    roles=prompt["roles"]
    if any(r in reject for r in roles):return "reject"
    if len(roles)==3 and all(roles) and absent and not absent.intersection(roles):return "accept"
    return None

class MatchGate:
    def __init__(self):
        self.key=None
        self.fired=None
        self.empty=0

    def ready(self,prompt,action):
        if not prompt:
            self.empty+=1
            self.key=None
            if self.empty>=2:self.fired=None
            return False
        self.empty=0
        if not action:self.key=None;return False
        point=prompt[action]
        key=(prompt["kind"],action,tuple(prompt.get("roles",())),round(point[0]*50),round(point[1]*50))
        repeat=key==self.key
        self.key=key
        return repeat and self.fired!=prompt["kind"]

def click_game(point,observed,target):
    if time.monotonic()-observed>1.6:return False
    hwnd=win32gui.GetForegroundWindow()
    if not hwnd or hwnd!=target or win32gui.GetWindowText(hwnd) not in ("绝区零","絕區零","Zenless Zone Zero") or win32gui.IsIconic(hwnd):return False
    _,_,w,h=win32gui.GetClientRect(hwnd)
    xy=win32gui.ClientToScreen(hwnd,(round(point[0]*w),round(point[1]*h)))
    if win32gui.WindowFromPoint(xy)!=hwnd:return False
    # Move and click only inside the verified, foreground client.
    old=win32gui.GetCursorPos()
    if not ctypes.windll.user32.SetCursorPos(*xy):return False
    if win32gui.GetForegroundWindow()!=hwnd or win32gui.WindowFromPoint(xy)!=hwnd:
        if win32gui.GetCursorPos()==xy:ctypes.windll.user32.SetCursorPos(*old)
        return False
    ctypes.windll.user32.mouse_event(2,0,0,0,0)
    ctypes.windll.user32.mouse_event(4,0,0,0,0)
    if win32gui.GetCursorPos()==xy:ctypes.windll.user32.SetCursorPos(*old)
    return True
