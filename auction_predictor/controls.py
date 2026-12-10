import ctypes
import json
import time
from ctypes import wintypes
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from .const import SKILLS

KEYS={101:("切换鼠标穿透","Ctrl+Alt+O"),102:("显示或隐藏悬浮窗","Ctrl+Alt+H"),
      103:("提高不透明度","Ctrl+Alt+Up"),104:("降低不透明度","Ctrl+Alt+Down"),
      105:("开启或停止自动匹配","Ctrl+Shift+M")}
SPECIAL={"Up":0x26,"Down":0x28,"Left":0x25,"Right":0x27,"Space":0x20,"Home":0x24,
         "End":0x23,"Ins":0x2d,"Del":0x2e,"PgUp":0x21,"PgDown":0x22,"Tab":9,
         **{f"F{i}":0x6f+i for i in range(1,25)}}
def bindings(prefs):
    return {i:prefs.value(f"keys/{i}",default,str) for i,(_,default) in KEYS.items()}

def win_key(s):
    bits=s.split("+")
    mods={"Ctrl":2,"Alt":1,"Shift":4,"Meta":8}
    base=bits[-1];vk=SPECIAL.get(base)
    if len(base)==1 and base.isascii() and base.isalnum():vk=ord(base.upper())
    if not vk or any(m not in mods for m in bits[:-1]):raise ValueError("请使用字母、数字、方向键或功能键")
    if len(bits)==1 and base not in {f"F{i}" for i in range(1,25)}:raise ValueError("普通按键需要搭配 Ctrl、Alt、Shift 或 Win")
    return 0x4000 | sum(mods[m] for m in bits[:-1]),vk

class Hotkeys(C.QAbstractNativeEventFilter):
    def __init__(self,handler):
        super().__init__()
        self.handler=handler
        self.active={}
        self.requested=None
        self.warning=""

    def update(self,wanted):
        if self.requested==wanted:return
        self.requested=dict(wanted)
        before=dict(self.active)
        self.close()
        self.warning=""
        failed=[]
        for i,s in wanted.items():
            if not s:continue
            try: registered=ctypes.windll.user32.RegisterHotKey(None,i,*win_key(s))
            except ValueError:registered=False
            if registered:self.active[i]=s
            else:failed.append(KEYS[i][0]+" "+s)
        if failed:
            if before:
                self.close()
                for i,s in before.items():
                    if ctypes.windll.user32.RegisterHotKey(None,i,*win_key(s)):self.active[i]=s
            self.warning="无法注册 "+"、".join(failed)
        print("生效快捷键", self.active, self.warning, flush=True)

    def close(self):
        for i in self.active:ctypes.windll.user32.UnregisterHotKey(None,i)
        self.active.clear()

    def nativeEventFilter(self,typ,msg):
        if bytes(typ) in (b"windows_generic_MSG",b"windows_dispatcher_MSG"):
            m=wintypes.MSG.from_address(int(msg))
            if m.message==0x312 and m.wParam in self.active:
                self.handler(m.wParam)
                return True,0
        return False,0

def role_set(prefs,key):
    try:return set(json.loads(prefs.value("matching/"+key,"[]",str))) & set(SKILLS)
    except (ValueError,TypeError):return set()

class MatchSettings(W.QGroupBox):
    changed = C.Signal()
    def __init__(self,prefs,parent=None,preview=None):
        super().__init__("自动匹配",parent)
        self.prefs=prefs
        self.preview=preview
        form=W.QFormLayout(self)
        self.enabled=W.QCheckBox("启用自动匹配")
        self.queue=W.QCheckBox("在已选场次自动开始下一次匹配")
        form.addRow(self.enabled)
        self.roles_button=W.QToolButton()
        self.roles_button.setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu=W.QMenu(self.roles_button)
        self.actions={}
        for name in SKILLS:
            action=menu.addAction(name)
            action.setCheckable(True)
            action.toggled.connect(lambda on,n=name:self.set_role(n,on))
            self.actions[name]=action
        self.roles_button.setMenu(menu)
        form.addRow("避开的角色",self.roles_button)
        self.summary=W.QLabel()
        self.summary.setWordWrap(True)
        form.addRow(self.summary)
        more=W.QPushButton("更多设置")
        more.setCheckable(True)
        form.addRow(more)
        advanced=W.QWidget()
        extra=W.QFormLayout(advanced)
        extra.setContentsMargins(0,0,0,0)
        form.addRow(advanced)
        advanced.hide()
        more.toggled.connect(advanced.setVisible)
        extra.addRow(self.queue)
        sample=W.QPushButton("标注对手头像与按钮…")
        sample.clicked.connect(self.sample)
        extra.addRow(sample)
        self.enabled.toggled.connect(lambda value:self.set_value("enabled",value))
        self.queue.toggled.connect(lambda value:self.set_value("queue",value))
        self.refresh()

    def sample(self):
        from .portrait_setup import PortraitSetup
        PortraitSetup(self.prefs,self,self.preview() if self.preview else None).exec()

    def set_value(self,key,value):
        self.prefs.setValue("matching/"+key,value)
        self.prefs.sync()
        self.refresh()
        self.changed.emit()

    def set_role(self,name,on):
        names=role_set(self.prefs,"reject")
        if on:names.add(name)
        else:names.discard(name)
        self.prefs.remove("matching/absent")
        self.set_value("reject",json.dumps([n for n in SKILLS if n in names],ensure_ascii=False))

    def refresh(self):
        self.prefs.sync()
        for box,key,default in ((self.enabled,"enabled",False),(self.queue,"queue",True)):
            with C.QSignalBlocker(box):box.setChecked(self.prefs.value("matching/"+key,default,bool))
        names=role_set(self.prefs,"reject")
        legacy=role_set(self.prefs,"absent")
        for name,action in self.actions.items():
            with C.QSignalBlocker(action):action.setChecked(name in names)
        selected=[n for n in SKILLS if n in names]
        self.roles_button.setText("、".join(selected) or "选择角色…")
        self.summary.setText("沿用旧接受条件："+ "、".join(sorted(legacy))+" 均未出现时接受。编辑名单后使用统一规则。"
                             if legacy and legacy!=names else
                             "遇到名单角色就拒绝；三名对手都认清且都不在名单时接受。")

class ControlSettings(W.QDialog):
    def __init__(self,prefs,parent=None,preview=None):
        super().__init__(parent)
        self.setWindowTitle("快捷键设置")
        self.prefs=prefs
        outer=W.QVBoxLayout(self)
        tabs=W.QTabWidget();outer.addWidget(tabs)
        key_page=W.QWidget();form=W.QFormLayout(key_page)
        self.edits={}
        for i,s in bindings(prefs).items():
            edit=W.QKeySequenceEdit(G.QKeySequence(s));edit.setMaximumSequenceLength(1)
            edit.setClearButtonEnabled(True)
            self.edits[i]=edit;form.addRow(KEYS[i][0],edit)
        tabs.addTab(key_page,"快捷键")
        buttons=W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Save|W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save);buttons.rejected.connect(self.reject);outer.addWidget(buttons)

    def showEvent(self,event):
        super().showEvent(event)
        self.key_lease=C.QTimer(self)
        self.key_lease.timeout.connect(self.renew_lease)
        self.renew_lease()
        self.key_lease.start(1000)

    def renew_lease(self):
        self.prefs.setValue("runtime/key_editor_until",int(time.time())+3)
        self.prefs.sync()

    def hideEvent(self,event):
        if hasattr(self,"key_lease"):self.key_lease.stop()
        self.prefs.remove("runtime/key_editor_until")
        self.prefs.sync()
        super().hideEvent(event)

    def save(self):
        values={i:w.keySequence().toString(G.QKeySequence.SequenceFormat.PortableText) for i,w in self.edits.items()}
        try:
            chords=[win_key(s) for s in values.values() if s]
            if len(chords)!=len(set(chords)):raise ValueError("两个操作不能使用相同的快捷键")
        except ValueError as exc:
            W.QMessageBox.warning(self,"快捷键",str(exc));return
        for i,s in values.items():self.prefs.setValue(f"keys/{i}",s)
        self.prefs.sync();self.accept()
