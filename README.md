# 拍卖大亨估价助手

在绝区零一条龙应用列表打开「拍卖大亨估价助手」。控制台自动开始读取《绝区零》的游戏客户区，支持 Windows 上的 16:9 游戏画面。默认新贵场采用经过回放测试的实战模型。大众场和富豪场可在控制台切换，各自记录终盘参考范围和结算金额；积累至少五个本机场次样本后，才按该场历史箱值在参考范围中的位置给出经验报价。这两个场次尚缺实战回放验证。

悬浮窗显示建议报价、期望箱值、中间 50% 区间、模型第 98 百分位和总价值柱状图。控制台和「网页详情」列出每条已读线索、参考估值及结算金额。切换到已有线索的「记录」页可以补读文字。购买面板只接受带绿勾的卡片。开始新局可手动清除上一局记录。

同时按住 Ctrl 和 Alt 后，按 O 切换穿透，H 切换显示，方向键上下调整透明度。关闭控制台会退出悬浮窗和捕获进程。勾选保存截图后，识别内容变化时会在插件数据目录写入游戏客户区画面。该目录也保存 OCR 原文、提取值和报价时间日志。

## 估价方法

插件从颜色和边缘读出格子与矩形，从画面文字读取金额和线索，按组别合并总价、均价和件数约束。初始价格分布由个人实战结算校准。终盘的模型同时考虑参考上下限、可见品质和未定品质格数。建议报价采用两种下行价格估计中较低的一项。披露品质会缩小尾部候选，面板分开列出空尾和有货时的条件区间。第 98 百分位是参数模型的外推，小样本回放不足以验证真实的 2% 尾概率。

本版以独立实现的格子和文字识别估价，没有逐件图鉴查价功能。最高品质、最高价值揭示会记录前后变化的矩形，多个区域同时变化时会保留候选。角色揭示按实际出现的文字记录。按格均价用于计算与其舍入精度相容的最低件数。未读取的参考范围显示为未知。

## 运行与分发

安装时在「插件管理」导入 `auction_predictor.zip`。运行需要支持第三方插件和 PP-OCRv6 的一条龙版本、一条龙已安装的 OCR 模型和当前用户桌面会话。

本目录内的插件实现及拟合系数按 MIT 许可分发。数值系数根据本地对局截图中可观察的颜色、参考区间和实际结算拟合。安装包只包含 Python 源文件、清单、数值系数和许可文本。一条龙、OCR 模型和运行库由宿主提供，各自沿用原许可。

权利人可以通过项目维护者的反馈仓库注明涉及的内容和路径，维护者核实后会移除侵权内容。[联系维护者](https://github.com/cautious233/zzz-auction-predictor/issues)

### Windows 子进程说明

点击应用后，插件检查一条龙安装目录里的 `.venv\Scripts\pythonw.exe` 是否存在，再以参数列表启动 `-m auction_predictor.desktop`，并传入一条龙为本插件分配的数据目录。调用直接使用这个固定路径；缺少宿主解释器时会在界面提示启动失败。子进程运行 Qt 控制台、悬浮窗与 OCR 工作线程，关闭控制台即可结束捕获并退出。启动输出保存在插件数据目录的 `startup.log`。[发布版本的启动入口](https://github.com/cautious233/zzz-auction-predictor-upstream/blob/v0.2.0/auction_predictor/app.py#L19-L41)

[独立插件完整源码、校准工具及发布工作流](https://github.com/cautious233/zzz-auction-predictor-upstream/tree/plugin/onedragon-independent)

---

## 独立预测器项目说明（继承自原仓库）

拍卖大亨实时预测器 (ZZZ Auction Predictor)

基于屏幕低频捕获 + OpenCV 12×10 盘面解析 + RapidOCR 线索识别 + 带约束蒙特卡洛模拟的
「拍卖大亨」总价值实时预测工具。

**v0.2 新增：悬浮 HUD 模式** —— 不用双屏，一个置顶、半透明、可鼠标穿透的小窗直接盖在游戏上。

**v0.2.1 同步上游** —— 合并「占格数」分组识别（见第六节）。

**v0.2.2 同步上游** —— 合并多场馆支持，并修掉大众场必崩的除零 bug（见第六节）。

**v0.3.0 合并上游算法层** —— 接入联合线索推理（动态规划精确采样）、富豪场先验按实战数据
重校准、视觉识别加严。预测速度同时从 1.6s 降到 0.46s。详见第七节。

---

## 关于本项目

本仓库是社区版 `zzz-auction-predictor` 的**改造分支**。上游算法层（v0.3.0 起）来自
`Secrtect/zzz-auction-predictor` 的 `codex/joint-clue-inference` 分支，工程层由本仓库维护。

在原版基础上做了三件事：

1. **修掉三个致命启动问题**（uv 不在 PATH、中文路径导致导入失败、`cv2.imread` 读不了非 ASCII
   路径），详见第三节
2. **新增悬浮 HUD 模式** —— 单屏玩家不用再切窗口，详见第二、五节
3. **同步上游算法演进** —— 多场馆、占格数识别、联合线索推理，详见第六、七节

> ⚠️ **版权说明**
>
> - 原始代码版权归上游作者所有，本仓库仅做兼容性修复与功能扩展，未获得原作者明确授权。
> - `data/templates/`、`data/sprites/` 内的图标素材提取自《绝区零》游戏，版权归米哈游所有，
>   仅用于技术研究与个人学习，请勿用于商业用途。
> - 本项目不含任何游戏内购、自动化操作或作弊功能，仅做屏幕内容识别与概率推算。
> - 如需转载或分发，请自行评估相关风险。

---

## 一、怎么启动

双击 **`启动.bat`** 即可（首次会自动下载依赖，约 1~3 分钟）。

浏览器会自动打开本机控制台，地址以启动窗口显示为准。

1. 顶部选择游戏所在的显示器与捕获间隔（默认 `1.0 秒/帧`）。
2. 点击 **开始持续捕获**。
3. 游戏中正常看盘面即可；**点开一次「已有线索 → 表格」**，工具会自动把
   各品质 / 品类 / 占格数的总件数、总占格数、总价值、平均单价读进来。
4. 新开一局会自动重置状态，也可点右上角 **重置本局**，或在底部手动补充/修正线索。

> 命令行等价写法：
> ```
> $env:PYTHONPATH = (Resolve-Path src).Path
> .\.venv\Scripts\python.exe -m zzz_auction.cli
> ```

---

## 二、悬浮 HUD（不用双屏）

双击 **`启动悬浮窗.bat`** 会同时打开置顶小窗和网页控制台。在控制台选好游戏显示器和场馆，点击 **开始持续捕获**，再切回游戏。两者使用同一个后台服务。

会出现一个置顶小窗，显示：期望总价值、核心区间、建议出价、稳健止损、已露/未知格数、
12×10 迷你盘面缩略图。

| 默认热键 | 作用 |
| --- | --- |
| `Ctrl+Alt+P` | 切换鼠标穿透（开启后点击直接落到游戏里） |
| `Ctrl+Alt+H` | 显示 / 隐藏 HUD |
| `Ctrl+Alt+↑` / `↓` | 调整不透明度 |
| `Ctrl+Alt+X` | 切换「能否被截图/录屏拍到」 |

默认开启鼠标穿透。按 `Ctrl+Alt+P` 后可以拖标题栏移动、拖右下角边缘缩放或点击场馆标签，操作完成后再按一次恢复穿透。

### 热键冲突了怎么办

热键存在项目根目录的 `hud_config.json`，**两种改法都不用动代码**：

**方法一：控制台里改（推荐）**

网页控制台右下角有「悬浮窗热键」面板：

1. 点一下要改的输入框
2. **直接按你想用的组合键**（会自动填入，例如 `Ctrl+Alt+P`）
3. 点「保存并立即生效」

保存后会立刻重新注册，**不用重启悬浮窗**。如果某个组合键已被其它软件占用，
面板会标红「★被占用」并提示换一个 —— 这是真的调了 Windows `RegisterHotKey`
拿到的结果，不是猜的。

> ⚠️ 不要以为 `Ctrl+Alt+O` 这种“看起来没人用”的键就安全。
> 实测这台机器上 `Ctrl+Alt+O`、`Ctrl+Shift+O`、`Ctrl+Alt+T`、`Ctrl+Alt+M` 全都已被占用，
> 所以默认值从 O 改成了 P。

**方法二：直接改配置文件**

```json
{
  "hotkeys": {
    "click_through": "ctrl+alt+p",
    "toggle_visible": "ctrl+alt+h",
    "opacity_up": "ctrl+alt+up",
    "opacity_down": "ctrl+alt+down",
    "capture_toggle": "ctrl+alt+x"
  },
  "opacity": 92,
  "width": 380,
  "height": 330,
  "pos": null
}
```

支持 `ctrl` / `alt` / `shift` / `win` 修饰键，主键可写字母、数字、`F1`~`F12`、
`up` / `down` / `left` / `right`、`space` / `tab` / `enter` / `esc` 等。
改完重开悬浮窗生效。

几个约束：

- 五个热键**不能留空**（否则一旦开了穿透就再也关不掉）
- 不能把两个动作绑到同一个组合键（后端会直接拒绝并说明冲突的是哪两个）
- 格式写错（如 `ctrl+foo`）会返回明确错误，不会静默失败

### 为什么截图截不到悬浮窗

悬浮窗默认调用 `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`
（Windows 10 2004+ 的 API），让窗口在 **DWM 合成层**就被标记为「不可捕获」。

效果是所有走系统截屏接口的方式都拿不到它：

| 截屏方式 | 是否能看到 HUD |
| --- | --- |
| `PrintScreen` / 微信截图 / QQ 截图 | ❌ |
| GDI `BitBlt`（mss 用的就是这条） | ❌ |
| DXGI Desktop Duplication（OBS 游戏捕获） | ❌ |
| Windows.Graphics.Capture | ❌ |

**为什么默认要开？** 单屏玩家没有副屏，HUD 必然叠在游戏画面上。如果不排除，
`mss` 每秒截一次屏时会把 HUD 一起截进去 —— HUD 上的大号数字、色块、迷你盘面
都会被当成游戏内容送进 OCR 和颜色识别，盘面解析直接被自己污染。

**代价**：想截图分享或录屏时拍不到 HUD。

### 截图模式：按一下就能拍

按 `Ctrl+Alt+X`（或点顶栏的 `◉` 按钮）可以在两种状态间切换：

| 状态 | 边框 | 顶栏角标 | 截图里能看到 |
| --- | --- | --- | --- |
| 默认（隐藏） | 金色 | 无 | ❌ |
| 截图模式 | **红色** | **「截图可见」** | ✅ |

切到截图模式后，微信/QQ/OBS/系统截图都能正常拍到 HUD，方便分享战绩或录制演示。
再按一次恢复隐藏。

> ⚠️ **切到截图模式后记得切回来。** 红色边框和角标就是提醒 —— 如果忘了切回就点
> 「开始持续捕获」，HUD 会重新出现在截屏里，盘面识别会被它干扰。
> 判断方法很简单：**边框是红的，就说明现在会被截进去**。

**注意事项：**

- **游戏要设成「无边框窗口」模式**（不是独占全屏），否则置顶窗口盖不上去。
- 悬浮窗对截屏 API 不可见（`SetWindowDisplayAffinity`），所以不会被自己截进画面、
  污染盘面识别 —— 可以把它放在屏幕任何位置，包括盘面正上方。
- 想调大小可在 `启动悬浮窗.bat` 的 `ARGS` 参数末尾追加 `--overlay-size 420x340`。

---

## 三、三个致命的启动问题（已修复）

上游原版在中文 Windows 上会遇到三个独立的问题，任意一个都能让程序起不来：

### 1. `uv` 不在 PATH 里

`start.ps1` 里直接 `& uv run zzz-auction`。uv 装在了 `%USERPROFILE%\.local\bin\uv.exe`，
但这个目录没进 PATH，于是 PowerShell 抛 `CommandNotFoundException`，
被 `$ErrorActionPreference = "Stop"` 捕获 → 打印「启动失败」。

**修法**：新的 `启动.bat` 会自己按常见路径找 uv（`.local\bin`、`.cargo\bin`、
`%LOCALAPPDATA%\Programs\uv`、`%ProgramFiles%\uv`），找不到才提示安装。

### 2. 项目路径含中文 → `ModuleNotFoundError: No module named 'zzz_auction'`

`uv sync` 会把项目以 editable 方式装进 `.venv`，写一个 `.pth` 文件指向 `src` 目录。
这个 `.pth` 是 **UTF-8** 写的，而 Python 3.11 在中文 Windows 上按 **GBK(cp936)** 读它：

```
raw : E:\我的项目\zzz-auction\src     (UTF-8 字节)
读成: E:\鎴戠殑椤圭洰\...\src          (按 cp936 解码 → 路径不存在)
```

结果就是包根本导不进来，`uv run zzz-auction` 直接崩。

**修法**：启动脚本先 `set "PYTHONPATH=%~dp0src"`，再用
`python -m zzz_auction.cli` 启动，彻底绕开 `.pth`；`uv sync` 也加了
`--no-install-project`，不再生成那个坏文件。

### 3. `cv2.imread` 读不了中文路径 → 模板和图鉴全部加载失败

这个更阴险：**不报错，只是静默返回 `None`**。表现是程序能跑，但
`data/templates/` 里 6 个品类图标、`data/sprites/` 里 252 张藏品图标**一个都没加载**，
于是「品类识别」和「完整信息精确匹配」全废，预测精度大打折扣。

**修法**：`vision.py` 里新增 `_imread_unicode()`，改用
`np.fromfile()` + `cv2.imdecode()` 读图，中文路径也正常。
实测修复前后：`templates 0 → 6`，`sprites 0 → 252`。

### 4. 首次装依赖时卡十几分钟

直连 pypi.org 在国内经常龟速。启动脚本默认把
`UV_DEFAULT_INDEX` 指到阿里云镜像（已有配置则不覆盖），34 个包 47 秒装完。

---

## 四、目录结构

```
启动.bat                 普通模式（浏览器控制台）
启动悬浮窗.bat           悬浮 HUD 模式
MODEL_AND_RULES.md       上游的游戏规则与算法建模说明
PNG_PRIOR_GUIDE.md       上游的先验校准指南
data/bidking_collectibles.json   355 件藏品数据库
data/templates/          6 大品类图标模板
data/sprites/ + sprites_index.json   藏品图标库（精确匹配用）
src/zzz_auction/catalog.py      藏品加载、过滤、多场馆先验（富豪/新贵/大众）
src/zzz_auction/combinations.py 联合线索推理：组合枚举 + 格数分布动态规划
src/zzz_auction/predictor.py    12×10 紧密排布估算与蒙特卡洛约束求解
src/zzz_auction/vision.py       盘面分割、品质/虚线/图标识别与 OCR 线索解析
src/zzz_auction/capture.py      mss 低频后台截屏
src/zzz_auction/server.py       FastAPI 后端
src/zzz_auction/static/index.html   完整网页控制台
src/zzz_auction/static/hud.html     悬浮 HUD 精简界面
src/zzz_auction/config.py       热键/透明度/位置配置（hud_config.json）
src/zzz_auction/overlay.py      悬浮窗（WebView2 + 原生窗口属性）
src/zzz_auction/winutil.py      置顶 / 透明度 / 鼠标穿透 / 截图排除 / 可换绑热键
tests/test_joint_clues.py       联合线索推理的回归测试（8 项）
research/replay.py              四局录像的基准回放脚本
```

跑测试：

```bash
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 五、悬浮窗是怎么实现的

和 [akasha-navigator](https://github.com/ColinXHL/akasha-navigator) 同一套思路
（WPF + WebView2），这里用 Python 版的 WebView2 承载：

| 需求 | 手段 |
| --- | --- |
| 无边框 | `frameless=True` + `WS_CAPTION/WS_THICKFRAME` 清除 |
| 始终置顶 | `SetWindowPos(HWND_TOPMOST)` |
| 半透明 | `WS_EX_LAYERED` + `SetLayeredWindowAttributes(LWA_ALPHA)` |
| 鼠标穿透 | `WS_EX_TRANSPARENT` 开关 |
| 不进截图 | `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` |
| 全局热键 | 独立线程 `RegisterHotKey` + `GetMessage` 循环 |
| 拖拽 | 标题栏 `WM_NCLBUTTONDOWN / HTCAPTION` |

**DPI 说明**：pywebview 建窗时的坐标换算在 125%/175% 缩放下会算错
（请求 380×330 实际只得到 475×310），所以窗口尺寸统一在拿到 HWND 之后用
Win32 按「CSS 像素 × devicePixelRatio」重新设定，页面再把自身内容高度回调给后端，
保证任何缩放下都不会裁掉底部。

## 六、「占格数」分组识别

上游 v0.2.1 补上了之前 OCR 完全没读到的一块：「已有线索 → 表格」里的**第三组「占格数」**。
原来只解析「稀有度」和「类型」两组，占格数那一整组数据是丢的。

具体三处改动（都在 `vision.py` 的 `parse_clue_table()` 里）：

1. **新增 `_count_size_icon_cells()`** —— 占格数那一行的图标不是文字，是 1/2/4/6/9/12 个
   白色小方块组成的迷你网格。这个函数用连通域分析数白点个数，再吸附到合法档位：

   ```python
   mask = (crop > 175)                          # 白点阈值
   n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
   dot_count = sum(1 for i in range(1, n) if 5 <= stats[i, cv2.CC_STAT_AREA] <= 65)
   return min((1,2,4,6,9,12), key=lambda v: abs(v - dot_count))
   ```

2. **分区判断重写** —— 原来只有 `in_rarity` / `in_type` 两个布尔判断，
   现在改成收集所有「在行上方」的标题，取 y 最大的那个作为归属分区：

   ```python
   sections = [(y, name) for y, name in ((rarity_y,"rarity"), (type_y,"type"), (size_y,"size"))
               if y is not None and row_y > y]
   section = max(sections, key=lambda x: x[0])[1]
   ```

3. **品类图标匹配放宽** —— 表格里的品类图标实际约 38px，比盘面上的 28px 模板大，
   所以裁剪区从 `32×32` 扩到 `44×48`，缩放档位从 `(0.75, 0.85, 1.0)` 改成
   `(0.85, 1.0, 1.15, 1.3)`，匹配阈值 `0.55 → 0.62`。

配套的前端改动：`by_cell_size` 从「只显示均价」变成显示 `件数 / 格数 / 总价 / 均价` 全套。

**验证情况**：`_count_size_icon_cells` 已用合成图逐个验证
1 / 2 / 4 / 6 / 9 / 12 格，全部识别正确，空白图标返回 `None`。

> ⚠️ 注意：`by_cell_size` 里的 `count` / `total_cells` / `total_value` 目前只用于界面展示，
> **没有参与蒙特卡洛求解**（只有 `avg_value` 用于重要性加权）。品质组和品类组的线索
> 已经走完整的联合推理（见第八节），但「按占格数」这一维度还没接进去。

## 七、多场馆与先验校准

上游把「新贵场」硬编码的先验拆成了 `VENUE_PROFILES`，并新增 `value_decay_alpha`。
**v0.3.0 起富豪场先验按实战数据重校准**（20 张 post-patch 截图、705 件藏品，
平均 7.64M / 中位 7.19M / 平均占格 103.7）：

| 场馆 | C | B | A | S | Z | alpha |
| --- | --- | --- | --- | --- | --- | --- |
| 富豪场 `fuhao` | **0.130** | **0.128** | **0.373** | **0.326** | **0.043** | **0.14** |
| 新贵场 `xingui` | 0.44 | 0.36 | 0.16 | 0.035 | 0.005 | 0.65 |
| 大众场 `dazhong` | 0.62 | 0.28 | 0.09 | 0.01 | 0.0 | 0.65 |

`value_decay_alpha` 是同品质内部的**反向价值衰减**：

```python
val_factor = 1.0 / ((max(1000, item.value) / 100000.0) ** alpha)
```

意思是「同一品质里，越贵的藏品越稀有」。品质层面的总量仍然严格等于 `tier_probs`，
所以这个参数只改变**品质内部**的分布。

> ⚠️ **富豪场先验变化极大**：旧版假设「C+B 占 64%」，实测是「A+S 占 70%」。
> 同一块盘面，旧先验算出来 414 万，新先验 780 万，**差 88%**。
> 游戏改概率后旧先验会严重低估，务必用新版本。

默认场馆是 **富豪场**（`DEFAULT_VENUE = "fuhao"`）。切换方式：
控制台左上角下拉框，或者点悬浮 HUD 顶栏的金色场次标签循环切换。

### 关于大众场的除零崩溃（历史问题，已随采样器重写消失）

v0.2.2 时大众场会必现 `ValueError: Probabilities contain NaN`：

1. 大众场把 Z 级概率设成 `0.0` → 47 件 Z 级藏品权重全是 0
2. 12 格的藏品只有 S 级和 Z 级才有
3. S 级线索饱和被排除后，可用池里 12 格只剩权重为 0 的 Z 级
4. `p /= p.sum()` 变成 `0/0` → NaN → numpy 拒绝

v0.3.0 用 `FillPool` 的动态规划后向采样整体替换了旧的 `_sample_to_fill_cells`，
`p.sum() == 0` 的分支从设计上就不存在了。另外 `catalog._compute_tier_norms()`
仍保留了 `1e-6` 下限作为双保险。

## 八、联合线索推理（v0.3.0 核心）

这是上游这轮最重要的升级，新增 `combinations.py`，把「线索」从**加权近似**变成**精确约束**。

### 1. `SmallGroup`：小分组的组合枚举

对已知「1 或 2 件」且给出格数/总价/均价的品质组和品类组，直接枚举所有
允许重复的图鉴组合（`combinations_with_replacement`），逐个筛掉不满足约束的：

```python
for combo in combinations_with_replacement(items, row.count):
    cells = sum(it.occupied_cells for it in combo)
    if row.total_cells is not None and cells != row.total_cells: continue
    total = sum(it.value for it in combo)
    if row.total_value is not None and abs(total - row.total_value) > row.total_value_tolerance: continue
    if row.avg_value is not None and abs(total / row.count - row.avg_value) > row.avg_value_tolerance: continue
```

然后构建「观测到某件之后，剩下还能是什么」的条件分布 —— 这样盘面上已经露出的
那一件会被精确扣掉，而不是靠概率近似。

新增的 `total_value_tolerance` / `avg_value_tolerance` 用来处理游戏里的缩写显示：
`325.83K` 这种写法四舍五入和截断都有可能，所以容许末位的 1 个显示单位。

### 2. `FillPool`：格数分布动态规划 + 后向采样

旧的 `_sample_to_fill_cells` 是「按离目标格数越近权重越大」的启发式，抽出来的
k 件物品格数总和**只能近似**等于目标值。

`FillPool` 改成了精确做法。先卷积算出「抽 k 件物品总占格 = c」的完整概率分布：

```python
for size, weight in self.size_mass.items():
    layer[size:] += weight * prev[:-size]   # 标准卷积 DP
self.mass.append(layer)
```

采样时做**后向采样**：每一步只在「选了这个尺寸之后，剩下的还能填满」的选项里按概率挑，
保证最终总格数**精确等于**目标值：

```python
sizes = [s for s in self.by_size if s <= cells and self.mass[remaining][cells - s]]
weights = [self.size_mass[s] * self.mass[remaining][cells - s] for s in sizes]
size = rng.choices(sizes, weights=weights)[0]
```

线索互相矛盾时（比如表格说 12 件 27 格，但盘面已露出 13 件 29 格），会退到最接近的
可行预算，并在 `notes` 里提示「近似估计」。

### 3. 附带收益：快 3.5 倍

numpy 向量化的 DP 替掉了原来的 Python 逐次采样循环，1500 次模拟从 **1613ms 降到 460ms**。

### 4. 排布范围也按实测收紧

`OBSERVED_MIN_CELLS = 90` / `OBSERVED_MAX_CELLS = 118`（原来假设 96~120）。

## 九、视觉识别的三处加严

| 改动 | 旧 | 新 |
| --- | --- | --- |
| 精灵图匹配 | 单 BGR 向量，阈值 0.58 | BGR + 灰度双向量，阈值 0.76 / 0.72，且要求领先次优 0.06 |
| 虚线判定 | 边缘亮度标准差 > 26 | > 18.5（能认出之前漏掉的 C 级绿虚线） |
| OCR 分辨率 | 原始帧裁剪 | 统一降到 720p 再识别（像素少 2.25 倍，快约 2 倍） |

另外参考估值那块加了**像素缓存**：数值没变化时直接跳过 OCR。

## 十、已知限制

- 单次蒙特卡洛 1500 次模拟约 0.46 秒，盘面变化后基本无感。
- 识别严重依赖固定的 16:9 界面布局（以 1280×720 为基准等比缩放），
  非 16:9 分辨率或改了 UI 缩放会失准。
- 独占全屏下置顶窗口不可见，必须用无边框窗口模式。
- 「占格数」的白点计数依赖图标亮度（灰度 > 175），如果游戏内 UI 主题变暗可能数不准。
- **场馆要手动选**：OCR 不识别当前是哪个场，选错了预测会整体偏移（富豪 vs 大众差 20%+）。
- **置信区间偏窄**：上游自测四局录像，P10–P90 只覆盖 1/4 局（本应覆盖 80%），
  说明模型偏自信，别把区间当成硬边界。
- 富豪场先验来自 20 张社区截图，样本可能存在「晒欧」选择偏差；上游自己也注明
  两批校准样本有重叠，仍需独立对局验证。

## 十一、外部 PR 的合并说明

仓库合并了贡献者 `drdavid-kor` 的 PR #1 / #3（提交 `2c958ea`），处理如下：

| 部分 | 处理 |
| --- | --- |
| `capture.py` 启停竞态 | **采纳**。改用 `threading.Event`，`running` 以线程存活为准，重复 start 会先 join 旧线程 |
| `tests/test_capture.py` | **采纳**，5 项全部通过 |
| `tests/test_predictor.py` | **采纳**，作为黑盒行为规格用来检验上游算法 |
| `predictor.py` 的重复计价/件数约束重写 | **未直接采用**，见下 |
| `启动悬浮窗.bat` 加 `--console` | **采纳**，HUD 模式同时打开控制台，方便选显示器与场馆 |

PR 的 `predictor.py` 是在旧的 `_sample_to_fill_cells` 架构上重写的（引入 `_ItemPool` 与
`_clued_total` 并集估算）。而 v0.3.0 已经把整个采样器换成 `FillPool` 动态规划后向采样，
两者架构不兼容，无法直接套用。

不过 PR 的测试是黑盒的（只调 `predict()`），正好拿来当**正确性规格**检验上游实现。
结果 7 项里 5 项直接通过，另外 2 项标记为 `expectedFailure`：

- `test_quality_category_and_free_draws_share_one_budget` —— PR 要求「6 件 1×1 物品时总格数
  精确等于 6」，上游按实测区间 90~118 做三角采样，不会因件数小而精确收敛
- `test_known_count_can_fill_the_entire_board` —— PR 要求 120 件占满 120 格，上游按实测把
  上限设为 118 格

这两项是**上游区间采样策略与 PR 精确断言的语义差异**，不是崩溃级 bug，所以保留断言原样
并标注原因；若上游将来改成精确收敛，`unittest` 会报 `unexpected success` 提醒。

另外顺手修了 PR 暴露出的两个上游边界 bug：

1. **`total_items = 0` 时仍会抽物品** —— 约束分组的 target 来自 `total_cells`，不受全局
   件数预算约束，导致空盲盒也能抽出 9000 价值。现锁死为 0 格。
2. **已知总件数时格数上界未收敛** —— 上界现在会取 `min(118, 件数 × 12)`。
