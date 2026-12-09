from __future__ import annotations

import json
import logging
import os
import queue
from logging.handlers import RotatingFileHandler
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .capture import ScreenCaptureWorker, list_monitors
from .catalog import CollectibleCatalog, VENUE_PROFILES
from .config import hotkey_items, load_config, save_config
from .hero_skills import effective_clues_with_hero_skill, list_hero_skills
from . import settlement_capture as samples
from .models import (
    CATEGORY_NAMES,
    LABEL_TO_QUALITY,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
    StatRow,
)
from .predictor import AuctionPredictor
from .community_predictor import AuctionPredictor as CommunityPredictor, NoRankSamples
from .settlement import SettlementJournal
from .vision import BoardVisionParser, MatchStateTracker

STATIC_DIR = Path(__file__).resolve().parent / "static"
LIVE_SIMULATIONS = 1500
MIN_PUBLISH_SIMULATIONS = 700


def forecast_clues(state):
    clues = state.clues.model_dump(mode="json", exclude={"raw_texts"})
    for field in ("exhausted_qualities", "exhausted_categories", "largest_item_values"):
        clues[field] = sorted(set(clues[field]))
    # Numeric clues are represented by their parsed value. OCR punctuation and
    # wrapping in the raw copy must not reroll the forecast.
    clues["reveals"] = sorted({s for s in state.clues.raw_texts if s.startswith("随机") or
                               (s.startswith("显示") and "类藏品的" in s)})
    return json.dumps(clues, sort_keys=True)


def forecast_board_facts(state):
    facts = set()
    for b in state.board_items:
        pos = (b.r0, b.c0)
        facts.add((pos, "marker"))
        if b.has_outline:
            facts.add((pos, "outline", b.r1, b.c1))
        for name in ("quality", "category_id", "exact_item_id"):
            value = getattr(b, name)
            if value is not None:
                facts.add((pos, name, value))
    return facts

app = FastAPI(title="ZZZ 拍卖大亨预测器")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


log_dir = Path(__file__).resolve().parents[2] / "logs"
replay_enabled = os.environ.get("ZZZ_AUCTION_RECORD_REPLAY") == "1"
trace_log = logging.getLogger("zzz.trace")
trace_log.setLevel(logging.INFO)
trace_log.propagate = False
if replay_enabled:
    log_dir.mkdir(exist_ok=True)
    trace_log.addHandler(RotatingFileHandler(
        log_dir / "capture.jsonl", maxBytes=16*1024*1024, backupCount=4, encoding="utf-8"))

def record(event, **fields):
    if replay_enabled:
        trace_log.info(json.dumps(dict(event=event, unix=time.time(), **fields), ensure_ascii=False))

def ocr_wall_ms(regions):
    elapsed = 0.0
    last_end = 0.0
    for region in sorted(regions, key=lambda item: item["start_t"]):
        end = region["end_t"]
        elapsed += max(0.0, end - max(last_end, region["start_t"]))
        last_end = max(last_end, end)
    return round(elapsed * 1000, 1)


class TextScreenshots:
    def __init__(self):
        self.previous = None
        self.jobs = queue.Queue(maxsize=4)
        self.directory = log_dir / "screenshots"
        self.directory.mkdir(exist_ok=True)
        threading.Thread(target=self._write, daemon=True, name="text-screenshots").start()

    def observe(self, trace_id, state, ocr, frame):
        if not state.in_auction:
            self.previous = None
            return
        if not ocr:
            return
        signature = (state.screen_type, tuple(
            (tuple(r["roi"]), tuple(t["text"] for t in r["tokens"])) for r in ocr
        ))
        if signature == self.previous or not any(r["tokens"] for r in ocr):
            return
        try:
            self.jobs.put_nowait((trace_id, frame))
            self.previous = signature
        except queue.Full:
            record("screenshot_skipped", id=trace_id, reason="writer_busy")

    def _write(self):
        while True:
            trace_id, frame = self.jobs.get()
            try:
                path = self.directory / f"ocr-{time.time_ns()}-{trace_id}.png"
                ok, data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise OSError("PNG encoding failed")
                data.tofile(path)
                record("screenshot", id=trace_id, file=path.relative_to(log_dir).as_posix())
                used = 0
                for old in sorted(self.directory.glob("ocr-[0-9]*-[0-9]*.png"), reverse=True):
                    used += old.stat().st_size
                    if used > 512 * 1024 * 1024:
                        old.unlink()
            except Exception as exc:
                record("screenshot_error", id=trace_id, error=str(exc))
            finally:
                self.jobs.task_done()


class AppEngine:
    def __init__(self) -> None:
        self.catalog = CollectibleCatalog()
        self.parser = BoardVisionParser()
        self.screenshots = TextScreenshots() if replay_enabled else None
        self.settlements = SettlementJournal(log_dir)
        self.tracker = MatchStateTracker(self.parser)
        self.predictor = AuctionPredictor(self.catalog)
        self.community_predictor = CommunityPredictor(self.catalog)
        self.forecast_mode = "upstream"
        self.hero_skill_id: Optional[str] = None
        self._compute_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._clue_changed = threading.Condition(self._snapshot_lock)
        self.clue_revision = time.monotonic_ns()
        self.last_prediction: Optional[PredictionResult] = None
        self._forecast_match = None
        self._forecast_key = None
        self._seen_board_facts = set()
        self._forecast_board = []
        self._forecast_ready = False
        self.capture_cutoff = 0.0
        self.last_predict_ms: float = 0.0
        self._state_snapshot: dict = self.tracker.state.model_dump()
        self._forecast_context_snapshot = (self.catalog.venue, self.forecast_mode, self.hero_skill_id)
        self.trace_id = None
        self._pred_snapshot: Optional[dict] = None
        self.prediction_revision = 0
        self.worker = ScreenCaptureWorker(on_frame=self._on_frame, monitor_index=1, interval_sec=1.0)
        self.settlement_frame = self.saved_sample = self.sample_error = None

    def _publish_snapshot(self, state: MatchState, pred: Optional[PredictionResult], trace_id=None) -> None:
        st_dict = state.model_dump()
        with self._snapshot_lock:
            self.trace_id = trace_id
            if self._state_snapshot["clues"] != st_dict["clues"]:
                self.clue_revision = max(self.clue_revision + 1, time.monotonic_ns())
                self._clue_changed.notify_all()
            self._state_snapshot = st_dict
            self._forecast_context_snapshot = (self.catalog.venue, self.forecast_mode, self.hero_skill_id)
            if pred is not self.last_prediction:
                self._pred_snapshot = pred.model_dump() if pred else None
                self.last_prediction = pred
                self.prediction_revision += 1

    def _refresh_forecast_context(self) -> None:
        # Caller holds _compute_lock. A quote is only reusable within its venue and mode.
        self._forecast_key = None
        self._forecast_ready = False
        state = self.tracker.state
        self._publish_snapshot(state, None)
        if state.in_auction:
            pred, _ = self._predict_on_evidence(state)
            self._publish_snapshot(state, pred)

    def _predict_on_evidence(self, state):
        previous = self.last_prediction
        if self._forecast_match is not state:
            self._forecast_match = state
            self._forecast_key = None
            self._seen_board_facts.clear()
            self._forecast_board = []
            previous = None
        board = forecast_board_facts(state)
        if board < self._seen_board_facts:
            state = state.model_copy(update={"board_items": self._forecast_board})
            board = self._seen_board_facts
        if self.hero_skill_id:
            effective = effective_clues_with_hero_skill(
                state.clues, self.hero_skill_id, state.round_num, state.board_items)
            state = state.model_copy(update={"clues": effective})
        key = (self.catalog.venue, self.forecast_mode, self.hero_skill_id,
               self.forecast_mode == "community" and state.round_num >= 4, forecast_clues(state))
        if key == self._forecast_key and board <= self._seen_board_facts:
            return previous, 0.0
        started = time.perf_counter()
        try:
            predictor = self.community_predictor if self.forecast_mode == "community" else self.predictor
            candidate = predictor.predict(state, n_sim=LIVE_SIMULATIONS)
        except NoRankSamples as exc:
            self._forecast_ready = False
            self._forecast_key = key
            self._seen_board_facts = board
            self._forecast_board = state.board_items
            elapsed = round((time.perf_counter() - started)*1000, 1)
            record("forecast_skipped", reason=str(exc), predict_ms=elapsed)
            return previous, elapsed
        self.last_predict_ms = round((time.perf_counter() - started)*1000, 1)
        self._forecast_key = key
        self._seen_board_facts = board
        self._forecast_board = state.board_items
        self._forecast_ready = candidate.simulations >= MIN_PUBLISH_SIMULATIONS
        # GET /api/state continues serving the previous complete snapshot while
        # this batch runs. Swap the whole forecast, including the histogram.
        return (candidate if self._forecast_ready else previous), self.last_predict_ms

    def _on_frame(self, frame_bgr, captured=None) -> None:
        received = time.perf_counter()
        captured = received if captured is None else captured
        with self._compute_lock:
            if captured < self.capture_cutoff:
                return
            started = time.perf_counter()
            before = self.tracker.state.clues.model_dump(mode="json")
            self.parser.ocr_trace = []
            self.parser.reveal_events.clear()
            settlement_panel, result = self.settlements.observe(
                frame_bgr, self.parser._ocr_roi, self.parser.read_amount_line)
            if result:
                record("settlement", id=result["frame_id"], value=result["value"],
                       cost=result["cost"], profit=result["profit"], bid_error=result["bid_error"],
                       verification=result["verification"], images=result["images"])
            if settlement_panel:
                state = self.tracker.state
                state.in_auction = False
                state.screen_type = "debrief"
            else:
                state = self.tracker.update(frame_bgr)
            self.settlement_frame = frame_bgr
            if state.in_auction:
                self.saved_sample = self.sample_error = None
            elif state.screen_type == "debrief" and self.saved_sample is None:
                try:
                    self._save_settlement_sample()
                except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                    self.sample_error = str(exc)
            parsed = time.perf_counter()
            pred = self.last_prediction
            predict_ms = 0.0
            if state.in_auction:
                if state.clues.model_dump(mode="json") != before or self._forecast_match is not state:
                    # Publish OCR as soon as it is parsed. Retain the last complete
                    # distribution only if it belongs to the same match.
                    self._publish_snapshot(state, pred if self._forecast_match is state else None)
                pred, predict_ms = self._predict_on_evidence(state)
            trace_id = time.monotonic_ns() // 1000
            self._publish_snapshot(state, pred, trace_id)
            if replay_enabled and state.in_auction and state.screen_type == "board" and pred and self._forecast_ready:
                bid_state = state.model_copy(update={"board_items": self._forecast_board})
                self.settlements.bid(trace_id, self.catalog.venue, bid_state, pred, frame_bgr,
                                     hero_skill_id=self.hero_skill_id)
            published = time.perf_counter()
            after = state.clues.model_dump(mode="json")
            ocr = self.parser.ocr_trace
            self.parser.ocr_trace = None
            record("frame", id=trace_id, screen=state.screen_type, round=state.round_num,
                   phase=state.phase, reveal_events=self.parser.reveal_events, trace_version=4,
                   capture_t=captured, publish_t=published, capture_ms=round((received-captured)*1000,1),
                   lock_ms=round((started-received)*1000,1), recognition_ms=round((parsed-started)*1000,1),
                   ocr_ms=ocr_wall_ms(ocr), predict_ms=predict_ms,
                   ocr=ocr if state.screen_type in ("board","clue_log","clue_table") else [],
                   clues=after if state.in_auction else {}, changed={k:v for k,v in after.items() if before[k]!=v},
                   items=len(state.board_items), fair=pred.recommended_bid_fair if pred else None,
                   venue=self.catalog.venue, iqr=[pred.p25, pred.p75] if pred else None,
                   visible_box_estimate=pred.visible_box_estimate if pred else None,
                   min_hidden_by_size=pred.min_hidden_by_size if pred else None,
                   extra_items_iqr=pred.extra_items_iqr if pred else None,
                   p98=pred.p98 if pred else None, extra_items_p98=pred.extra_items_p98 if pred else None,
                   effective_samples=pred.effective_sample_size if pred else None,
                   prediction_revision=self.prediction_revision, simulations=pred.simulations if pred else 0,
                   p98_unavailable_reason=pred.p98_unavailable_reason if pred else None)

            if self.screenshots is not None:
                self.screenshots.observe(trace_id, state, ocr, frame_bgr)

    def _save_settlement_sample(self):
        if self.settlement_frame is None:
            raise ValueError("当前画面不是结算页")
        frame = self.settlement_frame
        stats = samples.analyze_settlement_board(self.parser, frame)
        if not stats["ok"]:
            raise ValueError(stats["reason"])
        if self.saved_sample is not None:
            return self.saved_sample
        verified = self.settlements.read(frame, self.parser._ocr_roi, self.parser.read_amount_line)
        if verified:
            value, paid, source = verified["value"], verified["cost"], verified["value_source"]
        else:
            amounts = samples.extract_settlement_amounts(self.parser, frame)
            value, paid, source = amounts["value"], amounts["paid"], "column_ocr"
            if value is None:
                raise ValueError(amounts["reason"])
        pred = self.last_prediction
        venue = self.catalog.venue
        self.saved_sample = samples.save_sample(frame, venue, VENUE_PROFILES[venue]["name"],
            stats, value, {"winner_paid": paid, "value_source": source,
                "predicted_total": round(pred.expected_total) if pred else None,
                "predicted_p25": round(pred.p25) if pred else None,
                "predicted_p75": round(pred.p75) if pred else None,
                "hero_skill_id": self.hero_skill_id, "clues": self.tracker.state.clues.model_dump()})
        self.sample_error = None
        return self.saved_sample

    def recompute(self) -> Optional[PredictionResult]:
        with self._compute_lock:
            pred, _ = self._predict_on_evidence(self.tracker.state)
            self._publish_snapshot(self.tracker.state, pred)
            return pred

    def reset(self) -> None:
        with self._compute_lock:
            self.tracker.reset()
            self.settlements.clear()
            self.settlement_frame = self.saved_sample = self.sample_error = None
            self._publish_snapshot(self.tracker.state, None)


engine = AppEngine()


class StartCaptureReq(BaseModel):
    monitor_index: int = 1
    interval_sec: float = 0.9


class VenueReq(BaseModel):
    venue: str


@app.post("/api/venue")
def set_venue(req: VenueReq):
    if req.venue not in VENUE_PROFILES:
        raise HTTPException(status_code=400, detail="无效场次")
    with engine._compute_lock:
        if req.venue != engine.catalog.venue:
            engine.catalog.set_venue(req.venue)
            engine._refresh_forecast_context()
    return get_state()


class ForecastModeReq(BaseModel):
    mode: str


@app.post("/api/forecast-mode")
def set_forecast_mode(req: ForecastModeReq):
    if req.mode not in {"upstream", "community"}:
        raise HTTPException(status_code=400, detail="无效估价模式")
    with engine._compute_lock:
        if req.mode != engine.forecast_mode:
            engine.forecast_mode = req.mode
            engine._refresh_forecast_context()
    return get_state()


class ManualClueReq(BaseModel):
    kind: str  # "quality" | "category" | "cell_size" | "total_items"
    key: Optional[str] = None  # "C"/"B"/"A"/"S"/"Z" or category_id "1".."6" or cell_size "1".."12"
    count: Optional[int] = None
    total_cells: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/hud")
def hud():
    """悬浮 HUD 专用的精简页面（也可直接在浏览器里打开）。"""
    return FileResponse(str(STATIC_DIR / "hud.html"))


class HudConfigReq(BaseModel):
    hotkeys: Optional[dict] = None
    opacity: Optional[int] = None


@app.get("/api/hud/config")
def get_hud_config():
    from .overlay import get_active_controller

    cfg = load_config()
    ctrl = get_active_controller()
    return {
        "config": cfg,
        "hotkeys": hotkey_items(cfg),
        "status": ctrl.hotkey_status() if ctrl else {},
        "active": ctrl is not None,
    }


@app.post("/api/hud/config")
def update_hud_config(req: HudConfigReq):
    from .overlay import get_active_controller
    from .winutil import format_hotkey, parse_hotkey

    cfg = load_config()
    if req.opacity is not None:
        cfg["opacity"] = max(15, min(100, int(req.opacity)))
    if req.hotkeys:
        merged = dict(cfg.get("hotkeys", {}))
        for name, spec in req.hotkeys.items():
            if name not in merged:
                continue
            if spec in (None, ""):
                # 留空会导致「穿透」开启后无法用热键关掉，直接拒绝
                raise HTTPException(status_code=400, detail=f"「{name}」不能为空")
            if parse_hotkey(spec) is None:
                raise HTTPException(status_code=400, detail=f"热键格式无效: {spec}")
            merged[name] = spec
        # 同一组合键不能绑两个动作，否则后注册的那个必然失败
        seen = {}
        for name, spec in merged.items():
            key = parse_hotkey(spec)
            if key is None:
                continue
            if key in seen:
                raise HTTPException(
                    status_code=400,
                    detail=f"{format_hotkey(*key)} 被重复绑定到「{seen[key]}」和「{name}」",
                )
            seen[key] = name
        cfg["hotkeys"] = merged

    cfg = save_config(cfg)
    ctrl = get_active_controller()
    status = ctrl.reload_hotkeys(cfg) if ctrl else {}
    return {"config": cfg, "hotkeys": hotkey_items(cfg), "status": status, "active": ctrl is not None}


@app.post("/api/hud/probe")
def probe_hud_hotkey(req: HudConfigReq):
    """保存前先探一下组合键有没有被别的程序占用。"""
    from .winutil import parse_hotkey, probe_hotkey

    result = {}
    for name, spec in (req.hotkeys or {}).items():
        parsed = parse_hotkey(spec)
        result[name] = None if parsed is None else probe_hotkey(*parsed)
    return {"available": result}


class HeroReq(BaseModel):
    skill_id: Optional[str] = None


@app.post("/api/hero")
def set_hero(req: HeroReq):
    """设置当前竞拍角色技能；传 null 表示清除。"""
    if req.skill_id is not None and not any(
        h["id"] == req.skill_id for h in list_hero_skills()
    ):
        raise HTTPException(status_code=400, detail="未知的角色技能")
    with engine._compute_lock:
        if engine.hero_skill_id != req.skill_id:
            engine.hero_skill_id = req.skill_id
            engine._refresh_forecast_context()
    return get_state()


@app.get("/api/samples")
def get_samples():
    try:
        items = samples.list_samples()
        error = engine.sample_error
    except (ValueError, OSError) as exc:
        items, error = [], str(exc)
    return {
        "dir": str(samples.SAMPLES_DIR),
        "count": len(items),
        "samples": items[-30:],
        "last_error": error,
    }


@app.post("/api/samples/capture")
def capture_sample_now():
    with engine._compute_lock:
        try:
            row = engine._save_settlement_sample()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "record": row}


@app.get("/api/monitors")
def get_monitors():
    return {"monitors": list_monitors()}


@app.post("/api/capture/start")
def start_capture(req: StartCaptureReq):
    if not engine.worker.running or engine.worker.monitor_index != req.monitor_index:
        with engine._compute_lock:
            engine.capture_cutoff = time.perf_counter()
            engine.settlements.clear()
            engine.settlement_frame = engine.saved_sample = engine.sample_error = None
    engine.worker.start(monitor_index=req.monitor_index, interval_sec=req.interval_sec)
    return {"ok": True, "running": engine.worker.running}


@app.post("/api/capture/stop")
def stop_capture():
    engine.worker.stop()
    with engine._compute_lock:
        engine.capture_cutoff = time.perf_counter()
        engine.settlements.clear()
    return {"ok": True, "running": engine.worker.running}


@app.post("/api/capture/once")
def capture_once(req: StartCaptureReq):
    engine.worker.monitor_index = req.monitor_index
    frame = engine.worker.capture_once()
    if frame is None:
        raise HTTPException(status_code=500, detail="截屏失败")
    engine._on_frame(frame)
    return get_state()


@app.post("/api/reset")
def reset_match():
    engine.reset()
    return {"ok": True}


@app.post("/api/clue")
def add_manual_clue(req: ManualClueReq):
    with engine._compute_lock:
        clues = engine.tracker.state.clues
        if req.kind == "total_items" and req.count is not None:
            clues.total_items = req.count
        elif req.kind == "highest_quality":
            if req.key is None or req.key == "":
                clues.highest_quality = None
            else:
                q = LABEL_TO_QUALITY.get(req.key.upper())
                if q is None:
                    raise HTTPException(status_code=400, detail="无效品质")
                clues.highest_quality = q
        elif req.kind == "all_outlines" and req.key:
            labels = req.key.upper()
            if any(label not in LABEL_TO_QUALITY for label in labels):
                raise HTTPException(status_code=400, detail="无效品质")
            for label in labels:
                q = LABEL_TO_QUALITY[label]
                if q not in clues.exhausted_qualities:
                    clues.exhausted_qualities.append(q)
                    clues.raw_texts.append(f"手动确认：显示所有{label}级藏品的轮廓")
        elif req.kind == "quality" and req.key:
            q = LABEL_TO_QUALITY.get(req.key.upper())
            if q is None:
                raise HTTPException(status_code=400, detail="无效品质")
            st = clues.by_quality.setdefault(q, StatRow())
            if req.count is not None:
                st.count = req.count
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
        elif req.kind == "category" and req.key:
            cid = int(req.key)
            st = clues.by_category.setdefault(cid, StatRow())
            if req.count is not None:
                st.count = req.count
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
        elif req.kind == "cell_size" and req.key:
            sz = int(req.key)
            st = clues.by_cell_size.setdefault(sz, StatRow())
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
            if req.count is not None:
                st.count = req.count
            # 占格数分组也带总格数/总价值，手动补充时一并落库
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
        engine.tracker.state.in_auction = True
    engine.recompute()
    return get_state()


@app.post("/api/hud-painted/{frame_id}")
def hud_painted(frame_id: int):
    record("hud_painted", id=frame_id, ack_t=time.perf_counter())
    return {"ok": True}

@app.get("/api/state")
def get_state():
    with engine._snapshot_lock:
        st_dict = engine._state_snapshot
        pr_dict = engine._pred_snapshot
        revision = engine.prediction_revision
        clue_revision = engine.clue_revision
        trace_id = engine.trace_id
        venue, forecast_mode, hero_skill_id = engine._forecast_context_snapshot
    sample_status = get_samples()
    return {
        "trace_id": trace_id,
        "prediction_revision": revision,
        "clue_revision": str(clue_revision),
        "capture": {
            "running": engine.worker.running,
            "monitor_index": engine.worker.monitor_index,
            "interval_sec": engine.worker.interval_sec,
            "frame_count": engine.worker.frame_count,
            "last_capture_ms": engine.worker.last_capture_ms,
            "last_predict_ms": engine.last_predict_ms,
            "last_error": engine.worker.last_error,
        },
        "state": st_dict,
        "prediction": pr_dict,
        "meta": {
            "quality_labels": QUALITY_LABELS,
            "category_names": CATEGORY_NAMES,
            "sprites_loaded": len(engine.parser.sprites),
            "venue": venue,
            "forecast_mode": forecast_mode,
            "hero_skill_id": hero_skill_id,
            "hero_skills": list_hero_skills(),
            "samples_count": sample_status["count"],
            "sample_error": sample_status["last_error"],
            "venues": [{"id": k, "name": v["name"]} for k, v in VENUE_PROFILES.items()],
        },
    }


@app.get("/api/clues")
def wait_for_clues(since: str = ""):
    with engine._clue_changed:
        engine._clue_changed.wait_for(lambda: str(engine.clue_revision) != since, timeout=15)
        return {"revision": str(engine.clue_revision), "clues": engine._state_snapshot["clues"],
                "categories": CATEGORY_NAMES}
