"""Match final quotes to settlement screens for later replay and evaluation."""
import json
import logging
import re
import time
from pathlib import Path

import cv2

from .vision import DEFAULT_TEMPLATE_DIR, _crop_scaled, _imread_unicode


class SettlementJournal:
    def __init__(self, directory: Path):
        self.directory = directory
        self.template = _imread_unicode(DEFAULT_TEMPLATE_DIR / "settlement-value.png",
                                        cv2.IMREAD_GRAYSCALE)
        self.clear()
        self.finished_panel = False

    def bid(self, trace_id, venue, state, prediction, image, hero_skill_id=None):
        self.pending = dict(frame_id=trace_id, bid_time=time.time(), venue=venue,
                            state=state.model_dump(), prediction=prediction.model_dump(),
                            hero_skill_id=hero_skill_id)
        self.bid_image = image

    def panel(self, image):
        if self.template is None:
            return False
        region = _crop_scaled(image, 282, 282, 410, 338)
        gray = cv2.cvtColor(cv2.resize(region, (96, 42), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        return cv2.minMaxLoc(cv2.matchTemplate(gray, self.template,
                                               cv2.TM_CCOEFF_NORMED))[1] >= 0.8

    def read(self, image, reader, line_reader=None):
        if line_reader:
            # The panel has three fixed, single-line amount fields. Recognize each
            # entire line to avoid the detector producing overlapping digit groups.
            fields = [line_reader(image, roi) for roi in (
                (299, 322, 393, 344), (438, 322, 541, 344), (351, 387, 481, 409))]
            if all(re.fullmatch((r"[+-]?" if i == 2 else "") + r"(?:\d{1,3}(?:,\d{3})+|\d+)", t)
                   for i, t in enumerate(fields)):
                value, cost, profit = (int(t.replace(",", "")) for t in fields)
                if value > 0 and cost > 0 and value == cost + profit:
                    return dict(value=value, cost=cost, profit=profit, ocr=fields, value_source="line_ocr")
        raw = []
        fragments = []
        for region in ((270, 317, 414, 348), (425, 317, 557, 348), (280, 379, 550, 415)):
            entries = sorted(reader(image, *region))
            tokens = [t.strip() for _, _, t, score in entries if score >= 0.55]
            fragments.append(tokens)
            raw.append("".join(tokens))
        def amount(text, signed=False):
            sign = "[+-]?" if signed else ""
            if re.fullmatch(sign + r"(?:\d{1,3}(?:[,\.]\d{3})+|\d+)", text):
                return int(text.replace(",", "").replace(".", ""))
            return None
        value, cost, profit = amount(raw[0]), amount(raw[1]), amount(raw[2], True)
        if cost is None or profit is None or cost <= 0 or cost + profit <= 0:
            return None
        source = "ocr"
        if value != cost + profit:
            # Detection sometimes clips a leading digit. Recover only when the
            # visible suffix independently agrees with the other two amounts.
            suffix = raw[0].replace(",", "").replace(".", "")
            expected = str(cost + profit)
            parts = [t.replace(",", "").replace(".", "") for t in fragments[0]]
            split_match = (len(parts) == 2 and all(t.isdigit() for t in parts)
                           and expected.startswith(parts[0]) and expected.endswith(parts[1])
                           and sum(map(len, parts)) >= len(expected))
            if not split_match and (len(suffix) < 4 or not expected.endswith(suffix)):
                return None
            value = cost + profit
            source = "cost_plus_profit"
        return dict(value=value, cost=cost, profit=profit, ocr=raw, value_source=source)

    def save(self, result, image, verification):
        try:
            return self._write(result, image, verification)
        except (OSError, cv2.error):
            logging.getLogger(__name__).exception("Could not save settlement replay")
        finally:
            self.clear()

    def _write(self, result, image, verification):
        key = self.pending["frame_id"]
        files = {}
        folder = self.directory / "settlements"
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in (("bid", self.bid_image), ("result", image)):
            path = folder / f"{key}-{name}.jpg"
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
            if not ok:
                raise OSError("settlement image encode failed")
            buf.tofile(path)
            files[name] = path.relative_to(self.directory).as_posix()
        pred = self.pending["prediction"]
        extra = pred.get("extra_items_iqr")
        value = result["value"]
        row = dict(**self.pending, settlement_time=time.time(), **result, verification=verification,
                   images=files, bid_error=pred["recommended_bid_fair"] - value if value is not None else None,
                   inside_iqr=(pred["p25"] <= value <= pred["p75"]) if value is not None else None,
                   inside_extra_iqr=(extra[0] <= value <= extra[1]) if extra and value is not None else None)
        with (self.directory / "settlements.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def observe(self, image, reader, line_reader=None):
        if self.finished_panel:
            self.finished_panel = self.panel(image)
            if self.finished_panel:
                return True, None
        if not self.pending:
            return False, None
        if self.panel(image):
            self.panel_image = image
            result = self.read(image, reader, line_reader)
            if result:
                if self.candidate and all(result[k] == self.candidate[0][k]
                                          for k in ("value", "cost", "profit")):
                    row = self.save(result, image, "two_frames")
                    self.finished_panel = True
                    return True, row
                self.candidate = result, image
            return True, None
        if self.candidate:
            return False, self.save(*self.candidate, "single_frame")
        if self.panel_image is not None:
            return False, self.save(dict(value=None, cost=None, profit=None), self.panel_image, "unreadable")
        return False, None

    def clear(self):
        self.pending = self.bid_image = self.candidate = self.panel_image = None
