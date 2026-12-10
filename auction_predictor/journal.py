"""Bound the public text journal by matches, including legacy single-file logs."""
import json
import os
import re
import shutil
import sqlite3
import stat
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile


def remove_legacy_frames(folder):
    frames = folder / "frames"
    def linked(path):
        return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0)
                                         & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    if not frames.is_dir() or linked(folder) or linked(frames):
        return
    for p in frames.iterdir():
        if re.fullmatch(r"[0-9]{16,20}\.jpg", p.name) and p.is_file() and not linked(p):
            p.unlink(missing_ok=True)
    if not any(frames.iterdir()):
        frames.rmdir()


class RoundJournal:
    limit = 50

    def __init__(self, folder):
        self.path = Path(folder) / "events.jsonl"
        self.games = deque()
        self.last_round = None
        self.scene = None
        self.match = None
        self.sample_db = self.path.with_name("场次样本.sqlite")
        if self.path.exists():
            self.migrate()
        remove_legacy_frames(self.path.parent)
        self.trim_samples()

    def assign(self, event):
        scene, rd = event.get("scene"), event.get("round")
        if scene in ("lobby", "reset"):
            if self.match is None:
                return None
            match, self.match = self.match, None
            self.last_round, self.scene = None, scene
            return match
        if scene not in ("board", "drawer", "detail", "catalog", "settlement"):
            return None
        if self.scene == "settlement" and scene != "settlement" and rd == 5:
            return None  # The final screen may flash again after settlement.
        new = (self.match is None or (event.get("match") and event["match"] != self.match)
               or (self.scene == "settlement" and scene != "settlement")
               or (rd == 1 and self.last_round not in (None, 1)))
        if new:
            self.match = str(event.get("match") or event["captured"])
        self.scene = scene
        self.last_round = rd or self.last_round
        return self.match

    def write_event(self, out, event):
        match = self.assign(event)
        if match is None:
            return False
        new = not self.games or self.games[-1]["match"] != match
        if new:
            self.games.append(dict(match=match, start=out.tell(), ids=set(), pair=None))
        row = self.games[-1]
        if event.get("sample_id"):
            row["ids"].add(event["sample_id"])
        if event.get("scene") == "settlement" and event.get("result"):
            row["pair"] = (event.get("venue"), *event["result"])
        event = dict(event, match=match)
        event.pop("image", None)
        out.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf8"))
        return new

    def compact(self, source):
        kept = list(self.games)[-self.limit:]
        start = kept[0]["start"] if kept else 0
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as out:
            target = Path(out.name)
        try:
            with source.open("rb") as inp, target.open("wb") as out:
                inp.seek(start)
                shutil.copyfileobj(inp, out)
            os.replace(target, self.path)
        finally:
            target.unlink(missing_ok=True)
        for game in kept:
            game["start"] -= start
        self.games = deque(kept)

    def migrate(self):
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as out:
            temp = Path(out.name)
        try:
            with self.path.open("rb") as inp, temp.open("wb") as out:
                for line in inp:
                    try:
                        e = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue  # A legacy process may have stopped during a write.
                    if isinstance(e, dict) and isinstance(e.get("captured"), (int, float)):
                        self.write_event(out, e)
            self.compact(temp)
        finally:
            temp.unlink(missing_ok=True)

    def trim_samples(self):
        if not self.sample_db.is_file():
            return
        db = sqlite3.connect(self.sample_db)
        try:
            with db:
                pairs = {g["pair"] for g in self.games if g["pair"]}
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='samples'").fetchone():
                    old = db.execute("SELECT rowid,venue,value,cost FROM samples ORDER BY rowid DESC").fetchall()
                    seen = set()
                    discard = []
                    for n, (rowid, venue, val, cost) in enumerate(old):
                        pair = (venue, val, cost)
                        if (self.games and (pair not in pairs or pair in seen)) or n >= self.limit and not self.games:
                            discard.append((rowid,))
                        seen.add(pair)
                    db.executemany("DELETE FROM samples WHERE rowid=?", discard)
                if not db.execute("SELECT 1 FROM sqlite_master WHERE name='game_results'").fetchone():
                    return
                rows = db.execute("SELECT game,venue,value,cost FROM game_results ORDER BY rowid DESC").fetchall()
                keep = {key for g in self.games for key in g["ids"]}
                legacy_pairs = {g["pair"] for g in self.games if not g["ids"] and g["pair"]}
                for key, venue, value, cost in rows:
                    pair = (venue, value, cost)
                    if pair in legacy_pairs:
                        keep.add(key)
                        legacy_pairs.remove(pair)
                if not self.games:  # an installation with samples but no journal
                    keep = {row[0] for row in rows[:self.limit]}
                db.executemany("DELETE FROM game_results WHERE game=?",
                               [(row[0],) for row in rows if row[0] not in keep])
        finally:
            db.close()

    def append(self, event):
        with self.path.open("ab") as out:
            new = self.write_event(out, event)
        if len(self.games) > self.limit:
            self.compact(self.path)
            self.trim_samples()
