import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from auction_predictor.journal import RoundJournal
from auction_predictor.samples import GameSamples


class RoundJournalTests(unittest.TestCase):
    @staticmethod
    def events(i):
        stamp = i * 10
        return [
            dict(scene="board", round=1, captured=stamp, image="frames/old.jpg"),
            dict(scene="board", round=5, captured=stamp+1),
            dict(scene="settlement", round=5, captured=stamp+2, result=[i, 200], venue="新贵场"),
            dict(scene="board", round=5, captured=stamp+3),
            dict(scene="lobby", captured=stamp+4),
            dict(scene="lobby", captured=stamp+5),
        ]

    def test_upgrade_rotation_restart_and_owned_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "events.jsonl"
            frames = root / "frames"
            frames.mkdir()
            owned = frames / "1796832600000000000.jpg"
            owned.write_bytes(b"old")
            other = frames / "my-screenshot.jpg"
            other.write_bytes(b"private")
            path.write_text("".join(json.dumps(e) + "\n" for i in range(51)
                                    for e in self.events(i)) + "{partial", encoding="utf8")
            sample_path = root / "场次样本.sqlite"
            GameSamples(sample_path)
            with closing(sqlite3.connect(sample_path)) as db, db:
                db.executemany("INSERT INTO game_results VALUES(?, '新贵场', 1, 100, ?, 200, 'confirmed')",
                               [(str(i), i) for i in range(51)])
            journal = RoundJournal(root)
            self.assertFalse(owned.exists())
            self.assertEqual(other.read_bytes(), b"private")
            self.assertEqual(len(journal.games), 50)
            for e in self.events(51):
                journal.append(e)
            contents = path.read_bytes()
            rows = [json.loads(line) for line in contents.splitlines()]
            self.assertEqual(len(rows), 50*4)
            self.assertEqual(rows[0]["captured"], 20)
            self.assertFalse(any("image" in row for row in rows))
            RoundJournal(root)
            self.assertEqual(contents, path.read_bytes())
            with closing(sqlite3.connect(sample_path)) as db:
                self.assertEqual(db.execute("SELECT MIN(value) FROM game_results").fetchone()[0], 2)

    def test_round_rollback_and_manual_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            j = RoundJournal(folder)
            for i, (scene, rd) in enumerate([("board",1),("board",2),("board",1),
                                              ("drawer",1),("reset",None),("board",1)]):
                j.append(dict(captured=i, scene=scene, round=rd))
            self.assertEqual(len(j.games), 3)
            restarted = RoundJournal(folder)
            restarted.append(dict(captured=10, scene="board", round=2))
            self.assertEqual(len(restarted.games), 3)
