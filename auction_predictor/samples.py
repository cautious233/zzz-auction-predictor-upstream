import sqlite3
import uuid
from contextlib import closing


class GameSamples:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS game_results(
                game TEXT PRIMARY KEY, venue TEXT, lo INTEGER, hi INTEGER,
                value INTEGER, cost INTEGER, status TEXT)""")
        self.clear()

    def clear(self):
        self.game = None
        self.candidate = None
        self.since = None
        self.reads = 0
        self.stable = False
        self.last_round = None

    def finish(self):
        if self.game and self.stable:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("UPDATE game_results SET status='confirmed' WHERE game=?", (self.game,))
        self.clear()

    def observe(self, frame, venue, bounds, now):
        if frame.scene == "lobby" or (frame.round_no == 1 and self.last_round not in (None, 1)):
            self.finish()
        if frame.scene == "board" and frame.bounds:
            if self.game is None:
                self.game = uuid.uuid4().hex
            self.last_round = frame.round_no or self.last_round
        if frame.scene != "settlement" or not self.game:
            return
        if not frame.result:
            self.since = None
            self.reads = 0
            return
        if frame.result != self.candidate:
            self.candidate = frame.result
            self.since, self.reads, self.stable = now, 0, False
            lo, hi = bounds if bounds and self.last_round == 5 else (None, None)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("""INSERT OR REPLACE INTO game_results
                    VALUES(?,?,?,?,?,?,'pending')""",
                           (self.game, venue, lo, hi, *frame.result))
                db.execute("""DELETE FROM game_results WHERE rowid IN (
                    SELECT rowid FROM game_results ORDER BY rowid DESC LIMIT -1 OFFSET 50)""")
        if self.since is None:
            self.since = now
        self.reads += 1
        if self.reads >= 3 and now - self.since >= 1.5:
            self.stable = True

    def confirmed_values(self, venue):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT value FROM game_results
                WHERE status='confirmed' AND venue=? AND value>0
                ORDER BY rowid DESC LIMIT 50""", (venue,)).fetchall()
        return [row[0] for row in rows]

    def fractions(self, venue):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT lo,hi,value FROM game_results
                WHERE status='confirmed' AND venue=? AND hi>lo
                ORDER BY rowid DESC LIMIT 100""", (venue,)).fetchall()
        return [(value - lo) / (hi - lo) for lo, hi, value in rows]
