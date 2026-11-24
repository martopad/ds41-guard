"""Turn logging: JSONL metadata for every turn, gzip captures for intervened turns."""
import gzip
import itertools
import json
import os
import threading
import time

_lock = threading.Lock()
_seq = itertools.count()


class TurnLog:
    def __init__(self, cfg):
        self.dir = cfg["log_dir"]
        self.retention = cfg["log_retention_days"] * 86400
        self.max_capture = cfg["log_max_capture_mb"] * 1024 * 1024
        os.makedirs(os.path.join(self.dir, "captures"), exist_ok=True)
        self._last_prune = 0

    def turn(self, record, request=None, response=None):
        day = time.strftime("%Y%m%d", time.gmtime())
        line = json.dumps(record, ensure_ascii=False)
        with _lock:
            with open(os.path.join(self.dir, f"turns-{day}.jsonl"), "a") as f:
                f.write(line + "\n")
        if request is not None:
            # a sequence number keeps names unique for id-less turns in the same second
            name = (f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{next(_seq):06d}-"
                    f"{record.get('id') or 'noid'}.json.gz")
            with gzip.open(os.path.join(self.dir, "captures", name), "wt") as f:
                json.dump({"record": record, "request": request, "response": response}, f, ensure_ascii=False)
        with _lock:
            self._prune()

    @staticmethod
    def _remove(p):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass

    def _prune(self):
        """Age-prune logs and captures, then cap the captures' total size. Runs under
        the lock; files that vanished meanwhile are ignored."""
        now = time.time()
        if now - self._last_prune < 3600:
            return
        self._last_prune = now
        files = []
        for sub in ("", "captures"):
            d = os.path.join(self.dir, sub)
            for n in os.listdir(d):
                p = os.path.join(d, n)
                try:
                    st = os.stat(p)
                except FileNotFoundError:
                    continue
                if not os.path.isfile(p):
                    continue
                if now - st.st_mtime > self.retention:
                    self._remove(p)
                elif sub == "captures":
                    files.append((st.st_mtime, st.st_size, p))
        total = sum(s for _, s, _ in files)
        for _, size, p in sorted(files):
            if total <= self.max_capture:
                break
            self._remove(p)
            total -= size
