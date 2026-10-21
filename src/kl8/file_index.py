"""Incremental JSON metadata reads; unchanged history is never reparsed."""
import json
import threading


class JsonFileIndex:
    def __init__(self):
        self._lock = threading.Lock()
        self._entries = {}

    def read(self, directory, pattern, project):
        # Serialize cold builds: concurrent readers must not each parse the
        # entire archive. Entries are compact projections, not full snapshots.
        with self._lock:
            current, rows = {}, []
            for path in sorted(directory.glob(pattern)):
                try:
                    stat = path.stat()
                    signature = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
                    cached = self._entries.get(path)
                    if cached is not None and cached[0] == signature:
                        row = cached[1]
                    else:
                        data = json.loads(path.read_text(encoding='utf-8'))
                        row = project(path, data) if isinstance(data, dict) else None
                    current[path] = (signature, row)
                    if row is not None:
                        rows.append(row)
                except (OSError, ValueError, TypeError):
                    continue
            # Deleted files and old directories cannot accumulate in memory.
            self._entries = current
            return rows
