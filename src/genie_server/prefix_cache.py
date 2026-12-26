"""On-disk KV-cache snapshots for system-prompt prefixes.

Warmup: reset -> query(prefix, SENTENCE_BEGIN, cb) -> save
MISS: reset -> query(full, SENTENCE_COMPLETE, cb)
HIT:  reset -> restore -> query(remaining, SENTENCE_END, cb)
"""

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # No advisory locks, so leave abandoned saves alone.
    fcntl = None

logger = logging.getLogger(__name__)

# What key() produces. Anything else is refused before it reaches a path.
KEY_RE = re.compile(r"[0-9a-f]{16}")
_STAGING_PREFIX = ".prefix-save-"
_OWNER = ".ogs-prefix-save-v1"


@contextlib.contextmanager
def _lock_directory(path: Path):
    """Hold the same directory open and exclusively locked through removal."""
    fd = None
    locked = False
    try:
        if fcntl is not None:
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except (BlockingIOError, FileNotFoundError, NotADirectoryError):
                pass
            except OSError as exc:
                logger.warning("Cannot lock prefix staging directory %s: %s", path, exc)
        yield locked
    finally:
        if fd is not None:
            os.close(fd)


@contextlib.contextmanager
def _staging_directory(root: Path):
    # Publish ownership only after locking. A server starting concurrently
    # may see the new directory before we get the lock.
    with contextlib.ExitStack() as stack:
        tmp = tempfile.TemporaryDirectory(dir=root, prefix=_STAGING_PREFIX)
        path = Path(tmp.name)
        locked = stack.enter_context(_lock_directory(path))
        stack.enter_context(tmp)
        if locked:
            (path / _OWNER).touch(exist_ok=False)
        yield path


def _drop_sampler_state(entry: Path) -> None:
    """Removes the sampler's random generator from a saved dialog. A restore
    would load it back over the seed the request just set, so every hit on the
    entry would sample the same tokens, with any seed or none. The SDK's
    restore treats the file as optional: without it, the generator stays as
    the reset before the restore seeded it (and the Genie log has an error
    line for the missing file)."""
    if not entry.is_dir():
        return
    for path in entry.glob("sampler.*.rng"):
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Prefix cache: could not remove {path.name}: {e}. Hits on "
                           "this entry ignore the request's seed.")


def _remove_abandoned_saves(root: Path) -> None:
    for path in root.glob(_STAGING_PREFIX + "*"):
        marker = path / _OWNER
        if path.is_symlink() or not marker.is_file() or marker.is_symlink():
            continue
        with _lock_directory(path) as locked:
            if locked and marker.is_file() and not marker.is_symlink():
                try:
                    shutil.rmtree(path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning("Cannot remove abandoned prefix save %s: %s", path, exc)


class CacheBusyError(RuntimeError):
    """A save or restore is using the entry requested for deletion."""


class PrefixCache:
    def __init__(self, cache_dir: str) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        _remove_abandoned_saves(self._dir)
        # Count active saves and restores. Both deletion endpoints check
        # this under the same lock that protects removal of the entry.
        self._lock = threading.Lock()
        self._in_use: dict[str, int] = {}
        logger.info(f"PrefixCache: {self._dir}")

    def key(self, text: str, namespace: str = "") -> str:
        """namespace must encode whatever changes the KV-cache's meaning for
        a given prompt text — slot + active model id + LoRA adapter, at
        minimum. Without this, restoring a cache saved under one slot/model/
        LoRA into a dialog now running a different one would silently feed
        garbage KV state into generation. Since the key is content-addressed,
        switching slot/model/LoRA just changes the hash — old entries are
        never touched, they simply become unreachable (and can still be
        listed/deleted via the /v1/prefix/cache endpoints, which are
        namespace-agnostic)."""
        return hashlib.sha256(f"{namespace}\x1f{text}".encode("utf-8")).hexdigest()[:16]

    def _path(self, key: str) -> str:
        if not KEY_RE.fullmatch(key):
            raise ValueError(f"not a prefix cache key: {key!r} "
                             "(16 lowercase hex digits)")
        return str(self._dir / f"prefix_{key}.geniestate")

    def _meta_path(self, key: str) -> Path:
        """A small sidecar naming the namespace the entry was saved under.
        The key is a hash, so without it nobody can tell which entries a
        model or LoRA change has made unreachable."""
        return Path(self._path(key)).with_suffix(".json")

    def namespace_of(self, key: str) -> str | None:
        """The namespace recorded at save time; None for an entry saved
        before this was recorded, or whose record is unreadable."""
        try:
            ns = json.loads(self._meta_path(key).read_text()).get("namespace")
        except (OSError, ValueError, AttributeError):
            return None
        return ns if isinstance(ns, str) else None

    @contextlib.contextmanager
    def _using(self, key: str):
        with self._lock:
            self._in_use[key] = self._in_use.get(key, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                if self._in_use[key] > 1:
                    self._in_use[key] -= 1
                else:
                    del self._in_use[key]

    def _record_namespace(self, key: str, namespace: str) -> None:
        try:
            self._meta_path(key).write_text(json.dumps(
                {"namespace": namespace, "saved": int(time.time())}))
        except OSError as e:
            # The entry itself is fine; it just lists as unknown.
            logger.warning(f"Prefix cache: could not record the "
                           f"namespace of key={key}: {e}")

    def note_namespace(self, key: str, namespace: str) -> None:
        """Records the namespace of an entry saved before namespaces were,
        once a slot reaches it. The key hashes the namespace, so a key a slot
        computed from its current namespace and found on disk can only
        belong to that namespace. Without this an upgraded cache would list
        every old entry as unknown forever, and only scope=all could clear
        them."""
        if self.exists(key) and self.namespace_of(key) is None:
            self._record_namespace(key, namespace)

    def exists(self, key: str) -> bool:
        return Path(self._path(key)).exists()

    def save(self, lib, handle, key: str, namespace: str | None = None, *,
             timings: dict[str, float] | None = None) -> bool:
        # The SDK may write a file or a directory, even on failure. Keep
        # both out of lookups and listings until the entire save succeeds.
        target = Path(self._path(key))
        with self._using(key), _staging_directory(self._dir) as tmp:
            staged = tmp / target.name
            t0 = time.perf_counter()
            ret = lib.save_state(handle, str(staged))
            if timings is not None:
                timings["save_state_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            if ret != 0 or not staged.exists():
                logger.warning(f"GenieDialog_save failed: {ret}  key={key}")
                return False
            _drop_sampler_state(staged)
            size = (sum(f.stat().st_size for f in staged.rglob("*") if f.is_file())
                    if staged.is_dir() else staged.stat().st_size)
            if not size:
                logger.warning(f"GenieDialog_save produced an empty entry  key={key}")
                return False
            staged.rename(target)
            if namespace is not None:
                self._record_namespace(key, namespace)
        logger.info(f"Prefix cache SAVED  key={key}  size={size} B")
        return True

    def restore(self, lib, handle, key: str, *,
                timings: dict[str, float] | None = None) -> bool:
        """Only time the blocking SDK call. The caller owns the slot lock
        and the timings, even when multiple slots share this cache."""
        path = self._path(key)
        with self._using(key):
            _drop_sampler_state(Path(path))  # an entry saved by 1.11.0 or older
            t0 = time.perf_counter()
            ret = lib.restore_state(handle, path)
            elapsed = (time.perf_counter() - t0) * 1000
            if timings is not None:
                timings["restore_state_ms"] = round(elapsed, 3)
        if ret == 0:
            logger.info(f"Prefix cache HIT    key={key}  restore={elapsed:.1f}ms")
            return True
        logger.warning(f"GenieDialog_restore failed: {ret}  key={key}")
        return False

    def delete(self, key: str) -> bool:
        with self._lock:
            if key in self._in_use:
                raise CacheBusyError(f"Prefix cache key is in use: {key}")
            return self._delete_locked(key)

    def _delete_locked(self, key: str) -> bool:
        p = Path(self._path(key))
        self._meta_path(key).unlink(missing_ok=True)
        if p.is_dir():
            try:
                shutil.rmtree(p)
            except FileNotFoundError:
                pass  # a concurrent delete got there first; it finishes
            logger.info(f"Prefix cache DELETED key={key} (dir)")
            return True
        if p.is_file():
            p.unlink(missing_ok=True)
            logger.info(f"Prefix cache DELETED key={key} (file)")
            return True
        return False

    def list_entries(self, current_namespaces: set[str] | None = None) -> list:
        """Every entry, with the namespace it was saved under and, given the
        slots' current namespaces, whether any slot can still reach it
        (None when the namespace was not recorded)."""
        entries = []
        for p in sorted(self._dir.glob("prefix_*.geniestate")):
            key = p.name.removeprefix("prefix_").removesuffix(".geniestate")
            if not KEY_RE.fullmatch(key):
                continue
            try:
                st = p.stat()
                is_dir = stat.S_ISDIR(st.st_mode)
                size = (sum(f.stat().st_size for f in p.rglob("*")
                            if f.is_file())
                        if is_dir else st.st_size)
            except FileNotFoundError:
                continue  # deleted by a concurrent call while we listed
            ns = self.namespace_of(key)
            entries.append({
                "key": key,
                "path": str(p),
                "kind": "directory" if is_dir else "file",
                "size_bytes": size,
                "mtime": int(st.st_mtime),
                "namespace": ns,
                "reachable": (None if ns is None or current_namespaces is None
                              else ns in current_namespaces),
            })
        return entries

    def prune(self, current_namespaces: set[str], *,
              include_unknown: bool = False) -> dict:
        """Deletes the entries no slot can reach: saved under a namespace no
        slot has now. An entry whose namespace was not recorded is kept
        unless include_unknown, since it may well be reachable. Nothing is
        ever deleted on its own -- the cache fills only on an explicit
        warmup, and it empties only on an explicit call like this one, so a
        TTFT measurement never changes behind the caller's back.

        An entry a save or restore is working on right now is kept and
        listed in kept_in_use. A namespace record left without its entry
        (the entry removed by hand) is swept too."""
        deleted: list[str] = []
        unknown: list[str] = []
        in_use: list[str] = []
        freed = 0
        for e in self.list_entries(current_namespaces):
            if e["reachable"] is None and not include_unknown:
                unknown.append(e["key"])
            elif not e["reachable"]:
                with self._lock:
                    if e["key"] in self._in_use:
                        in_use.append(e["key"])
                    elif self._delete_locked(e["key"]):
                        deleted.append(e["key"])
                        freed += max(e["size_bytes"], 0)
        for meta in self._dir.glob("prefix_*.json"):
            key = meta.name.removeprefix("prefix_").removesuffix(".json")
            if not KEY_RE.fullmatch(key):
                continue
            with self._lock:
                if key not in self._in_use and not self.exists(key):
                    meta.unlink(missing_ok=True)
                    logger.info(f"Prefix cache: removed the namespace record "
                                f"of missing entry key={key}")
        if include_unknown:
            # scope=all also reports saves still in their staging directory.
            with self._lock:
                in_use.extend(k for k in self._in_use
                              if k not in in_use and not self.exists(k))
        return {"deleted": deleted, "freed_bytes": freed,
                "kept_unknown": unknown, "kept_in_use": in_use}
