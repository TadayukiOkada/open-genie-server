"""Persistent prefix identity and recovery from interrupted saves."""

import dataclasses
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from genie_server import prefix_cache, slots
from genie_server.config import load_config
from genie_server.prefix_cache import PrefixCache


def _bundle(parent):
    model = parent / "chatml"
    model.mkdir(parents=True)
    (model / "part.bin").write_bytes(b"weights")
    (model / "tokenizer.json").write_bytes(b"{}")
    (model / "backend.json").write_text('{"devices":[{"device_id":0}]}')
    dialog = {
        "context": {"size": 4096},
        "tokenizer": {"path": "tokenizer.json"},
        "engine": {"model": {"binary": {"ctx-bins": ["part.bin"]}},
                   "backend": {"extensions": "backend.json"}},
    }
    (model / "genie_config.json").write_text(json.dumps({"dialog": dialog}))
    return model


def _load(client, model, config_file="genie_config.json"):
    response = client.post("/v1/models/switch", json={
        "model_dir": str(model), "config_file": config_file})
    assert response.status_code == 200, response.text


def _warm(client, expected="cached"):
    result = client.post("/v1/prefix/warmup", json={"system_prompt": "Be brief."})
    assert result.status_code == 200, result.text
    assert result.json()["status"] == expected
    return result.json()["key"]


def test_listing_allows_other_requests_and_keeps_initial_slot_metadata(
        client, state, tmp_path, monkeypatch):
    slot, = state.manager.slots
    slot.sdk_prefix_cache = {"prefix_boundary": "end", "max_entries": 3}
    model = _bundle(tmp_path)
    started, release = threading.Event(), threading.Event()
    scan = state.prefix_cache.list_entries

    def paused_scan(namespaces):
        started.set()
        assert release.wait(5), "cache scan blocked the event loop"
        return scan(namespaces)

    # A shared TestClient context puts both requests on the same event loop.
    with client, ThreadPoolExecutor(1) as pool:
        key = _warm(client)
        before = client.get("/v1/prefix/cache").json()
        assert before["entries"][0]["key"] == key and before["entries"][0]["reachable"]
        assert before["sdk"] == [{"slot": slot.name, **slot.sdk_prefix_cache}]
        monkeypatch.setattr(state.prefix_cache, "list_entries", paused_scan)
        pending = pool.submit(client.get, "/v1/prefix/cache")
        try:
            assert started.wait(2)
            assert client.get("/health").status_code == 200
            _load(client, model)
            assert not pending.done()
        finally:
            release.set()
        assert pending.result(3).json() == before
        after = client.get("/v1/prefix/cache").json()
        assert not after["entries"][0]["reachable"] and after["sdk"] == []


def test_listing_during_model_adoption_uses_one_complete_view(
        client, state, tmp_path, monkeypatch):
    slot, = state.manager.slots
    slot.sdk_prefix_cache = {"prefix_boundary": "end", "max_entries": 3}
    model = _bundle(tmp_path)
    updating, resume = threading.Event(), threading.Event()
    assign = slots.Slot.__setattr__

    def pause_during_adopt(current, name, value):
        if current is slot and name == "cache_fingerprint":
            updating.set()
            assert resume.wait(5)
        assign(current, name, value)

    with client, ThreadPoolExecutor(1) as pool:
        key = _warm(client)
        before = client.get("/v1/prefix/cache").json()
        assert before["entries"][0]["key"] == key and before["entries"][0]["reachable"]
        assert before["sdk"] == [{"slot": slot.name, **slot.sdk_prefix_cache}]
        monkeypatch.setattr(slots.Slot, "__setattr__", pause_during_adopt)
        switch = pool.submit(_load, client, model)
        try:
            assert updating.wait(3)
            assert client.get("/v1/prefix/cache").json() == before
            assert not switch.done()
        finally:
            resume.set()
        switch.result(3)
        after = client.get("/v1/prefix/cache").json()
        assert not after["entries"][0]["reachable"] and after["sdk"] == []


def test_same_name_bundles_cannot_restore_each_others_state(tmp_path, client, state):
    a, b = _bundle(tmp_path / "a"), _bundle(tmp_path / "b")
    _load(client, a)
    old = _warm(client)
    _load(client, b)
    response = client.post("/v1/chat/completions", json={"messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "go"}]})
    assert response.status_code == 200
    assert "Be brief." in state.lib.queries[-1]
    new = _warm(client)
    assert old != new
    entries = client.get("/v1/prefix/cache").json()["entries"]
    assert {e["key"]: e["reachable"] for e in entries} == {old: False, new: True}
    assert all(str(tmp_path) not in e["namespace"] for e in entries)
    _load(client, a)
    assert _warm(client, "already_cached") == old


def test_identity_uses_config_path_content_backend_and_runtime(tmp_path, client, state):
    model = _bundle(tmp_path)
    _load(client, model)
    keys = [_warm(client)]
    alt = model / "second.json"
    alt.write_bytes((model / "genie_config.json").read_bytes())
    _load(client, model, alt.name)
    keys.append(_warm(client))
    alt.write_text(alt.read_text().replace("4096", "2048"))
    _load(client, model, alt.name)
    keys.append(_warm(client))
    backend = model / "backend.json"
    backend.touch()
    _load(client, model, alt.name)
    assert _warm(client, "already_cached") == keys[-1]
    backend.write_text(backend.read_text().replace(":0", ":1"))
    _load(client, model, alt.name)
    keys.append(_warm(client))
    state.lib.api_minor += 1
    for release in ("", "2.52.0", "2.53.0"):
        state.manager.config = dataclasses.replace(state.manager.config, qairt_version=release)
        _load(client, model, alt.name)
        keys.append(_warm(client))
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("asset", ["part.bin", "tokenizer.json"])
def test_asset_metadata_is_sampled_only_at_load(tmp_path, client, monkeypatch, asset):
    model = _bundle(tmp_path)
    real_digest = slots._file_digest

    def small_files_only(path):
        assert path.name == "backend.json"
        return real_digest(path)

    monkeypatch.setattr(slots, "_file_digest", small_files_only)
    _load(client, model)
    key = _warm(client)
    path = model / asset
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert _warm(client, "already_cached") == key
    _load(client, model)
    assert _warm(client) != key


def test_pinned_backend_identity_ignores_generated_path(tmp_path, state):
    model = _bundle(tmp_path)

    def fingerprint(cache_dir, device):
        config, _ = slots.load_dialog_config(model, device, "chat", tmp_path / cache_dir)
        return slots._bundle_fingerprint(model, "genie_config.json", config,
                                         state.config, state.lib.api_version())

    assert fingerprint("a", 0) == fingerprint("b", 0)
    assert fingerprint("a", 0) != fingerprint("a", 1)


def test_optional_file_hash_detects_same_size_and_mtime(tmp_path, client, state):
    model = _bundle(tmp_path)
    state.manager.config = dataclasses.replace(state.manager.config, prefix_cache_hash_files=True)
    _load(client, model)
    key = _warm(client)
    path = model / "part.bin"
    st = path.stat()
    path.write_bytes(b"changed")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    _load(client, model)
    assert _warm(client) != key


def test_file_hash_setting_requires_a_boolean(tmp_path):
    config = tmp_path / "env.json"
    raw = {"TEXT_SLOTS": [{"model_root": str(tmp_path)}]}
    config.write_text(json.dumps(raw))
    assert load_config(str(config)).prefix_cache_hash_files is False
    config.write_text(json.dumps(dict(raw, PREFIX_CACHE_HASH_FILES=True)))
    assert load_config(str(config)).prefix_cache_hash_files is True
    config.write_text(json.dumps(dict(raw, PREFIX_CACHE_HASH_FILES="false")))
    with pytest.raises(ValueError, match="PREFIX_CACHE_HASH_FILES"):
        load_config(str(config))


@pytest.mark.skipif(prefix_cache.fcntl is None, reason="requires flock")
def test_startup_reclaims_only_interrupted_saves(tmp_path):
    root = tmp_path / "prefix"
    cache = PrefixCache(root)
    published = Path(cache._path(cache.key("saved")))
    published.write_bytes(b"published")
    other = root / ".prefix-save-unmarked"
    other.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / prefix_cache._OWNER).touch()
    (root / ".prefix-save-link").symlink_to(outside, target_is_directory=True)
    (root / ".prefix-save-marker").mkdir()
    (root / ".prefix-save-marker" / prefix_cache._OWNER).symlink_to(outside / prefix_cache._OWNER)

    # Die in the SDK save, bypassing Python's finally and atexit handlers.
    script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from genie_server.prefix_cache import PrefixCache

class Interrupted:
    def save_state(self, handle, path):
        Path(path).mkdir()
        (Path(path) / 'partial').write_bytes(b'partial')
        os._exit(42)

cache = PrefixCache(sys.argv[2])
cache.save(Interrupted(), None, cache.key('unfinished'))
"""
    src = Path(prefix_cache.__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-B", "-c", script, str(src), str(root)],
                            timeout=10)
    assert result.returncode == 42
    partial, = root.glob(".prefix-save-*/*/partial")
    with prefix_cache._staging_directory(root) as live:
        (live / "active").touch()
        PrefixCache(root)
        assert (live / "active").exists()
        assert not partial.parent.parent.exists()
    assert published.read_bytes() == b"published"
    assert other.is_dir() and (outside / prefix_cache._OWNER).is_file()
    assert (root / ".prefix-save-link").is_symlink()
    assert (root / ".prefix-save-marker").is_dir()


def test_no_lock_support_preserves_staging_and_allows_save(tmp_path, monkeypatch):
    monkeypatch.setattr(prefix_cache, "fcntl", None)
    orphan = tmp_path / ".prefix-save-unknown"
    orphan.mkdir()
    (orphan / prefix_cache._OWNER).touch()
    cache = PrefixCache(tmp_path)
    assert orphan.is_dir()

    class Writer:
        def save_state(self, handle, path):
            Path(path).write_bytes(b"saved")
            return 0

    assert cache.save(Writer(), None, cache.key("prompt"))
    assert cache.exists(cache.key("prompt"))
