"""The request's seed has to drive the request that sends it.

SeedingLib models what the SDK does with a seed (read from its 2.49 to 2.53
sources and measured on 2.53.0): setting one only stores it, GenieDialog_reset
seeds the random generator with it, GenieDialog_save writes the generator next
to the KV, and GenieDialog_restore loads it back if the file is there.
"""

import logging
from pathlib import Path

import pytest

from genie_server import prefix_cache as prefix_cache_mod

SYSTEM = "You are a test."
RNG = "sampler.primary.rng"


class SeedingLib:
    def __init__(self, lib, monkeypatch):
        self.stored = self.generator = "bundle"
        self.sampled_with: list[str] = []
        apply, query, reset = lib.apply_sampler_params, lib.query, lib.reset

        def apply_sampler_params(handle, params):
            self.stored = params.get("seed", self.stored)
            return apply(handle, params)

        def reset_dialog(handle):
            self.generator = self.stored
            return reset(handle)

        def run_query(handle, *args):
            self.sampled_with.append(self.generator)
            return query(handle, *args)

        def save_state(handle, path):
            Path(path).mkdir()
            (Path(path) / "kv-cache.primary.qnn-htp").write_bytes(b"kv")
            (Path(path) / RNG).write_text(self.generator)
            return 0

        def restore_state(handle, path):
            if not (Path(path) / "kv-cache.primary.qnn-htp").is_file():
                return -1
            if (Path(path) / RNG).exists():
                self.generator = (Path(path) / RNG).read_text()
            return 0

        for name, fn in (("apply_sampler_params", apply_sampler_params), ("reset", reset_dialog),
                         ("query", run_query), ("save_state", save_state),
                         ("restore_state", restore_state)):
            monkeypatch.setattr(lib, name, fn)


@pytest.fixture
def sdk(state, monkeypatch):
    return SeedingLib(state.lib, monkeypatch)


def _seeds_used(client, sdk, seeds, **extra) -> list[str]:
    del sdk.sampled_with[:]
    for seed in seeds:
        body = {"messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": "hi"}], "temperature": 0.7, **extra}
        if seed is not None:
            body["seed"] = seed
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
    return list(sdk.sampled_with)


def _warm(client) -> None:
    response = client.post("/v1/prefix/warmup", json={"system_prompt": SYSTEM})
    assert response.status_code == 200 and response.json()["status"] == "cached", response.text


def _entry(state) -> Path:
    return next(Path(state.config.prefix_cache_dir).glob("prefix_*.geniestate"))


@pytest.mark.parametrize("api_minor, extra", [
    (21, {}), (22, {}), (22, {"logprobs": True, "top_logprobs": 2})])
def test_seed_drives_the_request_that_sends_it(client, state, sdk, api_minor, extra):
    state.lib.api_minor = api_minor
    assert _seeds_used(client, sdk, [5, 6, 5], **extra) == ["5", "6", "5"]


def test_unseeded_requests_differ(client, sdk):
    used = _seeds_used(client, sdk, [7, None, None, None])
    assert used[0] == "7" and "7" not in used[1:] and len(set(used[1:])) > 1


def test_seed_holds_on_a_prefix_cache_hit(client, state, sdk):
    _seeds_used(client, sdk, [9])
    _warm(client)
    assert not (_entry(state) / RNG).exists()
    assert _seeds_used(client, sdk, [5, 6, 5]) == ["5", "6", "5"]
    unseeded = _seeds_used(client, sdk, [None] * 4)
    assert len(set(unseeded)) > 1


def test_an_entry_saved_with_the_generator_is_cleaned_on_its_first_hit(client, state, sdk):
    """Entries saved by 1.11.0 or older still hold the file."""
    _warm(client)
    (_entry(state) / RNG).write_text("old")
    assert _seeds_used(client, sdk, [5, 6]) == ["5", "6"]
    assert not (_entry(state) / RNG).exists()


def test_a_generator_that_cannot_be_removed_is_reported(client, state, sdk, monkeypatch, caplog):
    _warm(client)
    (_entry(state) / RNG).write_text("old")

    def refuse(self, missing_ok=False):
        raise PermissionError("read-only")
    monkeypatch.setattr(prefix_cache_mod.Path, "unlink", refuse)
    with caplog.at_level(logging.WARNING, logger="genie_server.prefix_cache"):
        assert _seeds_used(client, sdk, [5]) == ["old"]
    assert "ignore the request's seed" in caplog.text
