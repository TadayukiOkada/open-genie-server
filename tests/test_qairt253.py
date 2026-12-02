"""QAIRT 2.53.0: the release comes from the SDK path (libGenie reports the
same Genie API 1.22.0 as 2.52.0), and it decides how the SDK prefix cache is
set up for bundles with BOS or linear attention."""

import json
import logging
from types import SimpleNamespace

import pytest

from genie_server import config as config_mod
from genie_server import slots
from genie_server.config import ServerConfig, parse_qairt_release, qairt_release_of


def _lib():
    return SimpleNamespace(has_sdk_prefix_cache=True)


def _sdk(sdk_root="/x", **kw) -> ServerConfig:
    return ServerConfig(sdk_root=sdk_root, prefix_cache_backend="sdk", **kw)


LINEAR = {"engine": {"model": {"linear-attention": {"conv": 4}}}}


@pytest.mark.parametrize("text,release", [
    ("2.53.0", (2, 53, 0)), ("2.53.0.261127", (2, 53, 0)), (" 2.52.0 ", (2, 52, 0)),
    ("v2.53.0", None), ("2.53", None), ("", None)])
def test_parse_qairt_release(text, release):
    assert parse_qairt_release(text) == release


def test_release_from_sdk_yaml(tmp_path):
    root = tmp_path / "qairt-custom"
    root.mkdir()
    (root / "sdk.yaml").write_text("# header\nproduct: QAIRT\nversion: 2.53.0\nbuild_id: 1\n")
    qairt_release_of.cache_clear()
    assert ServerConfig(sdk_root=str(root)).qairt_release == (2, 53, 0)


def test_release_from_directory_name(tmp_path):
    root = tmp_path / "2.52.0.261104"
    root.mkdir()
    qairt_release_of.cache_clear()
    assert ServerConfig(sdk_root=str(root) + "/").qairt_release == (2, 52, 0)
    assert ServerConfig(sdk_root=str(tmp_path / "qairt")).qairt_release is None
    assert ServerConfig(sdk_root="").qairt_release is None


def test_qairt_sdk_version_overrides_path(tmp_path):
    root = tmp_path / "2.52.0.261104"
    root.mkdir()
    cfg = ServerConfig(sdk_root=str(root), qairt_version="2.53.0")
    assert cfg.qairt_release == (2, 53, 0)


def _write_config(tmp_path, **extra) -> str:
    model = tmp_path / "m"
    model.mkdir()
    path = tmp_path / "env_config.json"
    path.write_text(json.dumps({"QAIRT_SDK_ROOT": "/x",
                                "TEXT_SLOTS": [{"model_root": str(model)}], **extra}))
    return str(path)


def test_load_config_reads_qairt_sdk_version(tmp_path):
    cfg = config_mod.load_config(_write_config(tmp_path, QAIRT_SDK_VERSION="2.53.0"))
    assert cfg.qairt_version == "2.53.0" and cfg.qairt_release == (2, 53, 0)


def test_load_config_rejects_bad_qairt_sdk_version(tmp_path):
    with pytest.raises(ValueError, match="QAIRT_SDK_VERSION"):
        config_mod.load_config(_write_config(tmp_path, QAIRT_SDK_VERSION="latest"))


def test_linear_attention_needs_2_53(caplog):
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(
            _lib(), _sdk(qairt_version="2.52.0"), LINEAR, "qwen3_5", "s") is None
    assert "only from QAIRT 2.53.0" in caplog.text and "2.52.0" in caplog.text


def test_linear_attention_unknown_release_stays_off(caplog):
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(_lib(), _sdk(), LINEAR, "qwen3_5", "s") is None
    assert "this SDK: unknown" in caplog.text and "QAIRT_SDK_VERSION" in caplog.text


def test_linear_attention_on_2_53_is_opt_in(caplog):
    assert slots.sdk_prefix_cache_plan(
        _lib(), ServerConfig(sdk_root="/x", qairt_version="2.53.0"),
        LINEAR, "qwen3_5", "s") is None
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        plan = slots.sdk_prefix_cache_plan(
            _lib(), _sdk(qairt_version="2.53.0"), LINEAR, "qwen3_5", "s")
    assert plan and plan["enabled"] and plan["prefix_boundary"] == "<|im_end|>\n"
    assert "linear-attention" in caplog.text and "AR" in caplog.text
    assert "a hit was measured" not in caplog.text


def test_no_bos_warning_on_2_53(caplog):
    dcfg = {"context": {"bos-token": 2}}
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(
            _lib(), _sdk(qairt_version="2.53.0"), dcfg, "gemma4", "s")
    assert "never hits" not in caplog.text
    assert "still saves a prefix of any length" in caplog.text


def test_bos_warning_kept_on_2_52(caplog):
    dcfg = {"context": {"bos-token": 2}}
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.52.0"), dcfg, "gemma4", "s")
    assert "never hits" in caplog.text


def test_ssd_stays_off_on_2_53():
    assert slots.sdk_prefix_cache_plan(
        _lib(), _sdk(qairt_version="2.53.0"), {"type": "ssd-q1"}, "chatml", "s") is None
