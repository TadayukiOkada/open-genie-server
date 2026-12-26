"""QAIRT 2.53.0: the release comes from the SDK path (libGenie reports the
same Genie API 1.22.0 as 2.52.0), and it decides how the SDK prefix cache is
set up for bundles with BOS or linear attention."""

import json
import logging
from types import SimpleNamespace

import pytest

from genie_server import config as config_mod
from genie_server import slots
from genie_server.config import ServerConfig, parse_qairt_release


def _lib():
    return SimpleNamespace(has_sdk_prefix_cache=True)


def _sdk(sdk_root="/x", **kw) -> ServerConfig:
    return ServerConfig(sdk_root=sdk_root, prefix_cache_backend="sdk", **kw)


LINEAR = {"engine": {"model": {"linear-attention": {"conv": 4}}}}


@pytest.mark.parametrize("text,release", [
    ("2.53.0", (2, 53, 0)), ("2.53.0.261127", (2, 53, 0)), (" 2.52.0 ", (2, 52, 0)),
    ("v2.53.0", None), ("2.53", None), ("", None), ("2.53.0-rc1", None),
    ("2.53.0 beta", None)])
def test_parse_qairt_release(text, release):
    assert parse_qairt_release(text) == release


def test_release_from_sdk_yaml(tmp_path):
    root = tmp_path / "qairt-custom"
    root.mkdir()
    (root / "sdk.yaml").write_text("# header\nproduct: QAIRT\nversion: 2.53.0\nbuild_id: 1\n")
    assert ServerConfig(sdk_root=str(root)).qairt_release == (2, 53, 0)


@pytest.mark.parametrize("text", [
    'version: "2.53.0"\n', "version: '2.53.0'  # release\n",
    "components:\n  version: 9.9.9\nversion: 2.53.0\n"])
def test_sdk_yaml_quoted_commented_and_nested(tmp_path, text):
    root = tmp_path / "sdk"
    root.mkdir()
    (root / "sdk.yaml").write_text(text)
    assert ServerConfig(sdk_root=str(root)).qairt_release == (2, 53, 0)


def test_sdk_yaml_undecodable_falls_back_to_the_name(tmp_path):
    root = tmp_path / "2.52.0.261104"
    root.mkdir()
    (root / "sdk.yaml").write_bytes(b"\xff\xfe version: x\n")
    assert ServerConfig(sdk_root=str(root)).qairt_release == (2, 52, 0)


def test_genie_lib_path_outside_the_sdk_names_its_own_release(tmp_path):
    sdk = tmp_path / "2.53.0.261127"
    other = tmp_path / "qairt" / "2.52.0-patched" / "lib" / "aarch64-oe-linux-gcc11.2"
    other.mkdir(parents=True)
    lib = other / "libGenie.so"
    assert ServerConfig(sdk_root=str(sdk), genie_lib_path=str(lib)).qairt_release == (2, 52, 0)
    inside = sdk / "lib" / "x" / "libGenie.so"
    assert ServerConfig(sdk_root=str(sdk), genie_lib_path=str(inside)).qairt_release == (2, 53, 0)
    assert ServerConfig(sdk_root=str(sdk), genie_lib_path=str(lib)).qairt_release_source \
        == "GENIE_LIB_PATH"
    loose = tmp_path / "build" / "libGenie.so"
    assert ServerConfig(sdk_root=str(sdk), genie_lib_path=str(loose)).qairt_release is None
    assert ServerConfig(sdk_root=str(sdk), genie_lib_path=str(loose),
                        qairt_version="2.53.0").qairt_release == (2, 53, 0)


def test_release_from_directory_name(tmp_path):
    root = tmp_path / "2.52.0.261104"
    root.mkdir()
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
    assert "saves a prefix of any length" in caplog.text and "2.53.0" in caplog.text
    assert "several context lengths" in caplog.text


def test_bos_warning_kept_on_2_52(caplog):
    dcfg = {"context": {"bos-token": 2}}
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.52.0"), dcfg, "gemma4", "s")
    assert "never hits" in caplog.text


def test_ssd_stays_off_on_2_53():
    assert slots.sdk_prefix_cache_plan(
        _lib(), _sdk(qairt_version="2.53.0"), {"type": "ssd-q1"}, "chatml", "s") is None


def test_bundle_system_prompt_cache_is_dropped_when_the_server_keeps_it_off(tmp_path, caplog):
    model = tmp_path / "qwen3_5-bundle"
    model.mkdir()
    (model / "genie_config.json").write_text(json.dumps({"dialog": {
        "version": 1, "type": "basic",
        "engine": {"model": {"linear-attention": True}},
        "system_prompt_cache": {"enabled": True, "prefix_boundary": "x",
                                "global_max_total_mb": 64}}}))
    plan = lambda d: slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.52.0"),
                                                 d, "qwen3_5", "s")
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        raw, dcfg = slots.load_dialog_config(model, None, "s", tmp_path / "ext",
                                             system_prompt_cache=plan)
    assert "system_prompt_cache" not in dcfg
    assert "system_prompt_cache" not in json.loads(raw)["dialog"]
    assert "is ignored" in caplog.text
    raw, dcfg = slots.load_dialog_config(
        model, None, "s", tmp_path / "ext",
        system_prompt_cache=lambda d: slots.sdk_prefix_cache_plan(
            _lib(), _sdk(qairt_version="2.53.0"), d, "qwen3_5", "s"))
    assert json.loads(raw)["dialog"]["system_prompt_cache"]["prefix_boundary"] == "<|im_end|>\n"


def test_context_length_warning_only_on_2_53(caplog):
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.52.0"), {}, "chatml", "s")
    assert "several context lengths" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.53.0"), LINEAR, "qwen3_5", "s")
    assert "several context lengths" in caplog.text and "uncached answers" in caplog.text


def test_sliding_window_warning_names_the_window(caplog):
    dcfg = {"engine": {"cache-groups": [{"prefix": "past_"},
                                         {"prefix": "swa_", "longcontext": {"type": "sliding-window"}}]}}
    assert slots.has_sliding_window(dcfg)
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.53.0"), dcfg, "gemma4", "s")
    assert "within the window" in caplog.text and "wrong answers" in caplog.text
    assert "system and user turns together" in caplog.text and "D10" in caplog.text


def test_sliding_window_warning_left_out_where_it_never_hits(caplog):
    dcfg = {"context": {"bos-token": 2},
            "engine": {"cache-groups": [{"prefix": "swa_", "longcontext": {"type": "sliding-window"}}]}}
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.52.0"), dcfg, "gemma4", "s")
    assert "never hits" in caplog.text and "sliding-window" not in caplog.text


PLE = {"embedding": {"type": "lut"}, "perlayer-embedding": {"type": "lut"}}


@pytest.mark.parametrize("ple", [{"type": "lut"}, {"type": "multi-ple-lut", "version": 2}])
def test_per_layer_embedding_warning_keeps_the_cache_on(caplog, ple):
    """D11 is reported, not hidden: the setting still takes effect, with the
    same plan as a bundle without per-layer embeddings."""
    dcfg = {"context": {"bos-token": 2}, "perlayer-embedding": ple}
    cfg = _sdk(qairt_version="2.53.0")
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        plan = slots.sdk_prefix_cache_plan(_lib(), cfg, dcfg, "gemma4", "s")
    assert plan and plan["enabled"]
    assert plan == slots.sdk_prefix_cache_plan(
        _lib(), cfg, {"context": {"bos-token": 2}}, "gemma4", "s")
    warned = [r.getMessage() for r in caplog.records if "D11" in r.getMessage()]
    assert len(warned) == 1
    assert "per-layer" in warned[0] and "wrong answers with no error" in warned[0]
    assert "not confirmed on a full-size bundle" in warned[0]


@pytest.mark.parametrize("dcfg", [{}, {"embedding": {"type": "lut"}},
                                  {"perlayer-embedding": {}}])
def test_no_per_layer_embedding_warning_without_the_table(caplog, dcfg):
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.53.0"), dcfg,
                                           "gemma4", "s")
    assert "D11" not in caplog.text


def test_per_layer_embedding_warning_on_2_52_only_where_it_can_hit(caplog):
    def warned(bos):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
            assert slots.sdk_prefix_cache_plan(_lib(), _sdk(qairt_version="2.52.0"),
                                               {**PLE, "context": {"bos-token": bos}},
                                               "gemma4", "s")
        return "D11" in caplog.text
    assert not warned(2)
    assert warned(-1)


def test_no_per_layer_embedding_warning_with_the_host_cache(caplog):
    with caplog.at_level(logging.WARNING, logger="genie_server.slots"):
        assert slots.sdk_prefix_cache_plan(
            _lib(), ServerConfig(sdk_root="/x", qairt_version="2.53.0"), PLE, "gemma4", "s") is None
    assert caplog.text == ""
