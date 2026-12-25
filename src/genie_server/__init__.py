"""genie-server — OpenAI-compatible REST API server for Qualcomm Genie (libGenie.so).

Package layout:
    config.py        env_config.json parsing and process-environment setup
    capi.py          ctypes bindings for the GenieDialog C API + SDK constants
    templates.py     chat-template rendering and system-prefix splitting
    tool_parser.py   streaming parser shared by the tool-call dialects
    tools.py         OpenAI tools and the Hermes dialect
    tool_formats.py  tool-call dialects and selection
    slots.py         Slot / SlotManager (model loading, routing, hot-swap)
    prefix_cache.py  on-disk KV-cache snapshots for system-prompt prefixes
    engine.py        the generation engine (lock, watchdog, prefix cache, SDK params)
    vlm.py           VLMSlot, image/video inputs and GenieNode pipeline execution
    genie_node.py    ctypes bindings for the GenieNode/GeniePipeline composable API
    vlm_layout.py    VLM bundle layout auto-read (node configs, connections, static tensors)
    vlm_specs/       per-VLM-family specs (preprocessing, topology defaults, prompt template)
    logprobs.py      native token logprobs, custom sampling and prompt scoring
    protocol.py      OpenAI wire-format builders and error shapes
    app.py           FastAPI application factory (all HTTP routes)
    cli.py           command-line entry point (argument parsing -> uvicorn)

Run it either way — both call genie_server.cli.main():
    genie-server                  (console script, once the package is installed)
    python3 genie-server.py       (repository-root launcher; needs no install)
"""

__version__ = "1.10.0"
