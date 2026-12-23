# yllama Core Instructions

This file contains the core instructions and usage patterns for the `yllama` CLI.

## Overview
`yllama` is a CLI tool for managing a local AI stack: `llama.cpp` (inference), GGUF models, and `Vibe` (editor).

## Core Commands

### Model Management
- `yllama models add <url>`: Register a HuggingFace GGUF URL.
- `yllama models add <path.gguf> [--link|--copy]`: Register a GGUF already on disk (`--link` symlinks it, the default; `--copy` duplicates it into `~/.yllama/models`).
- `yllama models add <owner/repo|dir> [--engine omlx|mlx]`: Register an MLX checkpoint (a repo tagged `mlx`, or a local directory with `config.json` + `*.safetensors`). It is stored as a directory in `~/.yllama/models/mlx/<name>/` and served by oMLX by default (`--engine mlx` for `mlx_lm.server`).
- `yllama models download <name>`: Download a registered model.
- `yllama models list`: List all registered models.
- `models add` refuses a GGUF with no `general.architecture` metadata: llama.cpp can't
  load those at any version. Image-generation exports (ComfyUI / stable-diffusion.cpp
  quants of Flux, Qwen-Image, SD) are the usual case — serve them with
  stable-diffusion.cpp or ComfyUI instead.
- `yllama models sync`: Reconcile the manifest — backfill MTP + vision (`mmproj`) detection for models registered before that support existed, and re-fetch any registered file missing from `~/.yllama/models`.
- `yllama models rename <name> <new>` (alias `mv`): Change a model's short name. Manifest only: files keep their names, and running servers' records follow.
- `yllama models delete <name>`: Remove a model from cache.

### Vision (multimodal)
- A VLM needs its `mmproj-*.gguf` projector; `models add` / `models sync` fetch it and `serve` passes it as `--mmproj` automatically.
- Without it llama-server loads the weights text-only and reports `modalities: {"vision": false}` on `/props`.
- Force text-only with `yllama serve <model> -- --no-mmproj`.

### Server Management
Several llama-servers can run at once, one per port (a service-style setup: chat model + embedding model, …).
- `yllama serve [model] [--port N] [-- <flags>]`: Start llama-server as a background daemon.
- `yllama start [model] [--port N] [-- <flags>]`: Start llama-server in the **foreground** (useful for debugging).
- `yllama list` (alias `ps`): List running servers — port, model, health status, PID, uptime, URL.
- `yllama status [target]`: Details for one server (context size, vision, log, args).
- `yllama stop [target] | --all`: Stop a server (SIGTERM, escalating to SIGKILL after 10s).
- `yllama attach [target]`: Follow a server's log.
- `target` is a port, PID or model name; it may be omitted when exactly one server runs.
- Each server yllama starts is recorded in `~/.yllama/instances/<port>.json` and logs to `~/.yllama/logs/<port>.log`. `list` reconciles those records with the process table (`ps`): dead servers are pruned, and llama-servers started any other way show up as untracked (`*`, no log).

### Vibe Integration
- `yllama vibe [folder] [-- <vibe-args>]`: Launch Vibe, auto-starting the server and syncing config.

## Usage Patterns
- Changes should be committed along the way.
- Background server with GPU layers: `yllama serve -- -ngl 35 -c 8192`
- Foreground server (debug): `yllama start -- -ngl 35 -c 8192`
- Second instance on another port: `yllama serve <model> --port 4202` (same as `-- --port 4202`); the integrations (`vibe`, `claude`, `sync`, …) still use the configured port.
- Vibe with a specific theme: `yllama vibe -- --theme dark`
- Vibe in a folder with extra flags: `yllama vibe ~/project -- --theme dark`
