# yllama

A local AI stack manager for developers: one CLI to download GGUF models, run llama.cpp, and integrate with your favorite AI editor.

```
yllama models add unsloth/Qwen3.6-35B-A3B-GGUF
yllama models download qwen3.6-35b-a3b
yllama serve -ngl 35 -c 8192
```

## What it does

| Workflow          | Before yllama                          | With yllama                   |
|-------------------|----------------------------------------|-------------------------------|
| Get a model       | Search HuggingFace → copy URL → download manually | `yllama models add <url>`     |
| Start inference   | Spawn server, manage PID, health-check | `yllama serve`                |
| Editor integration| Manually sync host/port in every config | `yllama vibe` (auto-starts + syncs) |
| LiteLLM proxy     | Write YAML by hand                     | `yllama litellm`              |

## Prerequisites

yllama delegates inference to **[llama.cpp](https://github.com/ggerganov/llama.cpp)**. Editor integrations require additional tools.

### llama.cpp (`llama-server`)

**macOS**
```bash
brew install llama-cpp
```

**Linux**
```bash
# Debian / Ubuntu
sudo apt install llama.cpp

# Fedora
sudo dnf install llama.cpp
```

**Verify:** `llama-server --help` should display usage info.

### Claude Code (optional — needed for `yllama claude`)

```bash
npm install -g @anthropic-ai/claude-code
```

**Linux:** If npm installs to a custom prefix, add it to your PATH:
```bash
export PATH="$(npm config get prefix)/bin:$PATH"
```

**Verify:** `claude --version` should show the installed version.

### Vibe (optional — needed for `yllama vibe`)

Install [Vibe](https://www.vibe.dev) from the official source. After installation, ensure the binary is on your PATH (create a symlink if needed):
```bash
ln -s "/Applications/Vibe.app/Contents/MacOS/Vibe" ~/.local/bin/vibe
```

---

## Quick start

```bash
# Register, download, and go
yllama models add <hf-url>
yllama models download <name>
yllama serve                        # auto-selects your model
```

Or skip the two-step add/download with `--download`:

```bash
yllama models add <hf-url> --download
yllama serve
```

## Commands

### Models

```
yllama models list                  # show cached models
yllama models add <url>             # register a GGUF model (HF repo URLs, owner/repo, or search)
yllama models add <url> --download  # register and download in one step
yllama models add <path.gguf>       # register a GGUF already on disk (symlinked)
yllama models add <path.gguf> --copy  # ...copied into ~/.yllama/models instead
yllama models download <name>       # download with progress bar
yllama models rename <name> <new>   # give it a shorter name (alias: mv)
yllama models delete <name>         # remove from disk and registry
```

### Local GGUF files

Point `models add` at a `.gguf` you already have and it is registered without
any download:

```bash
yllama models add ~/models/Qwen3-30B-Q4_K_M.gguf            # --link (default)
yllama models add ~/models/Qwen3-30B-Q4_K_M.gguf --copy     # duplicate it
```

| Flag              | What lands in `~/.yllama/models` | Notes |
|-------------------|----------------------------------|-------|
| `--link` (default)| a symlink                        | no extra disk; breaks if you move the original |
| `--copy`          | a real copy                      | self-contained; instant and free on APFS/Btrfs (copy-on-write) |

Either way the original file is never moved, and `models delete` only removes
what's inside `~/.yllama/models`. GGUF metadata is scanned locally, so built-in
MTP heads are still detected and enabled at serve time. `models list` shows
`local: <path>` as the source, and flags an entry as `missing` if the file (or
a symlink's target) is gone.

### Vision (multimodal)

A VLM is two GGUF files: the text weights and a separate `mmproj-*.gguf`
projector that turns pixels into tokens. `models add` finds the projector in
the same HF repo (or next to the file, for a local `.gguf`) and fetches it
alongside the weights; `serve` then passes it as `--mmproj` on its own.

```
yllama models sync                  # fetch projectors for models added earlier
yllama models list                  # VISION column: yes / missing / -
yllama serve nuextract -- --no-mmproj   # force text-only
```

Without the projector, llama-server loads the weights text-only and answers
`modalities: {"vision": false}` on `/props` — images are rejected even though
the model is a VLM. Check it with:

```
curl -s localhost:4200/props | jq .modalities
```

`models sync` also re-fetches any registered file (weights, drafter or
projector) that has gone missing from `~/.yllama/models`.

### Server

```
yllama start [model] [--port N] [-- <flags>]   # foreground (debug-friendly)
yllama serve [model] [--port N] [-- <flags>]   # background daemon
yllama list                                    # running servers (alias: ps)
yllama status [port|model]                     # details for one server
yllama stop [port|model] | --all               # SIGTERM, SIGKILL after 10s
yllama attach [port|model]                     # tail -f that server's log
```

Several servers can run side by side, one per port — e.g. a chat model and
an embedding model:

```
yllama serve Qwen3-4B-Q4_K_M                   # default port 4200
yllama serve Qwen3-Embedding-0.6B-Q8_0 -p 4201 -- --embedding
yllama list
PORT    MODEL                      STATUS       PID      UPTIME   URL
4200    Qwen3-4B-Q4_K_M            ready        70713    2h05m    http://127.0.0.1:4200
4201    Qwen3-Embedding-0.6B-Q8_0  ready        70648    2h04m    http://127.0.0.1:4201
```

Each server yllama starts is recorded in `~/.yllama/instances/<port>.json` and
logs to `~/.yllama/logs/<port>.log`. `list` checks those records against the
process table, so a server that died drops out on its own, and a
`llama-server` started any other way still shows up (marked `*`, no log).
`status`/`stop`/`attach` take a port, PID or model name, and need none when a
single server runs. The integrations (`vibe`, `claude`, `sync`, …) talk to
the configured port.

Extra flags are forwarded verbatim to `llama-server` (`-ngl`, `-c`, `--temp`, etc.).

### Integrations

```
yllama vibe [folder] [-- <args>]    # launch Vibe (auto-starts server, syncs config)
yllama claude [folder] [-- <args>]  # launch Claude Code with local llama.cpp
yllama sync                         # sync running server into ~/.vibe/config.toml
yllama litellm [--output <path>]    # generate LiteLLM proxy YAML
```

### Utility

```
yllama install [--dir PATH]         # install the binary to PATH
```

## Model selection

- **0 models** — error with a helpful message
- **1 model** — used automatically
- **default set** — used automatically (no picker)
- **2+ models, no default** — interactive TUI picker

## Configuration

| File                          | Contents                                    |
|-------------------------------|---------------------------------------------|
| `~/.yllama/config.toml`       | server host, port, binary path              |
| `~/.yllama/models/manifest.json` | registered models, download status, extra flags |

## Install

```bash
cargo install --path .
yllama install --dir ~/.local/bin   # or any PATH directory
```

## License

MIT
