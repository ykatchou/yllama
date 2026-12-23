mod commands;
mod config;
mod deps;
mod instances;
mod manifest;
mod server;
mod vibe_config;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "lower")]
enum ReasoningLevel {
    Off,
    Low,
    Medium,
    High,
    Max,
}

#[derive(Parser)]
#[command(
    name = "yllama",
    about = "Manage your local AI stack: inference engines (llama.cpp, MLX), models, coding agents",
    version,
    after_long_help = r#"
COMMANDS:
  SERVER          (one server per port — run as many as you like; the model picks the engine)
    serve (bg)    Launch a model server as a background daemon
    start (fg)    Launch a model server in the foreground
    list (ps)     List running servers: port, model, status, uptime
    status        Details for one server (port or model name)
    stop          Stop a server (port or model name), or --all
    attach        Follow a server's log (port or model name)

  MODELS
    models list   List all registered models
    models add    Register a model URL
    models download  Download a registered model
    models sync   Reconcile the manifest: backfill MTP + vision detection
                  and re-fetch any registered file missing from disk
    models rename   Give a model a shorter name (alias: mv)
    models delete   Remove a model from cache

  MTP (multi-token prediction / self-speculative decoding) is detected
  automatically on `models add` — if the requested quant lacks built-in
  MTP heads but an MTP-enabled sibling quant exists, you'll be offered
  that instead (same size, no extra download). Enabled automatically at
  serve time via `--spec-type draft-mtp` when available — no flags
  needed. Run `models sync` to backfill detection for models added
  before this existed.

  VISION is detected the same way: a VLM ships a separate `mmproj-*.gguf`
  projector, fetched on `models add` and passed to llama-server as
  `--mmproj` automatically at serve time. Without it the weights load
  text-only and the server reports `modalities: {vision: false}`. Run
  `models sync` to fetch the projector for models added before this
  existed. Pass `--no-mmproj` after `--` to force text-only.

  INTEGRATION
    vibe          Launch Vibe (auto-starts server + syncs config)
    claude        Launch Claude Code (alias: claude-code)
    hermes        Launch Hermes (auto-starts server + syncs config)
    pi            Launch pi (auto-starts server + syncs config)
    litellm       Generate LiteLLM proxy config
    sync          Sync Vibe config from running server
    install       Self-install yllama to PATH
"#
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch a model server (llama-server, mlx_lm.server) as a background daemon
    #[command(long_about = r#"
Launch the model's engine server (llama-server for GGUF, mlx_lm.server for MLX)
as a background daemon.

If multiple models are downloaded and none is specified, an interactive menu
appears to select one. Use `yllama models download <name>` to add models.

MODEL:
    Name from cache (uses first downloaded model if omitted)

EXTRA FLAGS (forwarded verbatim to the engine's server; llama-server shown):
    GPU
      -ngl <N>              Number of GPU layers (e.g., -ngl 35)
      --split-mode <m>      Split mode: none, layer, row, tensor
      --tensor-split <f>    Fraction of VRAM per GPU (e.g., --tensor-split 0.7,0.3,0)
      --rope-scaling <m>    RoPE scaling: none, linear, yarn
      --freq-params <f>     RoPE frequency params: none, linear, yarn, linear+yarn
      --offload-kv <b>      Offload KV cache: 0=off, 1=on, 2=auto (half/half of layers in VRAM)

    PERFORMANCE
      -t/--threads <N>      CPU threads (auto-detected if omitted)
      -b/--batch-size <N>   Logical processing batch size (default: 2048)
      -c/--ctx-size <N>     Context window size (e.g., -c 8192)
      --ubatch-size <N>     Physical unrolling batch size (default: 512)
      --batched             Process multiple prompts in parallel

    GENERATION
      --temp <f>            Sampling temperature (default: 0.8)
      --top-k <N>           Top-k sampling (default: 40)
      --top-p <f>           Top-p sampling (default: 0.95)
      --min-p <f>           Min-p sampling (default: 0.05)
      --xtc-p <f>           XTC probability threshold (default: 0.0)
      --typical-p <f>       Locally typical sampling parameter (default: 1.0)
      --repeat-penalty <f>  Repeat penalty (default: 1.1)
      --presence-penalty <f> Presence penalty (default: 0.0)
      --frequency-penalty <f> Frequency penalty (default: 0.0)
      --mirostat <N>        Mirostat sampling (0=off, 1=mirostat, 2=mirostat 2.0)
      --mirostat-ta <f>     Mirostat target alpha (default: 0.1)
      --mirostat-tau <f>    Mirostat tau (default: 5.0)
      --seed <N>            RNG seed (default: random, use -1 for time-based)
      --logit-bias <pat>    Logit bias: -1000..1000, or <token_hex>:<bias>
      --tk/--thinking <lvl> Reasoning level: off|low|medium|high|max (default: off)

    CONTEXT & SLOTS
      --slot-prompt <str>   Custom slot prompt
      --keep <N>            Keep model in memory after use (seconds)
      --no-ctx-drain        Disable context drain after use
      --log-idle            Log idle time in seconds
      --flush-logs          Flush logs to disk

    ADVANCED
      --flash-attn          Enable Flash Attention
      --kv-offload          Offload KV cache to CPU
      --mlock               Lock model in RAM
      --mmap                Memory-map model file (default)
      --no-mmap             Disable memory-mapping
      --no-pos-emb          Disable positional embeddings
      --no-cuda              Disable CUDA
      --no-ascend            Disable Ascend
      --lora <path>         Load a LoRA adapter
      --base <url>          Base model for LoRA fusion
      --log-prefix <str>    Log prefix
      --log-disable         Disable logging
      --log-only            Log only --log-prefix
      --log-no-meta         Don't log metadata
      --verbose             Verbose output (stdout)
      --host <ip>           Bind to IP (default: 127.0.0.1)
      --port <N>            Port (default: 8080)

EXAMPLES:
    yllama serve                         # Use first/default downloaded model
    yllama serve my-model                # Use specific model
    yllama serve my-model -- -ngl 35     # Use specific model with GPU layers
    yllama serve other-model --port 4201 # A second server alongside the first
    yllama start -- -ngl 35 -c 8192      # Foreground with GPU + context size
"#)]
    #[command(alias = "bg")]
    Serve {
        /// Model name from cache (interactive selection if omitted and multiple models available)
        model: Option<String>,
        /// Port to listen on (default: the configured port, 4200). Use a
        /// different one per model to run several servers side by side.
        #[arg(short, long)]
        port: Option<u16>,
        /// Reasoning/thinking level (llama-server `--reasoning`, MLX `enable_thinking`).
        /// `off` disables reasoning; `low`, `medium`, `high`, `max` enable it with
        /// the corresponding effort (sent as `--reasoning on` — the OpenAI API
        /// parameter `reasoning_effort` overrides this per-request).
        #[arg(long, visible_alias = "tk", value_enum, default_value = "off")]
        thinking: ReasoningLevel,
        /// Extra flags forwarded verbatim to the engine's server
        /// Use `--` to separate flags from the model name (e.g. `yllama serve model1 -- -ngl 35`)
        #[arg(last = true)]
        extra_args: Vec<String>,
    },
    /// Launch a model server in the foreground (useful for debugging)
    #[command(long_about = r#"
Launch the model's engine server in the foreground (useful for debugging).

EXTRA FLAGS (forwarded verbatim to the engine's server; llama-server shown):
    GPU
      -ngl <N>              Number of GPU layers (e.g., -ngl 35)
      --split-mode <m>      Split mode: none, layer, row, tensor
      --tensor-split <f>    Fraction of VRAM per GPU (e.g., --tensor-split 0.7,0.3,0)
      --rope-scaling <m>    RoPE scaling: none, linear, yarn
      --freq-params <f>     RoPE frequency params: none, linear, yarn, linear+yarn
      --offload-kv <b>      Offload KV cache: 0=off, 1=on, 2=auto

    PERFORMANCE
      -t/--threads <N>      CPU threads (auto-detected if omitted)
      -b/--batch-size <N>   Logical processing batch size (default: 2048)
      -c/--ctx-size <N>     Context window size (e.g., -c 8192)
      --ubatch-size <N>     Physical unrolling batch size (default: 512)
      --batched             Process multiple prompts in parallel

    GENERATION
      --temp <f>            Sampling temperature (default: 0.8)
      --top-k <N>           Top-k sampling (default: 40)
      --top-p <f>           Top-p sampling (default: 0.95)
      --min-p <f>           Min-p sampling (default: 0.05)
      --xtc-p <f>           XTC probability threshold (default: 0.0)
      --typical-p <f>       Locally typical sampling parameter (default: 1.0)
      --repeat-penalty <f>  Repeat penalty (default: 1.1)
      --presence-penalty <f> Presence penalty (default: 0.0)
      --frequency-penalty <f> Frequency penalty (default: 0.0)
      --mirostat <N>        Mirostat sampling (0=off, 1=mirostat, 2=mirostat 2.0)
      --mirostat-ta <f>     Mirostat target alpha (default: 0.1)
      --mirostat-tau <f>    Mirostat tau (default: 5.0)
      --seed <N>            RNG seed (default: random)
      --logit-bias <pat>    Logit bias: <token_hex>:<bias>
      --tk/--thinking <lvl> Reasoning level: off|low|medium|high|max (default: off)

    CONTEXT & SLOTS
      --slot-prompt <str>   Custom slot prompt
      --keep <N>            Keep model in memory after use (seconds)
      --no-ctx-drain        Disable context drain after use

    ADVANCED
      --flash-attn          Enable Flash Attention
      --kv-offload          Offload KV cache to CPU
      --mlock               Lock model in RAM
      --mmap                Memory-map model file (default)
      --no-mmap             Disable memory-mapping
      --lora <path>         Load a LoRA adapter
"#)]
    #[command(alias = "fg")]
    Start {
        /// Model name from cache (interactive selection if omitted and multiple models available)
        model: Option<String>,
        /// Port to listen on (default: the configured port, 4200). Use a
        /// different one per model to run several servers side by side.
        #[arg(short, long)]
        port: Option<u16>,
        /// Reasoning/thinking level (llama-server `--reasoning`, MLX `enable_thinking`).
        /// `off` disables reasoning; `low`, `medium`, `high`, `max` enable it with
        /// the corresponding effort (sent as `--reasoning on` — the OpenAI API
        /// parameter `reasoning_effort` overrides this per-request).
        #[arg(long, visible_alias = "tk", value_enum, default_value = "off")]
        thinking: ReasoningLevel,
        /// Extra flags forwarded verbatim to the engine's server
        /// Use `--` to separate flags from the model name (e.g. `yllama start -- -ngl 35`)
        #[arg(last = true)]
        extra_args: Vec<String>,
    },
    /// List running servers (port, model, engine, status, PID, uptime)
    #[command(visible_alias = "ps", alias = "ls")]
    List,
    /// Show details for one running server
    Status {
        /// Port, PID or model name (optional when only one server runs)
        target: Option<String>,
    },
    /// Stop a running server (SIGTERM, then SIGKILL after 10s)
    Stop {
        /// Port, PID or model name (optional when only one server runs)
        #[arg(conflicts_with = "all")]
        target: Option<String>,
        /// Stop every running server
        #[arg(short, long)]
        all: bool,
    },
    /// Follow a running server's log
    Attach {
        /// Port, PID or model name (optional when only one server runs)
        target: Option<String>,
    },
    /// Sync ~/.vibe/config.toml from the running server
    Sync,
    /// Launch Vibe in a directory (auto-starts a server and syncs Vibe config)
    Vibe {
        /// Directory to open in Vibe (defaults to current directory)
        folder: Option<PathBuf>,
        /// Extra arguments forwarded verbatim to the vibe binary
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },
    /// Launch Claude Code with the local server (auto-starts one)
    #[command(alias = "claude")]
    ClaudeCode {
        /// Directory to open in Claude Code (defaults to current directory)
        folder: Option<PathBuf>,
        /// Extra arguments forwarded verbatim to the claude binary
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },

    /// Launch Hermes with the local server (auto-starts one)
    Hermes {
        /// Directory to open in Hermes (defaults to current directory)
        folder: Option<PathBuf>,
        /// Extra arguments forwarded verbatim to the hermes binary
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },

    /// Launch pi with the local server (auto-starts one)
    Pi {
        /// Directory to open in pi (defaults to current directory)
        folder: Option<PathBuf>,
        /// Extra arguments forwarded verbatim to the pi binary
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra_args: Vec<String>,
    },

    /// Generate a LiteLLM proxy config from the running server
    Litellm {
        /// Output file path (default: ./litellm_config.yaml)
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Install the yllama binary into a directory on your PATH
    Install {
        /// Target directory (default: ~/.local/bin)
        #[arg(short, long)]
        dir: Option<PathBuf>,
    },
    /// Manage the local GGUF model cache
    Models {
        #[command(subcommand)]
        subcommand: ModelsSubcommand,
    },
}

#[derive(Subcommand)]
enum ModelsSubcommand {
    /// List all registered models and their download status
    List,
    /// Register a HuggingFace GGUF URL, an MLX repo, a local .gguf file or
    /// checkpoint directory, or search by name
    Add {
        /// HuggingFace URL (e.g. 'https://huggingface.co/owner/repo/blob/main/model.gguf'),
        /// owner/repo shorthand (auto-discovers GGUF files; an MLX repo is
        /// downloaded whole and served by oMLX),
        /// path to a .gguf file or MLX checkpoint directory already on disk, or
        /// free-text search query (e.g. 'gemma')
        url: String,
        /// Short name for this model (derived from filename if omitted)
        #[arg(short, long)]
        name: Option<String>,
        /// Download the model immediately after registering it
        /// (skips if already downloaded)
        #[arg(short, long, default_value_t = true)]
        download: bool,
        /// For a local .gguf: copy it into ~/.yllama/models
        /// (instant copy-on-write clone on APFS/Btrfs)
        #[arg(long, conflicts_with = "link")]
        copy: bool,
        /// For a local .gguf: symlink it into ~/.yllama/models,
        /// leaving the file where it is (default)
        #[arg(long)]
        link: bool,
        /// Engine that serves the model: llama.cpp (GGUF), omlx or mlx
        /// (MLX checkpoint directory). Default: llama.cpp for GGUFs, omlx
        /// for MLX repos and directories
        #[arg(long)]
        engine: Option<yllama_core::engine::EngineKind>,
    },
    /// Download a registered model with a progress bar
    Download {
        /// Model name as shown in `yllama models list`
        name: String,
    },
    /// Reconcile the manifest with the model repos and the models directory:
    /// backfill MTP + vision (mmproj) detection for models registered before
    /// that support existed, and re-fetch any registered file missing on disk
    Sync,
    /// Change the short name a model goes by; its files are left as they are
    #[command(visible_alias = "mv")]
    Rename {
        /// Current name as shown in `yllama models list`
        name: String,
        /// New name
        new_name: String,
    },
    /// Delete a model from the cache and remove it from the manifest
    Delete {
        /// Model name as shown in `yllama models list`
        name: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = config::load()?;

    match cli.command {
        Commands::Serve {
            model,
            port,
            thinking,
            extra_args,
        } => {
            commands::serve::run(&cfg, model.as_deref(), port, false, thinking, &extra_args)
                .await?;
        }
        Commands::Start {
            model,
            port,
            thinking,
            extra_args,
        } => {
            commands::serve::run(&cfg, model.as_deref(), port, true, thinking, &extra_args).await?;
        }
        Commands::List => {
            commands::list::run(&cfg).await?;
        }
        Commands::Status { target } => {
            commands::status::run(&cfg, target.as_deref()).await?;
        }
        Commands::Stop { target, all } => {
            commands::stop::run(&cfg, target.as_deref(), all)?;
        }
        Commands::Attach { target } => {
            commands::attach::run(&cfg, target.as_deref())?;
        }
        Commands::Sync => {
            commands::sync::run(&cfg).await?;
        }
        Commands::Vibe { folder, extra_args } => {
            commands::vibe::run(&cfg, folder, &extra_args).await?;
        }
        Commands::ClaudeCode { folder, extra_args } => {
            commands::claude_code::run(&cfg, folder, &extra_args).await?;
        }
        Commands::Hermes { folder, extra_args } => {
            commands::hermes::run(&cfg, folder, &extra_args).await?;
        }
        Commands::Pi { folder, extra_args } => {
            commands::pi::run(&cfg, folder, &extra_args).await?;
        }
        Commands::Litellm { output } => {
            commands::litellm::run(&cfg, output).await?;
        }
        Commands::Install { dir } => {
            commands::install::run(dir)?;
        }
        Commands::Models { subcommand } => match subcommand {
            ModelsSubcommand::List => {
                commands::models::list::run()?;
            }
            ModelsSubcommand::Add {
                url,
                name,
                download,
                copy,
                link,
                engine,
            } => {
                let local_mode = commands::models::add::LocalMode::from_flags(copy, link)?;
                commands::models::add::run(&url, name.as_deref(), download, local_mode, engine)
                    .await?;
            }
            ModelsSubcommand::Download { name } => {
                commands::models::download::run(&name).await?;
            }
            ModelsSubcommand::Sync => {
                commands::models::sync::run().await?;
            }
            ModelsSubcommand::Rename { name, new_name } => {
                commands::models::rename::run(&name, &new_name)?;
            }
            ModelsSubcommand::Delete { name } => {
                commands::models::delete::run(&name)?;
            }
        },
    }

    Ok(())
}
