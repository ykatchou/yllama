# Moteurs d'inférence multiples : llama.cpp, MLX, Basalt, Strata

Statut : trait `Engine` dans `yllama-core/src/engine/` avec trois moteurs (llama.cpp, mlx-lm, oMLX),
`src/server.rs` générique. `models add <owner/repo|dossier>` enregistre un checkpoint MLX (repo taggé
`mlx`) dans `~/.yllama/models/mlx/<nom>/`, servi par oMLX par défaut. Le benchmark Qwen4-35B-A3B
llama.cpp vs oMLX n'a pas encore été fait sur le M1 Pro (il manque de la place disque).

Notes oMLX (lues dans le code v0.8.6rc1) :
- `omlx serve --model-dir <dossier> --host --port --headless` ; l'id d'un modèle est le nom de son
  sous-dossier : yllama le passe dans les requêtes (`Engine::request_model`).
- `/health` répond 503 pendant le préchargement, 200 ensuite. Le modèle se charge à la première requête.
- Le processus se renomme `omlx-server` (`setproctitle`), donc ses arguments disparaissent de `ps`.
- MTP (`mtp_enabled`), thinking (`enable_thinking`) et contexte se règlent par modèle dans
  `~/.omlx/model_settings.json`, pas en ligne de commande. Le MTP est désactivé par défaut.
- La table n-gram de Qwen4 passe sur SSD (`qwen4_ple_ssd_offload`) automatiquement quand elle ne
  tient pas en mémoire.

## 1. Les moteurs candidats

| | llama.cpp (actuel) | mlx-lm | Basalt | Strata |
|---|---|---|---|---|
| Binaire serveur | `llama-server` | `mlx_lm.server` (script Python) | `basalt` (voir §1.1) | aucun CLI documenté (installeur `setup.sh` / `START-HERE.bat`) |
| Lancement | `-m <file> --host --port` | `--model <dir\|repo HF> --host --port` | selon la variante | interactif |
| Format modèle | 1 fichier GGUF (+ mmproj, drafter) | **répertoire** MLX (safetensors + config + tokenizer) | `.basalt` / GGUF / MLX selon la variante | GGUF (fork ggml) |
| Plateforme | toutes | Apple Silicon uniquement | selon la variante | Win/Linux GPU ≥ 12 Go ; Mac M1–M5 (Metal, expérimental) |
| OpenAI `/v1/chat/completions` | oui | oui | oui | oui |
| `/v1/models` | oui | oui | oui (g-cqd), non documenté ailleurs | non documenté |
| Anthropic `/v1/messages` | oui | **non** (seulement `mlx_lm.server_v2`, expérimental) | oui | oui |
| `/health` | oui (503 pendant le chargement) | non documenté | non documenté | non documenté |
| `/props` (n_ctx, template, vision) | oui | non | non | non |
| Contexte | `-c` | `--max-kv-size` | config / flags | choisi dans l'installeur |
| Port par défaut | 8080 (yllama force 4200) | 8080 | 8080 | 8080 |
| Installation | brew / apt | `uv tool install mlx-lm` / pip | release / cmake / swift / brew | zip + installeur (~70 Go) |

### 1.1 « Basalt » désigne trois projets différents

1. **jesdga95/basalt** : C++/CUDA, uniquement **NVIDIA Blackwell** (RTX 50, DGX Spark), Linux/Windows.
   `bin/basalt serve --config basalt_config.json` : le modèle (`.basalt`), le GPU et le port sont dans le
   JSON, pas de `--model`. Projet le plus abouti (4,8k ★), mais il **ne tourne pas sur un Mac**.
2. **goodmai/basalt** : Swift + MLX, macOS 27+ / Apple Silicon. `basalt serve --model <repo HF MLX>`,
   s'installe via brew ou une archive de release. OpenAI + Anthropic + MCP.
3. **g-cqd/Basalt** : Swift + Metal/ANE, macOS 27+. `basalt --model x.gguf --serve --port 8080`,
   `basalt pull <repo>:<quant>`. OpenAI + Anthropic + Ollama + MCP. Projet de recherche (0 ★).

→ **Décision à prendre** : laquelle cibler. L'architecture proposée ci-dessous les accepte toutes. Seule
change la façon de construire la ligne de commande (flags directs, ou fichier de config JSON généré pour
jesdga95).

### 1.2 Strata

Strata (Niko1221/Strata, MIT) a d'abord été une application Windows/Linux pour GPU NVIDIA ou AMD. Depuis
la v0.1.44 (oct. 2026), il a un **moteur Metal expérimental**, pour Apple Silicon M1 à M5 et macOS 15+.
Il s'installe depuis les sources (`./setup.sh`) et propose `strata launch --model`, `--port`,
`--parallel N`, `strata bench run`, sur le port 8080. Il expose l'API OpenAI et Anthropic
(`/v1/messages`). Limites connues sur Mac (déc. 2026) :
- un échec au lancement sur les machines de 24 et 32 Go (« no arena region for the prompt buffers »,
  corrigé par la PR #2345, pas encore mergée) ;
- pas de génération parallèle ;
- un contexte testé seulement jusqu'à 32K.

Deux façons de l'intégrer :

- **mode « externe »** : yllama ne lance pas Strata, il s'y *attache* (`yllama attach-url
  http://host:8080 --engine strata`), par exemple quand Strata tourne sur un PC Linux avec GPU du
  réseau ;
- **spawn** via `strata launch`, une fois le CLI vérifié sur une version installée.

### 1.3 Autres moteurs repérés (déc. 2026)

| Moteur | Plateforme | Serveur | API | Qwen4-35B-A3B |
|---|---|---|---|---|
| **oMLX** (jundot/omlx, Apache-2.0) | macOS 15+ | `omlx serve --model-dir <dir> --port N` | OpenAI + Anthropic | oui (oQ4e-mtp, MTP, table n-gram sur SSD) |
| **Splash** (incoai/splash, Apache-2.0) | M3+ et macOS 26.4+ (build M1/M2 séparé, non vérifié) | `splash serve --model <hf:quant> --port N` | OpenAI + Anthropic | oui (GGUF et MLX), DFlash 2 |
| **uzu / Mirai** (trymirai/uzu, MIT) | macOS 27+ | `mirai server --model <id> --host --port` | OpenAI seulement | oui (format maison `trymirai/…-M`) |
| **mlx-serve** (ddalcu/mlx-serve) | macOS | GGUF + MLX, API Ollama | OpenAI + Ollama | non documenté |
| **vllm-metal** | Apple Silicon | `vllm serve` | OpenAI | non documenté |
| **LM Studio**, **Ollama** | toutes | applications | OpenAI (+ Ollama) | LM Studio garde la table n-gram en RAM (34 Go à 8K) ; Ollama non mesuré |

**Débits mesurés** sur Mac Studio M5 Ultra (libre-software.net, 4-bit, contexte court) :

| Moteur | sans MTP | avec MTP ou draft |
|---|---|---|
| Splash 1.7.7 | – | 347 (draft DFlash2) |
| oMLX 0.8.5 | 193 | 305 |
| uzu 0.7.12 | 277 | – |
| Strata 0.2.28 | 148 | 222 |
| llama.cpp b13044 | 100 | 162 |
| mlx-lm (PR #2141) | 62–69 | – |

Basalt (goodmai) **refuse encore** le type `qwen4_moe` des fichiers publiés. Sur sa propre build
3-bit, il annonce 34–38 tok/s sur un M4 Pro 24 Go.

## 2. Ce qui est couplé à llama.cpp aujourd'hui

| Où | Couplage |
|---|---|
| `src/config.rs` | `server_bin` unique, `llama-server` par défaut |
| `src/llamacpp.rs::base_cmd` | `-m <path> --host --port -t <threads>` |
| `crates/yllama-core/src/serve.rs::server_args` | `--reasoning on/off`, `--spec-type`, `--model-draft`, `--mmproj` |
| `src/llamacpp.rs::effective_config` | lit `--host`/`--port` dans les flags (syntaxe llama.cpp) |
| `src/llamacpp.rs::{is_running, wait_for_ready}`, `instances::health` | `GET /health` |
| `src/llamacpp.rs::fetch_props`, `context_size` ; `status`, `claude`, `pi` | `GET /props` (`n_ctx`, `chat_template`, `modalities.vision`) |
| `src/llamacpp.rs::diagnose_error` | motifs de log llama.cpp |
| `src/instances.rs::parse_ps` / `model_arg` | filtre `ps` sur le *basename de l'exécutable* = `server_bin`, modèle via `-m` |
| `src/vibe_config.rs::parse_extra_args` | `-c`, `--temp`, `--top-k`, `--top-p` |
| `ModelEntry` (`filename`, `mmproj_*`, `draft_*`, `mtp_*`) | un modèle = un fichier GGUF dans `~/.yllama/models` |
| `registry.rs` / `hf.rs` / `gguf.rs` | résolution HF et lecture de métadonnées GGUF |
| `src/deps.rs` | instructions d'installation llama.cpp |
| `vibe.rs`, `claude_code.rs`, `pi.rs`, `hermes.rs` | même bloc « is_running → select → spawn_daemon → wait_for_ready » copié quatre fois |

Piège pour MLX : `mlx_lm.server` est un script Python. Dans `ps`, l'exécutable apparaît comme
`python3.x …/mlx_lm.server …`, donc le filtre actuel sur le basename de l'exécutable ne le trouvera
jamais. La découverte doit porter sur l'argv complet.

## 3. Architecture proposée

### 3.1 Un trait `Engine` dans `yllama-core`

```rust
pub enum EngineKind { LlamaCpp, Mlx, Basalt, Strata }   // serde: "llama.cpp", "mlx", …

pub enum ModelLayout {
    GgufFile,       // un fichier (+ mmproj / drafter éventuels)
    MlxDir,         // snapshot d'un repo HF : config.json, *.safetensors, tokenizer*
    BasaltPack,     // un fichier .basalt
}

pub struct LaunchSpec<'a> {
    pub model: &'a Path,          // fichier ou répertoire selon le layout
    pub host: &'a str,
    pub port: u16,
    pub reasoning: bool,
    pub extra: &'a [String],      // flags propres au moteur, transmis tels quels
}

/// Ce que les intégrations veulent savoir, quel que soit le moteur.
pub struct ServerInfo {
    pub model_ids: Vec<String>,
    pub context_size: Option<u64>,
    pub vision: bool,
    pub chat_template: Option<String>,
}

pub trait Engine {
    fn kind(&self) -> EngineKind;
    fn layouts(&self) -> &[ModelLayout];
    /// Programme + arguments ; yllama s'occupe du spawn, des logs et du registre.
    fn command(&self, bin: &str, spec: &LaunchSpec, entry: &ModelEntry, store: &ModelStore)
        -> (Vec<String>, Vec<ServeNote>);
    /// `--host`/`--port` présents dans les flags transmis (syntaxe du moteur).
    fn bind_override(&self, extra: &[String]) -> (Option<String>, Option<u16>);
    /// Chemin à sonder pour « prêt » : `/health` pour llama.cpp, `/v1/models` ailleurs.
    fn ready_path(&self) -> &'static str;
    /// Normalise `/props` (llama.cpp) ou `/v1/models` + métadonnées du manifest.
    async fn info(&self, base_url: &str, entry: Option<&ModelEntry>) -> ServerInfo;
    fn speaks_anthropic(&self) -> bool;
    /// Reconnaît un argv `ps` comme un serveur de ce moteur, et en extrait le modèle.
    fn match_process(&self, argv: &[String]) -> Option<ProcMatch>;
    fn diagnose(&self, log: &str) -> Option<String>;
    fn install_hint(&self) -> String;
}
```

Le spawn (setsid, log par port, registre, SIGTERM→SIGKILL) reste **générique**. Il ne dépend pas du
moteur et représente déjà l'essentiel de `llamacpp.rs`. Seul ce qui varie passe par le trait.

### 3.2 Manifest et registre

- `ModelEntry` gagne `engine: EngineKind` (`#[serde(default)]` = `LlamaCpp`, donc les manifests
  existants restent valides). Les champs `mmproj_*`, `draft_*` et `mtp_*` ne concernent que le GGUF.
- `filename` peut désigner un **répertoire** (`~/.yllama/models/mlx/<owner>__<repo>/`). `delete` et
  `sync` doivent alors gérer un dossier.
- `models add <url|repo>` détecte le moteur :
  - `.gguf` → llama.cpp (comme aujourd'hui) ;
  - repo HF avec `config.json` + `*.safetensors` et des métadonnées `quantization`, ou un repo
    `mlx-community/*` → MLX. On télécharge alors les fichiers utiles du repo, pas un seul fichier ;
  - `.basalt` → Basalt ;
  - `--engine` force le choix.
- `Record` (`instances/<port>.json`) gagne `engine`. `list` et `status` affichent une colonne ENGINE.

### 3.3 Configuration

```toml
# ~/.yllama/config.toml
port = 4200
host = "127.0.0.1"
default_engine = "llama.cpp"

[engines."llama.cpp"]
bin = "llama-server"        # remplace `server_bin`, toujours accepté par compatibilité

[engines.mlx]
bin = "mlx_lm.server"

[engines.basalt]
bin = "basalt"
```

### 3.4 Intégrations (`vibe`, `claude`, `pi`, `hermes`, `sync`, `litellm`)

1. Factoriser le bloc dupliqué en `ensure_server(cfg) -> Running { base_url, engine, model, info }`.
2. Remplacer `fetch_props` / `context_size` par `engine.info()`. Pour MLX, `context_size` vient du
   manifest (`max_position_embeddings` du `config.json`, ou `--max-kv-size` s'il est passé).
3. `claude` exige `/v1/messages`. Si `!engine.speaks_anthropic()` (mlx-lm), on refuse avec un message
   clair, ou on passe par `yllama litellm` comme traducteur Anthropic → OpenAI.
4. `vibe_config::parse_extra_args` ne lit les flags llama.cpp que pour ce moteur. Ailleurs, les
   paramètres viennent du manifest.

### 3.5 Le flag `--reasoning`

llama.cpp le prend en argument du serveur. Pour mlx-lm, le thinking se pilote par requête
(`chat_template_kwargs`) : `command()` l'ignore et l'intégration le passe dans la requête. C'est déjà ce que fait `litellm`.

## 4. Découpage proposé

1. **Refactor sans changement de comportement** : trait `Engine`, implémentation `LlamaCpp`
   seulement, `ensure_server` factorisé, champ `engine` (par défaut) dans le manifest et les records.
   Les tests existants doivent passer tels quels.
2. **MLX** : c'est le plus utile sur Mac, avec la cible la plus stable (ml-explore, CLI simple).
   Il faut ajouter le layout répertoire, le téléchargement d'un snapshot HF, la découverte `ps` par
   argv, la readiness sur `/v1/models` et le refus (ou le passage par litellm) pour `claude`.
3. **Basalt**, une fois la variante choisie (§1.1). goodmai et g-cqd ressemblent à MLX ou llama.cpp.
   jesdga95 demande de générer un `basalt_config.json` par instance.
4. **Strata** en mode « serveur externe » (attacher une URL), pas en spawn, tant qu'il n'a pas de
   CLI non interactif.

## 5. Questions ouvertes

- Quel Basalt ? (jesdga95 = NVIDIA uniquement ; goodmai et g-cqd = macOS 27+.)
- Faut-il des serveurs distants pour Basalt-Blackwell (NVIDIA uniquement) et Strata sur un PC GPU ?
  Cela demande un type d'instance « distante » dans `list` (sans PID, seulement une URL).
- MLX : `mlx_lm.server` (stable, sans Anthropic) ou `mlx_lm.server_v2` (expérimental, avec
  Anthropic) ?
- Où ranger un même modèle publié dans plusieurs formats (GGUF et MLX) ? Proposition : deux
  entrées de manifest distinctes, chacune avec son moteur.

## Sources

- llama.cpp : code actuel de yllama.
- mlx-lm : <https://github.com/ml-explore/mlx-lm> (README, `mlx_lm/SERVER.md`).
- Basalt : <https://github.com/jesdga95/basalt>, <https://basalt.jgulfo.com/>,
  <https://github.com/goodmai/basalt>, <https://github.com/g-cqd/Basalt>.
- Strata : <https://github.com/Niko1221/Strata>, <https://smartscope.blog/en/blog/strata-mac-metal-support-setup-guide-model-selection-2026/>.
- Comparatif Qwen4 sur Mac : <https://libre-software.net/ai/qwen4-35b-a3b-mac-studio-m5-ultra/>,
  <https://github.com/eppser/qwen4-mac-bench>, <https://ai-on-mac.com/articles/qwen4-35b-a3b-mac-en/>.
- oMLX <https://github.com/jundot/omlx> · Splash <https://github.com/incoai/splash> ·
  uzu <https://github.com/trymirai/uzu> · mlx-serve <https://github.com/ddalcu/mlx-serve>.
