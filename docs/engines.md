# Moteurs d'inférence multiples : llama.cpp, MLX, Basalt, Strata

Statut : étape 1 faite (trait `Engine` dans `yllama-core/src/engine/`, llama.cpp + MLX côté
lancement, `src/server.rs` générique). Il reste, pour MLX : `models add`/`download` d'un repo MLX
(layout répertoire).

## 1. Les moteurs candidats

| | llama.cpp (actuel) | mlx-lm | Basalt | Strata |
|---|---|---|---|---|
| Binaire serveur | `llama-server` | `mlx_lm.server` (script Python) | `basalt` (voir §1.1) | aucun CLI documenté (installeur `setup.sh` / `START-HERE.bat`) |
| Lancement | `-m <file> --host --port` | `--model <dir\|repo HF> --host --port` | selon la variante | interactif |
| Format modèle | 1 fichier GGUF (+ mmproj, drafter) | **répertoire** MLX (safetensors + config + tokenizer) | `.basalt` / GGUF / MLX selon la variante | GGUF (fork ggml) |
| Plateforme | toutes | Apple Silicon uniquement | selon la variante | Win/Linux, GPU NVIDIA/AMD ≥ 12 Go |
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

Strata (mach10x, fork de Niko1221/Strata) est une **application**, pas un serveur pilotable. Un
installeur interactif choisit le modèle et le contexte, télécharge ~70 Go, puis lance le serveur en
avant-plan sur `127.0.0.1:8080`. Il ne supporte pas macOS et n'a pas de CLI documenté (des flags
existent peut-être dans `docs/INSTALL.md`, à vérifier). Deux options réalistes :

- **mode « externe »** : yllama ne lance pas Strata, il s'y *attache* (`yllama attach-url
  http://host:8080 --engine strata`) pour que `vibe` / `claude` / `pi` l'utilisent. C'est utile si
  Strata tourne sur une autre machine du réseau (un PC Linux avec GPU, par exemple) ;
- spawn complet, seulement si l'installeur expose un mode non interactif.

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
- Faut-il des serveurs distants pour Strata et Basalt-Blackwell, qui ne tournent pas sur Mac ?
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
- Strata : <https://github.com/mach10x/strata>, <https://stratallm.org/>.
