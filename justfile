# yllama — tâches de dev. `just` sans argument liste les recettes.

default:
    @just --list

# Build debug
build:
    cargo build

# Build release
release:
    cargo build --release

# Lance yllama en debug : `just run models list`, `just run serve -- -ngl 99`
run *args:
    cargo run -- {{args}}

# Tests (filtre optionnel : `just test gguf`)
test *filter:
    cargo test {{filter}}

# Vérif rapide de compilation
check:
    cargo check --all-targets

# Formate le code
fmt:
    cargo fmt

# Clippy, warnings en erreur
lint:
    cargo clippy --workspace --all-targets -- -D warnings

# Tout ce qu'il faut avant un commit
ci:
    cargo fmt --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace

bin_dir := env_var('HOME') / ".local/bin"

# Build release et copie le binaire dans `dir` (remplace un éventuel symlink)
install dir=bin_dir: release
    rm -f "{{dir}}/yllama"
    ./target/release/yllama install --dir "{{dir}}"

# Symlink `dir`/yllama vers le build debug : chaque `just build` met à jour la commande
link dir=bin_dir: build
    mkdir -p "{{dir}}"
    ln -sfn "{{justfile_directory()}}/target/debug/yllama" "{{dir}}/yllama"
    @echo "{{dir}}/yllama -> target/debug/yllama"

# Supprime target/
clean:
    cargo clean
