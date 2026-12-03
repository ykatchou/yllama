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
    cargo clippy --all-targets -- -D warnings

# Tout ce qu'il faut avant un commit
ci:
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo test

# Installe le binaire via cargo (~/.cargo/bin)
install:
    cargo install --path .

# Supprime target/
clean:
    cargo clean
