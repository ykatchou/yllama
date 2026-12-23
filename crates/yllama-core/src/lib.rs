//! Model management shared by the `yllama` CLI and the yllama Android app.
//!
//! Nothing here prints or prompts: front-ends render progress, ask questions
//! and spawn the engine's server themselves.

pub mod download;
pub mod engine;
pub mod gguf;
pub mod hf;
pub mod litellm;
pub mod manifest;
pub mod registry;
pub mod serve;
