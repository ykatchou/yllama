use anyhow::Result;

use crate::{config::Config, llamacpp};

pub fn run(cfg: &Config) -> Result<()> {
    llamacpp::kill_server(cfg)
}
