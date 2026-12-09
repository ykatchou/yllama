use anyhow::Result;
use futures_util::future::join_all;

use crate::{config::Config, instances};

/// `yllama list` — one line per running server, à la `docker ps`.
pub async fn run(cfg: &Config) -> Result<()> {
    let all = instances::discover(cfg);
    if all.is_empty() {
        println!("No server running. Start one with `yllama serve <model>`.");
        return Ok(());
    }
    print_table(&all).await;
    Ok(())
}

pub async fn print_table(all: &[instances::Instance]) {
    let client = instances::http_client();
    let health = join_all(all.iter().map(|i| instances::health(&client, i))).await;

    let model_cell = |i: &instances::Instance| {
        if i.tracked {
            i.model.clone()
        } else {
            format!("{} *", i.model)
        }
    };
    let model_w = all
        .iter()
        .map(|i| model_cell(i).len())
        .max()
        .unwrap_or(5)
        .max(5);

    println!(
        "{:<6}  {:<model_w$}  {:<9}  {:<11}  {:<7}  {:<7}  URL",
        "PORT", "MODEL", "ENGINE", "STATUS", "PID", "UPTIME"
    );
    for (i, h) in all.iter().zip(&health) {
        let uptime = i
            .uptime_secs
            .map(instances::format_uptime)
            .unwrap_or_else(|| "-".into());
        println!(
            "{:<6}  {:<model_w$}  {:<9}  {:<11}  {:<7}  {:<7}  {}",
            i.port,
            model_cell(i),
            i.engine.id(),
            h.to_string(),
            i.pid,
            uptime,
            i.url()
        );
    }
    if all.iter().any(|i| !i.tracked) {
        println!(
            "\n* not started by this yllama (by hand, or before instance tracking): \
             no log to attach to"
        );
    }
}
