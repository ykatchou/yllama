use anyhow::Result;

use crate::{commands::list, config::Config, instances};

/// `yllama status [target]` — details for one server. With no target and
/// several servers up, falls back to the `list` table.
pub async fn run(cfg: &Config, target: Option<&str>) -> Result<()> {
    let all = instances::discover(cfg);
    if target.is_none() && all.len() > 1 {
        list::print_table(&all).await;
        return Ok(());
    }
    let inst = instances::select(&all, target)?;

    let client = instances::http_client();
    let health = instances::health(&client, inst).await;
    let props: Option<serde_json::Value> =
        match client.get(format!("{}/props", inst.url())).send().await {
            Ok(r) if r.status().is_success() => r.json().await.ok(),
            _ => None,
        };

    let row = |k: &str, v: &str| println!("{:<9} {v}", format!("{k}:"));
    row("Model", &inst.model);
    row("Status", &health.to_string());
    row("URL", &inst.url());
    row("PID", &inst.pid.to_string());
    if let Some(up) = inst.uptime_secs {
        row("Uptime", &instances::format_uptime(up));
    }
    if let Some(p) = &props {
        if let Some(ctx) = p["default_generation_settings"]["n_ctx"].as_u64() {
            let slots = p["total_slots"].as_u64().unwrap_or(1);
            row(
                "Context",
                &format!("{ctx} ({slots} slot{})", if slots == 1 { "" } else { "s" }),
            );
        }
        if let Some(v) = p["modalities"]["vision"].as_bool() {
            row("Vision", if v { "yes" } else { "no" });
        }
    }
    match (&inst.log, inst.tracked) {
        (Some(log), _) => row("Log", &log.display().to_string()),
        (None, true) => row("Log", "(foreground — output goes to its terminal)"),
        (None, false) => row("Log", "(not started by yllama — none)"),
    }
    if !inst.args.is_empty() {
        row("Args", &inst.args.join(" "));
    }
    Ok(())
}
