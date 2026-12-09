use anyhow::Result;

use crate::{commands::list, config::Config, instances, server};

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
    let info = server::server_info(inst.engine, &inst.url(), inst.model_path.as_deref()).await;

    let row = |k: &str, v: &str| println!("{:<9} {v}", format!("{k}:"));
    row("Model", &inst.model);
    row("Engine", inst.engine.id());
    row("Status", &health.to_string());
    row("URL", &inst.url());
    row("PID", &inst.pid.to_string());
    if let Some(up) = inst.uptime_secs {
        row("Uptime", &instances::format_uptime(up));
    }
    if let Some(ctx) = info.context_size {
        match info.slots {
            Some(slots) => row(
                "Context",
                &format!("{ctx} ({slots} slot{})", if slots == 1 { "" } else { "s" }),
            ),
            None => row("Context", &ctx.to_string()),
        }
    }
    if let Some(v) = info.vision {
        row("Vision", if v { "yes" } else { "no" });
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
