use anyhow::Result;

use crate::manifest;

pub fn run() -> Result<()> {
    let entries = manifest::load()?;
    if entries.is_empty() {
        println!("No models registered. Use `yllama models add <hf-url>` to add one.");
        return Ok(());
    }

    let name_w = entries
        .iter()
        .map(|e| e.name.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let status_w = 14usize;
    let size_w = 10usize;
    let spec_w = 16usize;
    let vision_w = 9usize;
    let engine_w = 9usize;

    println!(
        "{:<name_w$}  {:<engine_w$}  {:<status_w$}  {:<size_w$}  {:<spec_w$}  {:<vision_w$}  SOURCE",
        "NAME", "ENGINE", "STATUS", "SIZE", "SPEC-DECODE", "VISION",
    );
    println!(
        "{}",
        "-".repeat(name_w + engine_w + status_w + size_w + spec_w + vision_w + 20)
    );

    for e in &entries {
        // A registered model whose file vanished (deleted by hand, or a link
        // whose target moved) would otherwise still read as "downloaded".
        let status = match (
            e.downloaded,
            manifest::model_path(e).is_ok_and(|p| p.exists()),
        ) {
            (true, true) => "downloaded",
            (true, false) => "missing",
            (false, _) => "not downloaded",
        };
        let size = e
            .size_bytes
            .map(manifest::format_bytes)
            .unwrap_or_else(|| "-".to_string());
        let spec_str = if e.mtp_builtin {
            "mtp".to_string()
        } else if e.draft_downloaded {
            e.draft_spec_type
                .clone()
                .unwrap_or_else(|| "drafter".to_string())
        } else if e.mtp_checked {
            "-".to_string()
        } else {
            "unchecked".to_string()
        };
        // A VLM whose projector is registered but absent still answers
        // text-only, so the two cases have to read differently.
        let vision_str = if manifest::vision_ready(e) {
            "yes"
        } else if e.mmproj_filename.is_some() {
            "missing"
        } else if e.vision_checked {
            "-"
        } else {
            "unchecked"
        };
        let source = match &e.local_source {
            Some(path) => format!("local: {path}"),
            None => e.hf_url.clone(),
        };
        println!(
            "{:<name_w$}  {:<engine_w$}  {:<status_w$}  {:<size_w$}  {:<spec_w$}  {:<vision_w$}  {}",
            e.name, e.engine.id(), status, size, spec_str, vision_str, source,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_format_bytes_gb() {
        assert_eq!(crate::manifest::format_bytes(2_147_483_648), "2.0 GB");
    }

    #[test]
    fn test_format_bytes_mb() {
        assert_eq!(crate::manifest::format_bytes(5_242_880), "5.0 MB");
    }

    #[test]
    fn test_format_bytes_bytes() {
        assert_eq!(crate::manifest::format_bytes(512), "512 B");
    }
}
