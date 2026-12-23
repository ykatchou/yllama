use anyhow::{Context, Result};

/// Bytes fetched from the start of a remote GGUF file to scan its metadata.
/// Architecture-specific scalar keys (including `nextn_predict_layers`) are
/// written before the large tokenizer vocab arrays by llama.cpp's conversion
/// scripts, so this comfortably covers them without downloading the whole file.
const RANGE_BYTES: u64 = 8 * 1024 * 1024;

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn string(&mut self) -> Option<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Skip a metadata value of the given GGUF value-type tag (see
    /// ggml-org/ggml's docs/gguf.md for the type enum and array layout).
    fn skip_value(&mut self, value_type: u32) -> Option<()> {
        match value_type {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4..=6 => {
                self.take(4)?;
            }
            10..=12 => {
                self.take(8)?;
            }
            8 => {
                self.string()?;
            }
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()?;
                for _ in 0..len {
                    self.skip_value(elem_type)?;
                }
            }
            _ => return None,
        }
        Some(())
    }
}

/// Scan the first few MiB of a remote GGUF file's metadata for a key ending in
/// `.nextn_predict_layers` — the marker llama.cpp uses to detect models with
/// Multi-Token Prediction (MTP) heads baked into the main checkpoint (e.g.
/// DeepSeek-V3/R1, GLM-4.5+).
///
/// Only fetches a byte range, never the whole file. Best-effort: returns
/// `Ok(false)` rather than an error if the range is truncated mid-value or the
/// key just isn't present — this is a convenience heuristic, not worth failing
/// a model registration over.
pub async fn has_builtin_mtp(url: &str) -> Result<bool> {
    Ok(match fetch_head(url).await? {
        Some(bytes) => scan_for_nextn_key(&bytes),
        None => false,
    })
}

/// Range-GET the first [`RANGE_BYTES`] of a remote GGUF. `Ok(None)` when the
/// server refuses the request — callers treat that as "couldn't tell".
///
/// A `200` to a Range request means the server ignored it and is sending the
/// whole file, so only a `206` whose `Content-Range` starts at 0 is accepted;
/// the body is then streamed and capped at [`RANGE_BYTES`] no matter what the
/// headers claim.
async fn fetch_head(url: &str) -> Result<Option<Vec<u8>>> {
    let client = reqwest::Client::builder()
        .user_agent("yllama/0.1")
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let mut resp = client
        .get(url)
        .header("Range", format!("bytes=0-{}", RANGE_BYTES - 1))
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;

    if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Ok(None);
    }
    let range_ok = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_content_range_start)
        .is_some_and(|start| start == 0);
    if !range_ok {
        return Ok(None);
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if buf.len() >= RANGE_BYTES as usize {
            break;
        }
        let take = (RANGE_BYTES as usize)
            .saturating_sub(buf.len())
            .min(chunk.len());
        buf.extend_from_slice(&chunk[..take]);
    }
    Ok(Some(buf))
}

/// The start byte of a `Content-Range: bytes <start>-<end>/<total>` header.
fn parse_content_range_start(value: &str) -> Option<u64> {
    let range = value.strip_prefix("bytes ")?;
    let (start, _) = range.split_once('-')?;
    start.parse().ok()
}

/// Same MTP probe as [`has_builtin_mtp`], against a GGUF already on disk.
/// Reads at most the first few MiB, so it costs nothing on a 30 GB model.
pub fn has_builtin_mtp_local(path: &std::path::Path) -> Result<bool> {
    Ok(scan_for_nextn_key(&read_head(path)?))
}

/// Read the first [`RANGE_BYTES`] of a GGUF on disk, so probes cost nothing on
/// a 30 GB model.
fn read_head(path: &std::path::Path) -> Result<Vec<u8>> {
    use std::io::Read;

    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut buf = Vec::new();
    file.take(RANGE_BYTES)
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(buf)
}

/// What a GGUF's metadata says the model is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Arch {
    /// `general.architecture` was present — llama.cpp will at least recognise
    /// the file as a model, even if this build is too old to run it.
    Named(String),
    /// A GGUF carrying no `general.architecture` key. llama.cpp reads the
    /// architecture as the empty string and refuses the file
    /// (`unknown model architecture: ''`), at any version.
    Missing {
        /// The tensor names look like an image-generation diffusion
        /// transformer / UNet rather than a language model.
        diffusion: bool,
    },
    /// Not a GGUF, or the header was cut short before the key — we can't tell,
    /// so callers must not treat this as a failure.
    Unreadable,
}

/// Probe a remote GGUF's architecture without downloading it, so a file
/// llama.cpp can never load is rejected before the multi-GB download starts.
pub async fn architecture(url: &str) -> Result<Arch> {
    Ok(match fetch_head(url).await? {
        Some(bytes) => scan_for_arch(&bytes),
        None => Arch::Unreadable,
    })
}

/// Both remote probes from a single head fetch: the architecture and
/// whether the file carries built-in MTP heads.
pub async fn probe_remote(url: &str) -> Result<(Arch, bool)> {
    Ok(match fetch_head(url).await? {
        Some(bytes) => (scan_for_arch(&bytes), scan_for_nextn_key(&bytes)),
        None => (Arch::Unreadable, false),
    })
}

/// Same probe as [`architecture`], against a GGUF already on disk.
pub fn architecture_local(path: &std::path::Path) -> Result<Arch> {
    Ok(scan_for_arch(&read_head(path)?))
}

/// The reason a GGUF can't be served, ready to print — `None` when nothing is
/// provably wrong with it.
///
/// Only [`Arch::Missing`] is rejected: an architecture we've never heard of is
/// still worth registering, since it may just need a newer llama.cpp.
pub fn unsupported_reason(arch: &Arch) -> Option<String> {
    match arch {
        Arch::Missing { diffusion } => {
            let what = if *diffusion {
                "Its tensors (img_in, time_text_embed, transformer_blocks…) are an\nimage-generation diffusion transformer, not a language model. Quants exported\nfor ComfyUI / stable-diffusion.cpp look like this: tensors kept, metadata\ndropped."
            } else {
                "It carries no metadata block at all — only tensor data."
            };
            Some(format!(
                "this GGUF has no 'general.architecture' metadata, so llama-server\nrejects it with `unknown model architecture: ''`.\n\n{what}\n\nUpgrading llama.cpp will not help — it has no code path for these models.\nRun it with stable-diffusion.cpp or ComfyUI instead."
            ))
        }
        Arch::Named(_) | Arch::Unreadable => None,
    }
}

/// Read `general.architecture` out of a GGUF header, falling back to a look at
/// the tensor names when the metadata block is empty.
fn scan_for_arch(buf: &[u8]) -> Arch {
    let mut c = Cursor::new(buf);

    let Some(kv_count) = read_header(&mut c) else {
        return Arch::Unreadable;
    };

    for _ in 0..kv_count {
        let Some(key) = c.string() else {
            return Arch::Unreadable;
        };
        let Some(value_type) = c.u32() else {
            return Arch::Unreadable;
        };
        if key == "general.architecture" {
            return match (value_type == 8, c.string()) {
                (true, Some(arch)) => Arch::Named(arch),
                _ => Arch::Unreadable,
            };
        }
        if c.skip_value(value_type).is_none() {
            return Arch::Unreadable;
        }
    }

    // Every KV pair parsed and no architecture among them: the cursor now sits
    // on the tensor directory, which is the only thing left to identify it by.
    Arch::Missing {
        diffusion: tensor_names_look_like_diffusion(&mut c),
    }
}

/// Tensor-name markers of a diffusion model (Flux/SD/Qwen-Image style DiTs and
/// UNets), none of which a llama.cpp text model ever uses.
const DIFFUSION_TENSOR_MARKERS: [&str; 7] = [
    "img_in",
    "txt_in",
    "time_text_embed",
    "double_blocks",
    "single_blocks",
    "diffusion_model",
    "input_blocks",
];

/// Peek at the first handful of tensor names, with the cursor positioned at the
/// start of the tensor directory (layout: name, n_dims, dims[], type, offset).
fn tensor_names_look_like_diffusion(c: &mut Cursor) -> bool {
    const PEEK: usize = 64;

    for _ in 0..PEEK {
        let Some(name) = c.string() else { return false };
        if DIFFUSION_TENSOR_MARKERS.iter().any(|m| name.contains(m)) {
            return true;
        }
        let Some(n_dims) = c.u32() else { return false };
        for _ in 0..n_dims {
            if c.u64().is_none() {
                return false;
            }
        }
        // ggml type tag + data offset.
        if c.u32().is_none() || c.u64().is_none() {
            return false;
        }
    }
    false
}

/// Parse magic, version and tensor count; returns the metadata KV count with
/// the cursor left on the first key.
fn read_header(c: &mut Cursor) -> Option<u64> {
    if c.u32()? != 0x4655_4747 {
        return None;
    }
    let _version = c.u32()?;
    let _tensor_count = c.u64()?;
    c.u64()
}

fn scan_for_nextn_key(buf: &[u8]) -> bool {
    let mut c = Cursor::new(buf);

    let Some(kv_count) = read_header(&mut c) else {
        return false;
    };

    for _ in 0..kv_count {
        let Some(key) = c.string() else { return false };
        let Some(value_type) = c.u32() else {
            return false;
        };
        if key.ends_with(".nextn_predict_layers") {
            return true;
        }
        if c.skip_value(value_type).is_none() {
            return false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn header(buf: &mut Vec<u8>, kv_count: u64) {
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
    }

    /// A one-shot HTTP server on 127.0.0.1 answering with the given status,
    /// headers and body, whatever the request says.
    fn serve_once(status: &str, headers: &[(String, String)], body: Vec<u8>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let status = status.to_string();
        let headers = headers.to_vec();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req = [0u8; 4096];
            let _ = stream.read(&mut req);
            let mut resp = format!("HTTP/1.1 {status}\r\n");
            for (k, v) in headers.iter() {
                resp.push_str(&format!("{k}: {v}\r\n"));
            }
            resp.push_str(&format!(
                "Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            ));
            stream.write_all(resp.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        });
        format!("http://{addr}/model.gguf")
    }

    fn arch_header(arch: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        header(&mut buf, 1);
        write_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut buf, arch);
        buf
    }

    #[tokio::test]
    async fn fetch_head_accepts_206_with_range_from_zero() {
        let body = arch_header("qwen3");
        let url = serve_once(
            "206 Partial Content",
            &[(
                "Content-Range".into(),
                format!("bytes 0-{}/{}", body.len() - 1, body.len()),
            )],
            body.clone(),
        );
        assert_eq!(
            architecture(&url).await.unwrap(),
            Arch::Named("qwen3".into())
        );
    }

    #[tokio::test]
    async fn fetch_head_rejects_200_even_with_a_body() {
        // A server ignoring Range sends the whole file; we must not swallow it.
        let url = serve_once("200 OK", &[], arch_header("qwen3"));
        assert_eq!(architecture(&url).await.unwrap(), Arch::Unreadable);
    }

    #[tokio::test]
    async fn fetch_head_rejects_range_not_starting_at_zero() {
        let url = serve_once(
            "206 Partial Content",
            &[("Content-Range".into(), "bytes 100-199/1000".into())],
            vec![0u8; 100],
        );
        assert_eq!(architecture(&url).await.unwrap(), Arch::Unreadable);
    }

    #[test]
    fn detects_nextn_key() {
        let mut buf = Vec::new();
        header(&mut buf, 2);

        write_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut buf, "deepseek2");

        write_string(&mut buf, "deepseek2.nextn_predict_layers");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());

        assert!(scan_for_nextn_key(&buf));
    }

    #[test]
    fn no_nextn_key_returns_false() {
        let mut buf = Vec::new();
        header(&mut buf, 1);

        write_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut buf, "qwen35moe");

        assert!(!scan_for_nextn_key(&buf));
    }

    #[test]
    fn skips_array_values_before_finding_key() {
        let mut buf = Vec::new();
        header(&mut buf, 2);

        // tokenizer.ggml.tokens = ["a", "b", "c"] (ARRAY of STRING)
        write_string(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        write_string(&mut buf, "a");
        write_string(&mut buf, "b");
        write_string(&mut buf, "c");

        write_string(&mut buf, "glm4moe.nextn_predict_layers");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());

        assert!(scan_for_nextn_key(&buf));
    }

    #[test]
    fn truncated_buffer_returns_false_not_panic() {
        let buf = vec![0x47, 0x47, 0x55, 0x46, 3, 0];
        assert!(!scan_for_nextn_key(&buf));
    }

    #[test]
    fn wrong_magic_returns_false() {
        let buf = vec![0u8; 32];
        assert!(!scan_for_nextn_key(&buf));
    }

    /// GGUF header with an explicit tensor count, for the arch tests.
    fn header_with_tensors(buf: &mut Vec<u8>, tensor_count: u64, kv_count: u64) {
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
    }

    fn write_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64]) {
        write_string(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // ggml type
        buf.extend_from_slice(&0u64.to_le_bytes()); // data offset
    }

    #[test]
    fn reads_the_architecture() {
        let mut buf = Vec::new();
        header(&mut buf, 1);
        write_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut buf, "qwen3");

        assert_eq!(scan_for_arch(&buf), Arch::Named("qwen3".into()));
        assert!(unsupported_reason(&scan_for_arch(&buf)).is_none());
    }

    #[test]
    fn finds_the_architecture_after_other_keys() {
        let mut buf = Vec::new();
        header(&mut buf, 2);
        write_string(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        write_string(&mut buf, "a");
        write_string(&mut buf, "b");

        write_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_string(&mut buf, "gemma3");

        assert_eq!(scan_for_arch(&buf), Arch::Named("gemma3".into()));
    }

    /// The Qwen-Image / ComfyUI shape: valid GGUF, zero metadata, diffusion
    /// tensors. llama-server reports `unknown model architecture: ''`.
    #[test]
    fn diffusion_export_has_no_architecture() {
        let mut buf = Vec::new();
        header_with_tensors(&mut buf, 3, 0);
        write_tensor(&mut buf, "img_in.weight", &[64, 4096]);
        write_tensor(
            &mut buf,
            "time_text_embed.timestep_embedder.linear_1.weight",
            &[256, 4096],
        );
        write_tensor(&mut buf, "transformer_blocks.0.attn.norm_q.weight", &[128]);

        let arch = scan_for_arch(&buf);
        assert_eq!(arch, Arch::Missing { diffusion: true });
        assert!(unsupported_reason(&arch)
            .unwrap()
            .contains("image-generation"));
    }

    #[test]
    fn metadata_less_gguf_without_diffusion_tensors_is_still_rejected() {
        let mut buf = Vec::new();
        header_with_tensors(&mut buf, 1, 0);
        write_tensor(&mut buf, "blk.0.attn_q.weight", &[4096, 4096]);

        let arch = scan_for_arch(&buf);
        assert_eq!(arch, Arch::Missing { diffusion: false });
        assert!(unsupported_reason(&arch).is_some());
    }

    /// A truncated range or a non-GGUF must never be reported as unsupported —
    /// that would block a perfectly good model on a flaky probe.
    #[test]
    fn unreadable_header_is_not_a_rejection() {
        assert_eq!(scan_for_arch(&[0u8; 32]), Arch::Unreadable);
        assert_eq!(scan_for_arch(&[]), Arch::Unreadable);

        let mut truncated = Vec::new();
        header(&mut truncated, 4);
        write_string(&mut truncated, "general.name");
        assert_eq!(scan_for_arch(&truncated), Arch::Unreadable);

        assert!(unsupported_reason(&Arch::Unreadable).is_none());
    }
}
