//! Text-only copies of MLX checkpoints, for the phone's tachyon runtime.
//!
//! The published Qwen3.5 conversions keep the vision tower in the same
//! `model.safetensors` as the text model, interleaved with it tensor by
//! tensor: about a third of the file, which the text runtime never reads.
//! The phone fetches only the text tensors with range requests and writes
//! them as a smaller safetensors file whose header lists only them. That
//! file's bytes depend only on the source file, so its SHA-256 is pinned
//! like a whole file's.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio::io::AsyncWriteExt;

type Res<T> = Result<T, String>;

/// The weights file, in the repo and in the phone's copy.
pub const WEIGHTS: &str = "model.safetensors";

/// Text tensors closer than this in the source share one request; the bytes
/// between them are read and dropped. On the Qwen3.5 conversions it halves
/// the requests for under 1 MB of extra reading.
const GAP: u64 = 1 << 20;

/// The first request, which holds the whole header of these checkpoints.
const HEAD_GUESS: u64 = 256 << 10;

/// Tensors the text model does not read.
fn dropped(name: &str) -> bool {
    ["vision_tower.", "model.visual.", "visual."]
        .iter()
        .any(|p| name.starts_with(p))
}

/// A run of source bytes the copy keeps, in the copy's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub src: u64,
    pub len: u64,
}

#[derive(Debug, PartialEq)]
pub struct Plan {
    /// The copy's first bytes: the header length and the header.
    pub head: Vec<u8>,
    pub segs: Vec<Seg>,
    /// The copy's size.
    pub bytes: u64,
}

/// The copy of a checkpoint whose header is `header` and whose data starts
/// at byte `data_start` of the source: the kept tensors in source order,
/// packed, under a header that lists only them.
pub fn plan(header: &[u8], data_start: u64) -> Res<Plan> {
    let bad = |m: String| format!("The checkpoint header is not valid: {m}.");
    let all: Map<String, Value> = serde_json::from_slice(header).map_err(|e| bad(e.to_string()))?;
    let mut out = Map::new();
    let mut kept = Vec::new();
    for (name, info) in all {
        if name == "__metadata__" {
            out.insert(name, info);
            continue;
        }
        if dropped(&name) {
            continue;
        }
        let range = info["data_offsets"]
            .as_array()
            .and_then(|r| Some((r.first()?.as_u64()?, r.get(1)?.as_u64()?)))
            .filter(|(a, b)| a <= b)
            .ok_or_else(|| bad(format!("{name} has no data range")))?;
        kept.push((range, name, info));
    }
    if kept.is_empty() {
        return Err(bad("no text tensors".into()));
    }
    kept.sort_by_key(|(range, _, _)| *range);
    let mut segs: Vec<Seg> = Vec::new();
    let mut pos = 0u64;
    let mut end = 0u64;
    for ((a, b), name, mut info) in kept {
        if a < end {
            return Err(bad(format!("{name} overlaps another tensor")));
        }
        end = b;
        let len = b - a;
        info["data_offsets"] = json!([pos, pos + len]);
        out.insert(name, info);
        let src = data_start + a;
        match segs.last_mut() {
            Some(s) if s.src + s.len == src => s.len += len,
            _ if len > 0 => segs.push(Seg { src, len }),
            _ => {}
        }
        pos += len;
    }
    let mut json = serde_json::to_vec(&Value::Object(out)).map_err(|e| bad(e.to_string()))?;
    // Padding keeps the data 8-byte aligned, as safetensors writers do.
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut head = (json.len() as u64).to_le_bytes().to_vec();
    head.extend_from_slice(&json);
    let bytes = head.len() as u64 + pos;
    Ok(Plan { head, segs, bytes })
}

/// The segments still to write once `done` data bytes are written.
pub fn rest(segs: &[Seg], mut done: u64) -> Vec<Seg> {
    let mut out = Vec::new();
    for s in segs {
        if done >= s.len {
            done -= s.len;
            continue;
        }
        out.push(Seg {
            src: s.src + done,
            len: s.len - done,
        });
        done = 0;
    }
    out
}

/// One range request: source bytes `start..end` and the segments in them.
#[derive(Debug, PartialEq)]
pub struct Request {
    pub start: u64,
    pub end: u64,
    pub segs: Vec<Seg>,
}

pub fn requests(segs: &[Seg]) -> Vec<Request> {
    let mut out: Vec<Request> = Vec::new();
    for &s in segs {
        match out.last_mut() {
            Some(r) if s.src >= r.end && s.src - r.end <= GAP => {
                r.end = s.src + s.len;
                r.segs.push(s);
            }
            _ => out.push(Request {
                start: s.src,
                end: s.src + s.len,
                segs: vec![s],
            }),
        }
    }
    out
}

/// Cuts the kept bytes out of one request's body as it arrives.
struct Cut {
    segs: std::collections::VecDeque<Seg>,
    /// The source offset of the next body byte.
    pos: u64,
}

impl Cut {
    fn new(r: &Request) -> Self {
        Self {
            segs: r.segs.iter().copied().collect(),
            pos: r.start,
        }
    }

    /// The kept parts of `chunk`, in order.
    fn take<'a>(&mut self, mut chunk: &'a [u8]) -> Vec<&'a [u8]> {
        let mut out = Vec::new();
        while !chunk.is_empty() {
            let Some(s) = self.segs.front_mut() else {
                self.pos += chunk.len() as u64;
                break;
            };
            if self.pos < s.src {
                let skip = ((s.src - self.pos) as usize).min(chunk.len());
                chunk = &chunk[skip..];
                self.pos += skip as u64;
                continue;
            }
            let n = (s.len as usize).min(chunk.len());
            out.push(&chunk[..n]);
            chunk = &chunk[n..];
            self.pos += n as u64;
            s.src += n as u64;
            s.len -= n as u64;
            if s.len == 0 {
                self.segs.pop_front();
            }
        }
        out
    }

    fn done(&self) -> bool {
        self.segs.is_empty()
    }
}

/// Requests `start..end` of `url`; the server must answer with that range.
async fn ranged(http: &reqwest::Client, url: &str, start: u64, end: u64) -> Res<reqwest::Response> {
    let resp = http
        .get(url)
        .header(reqwest::header::RANGE, format!("bytes={start}-{}", end - 1))
        .send()
        .await
        .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
    match resp.status() {
        reqwest::StatusCode::PARTIAL_CONTENT => Ok(resp),
        s if s.is_success() => Err("Hugging Face sent the whole file instead of a part.".into()),
        s => Err(format!("Hugging Face answered {s}.")),
    }
}

/// The checkpoint's header and the offset its data starts at, read from
/// `url`, and the URL the file is served from after redirects.
pub async fn header(http: &reqwest::Client, url: &str) -> Res<(Vec<u8>, u64, String)> {
    let resp = ranged(http, url, 0, HEAD_GUESS).await?;
    let served = resp.url().to_string();
    let mut got = resp
        .bytes()
        .await
        .map_err(|e| format!("The download broke off: {}", e.without_url()))?
        .to_vec();
    if got.len() < 8 {
        return Err("The checkpoint is too short to be safetensors.".into());
    }
    let n = u64::from_le_bytes(got[..8].try_into().unwrap());
    if n > 64 << 20 {
        return Err("The checkpoint header is implausibly large.".into());
    }
    let end = 8 + n;
    if (got.len() as u64) < end {
        let more = ranged(http, &served, got.len() as u64, end).await?;
        got.extend_from_slice(
            &more
                .bytes()
                .await
                .map_err(|e| format!("The download broke off: {}", e.without_url()))?,
        );
    }
    if (got.len() as u64) < end {
        return Err("The checkpoint header was cut short.".into());
    }
    got.truncate(end as usize);
    Ok((got.split_off(8), end, served))
}

async fn starts_with(path: &Path, head: &[u8]) -> bool {
    use tokio::io::AsyncReadExt;
    let mut got = vec![0u8; head.len()];
    match tokio::fs::File::open(path).await {
        Ok(mut f) => f.read_exact(&mut got).await.is_ok() && got == head,
        Err(_) => false,
    }
}

/// Writes the text-only copy of the weights at `url` into `part`, resuming
/// what `part` already holds; `expect` is the copy's size when known.
/// Reports bytes written and the total to `on`. Returns the copy's size.
pub async fn download(
    http: &reqwest::Client,
    url: &str,
    part: &Path,
    expect: Option<u64>,
    cancel: &AtomicBool,
    mut on: impl FnMut(u64, u64),
) -> Res<u64> {
    let (header, data_start, mut served) = header(http, url).await?;
    let plan = plan(&header, data_start)?;
    if expect.is_some_and(|b| b != plan.bytes) {
        return Err("The model on Hugging Face is not the one the app expects.".into());
    }
    let mut have = tokio::fs::metadata(part).await.map_or(0, |f| f.len());
    // A part shorter than the head, or one past the end, starts over; a
    // part whose head differs is from another checkpoint.
    let same_head =
        have >= plan.head.len() as u64 && have <= plan.bytes && starts_with(part, &plan.head).await;
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(same_head)
        .truncate(!same_head)
        .open(part)
        .await
        .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
    if !same_head {
        file.write_all(&plan.head)
            .await
            .map_err(|e| format!("cannot write the model: {e}"))?;
        have = plan.head.len() as u64;
    }
    let todo = rest(&plan.segs, have - plan.head.len() as u64);
    on(have, plan.bytes);
    let mut told = std::time::Instant::now();
    for r in requests(&todo) {
        let resp = match ranged(http, &served, r.start, r.end).await {
            Ok(resp) => resp,
            // A signed CDN address expires; the repo's address signs anew.
            Err(_) => {
                let resp = ranged(http, url, r.start, r.end).await?;
                served = resp.url().to_string();
                resp
            }
        };
        let mut cut = Cut::new(&r);
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                file.flush().await.ok();
                return Err("Download paused.".into());
            }
            let chunk =
                chunk.map_err(|e| format!("The download broke off: {}", e.without_url()))?;
            for piece in cut.take(&chunk) {
                file.write_all(piece)
                    .await
                    .map_err(|e| format!("cannot write the model: {e}"))?;
                have += piece.len() as u64;
            }
            if told.elapsed() > std::time::Duration::from_millis(400) {
                told = std::time::Instant::now();
                on(have, plan.bytes);
            }
        }
        if !cut.done() {
            file.flush().await.ok();
            return Err("The download broke off; try again to resume.".into());
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    on(have, plan.bytes);
    if have != plan.bytes {
        return Err(format!(
            "The download ended at {have} of {} bytes; try again to resume.",
            plan.bytes
        ));
    }
    Ok(plan.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors file: the vision tensor sits between the text ones.
    fn source() -> Vec<u8> {
        let header = json!({
            "__metadata__": {"format": "mlx"},
            "language_model.model.a": {"dtype": "U32", "shape": [2], "data_offsets": [0, 8]},
            "vision_tower.v": {"dtype": "U32", "shape": [3], "data_offsets": [8, 20]},
            "language_model.model.b": {"dtype": "BF16", "shape": [4], "data_offsets": [20, 28]},
            "language_model.model.c": {"dtype": "BF16", "shape": [2], "data_offsets": [28, 32]},
        });
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(&h);
        f.extend((0u8..32).collect::<Vec<_>>());
        f
    }

    fn split(f: &[u8]) -> (&[u8], u64) {
        let n = u64::from_le_bytes(f[..8].try_into().unwrap());
        (&f[8..8 + n as usize], 8 + n)
    }

    /// Builds the copy from the source the way [`download`] does, one
    /// request at a time, in chunks of `chunk` bytes.
    fn copy(f: &[u8], segs: &[Seg], chunk: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for r in requests(segs) {
            let mut cut = Cut::new(&r);
            for c in f[r.start as usize..r.end as usize].chunks(chunk) {
                for piece in cut.take(c) {
                    out.extend_from_slice(piece);
                }
            }
            assert!(cut.done());
        }
        out
    }

    #[test]
    fn the_copy_lists_and_holds_only_the_text_tensors() {
        let f = source();
        let (header, start) = split(&f);
        let p = plan(header, start).unwrap();
        assert_eq!(
            p.segs,
            vec![
                Seg { src: start, len: 8 },
                Seg {
                    src: start + 20,
                    len: 12
                },
            ]
        );
        let mut copy_bytes = p.head.clone();
        copy_bytes.extend(copy(&f, &p.segs, 5));
        assert_eq!(copy_bytes.len() as u64, p.bytes);
        let (h, s) = split(&copy_bytes);
        assert_eq!(s % 8, 0);
        let h: Value = serde_json::from_slice(h).unwrap();
        assert!(h.get("vision_tower.v").is_none());
        assert_eq!(h["__metadata__"]["format"], "mlx");
        assert_eq!(h["language_model.model.a"]["data_offsets"], json!([0, 8]));
        assert_eq!(h["language_model.model.b"]["data_offsets"], json!([8, 16]));
        assert_eq!(h["language_model.model.c"]["data_offsets"], json!([16, 20]));
        let data = &copy_bytes[s as usize..];
        assert_eq!(&data[..8], &(0u8..8).collect::<Vec<_>>()[..]);
        assert_eq!(&data[8..], &(20u8..32).collect::<Vec<_>>()[..]);
        // The same source always gives the same bytes: the pinned hash holds.
        assert_eq!(plan(header, start).unwrap(), p);
    }

    #[test]
    fn a_resumed_copy_matches_one_written_at_once() {
        let f = source();
        let (header, start) = split(&f);
        let p = plan(header, start).unwrap();
        let whole = copy(&f, &p.segs, 64);
        for done in 0..whole.len() as u64 {
            let mut resumed = whole[..done as usize].to_vec();
            resumed.extend(copy(&f, &rest(&p.segs, done), 3));
            assert_eq!(resumed, whole, "resumed after {done} bytes");
        }
    }

    #[test]
    fn near_segments_share_a_request_and_far_ones_do_not() {
        let segs = [
            Seg { src: 0, len: 10 },
            Seg {
                src: 10 + GAP,
                len: 5,
            },
            Seg {
                src: 15 + 2 * GAP + 1,
                len: 5,
            },
        ];
        let r = requests(&segs);
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].start, r[0].end, r[0].segs.len()), (0, 15 + GAP, 2));
        assert_eq!(r[1].segs, vec![segs[2]]);
    }

    #[test]
    fn broken_headers_are_refused() {
        assert!(plan(b"not json", 8).is_err());
        assert!(plan(br#"{"vision_tower.v": {"data_offsets": [0, 4]}}"#, 8).is_err());
        let overlap = br#"{"a": {"data_offsets": [0, 8]}, "b": {"data_offsets": [4, 12]}}"#;
        assert!(plan(overlap, 8).is_err());
        assert!(plan(br#"{"a": {"data_offsets": [8, 4]}}"#, 8).is_err());
    }

    /// Writes the copy of a local checkpoint and prints its size and SHA-256,
    /// for pinning a model in the list:
    /// `TACHYON_TEXT_ONLY_SRC=<dir>/model.safetensors cargo test --lib
    /// pin_a_local_checkpoint -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn pin_a_local_checkpoint() {
        use sha2::{Digest, Sha256};
        let src = std::env::var("TACHYON_TEXT_ONLY_SRC").expect("TACHYON_TEXT_ONLY_SRC");
        let f = std::fs::read(&src).unwrap();
        let (header, start) = split(&f);
        let p = plan(header, start).unwrap();
        let mut h = Sha256::new();
        h.update(&p.head);
        for s in &p.segs {
            h.update(&f[s.src as usize..(s.src + s.len) as usize]);
        }
        let sum: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        println!(
            "bytes {} sha256 {sum} requests {}",
            p.bytes,
            requests(&p.segs).len()
        );
    }

    /// Downloads the copy over HTTP, as the phone does:
    /// `TACHYON_TEXT_ONLY_URL=<resolve url> TACHYON_TEXT_ONLY_OUT=<file>
    /// cargo test --lib download_over_http -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn download_over_http() {
        let url = std::env::var("TACHYON_TEXT_ONLY_URL").expect("TACHYON_TEXT_ONLY_URL");
        let out = std::env::var("TACHYON_TEXT_ONLY_OUT").expect("TACHYON_TEXT_ONLY_OUT");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let http = crate::gguf_hub::client();
        let cancel = AtomicBool::new(false);
        let t0 = std::time::Instant::now();
        let bytes = rt
            .block_on(download(
                &http,
                &url,
                Path::new(&out),
                None,
                &cancel,
                |_, _| {},
            ))
            .unwrap();
        println!("bytes {bytes} in {:.1} s", t0.elapsed().as_secs_f64());
    }
}
