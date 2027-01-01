// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah and Concat contributors

//! Automatic low-resolution video proxies for smooth preview and scrubbing.
//!
//! Proxies are video-only, intra-frame MPEG-4 Part 2 copies written under
//! `<project>/cache/proxy/` so every frame is a single decode away. Audio
//! playback and final exports continue to read the original media (or an
//! Enhanced copy when active); only [`crate::preview::Monitor`] maps original
//! paths to their ready proxy paths when requesting preview, prefetch, and
//! upcoming-cut frames.
//!
//! Tuned for low-end laptops (e.g. dual-core CPU, 8 GB RAM):
//! - At most one proxy transcode runs at a time (`SingleFlight`).
//! - Runs on software decode/encode with one thread each so it does not starve
//!   the monitor, timeline UI, or hardware video decoder/VRAM.
//! - Target size fits within 960x540 (landscape) or 540x960 (portrait) while
//!   preserving aspect ratio and even dimensions.
//! - Files are written to a `.part.mp4` temporary path and atomically renamed
//!   into place only after encoding succeeds, so incomplete or cancelled jobs
//!   never masquerade as usable proxies.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, UNIX_EPOCH};

use concat_core::Halt;
use concat_media::{
    ColorRange, DecodeOptions, Decoder, EncodeOptions, Encoder, FrameSink, FrameSource, RateMode,
    VideoCodec,
};

use crate::jobs::SingleFlight;

/// Subfolder under `<project>/cache/` holding regenerable video proxies.
pub const PROXY_SUBDIR: &str = "proxy";

/// Maximum long edge of a generated proxy in pixels.
pub const MAX_LONG_EDGE: u32 = 960;

/// Maximum short edge of a generated proxy in pixels.
pub const MAX_SHORT_EDGE: u32 = 540;

/// Quantiser seed for `VideoCodec::WORKING` (MPEG-4 Part 2).
/// At CRF 23, `mpeg4_quantiser` maps to q=7: compact, fast to encode, and
/// crisp enough for half-resolution editing previews.
pub const PROXY_CRF: u8 = 23;

/// Version tag folded into proxy cache keys so incompatible parameter changes
/// regenerate clean proxies instead of reusing stale files.
const PROXY_SPEC_VERSION: &str = "v1:960x540:mpeg4:crf23:gop1";

/// Request to ensure a proxy exists for one video file in a project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxyRequest {
    /// Absolute path to the project folder.
    pub project: PathBuf,
    /// Original media file path on disk.
    pub source: PathBuf,
    /// Destination cache path returned by [`target_for`].
    pub target: PathBuf,
}

/// Reason a media item did not receive a proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// Source lives inside the project's `cache/` directory (derived media or proxy).
    InProjectCache,
    /// File has no video stream.
    NoVideo,
    /// Source carries an alpha channel, which MPEG-4 Part 2 cannot represent.
    HasAlpha,
    /// Source already fits within the proxy target size.
    AlreadySmall,
    /// Source has invalid or zero frame rate.
    InvalidFrameRate,
}

/// Result of attempting to ensure a proxy for one source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProxyOutcome {
    /// A verified proxy file is ready on disk at `proxy`.
    Ready { source: PathBuf, proxy: PathBuf },
    /// Proxy generation was intentionally skipped; keep using `source`.
    Skipped { source: PathBuf, reason: SkipReason },
}

/// Background proxy builder: single-flight, deduplicated, and cancellable.
pub struct Proxies {
    gate: Arc<SingleFlight>,
    in_flight: Mutex<HashSet<PathBuf>>,
    idle_lock: Mutex<usize>,
    idle_cv: Condvar,
}

impl Default for Proxies {
    fn default() -> Self {
        Self::new()
    }
}

impl Proxies {
    /// Creates an idle proxy builder.
    pub fn new() -> Self {
        Self {
            gate: Arc::new(SingleFlight::new()),
            in_flight: Mutex::new(HashSet::new()),
            idle_lock: Mutex::new(0),
            idle_cv: Condvar::new(),
        }
    }

    /// Whether a proxy transcode is currently running.
    pub fn is_busy(&self) -> bool {
        self.gate.is_busy()
    }

    /// Whether `target` is currently being generated.
    pub fn is_active(&self, target: &Path) -> bool {
        self.in_flight
            .lock()
            .map(|set| set.contains(target))
            .unwrap_or(false)
    }

    /// Requests cancellation of the active proxy transcode, if any.
    pub fn cancel(&self) {
        self.gate.cancel();
    }

    /// Waits briefly for an active proxy transcode to exit (for example after
    /// [`Proxies::cancel`] before clearing `cache/proxy/` on Windows).
    /// Returns `true` if idle before `timeout`.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let mut active = self
            .idle_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let deadline = std::time::Instant::now() + timeout;
        while *active > 0 {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (guard, timed_out) = self
                .idle_cv
                .wait_timeout(active, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            active = guard;
            if timed_out.timed_out() && *active > 0 {
                return false;
            }
        }
        true
    }

    /// Ensures a proxy exists for `request`, returning immediately when a valid
    /// cached proxy is already present on disk. Blocks while transcoding, so
    /// run this on the background scheduler lane.
    pub fn ensure(
        &self,
        request: &ProxyRequest,
        progress: &mut dyn FnMut(f32),
    ) -> Result<ProxyOutcome, Halt> {
        if is_in_project_cache(&request.project, &request.source) {
            return Ok(ProxyOutcome::Skipped {
                source: request.source.clone(),
                reason: SkipReason::InProjectCache,
            });
        }
        if is_ready_proxy(&request.target) {
            return Ok(ProxyOutcome::Ready {
                source: request.source.clone(),
                proxy: request.target.clone(),
            });
        }
        if !request.source.is_file() {
            return Err(Halt::Failed(format!(
                "source media not found: {}",
                request.source.display()
            )));
        }

        // Prevent duplicate work for the same destination path.
        {
            let mut active = self
                .in_flight
                .lock()
                .map_err(|_| Halt::Failed("proxy state poisoned".to_owned()))?;
            if !active.insert(request.target.clone()) {
                return Err(Halt::Failed("proxy already in progress".to_owned()));
            }
        }
        let _active_guard = ActiveTargetGuard {
            owner: self,
            target: request.target.clone(),
        };

        let job = self.gate.begin("proxy").map_err(Halt::Failed)?;
        let _idle_guard = IdleGuard::enter(self);

        if job.cancelled() {
            return Err(Halt::Cancelled);
        }

        let info = concat_media::probe(&request.source)
            .map_err(|error| Halt::Failed(format!("probe failed: {error}")))?;
        let Some(video) = info.video.as_ref() else {
            return Ok(ProxyOutcome::Skipped {
                source: request.source.clone(),
                reason: SkipReason::NoVideo,
            });
        };
        if video.alpha {
            return Ok(ProxyOutcome::Skipped {
                source: request.source.clone(),
                reason: SkipReason::HasAlpha,
            });
        }
        let Some((target_width, target_height)) = proxy_size(video.width, video.height) else {
            return Ok(ProxyOutcome::Skipped {
                source: request.source.clone(),
                reason: SkipReason::AlreadySmall,
            });
        };
        let rate = if video.frame_rate.fps().numerator() > 0 && video.frame_rate.fps().denominator() > 0 {
            video.frame_rate
        } else if video.cadence.fps().numerator() > 0 && video.cadence.fps().denominator() > 0 {
            video.cadence
        } else {
            return Ok(ProxyOutcome::Skipped {
                source: request.source.clone(),
                reason: SkipReason::InvalidFrameRate,
            });
        };

        if let Some(parent) = request.target.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                Halt::Failed(format!("cannot create {}: {error}", parent.display()))
            })?;
        }

        // Re-check after acquiring the slot in case a previous run finished it.
        if is_ready_proxy(&request.target) {
            return Ok(ProxyOutcome::Ready {
                source: request.source.clone(),
                proxy: request.target.clone(),
            });
        }

        let partial = partial_path(&request.target);
        let _ = std::fs::remove_file(&partial);

        let expected_frames = info
            .duration
            .map(|duration| (duration.as_f64() * rate.fps().as_f64()).max(1.0));

        let decode_options = DecodeOptions::default()
            .in_software()
            .threaded(1)
            .scaled_to(target_width, target_height)
            .at_rate(rate);
        let mut decoder = Decoder::open(&request.source, &decode_options)
            .map_err(|error| Halt::Failed(format!("open decoder failed: {error}")))?;

        let encode_options = proxy_encode_options();
        let mut encoder =
            Encoder::create(&partial, target_width, target_height, rate, &encode_options)
                .map_err(|error| Halt::Failed(format!("open encoder failed: {error}")))?;

        progress(0.0);
        let mut written = 0u64;
        let transcode = (|| -> Result<(), Halt> {
            loop {
                if job.cancelled() {
                    return Err(Halt::Cancelled);
                }
                let Some(frame) = decoder
                    .next_frame()
                    .map_err(|error| Halt::Failed(format!("decode failed: {error}")))?
                else {
                    break;
                };
                if job.cancelled() {
                    return Err(Halt::Cancelled);
                }
                encoder
                    .write_frame(&frame)
                    .map_err(|error| Halt::Failed(format!("encode failed: {error}")))?;
                written += 1;
                if let Some(expected) = expected_frames {
                    progress(((written as f64) / expected).clamp(0.0, 0.99) as f32);
                }
            }
            if written == 0 {
                return Err(Halt::Failed("source produced no video frames".to_owned()));
            }
            if job.cancelled() {
                return Err(Halt::Cancelled);
            }
            encoder
                .finish()
                .map_err(|error| Halt::Failed(format!("finish proxy failed: {error}")))?;
            Ok(())
        })();

        if let Err(error) = transcode {
            drop(encoder);
            let _ = std::fs::remove_file(&partial);
            return Err(error);
        }
        drop(encoder);

        if job.cancelled() {
            let _ = std::fs::remove_file(&partial);
            return Err(Halt::Cancelled);
        }

        if let Err(error) = replace_file(&partial, &request.target) {
            let _ = std::fs::remove_file(&partial);
            return Err(Halt::Failed(error));
        }

        progress(1.0);
        log::info!(
            "proxy: built {}x{} proxy for {} ({written} frames) at {}",
            target_width,
            target_height,
            request.source.display(),
            request.target.display()
        );
        Ok(ProxyOutcome::Ready {
            source: request.source.clone(),
            proxy: request.target.clone(),
        })
    }
}

struct ActiveTargetGuard<'a> {
    owner: &'a Proxies,
    target: PathBuf,
}

impl Drop for ActiveTargetGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.owner.in_flight.lock() {
            active.remove(&self.target);
        }
    }
}

struct IdleGuard<'a> {
    owner: &'a Proxies,
}

impl<'a> IdleGuard<'a> {
    fn enter(owner: &'a Proxies) -> Self {
        let mut active = owner
            .idle_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active += 1;
        Self { owner }
    }
}

impl Drop for IdleGuard<'_> {
    fn drop(&mut self) {
        let mut active = self
            .owner
            .idle_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.owner.idle_cv.notify_all();
        }
    }
}

/// Software-only, single-threaded intra-frame MPEG-4 encoding options tuned
/// for low CPU/RAM overhead and instant scrubbing.
pub fn proxy_encode_options() -> EncodeOptions {
    EncodeOptions {
        codec: VideoCodec::WORKING,
        preset: "ultrafast".to_owned(),
        crf: PROXY_CRF,
        rate_mode: RateMode::Vbr,
        bitrate_kbps: 0,
        ten_bit: false,
        color_range: ColorRange::Limited,
        hardware: false,
        threads: 1,
        software_only: true,
    }
}

/// Computes the proxy dimensions for a video with displayed size `(width, height)`.
///
/// Landscape media fits within `960x540` and portrait media fits within
/// `540x960` (same pixel budget, aspect ratio preserved, rounded down to even
/// dimensions with a minimum of 2x2). Returns `None` when the source already
/// fits within that budget or has zero size.
pub fn proxy_size(width: u32, height: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let (max_w, max_h) = if width >= height {
        (MAX_LONG_EDGE, MAX_SHORT_EDGE)
    } else {
        (MAX_SHORT_EDGE, MAX_LONG_EDGE)
    };
    if width <= max_w && height <= max_h {
        return None;
    }
    let scale = (f64::from(max_w) / f64::from(width)).min(f64::from(max_h) / f64::from(height));
    let even = |value: f64| -> u32 { ((value.round() as u32).max(2)) & !1 };
    let target_w = even(f64::from(width) * scale).min(max_w & !1).max(2);
    let target_h = even(f64::from(height) * scale).min(max_h & !1).max(2);
    if target_w >= width && target_h >= height {
        return None;
    }
    Some((target_w, target_h))
}

/// Directory storing project proxies: `<project>/cache/proxy`.
pub fn proxy_dir(project: &Path) -> PathBuf {
    project.join("cache").join(PROXY_SUBDIR)
}

/// Deterministic proxy file path under `<project>/cache/proxy/` keyed by the
/// proxy spec version, source path, file size, and modification time.
/// Returns `None` if `source` cannot be stat'ed.
pub fn target_for(project: &Path, source: &Path) -> Option<PathBuf> {
    let meta = std::fs::metadata(source).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|since| (since.as_secs(), since.subsec_nanos()))
        .unwrap_or((0, 0));
    let key = format!(
        "{PROXY_SPEC_VERSION}|{}|{}|{}.{}",
        source.to_string_lossy(),
        meta.len(),
        modified.0,
        modified.1
    );
    let hash = crate::media::fnv1a(key.as_bytes());
    Some(proxy_dir(project).join(format!("proxy-{hash:016x}.mp4")))
}

/// Whether `source` already lives inside `<project>/cache/` (for example an
/// Enhanced clip, a reversed clip, or a proxy itself).
pub fn is_in_project_cache(project: &Path, source: &Path) -> bool {
    let cache = project.join("cache");
    if source.starts_with(&cache) {
        return true;
    }
    if let (Ok(cache_canon), Ok(source_canon)) =
        (std::fs::canonicalize(&cache), std::fs::canonicalize(source))
    {
        return source_canon.starts_with(&cache_canon);
    }
    false
}

/// Whether a finished proxy file exists and is non-empty.
pub fn is_ready_proxy(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

fn partial_path(target: &Path) -> PathBuf {
    let stem = target
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("proxy");
    target.with_file_name(format!("{stem}.part.mp4"))
}

fn replace_file(partial: &Path, target: &Path) -> Result<(), String> {
    if target.exists() {
        let _ = std::fs::remove_file(target);
    }
    std::fs::rename(partial, target)
        .map_err(|error| format!("cannot move proxy to {}: {error}", target.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("concat-proxy-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn proxy_size_fits_budget_and_preserves_aspect_ratio() {
        assert_eq!(proxy_size(3840, 2160), Some((960, 540)));
        assert_eq!(proxy_size(1920, 1080), Some((960, 540)));
        assert_eq!(proxy_size(1280, 720), Some((960, 540)));
        assert_eq!(proxy_size(1080, 1920), Some((540, 960)));
        assert_eq!(proxy_size(1080, 1080), Some((540, 540)));
        assert_eq!(proxy_size(1080, 1350), Some((432, 540)));
        // Already within budget: no proxy needed.
        assert_eq!(proxy_size(960, 540), None);
        assert_eq!(proxy_size(854, 480), None);
        assert_eq!(proxy_size(540, 960), None);
        assert_eq!(proxy_size(0, 1080), None);
        assert_eq!(proxy_size(1920, 0), None);
        // Odd sizes remain even and within bounds.
        let (w, h) = proxy_size(1921, 1081).expect("scaled");
        assert!(w % 2 == 0 && h % 2 == 0);
        assert!(w <= MAX_LONG_EDGE && h <= MAX_SHORT_EDGE);
    }

    #[test]
    fn target_for_is_deterministic_and_invalidates_on_change() {
        let dir = scratch("target");
        let project = dir.join("proj");
        let media = dir.join("sample.mp4");
        std::fs::write(&media, b"original-bytes").expect("write");

        let first = target_for(&project, &media).expect("target");
        assert!(first.starts_with(project.join("cache").join("proxy")));
        assert_eq!(target_for(&project, &media), Some(first.clone()));
        assert_eq!(
            target_for(&project, &dir.join("missing.mp4")),
            None,
            "missing file has no target"
        );

        std::fs::write(&media, b"modified-bytes-longer").expect("rewrite");
        assert_ne!(target_for(&project, &media), Some(first));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_files_inside_project_cache() {
        let dir = scratch("cache-skip");
        let project = dir.join("proj");
        let cached = project.join("cache").join("reverse-abc.mp4");
        std::fs::create_dir_all(cached.parent().expect("parent")).expect("mkdir");
        std::fs::write(&cached, b"derived").expect("write");

        let outside = dir.join("clip.mp4");
        std::fs::write(&outside, b"source").expect("write");

        assert!(is_in_project_cache(&project, &cached));
        assert!(!is_in_project_cache(&project, &outside));

        let proxies = Proxies::new();
        let outcome = proxies
            .ensure(
                &ProxyRequest {
                    project: project.clone(),
                    source: cached.clone(),
                    target: target_for(&project, &cached).expect("target"),
                },
                &mut |_| {},
            )
            .expect("skip outcome");
        assert_eq!(
            outcome,
            ProxyOutcome::Skipped {
                source: cached,
                reason: SkipReason::InProjectCache,
            }
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn returns_existing_proxy_without_reencoding() {
        let dir = scratch("reuse");
        let project = dir.join("proj");
        let source = dir.join("clip.mp4");
        std::fs::write(&source, b"source").expect("write");
        let target = target_for(&project, &source).expect("target");
        std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
        std::fs::write(&target, b"existing-proxy-payload").expect("write proxy");

        let proxies = Proxies::new();
        let outcome = proxies
            .ensure(
                &ProxyRequest {
                    project,
                    source: source.clone(),
                    target: target.clone(),
                },
                &mut |_| {},
            )
            .expect("reused");
        assert_eq!(
            outcome,
            ProxyOutcome::Ready {
                source,
                proxy: target
            }
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_source_fails_cleanly_without_leaving_partial_or_target() {
        let dir = scratch("corrupt");
        let project = dir.join("proj");
        let source = dir.join("broken.mp4");
        std::fs::write(&source, b"not a valid video file").expect("write");
        let target = target_for(&project, &source).expect("target");

        let proxies = Proxies::new();
        let result = proxies.ensure(
            &ProxyRequest {
                project,
                source,
                target: target.clone(),
            },
            &mut |_| {},
        );
        assert!(matches!(result, Err(Halt::Failed(_))));
        assert!(!target.exists());
        assert!(!partial_path(&target).exists());
        assert!(!proxies.is_busy());
        assert!(proxies.wait_idle(Duration::from_millis(100)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn proxy_encode_options_are_low_overhead_and_limited_range() {
        let options = proxy_encode_options();
        assert_eq!(options.codec, VideoCodec::WORKING);
        assert_eq!(options.color_range, ColorRange::Limited);
        assert_eq!(options.threads, 1);
        assert!(!options.hardware);
        assert!(options.software_only);
        assert!(!options.ten_bit);
    }

    #[test]
    fn clear_cache_removes_proxy_files_and_partials() {
        let dir = scratch("clear-cache");
        let project = dir.join("proj");
        let pdir = proxy_dir(&project);
        std::fs::create_dir_all(&pdir).expect("mkdir");
        let ready = pdir.join("proxy-0123456789abcdef.mp4");
        let part = pdir.join("proxy-0123456789abcdef.part.mp4");
        std::fs::write(&ready, b"proxy").expect("write ready");
        std::fs::write(&part, b"partial").expect("write part");

        let removed = crate::projects::clear_cache(&project.to_string_lossy()).expect("clear");
        assert_eq!(removed, 2);
        assert!(!ready.exists());
        assert!(!part.exists());
        assert!(!pdir.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
