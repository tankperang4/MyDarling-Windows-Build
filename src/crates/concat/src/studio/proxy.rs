// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah and Concat contributors
//! Automatic low-resolution video proxies for preview, playback, and scrubbing.
//!
//! Only the monitor's video frame/prefetch/cut-warming paths read proxies
//! through `concat_host::preview::Monitor`. Audio playback (`sync_audio`) and
//! final exports (`panes::export`) continue to read original or Enhanced media.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use concat_core::Halt;
use concat_doc::model::MediaKind;
use concat_host::proxy::{self, ProxyOutcome, ProxyRequest};

use super::*;

/// Delay before retrying proxy scheduling when a previous project's cancelled
/// proxy job is still finishing its current frame.
const RETRY_BUSY_DELAY: Duration = Duration::from_millis(250);

/// Per-project automatic proxy bookkeeping owned by [`Studio`].
#[derive(Default)]
pub(super) struct ProxyState {
    /// Original source path currently being transcoded, if any.
    active: Option<PathBuf>,
    /// Bin media items already inspected (`media_id -> source_path`), avoiding
    /// filesystem stat calls on unrelated timeline edits.
    checked: HashMap<String, String>,
    /// Source paths awaiting background proxy creation (deduplicated).
    queue: VecDeque<PathBuf>,
    /// Source paths with a verified proxy registered on `Monitor`.
    ready: HashMap<PathBuf, PathBuf>,
    /// Source paths intentionally skipped (already small, alpha, in cache).
    skipped: HashSet<PathBuf>,
    /// Source paths whose proxy generation failed during this project session.
    failed: HashSet<PathBuf>,
    /// Single-shot timer used when waiting for a cancelled job to release the
    /// single-flight slot.
    retry_timer: slint::Timer,
}

impl Studio {
    /// Scans the bin for video media that changed since the last check,
    /// immediately attaches any valid proxy already cached on disk, and queues
    /// missing proxies one at a time on `Lane::Background`.
    pub(crate) fn ensure_proxies(&mut self) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let project = PathBuf::from(session.path());

        // Collect all current non-placeholder video items in the bin.
        let videos: Vec<(String, String)> = doc_view::bin(self.doc())
            .filter(|(_, item)| {
                item.kind == MediaKind::Video && !item.placeholder && !item.path.is_empty()
            })
            .map(|(id, item)| (id.to_string(), item.path.clone()))
            .collect();

        let current_ids: HashMap<&str, &str> = videos
            .iter()
            .map(|(id, path)| (id.as_str(), path.as_str()))
            .collect();
        let current_paths: HashSet<PathBuf> =
            videos.iter().map(|(_, path)| PathBuf::from(path)).collect();

        // Forget removed or relinked media items.
        self.proxy
            .checked
            .retain(|id, path| current_ids.get(id.as_str()) == Some(&path.as_str()));

        // Drop monitor proxy mappings for source paths no longer in the bin.
        let stale_sources: Vec<PathBuf> = self
            .proxy
            .ready
            .keys()
            .filter(|source| !current_paths.contains(*source))
            .cloned()
            .collect();
        for source in stale_sources {
            self.proxy.ready.remove(&source);
            self.host.monitor.remove_proxy(&source);
        }
        self.proxy
            .queue
            .retain(|source| current_paths.contains(source));
        self.proxy
            .skipped
            .retain(|source| current_paths.contains(source));
        self.proxy
            .failed
            .retain(|source| current_paths.contains(source));

        let mut attached_existing = false;
        for (id, raw_path) in videos {
            if self
                .proxy
                .checked
                .get(&id)
                .is_some_and(|prev| prev == &raw_path)
            {
                continue;
            }
            self.proxy.checked.insert(id, raw_path.clone());
            let source = PathBuf::from(&raw_path);
            if proxy::is_in_project_cache(&project, &source) {
                self.proxy.skipped.insert(source);
                continue;
            }
            if self.proxy.ready.contains_key(&source)
                || self.proxy.skipped.contains(&source)
                || self.proxy.failed.contains(&source)
                || self.proxy.active.as_ref() == Some(&source)
                || self.proxy.queue.contains(&source)
            {
                continue;
            }
            let Some(target) = proxy::target_for(&project, &source) else {
                continue;
            };
            if proxy::is_ready_proxy(&target) {
                log::info!(
                    "proxy: reusing cached proxy {} for {}",
                    target.display(),
                    source.display()
                );
                self.proxy.ready.insert(source.clone(), target.clone());
                self.host.monitor.set_proxy(source, target);
                attached_existing = true;
            } else {
                self.proxy.queue.push_back(source);
            }
        }

        if attached_existing {
            self.request_preview();
        }

        self.start_next_proxy(project);
    }

    /// Starts the next queued background proxy job if the slot is free.
    fn start_next_proxy(&mut self, project: PathBuf) {
        if self.proxy.active.is_some() {
            return;
        }
        if self.host.proxies.is_busy() {
            if !self.proxy.queue.is_empty() {
                self.proxy.retry_timer.start(
                    slint::TimerMode::SingleShot,
                    RETRY_BUSY_DELAY,
                    || {
                        crate::host::Shell::with(|shell, _| {
                            shell.studio.borrow_mut().ensure_proxies();
                        });
                    },
                );
            }
            return;
        }

        let next = loop {
            let Some(source) = self.proxy.queue.pop_front() else {
                return;
            };
            if self.proxy.ready.contains_key(&source)
                || self.proxy.skipped.contains(&source)
                || self.proxy.failed.contains(&source)
            {
                continue;
            }
            let Some(target) = proxy::target_for(&project, &source) else {
                self.proxy.failed.insert(source);
                continue;
            };
            if proxy::is_ready_proxy(&target) {
                self.proxy.ready.insert(source.clone(), target.clone());
                self.host.monitor.set_proxy(source, target);
                self.request_preview();
                continue;
            }
            break ProxyRequest {
                project: project.clone(),
                source,
                target,
            };
        };

        self.proxy.active = Some(next.source.clone());
        let proxies = Arc::clone(&self.host.proxies);
        spawn_long_in_project(
            move || {
                let source = next.source.clone();
                let result = proxies.ensure(&next, &mut |_| {});
                (source, result)
            },
            |studio, _, _, (source, result)| {
                studio.proxy.active = None;
                match result {
                    Ok(ProxyOutcome::Ready { source, proxy }) => {
                        let still_present = doc_view::bin(studio.doc()).any(|(_, item)| {
                            item.kind == MediaKind::Video
                                && !item.placeholder
                                && PathBuf::from(&item.path) == source
                        });
                        if still_present {
                            studio.proxy.ready.insert(source.clone(), proxy.clone());
                            studio.host.monitor.set_proxy(source, proxy);
                            studio.request_preview();
                        }
                    }
                    Ok(ProxyOutcome::Skipped { source, reason }) => {
                        log::debug!("proxy: skipped {} ({reason:?})", source.display());
                        studio.proxy.skipped.insert(source);
                    }
                    Err(Halt::Cancelled) => {
                        log::debug!("proxy: cancelled {}", source.display());
                    }
                    Err(Halt::Failed(error)) => {
                        log::warn!("proxy: failed for {}: {error}", source.display());
                        studio.proxy.failed.insert(source);
                    }
                }
                studio.ensure_proxies();
            },
        );
    }

    /// Cancels any active background proxy job and clears all proxy state and
    /// monitor mappings (used on project close and Clear Project Cache).
    pub(super) fn cancel_and_reset_proxies(&mut self) {
        self.host.proxies.cancel();
        self.proxy.retry_timer.stop();
        self.proxy.active = None;
        self.proxy.checked.clear();
        self.proxy.queue.clear();
        self.proxy.ready.clear();
        self.proxy.skipped.clear();
        self.proxy.failed.clear();
        self.host.monitor.clear_proxies();
    }
}
