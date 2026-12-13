//! Loopback HTTP client for sidecar health checks and active-job queries/cancellation.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::supervisor::EngineEndpoint;
use serde::Deserialize;
use std::time::{Duration, Instant};

const ACTIVE_JOBS_PAGE_LIMIT: usize = 1000;

/// Lightweight summary of an active (`running` or `queued`) Python engine job.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ActiveJobSummary {
    pub id: String,
    pub kind: String,
    pub status: String,
}

#[derive(Debug, Deserialize)]
struct ActiveJobsPage {
    #[serde(default, alias = "items")]
    rows: Vec<ActiveJobSummary>,
    #[serde(default)]
    total: usize,
}

/// Build a `ureq::Agent` for loopback `127.0.0.1` calls with env proxy resolution disabled so
/// `HTTP_PROXY`/`ALL_PROXY` never leaks `Bearer <FUSED_TOKEN>` off-box or breaks loopback probes.
#[must_use]
pub(crate) fn loopback_agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .proxy(None)
        .build()
        .new_agent()
}

/// Probe `GET /api/v1/health` on the local sidecar port via `ureq` with a 2-second timeout.
#[must_use]
pub fn check_health(port: u16) -> bool {
    loopback_agent(Duration::from_secs(2))
        .get(&format!("http://127.0.0.1:{port}/api/v1/health"))
        .call()
        .is_ok_and(|resp| resp.status().as_u16() == 200)
}

fn fetch_jobs_by_status(
    endpoint: &EngineEndpoint,
    status_filter: &str,
    timeout: Duration,
) -> Option<Vec<ActiveJobSummary>> {
    let deadline = Instant::now() + timeout;
    let mut offset = 0usize;
    let mut all_rows = Vec::new();
    loop {
        let remaining = deadline.checked_duration_since(Instant::now())?;
        if remaining.is_zero() {
            return None;
        }
        let agent = loopback_agent(remaining);
        let url = if offset == 0 {
            format!(
                "{}/jobs?status={status_filter}&limit={ACTIVE_JOBS_PAGE_LIMIT}",
                endpoint.base_url
            )
        } else {
            format!(
                "{}/jobs?status={status_filter}&offset={offset}&limit={ACTIVE_JOBS_PAGE_LIMIT}",
                endpoint.base_url
            )
        };
        let mut resp = agent
            .get(&url)
            .header("Authorization", &format!("Bearer {}", endpoint.token))
            .call()
            .ok()?;
        if resp.status().as_u16() != 200 {
            return None;
        }
        let page = resp.body_mut().read_json::<ActiveJobsPage>().ok()?;
        let fetched = page.rows.len();
        all_rows.extend(page.rows);
        if fetched < ACTIVE_JOBS_PAGE_LIMIT || offset + fetched >= page.total {
            return Some(all_rows);
        }
        offset += fetched;
    }
}

/// Try querying active (`running` and `queued`) jobs concurrently from the local Python sidecar.
/// Returns `None` if either status query fails or times out.
#[must_use]
pub fn try_fetch_active_jobs(
    endpoint: &EngineEndpoint,
    timeout: Duration,
) -> Option<Vec<ActiveJobSummary>> {
    let (running, queued) = std::thread::scope(|s| {
        let running_h = s.spawn(|| fetch_jobs_by_status(endpoint, "running", timeout));
        let queued_h = s.spawn(|| fetch_jobs_by_status(endpoint, "queued", timeout));
        (
            running_h.join().ok().flatten(),
            queued_h.join().ok().flatten(),
        )
    });
    let mut jobs = running?;
    for job in queued? {
        if !jobs.iter().any(|existing| existing.id == job.id) {
            jobs.push(job);
        }
    }
    Some(jobs)
}

/// Query active (`running` and `queued`) jobs from the local Python sidecar.
/// Returns an empty list if no project is open or the sidecar is unreachable.
#[must_use]
pub fn fetch_active_jobs(endpoint: &EngineEndpoint, timeout: Duration) -> Vec<ActiveJobSummary> {
    try_fetch_active_jobs(endpoint, timeout).unwrap_or_default()
}

/// Request cancellation for all `jobs` and wait up to `drain_timeout` for them to finish cleanly.
/// Returns `true` when both `running` and `queued` queries succeed with zero active jobs before
/// `drain_timeout`; keeps polling across transient HTTP errors or timeouts.
#[must_use]
pub fn cancel_and_drain_jobs(
    endpoint: &EngineEndpoint,
    jobs: &[ActiveJobSummary],
    drain_timeout: Duration,
) -> bool {
    if jobs.is_empty() {
        return true;
    }
    let cancel_agent = loopback_agent(Duration::from_millis(500));
    // Cancel queued jobs before running jobs so the FIFO worker cannot dequeue another job mid-drain.
    for job in jobs
        .iter()
        .filter(|j| j.status != "running")
        .chain(jobs.iter().filter(|j| j.status == "running"))
    {
        let _ = cancel_agent
            .post(&format!("{}/jobs/{}/cancel", endpoint.base_url, job.id))
            .header("Authorization", &format!("Bearer {}", endpoint.token))
            .send_empty();
    }
    let deadline = Instant::now() + drain_timeout;
    loop {
        if matches!(
            try_fetch_active_jobs(endpoint, Duration::from_millis(500)),
            Some(ref active) if active.is_empty()
        ) {
            return true;
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        std::thread::sleep(rem.min(Duration::from_millis(100)));
    }
}
