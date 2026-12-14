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

fn fetch_active_jobs_pair(
    endpoint: &EngineEndpoint,
    timeout: Duration,
) -> (Option<Vec<ActiveJobSummary>>, Option<Vec<ActiveJobSummary>>) {
    std::thread::scope(|s| {
        let running_h = s.spawn(|| fetch_jobs_by_status(endpoint, "running", timeout));
        let queued_h = s.spawn(|| fetch_jobs_by_status(endpoint, "queued", timeout));
        (
            running_h.join().ok().flatten(),
            queued_h.join().ok().flatten(),
        )
    })
}

fn merge_active_jobs(
    running: Vec<ActiveJobSummary>,
    queued: Vec<ActiveJobSummary>,
) -> Vec<ActiveJobSummary> {
    let mut jobs = running;
    for job in queued {
        if !jobs.iter().any(|existing| existing.id == job.id) {
            jobs.push(job);
        }
    }
    jobs
}

/// Try querying active (`running` and `queued`) jobs concurrently from the local Python sidecar.
/// Returns `None` if either status query fails or times out.
#[must_use]
pub fn try_fetch_active_jobs(
    endpoint: &EngineEndpoint,
    timeout: Duration,
) -> Option<Vec<ActiveJobSummary>> {
    let (running, queued) = fetch_active_jobs_pair(endpoint, timeout);
    Some(merge_active_jobs(running?, queued?))
}

/// Query active (`running` and `queued`) jobs from the local Python sidecar.
/// Preserves confirmed active jobs if one status query succeeds while the other fails;
/// returns an empty list only when both queries fail or report zero active jobs.
#[must_use]
pub fn fetch_active_jobs(endpoint: &EngineEndpoint, timeout: Duration) -> Vec<ActiveJobSummary> {
    let (running, queued) = fetch_active_jobs_pair(endpoint, timeout);
    merge_active_jobs(running.unwrap_or_default(), queued.unwrap_or_default())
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn spawn_scripted_http(
        responses: Vec<(u16, String)>,
    ) -> (u16, Arc<AtomicUsize>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let handle = std::thread::spawn(move || {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                hits_bg.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        (port, hits, handle)
    }

    #[test]
    fn check_health_distinguishes_200_from_503_and_closed_port() {
        let (port, _, handle) = spawn_scripted_http(vec![
            (503, r#"{"status":"starting"}"#.to_string()),
            (200, r#"{"status":"ok"}"#.to_string()),
        ]);
        assert!(!check_health(port));
        assert!(check_health(port));
        let _ = handle.join();
        assert!(!check_health(port));
    }

    #[test]
    fn fetch_jobs_by_status_stops_on_exact_full_page_and_paginates_when_more_exist() {
        let full_items: Vec<String> = (0..ACTIVE_JOBS_PAGE_LIMIT)
            .map(|i| format!(r#"{{"id":"j{i}","kind":"train","status":"running"}}"#))
            .collect();
        let full_body = format!(
            r#"{{"rows":[{}],"total":{ACTIVE_JOBS_PAGE_LIMIT}}}"#,
            full_items.join(",")
        );
        // Exact page boundary (fetched == 1000, total == 1000) must stop after 1 request,
        // whereas offset * fetched == 0 < 1000 would issue an extra request and fail.
        let (port_exact, hits_exact, h_exact) = spawn_scripted_http(vec![(200, full_body)]);
        let ep_exact = EngineEndpoint {
            port: port_exact,
            token: "tok".to_string(),
            base_url: format!("http://127.0.0.1:{port_exact}/api/v1"),
            pid: 0,
            version: "0.8.0".to_string(),
        };
        let rows = fetch_jobs_by_status(&ep_exact, "running", Duration::from_secs(2));
        assert_eq!(rows.as_ref().map(Vec::len), Some(ACTIVE_JOBS_PAGE_LIMIT));
        assert_eq!(hits_exact.load(Ordering::SeqCst), 1);
        let _ = h_exact.join();

        // Short page (1 < 1000) with larger total still terminates on first page without extra round-trip.
        let short_body =
            r#"{"rows":[{"id":"j0","kind":"train","status":"running"}],"total":5}"#.to_string();
        let (port_short, hits_short, h_short) = spawn_scripted_http(vec![(200, short_body)]);
        let ep_short = EngineEndpoint {
            port: port_short,
            token: "tok".to_string(),
            base_url: format!("http://127.0.0.1:{port_short}/api/v1"),
            pid: 0,
            version: "0.8.0".to_string(),
        };
        let short_rows = fetch_jobs_by_status(&ep_short, "running", Duration::from_secs(2));
        assert_eq!(short_rows.as_ref().map(Vec::len), Some(1));
        assert_eq!(hits_short.load(Ordering::SeqCst), 1);
        let _ = h_short.join();
    }

    #[test]
    fn f004_fetch_active_jobs_preserves_confirmed_jobs_on_partial_query_failure() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        let handle = std::thread::spawn(move || {
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let (status, body) = if req.contains("status=running") {
                    (
                        200,
                        r#"{"rows":[{"id":"j_run","kind":"predict","status":"running"}],"total":1}"#,
                    )
                } else {
                    (503, r#"{"title":"queued query failed"}"#)
                };
                let resp = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        let ep = EngineEndpoint {
            port,
            token: "tok".to_string(),
            base_url: format!("http://127.0.0.1:{port}/api/v1"),
            pid: 0,
            version: "0.8.0".to_string(),
        };
        let preserved = fetch_active_jobs(&ep, Duration::from_secs(2));
        assert_eq!(preserved.len(), 1);
        assert_eq!(preserved[0].id, "j_run");
        assert!(
            try_fetch_active_jobs(&ep, Duration::from_secs(2)).is_none(),
            "try_fetch_active_jobs must stay None on partial failure so drain polling continues"
        );
        let _ = handle.join();
    }
}
