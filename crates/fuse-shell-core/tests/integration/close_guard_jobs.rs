//! Integration tests for active-job fetching, cancellation/drain polling,
//! concurrency/pagination, and close-guard endpoint re-read semantics.

use crate::common::{MockHttpResponse, MockHttpServer, TestResult};
use fuse_shell_core::supervisor::{
    cancel_and_drain_jobs, fetch_active_jobs, try_fetch_active_jobs, ActiveJobSummary,
};
use fuse_shell_core::{
    evaluate_close_guard, evaluate_close_guard_with_provider, CloseGuardOutcome,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn handle_mock_jobs_request(
    req: &str,
    expected_token: &str,
    job_active: &AtomicBool,
    cancel_hits: &Mutex<u32>,
) -> MockHttpResponse {
    if !req.contains(&format!("Bearer {expected_token}")) {
        return MockHttpResponse::json("HTTP/1.1 401 Unauthorized", "{}");
    }
    if req.starts_with("POST /api/v1/jobs/job_active_1/cancel") {
        if let Ok(mut c) = cancel_hits.lock() {
            *c += 1;
        }
        job_active.store(false, Ordering::Release);
        return MockHttpResponse::ok_json(
            r#"{"job_id":"job_active_1","status":"cancelled","message":"ok","cancelled":true}"#,
        );
    }
    if req.starts_with("GET /api/v1/jobs?status=running") && job_active.load(Ordering::Acquire) {
        return MockHttpResponse::ok_json(
            r#"{"rows":[{"id":"job_active_1","kind":"score_full","status":"running"}],"total":1,"offset":0,"limit":50}"#,
        );
    }
    MockHttpResponse::ok_json(r#"{"rows":[],"total":0,"offset":0,"limit":50}"#)
}

#[test]
fn test_close_guard_active_job_confirmation_and_cancel_drain() -> TestResult {
    assert_eq!(
        evaluate_close_guard(None, |_| unreachable!(), Duration::from_millis(200)),
        CloseGuardOutcome::AllowClose
    );

    let token = "closeguardtoken123".to_string();
    let job_active = Arc::new(AtomicBool::new(true));
    let cancel_hits = Arc::new(Mutex::new(0u32));
    let srv_active = Arc::clone(&job_active);
    let srv_cancels = Arc::clone(&cancel_hits);
    let srv_token = token.clone();
    let srv = MockHttpServer::spawn(move |req| {
        Some(handle_mock_jobs_request(
            req,
            &srv_token,
            &srv_active,
            &srv_cancels,
        ))
    })?;
    let ep = srv.endpoint(token, 1234);

    let active = fetch_active_jobs(&ep, Duration::from_secs(1));
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id, "job_active_1");
    assert_eq!(active[0].kind, "score_full");

    let keep = evaluate_close_guard(
        Some(&ep),
        |jobs| {
            assert_eq!(jobs.len(), 1);
            false
        },
        Duration::from_millis(500),
    );
    assert_eq!(keep, CloseGuardOutcome::KeepOpen);
    assert!(job_active.load(Ordering::Acquire));
    assert_eq!(*cancel_hits.lock().map_err(|_| "poisoned")?, 0);

    let close = evaluate_close_guard(
        Some(&ep),
        |jobs| {
            assert_eq!(jobs.len(), 1);
            true
        },
        Duration::from_secs(1),
    );
    assert_eq!(close, CloseGuardOutcome::AllowClose);
    assert!(!job_active.load(Ordering::Acquire));
    assert_eq!(*cancel_hits.lock().map_err(|_| "poisoned")?, 1);

    let idle = evaluate_close_guard(
        Some(&ep),
        |_| panic!("confirm_cancel must not run when no jobs are active"),
        Duration::from_millis(200),
    );
    assert_eq!(idle, CloseGuardOutcome::AllowClose);
    Ok(())
}

fn handle_dedup_drain_request(
    req: &str,
    cancelled: &AtomicBool,
    polls_until_clear: &AtomicUsize,
    cancel_order: &Mutex<Vec<String>>,
) -> MockHttpResponse {
    if let Some(rest) = req.strip_prefix("POST /api/v1/jobs/") {
        if let Some(id) = rest.split('/').next() {
            if let Ok(mut order) = cancel_order.lock() {
                order.push(id.to_string());
            }
        }
        cancelled.store(true, Ordering::Release);
        return MockHttpResponse::ok_json(r#"{"status":"cancelled","cancelled":true}"#);
    }
    let still_active = if cancelled.load(Ordering::Acquire) {
        let prev = polls_until_clear.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.saturating_sub(1))
        });
        matches!(prev, Ok(v) if v > 1)
    } else {
        true
    };
    if !still_active {
        return MockHttpResponse::ok_json(r#"{"rows":[],"total":0,"offset":0,"limit":50}"#);
    }
    if req.starts_with("GET /api/v1/jobs?status=running") {
        return MockHttpResponse::ok_json(
            r#"{"rows":[{"id":"j_run","kind":"score_full","status":"running"}],"total":1,"offset":0,"limit":50}"#,
        );
    }
    if req.starts_with("GET /api/v1/jobs?status=queued") {
        return MockHttpResponse::ok_json(
            r#"{"rows":[{"id":"j_run","kind":"score_full","status":"running"},{"id":"j_q","kind":"train_em","status":"queued"}],"total":2,"offset":0,"limit":50}"#,
        );
    }
    MockHttpResponse::ok_json(r#"{"rows":[],"total":0,"offset":0,"limit":50}"#)
}

#[test]
fn test_fetch_active_jobs_deduplicates_and_cancel_waits_for_drain() -> TestResult {
    let cancelled = Arc::new(AtomicBool::new(false));
    let polls_until_clear = Arc::new(AtomicUsize::new(2));
    let cancel_order = Arc::new(Mutex::new(Vec::<String>::new()));

    let s_cancelled = Arc::clone(&cancelled);
    let s_polls = Arc::clone(&polls_until_clear);
    let s_order = Arc::clone(&cancel_order);
    let srv = MockHttpServer::spawn(move |req| {
        Some(handle_dedup_drain_request(
            req,
            &s_cancelled,
            &s_polls,
            &s_order,
        ))
    })?;
    let ep = srv.endpoint("dedupdrain", 99);

    let active: Vec<ActiveJobSummary> = fetch_active_jobs(&ep, Duration::from_secs(1));
    assert_eq!(
        active.len(),
        2,
        "must combine running+queued without duplicating j_run"
    );
    assert_eq!(active[0].id, "j_run");
    assert_eq!(active[1].id, "j_q");

    let drained = cancel_and_drain_jobs(&ep, &active, Duration::from_secs(2));
    assert!(
        drained,
        "cancel_and_drain_jobs must poll until drain_timeout when jobs clear asynchronously"
    );
    let order = cancel_order.lock().map_err(|_| "poisoned")?.clone();
    assert_eq!(order, vec!["j_q".to_string(), "j_run".to_string()]);
    Ok(())
}

#[test]
fn test_cancel_and_drain_jobs_polls_past_transient_http_errors() -> TestResult {
    let get_hits = Arc::new(AtomicUsize::new(0));
    let always_fail = Arc::new(AtomicBool::new(false));
    let s_hits = Arc::clone(&get_hits);
    let s_fail = Arc::clone(&always_fail);
    let srv = MockHttpServer::spawn(move |req| {
        if req.starts_with("POST ") {
            return Some(MockHttpResponse::ok_json(r#"{"cancelled":true}"#));
        }
        let hit = s_hits.fetch_add(1, Ordering::AcqRel);
        if s_fail.load(Ordering::Acquire) || hit < 2 {
            Some(MockHttpResponse::json(
                "HTTP/1.1 503 Service Unavailable",
                r#"{"title":"busy"}"#,
            ))
        } else {
            Some(MockHttpResponse::ok_json(
                r#"{"rows":[],"total":0,"offset":0,"limit":50}"#,
            ))
        }
    })?;

    let ep = srv.endpoint("stall_drain_tok", 77);
    let jobs = vec![ActiveJobSummary {
        id: "j_stall".to_string(),
        kind: "score_full".to_string(),
        status: "running".to_string(),
    }];

    assert!(try_fetch_active_jobs(&ep, Duration::from_millis(200)).is_none());
    get_hits.store(0, Ordering::Release);
    assert!(cancel_and_drain_jobs(&ep, &jobs, Duration::from_secs(2)));
    assert!(
        get_hits.load(Ordering::Acquire) >= 4,
        "must keep polling past transient 503 errors until both running+queued succeed empty"
    );

    always_fail.store(true, Ordering::Release);
    assert!(!cancel_and_drain_jobs(
        &ep,
        &jobs,
        Duration::from_millis(220)
    ));
    Ok(())
}

#[test]
fn test_f050_try_fetch_active_jobs_queries_concurrently_with_high_limit() -> TestResult {
    let seen_limit_1000 = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));

    let s_limit = Arc::clone(&seen_limit_1000);
    let s_flight = Arc::clone(&in_flight);
    let s_max = Arc::clone(&max_concurrent);
    let srv = MockHttpServer::spawn(move |req| {
        if req.contains("limit=1000") {
            s_limit.store(true, Ordering::Release);
        }
        let cur = s_flight.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = s_max.fetch_max(cur, Ordering::AcqRel);
        std::thread::sleep(Duration::from_millis(80));
        s_flight.fetch_sub(1, Ordering::AcqRel);
        let body = if req.starts_with("GET /api/v1/jobs?status=running") {
            r#"{"rows":[{"id":"j_r","kind":"predict","status":"running"}],"total":1}"#
        } else {
            r#"{"rows":[{"id":"j_q","kind":"cluster","status":"queued"}],"total":1}"#
        };
        Some(MockHttpResponse::ok_json(body))
    })?;

    let ep = srv.endpoint("f050_tok", 42);
    let jobs = try_fetch_active_jobs(&ep, Duration::from_secs(2)).ok_or("expected Some(jobs)")?;
    assert_eq!(jobs.len(), 2);
    assert!(
        seen_limit_1000.load(Ordering::Acquire),
        "must request limit=1000 instead of truncating at 50"
    );
    assert!(
        max_concurrent.load(Ordering::Acquire) >= 2,
        "running and queued queries must execute concurrently"
    );
    Ok(())
}

fn spawn_single_job_mock_server(
    job_id: &'static str,
    kind: &'static str,
    cancels: &Arc<AtomicUsize>,
) -> Result<MockHttpServer, std::io::Error> {
    let s_canc = Arc::clone(cancels);
    let active = Arc::new(AtomicBool::new(true));
    let cancel_prefix = format!("POST /api/v1/jobs/{job_id}/cancel");
    let running_body =
        format!(r#"{{"rows":[{{"id":"{job_id}","kind":"{kind}","status":"running"}}],"total":1}}"#);
    MockHttpServer::spawn(move |req| {
        let body = if req.starts_with(&cancel_prefix) {
            s_canc.fetch_add(1, Ordering::AcqRel);
            active.store(false, Ordering::Release);
            r#"{"cancelled":true}"#
        } else if req.starts_with("POST ") {
            s_canc.fetch_add(1, Ordering::AcqRel);
            r#"{"cancelled":true}"#
        } else if req.starts_with("GET /api/v1/jobs?status=running")
            && active.load(Ordering::Acquire)
        {
            &running_body
        } else {
            r#"{"rows":[],"total":0}"#
        };
        Some(MockHttpResponse::ok_json(body))
    })
}

#[test]
fn test_f068_close_guard_rereads_endpoint_after_dialog_restart() -> TestResult {
    let old_cancels = Arc::new(AtomicUsize::new(0));
    let new_cancels = Arc::new(AtomicUsize::new(0));
    let old_srv = spawn_single_job_mock_server("j_old", "predict", &old_cancels)?;
    let new_srv = spawn_single_job_mock_server("j_new", "cluster", &new_cancels)?;

    let current_ep = Arc::new(Mutex::new(Some(old_srv.endpoint("old_tok", 100))));
    let new_ep = new_srv.endpoint("new_tok", 200);
    let ep_for_dialog = Arc::clone(&current_ep);
    let outcome = evaluate_close_guard_with_provider(
        || current_ep.lock().ok().and_then(|g| g.clone()),
        move |jobs| {
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].id, "j_old");
            if let Ok(mut g) = ep_for_dialog.lock() {
                *g = Some(new_ep.clone());
            }
            true
        },
        Duration::from_secs(2),
    );
    assert_eq!(outcome, CloseGuardOutcome::AllowClose);
    assert_eq!(
        old_cancels.load(Ordering::Acquire),
        0,
        "must not cancel against stale pre-dialog endpoint"
    );
    assert_eq!(
        new_cancels.load(Ordering::Acquire),
        1,
        "must re-read live endpoint and cancel active job on restarted sidecar"
    );
    Ok(())
}

#[test]
fn test_sidecar_http_edge_cases_pagination_zero_timeout_empty_cancel_and_none_reread() -> TestResult
{
    let page_hits = Arc::new(AtomicUsize::new(0));
    let s_hits = Arc::clone(&page_hits);
    let srv = MockHttpServer::spawn(move |req| {
        if req.contains("status=running") {
            if req.contains("offset=1000") {
                s_hits.fetch_add(1, Ordering::AcqRel);
                return Some(MockHttpResponse::ok_json(
                    r#"{"rows":[{"id":"j_last","kind":"predict","status":"running"}],"total":1001}"#,
                ));
            }
            let rows: Vec<String> = (0..1000)
                .map(|i| format!(r#"{{"id":"j_{i}","kind":"predict","status":"running"}}"#))
                .collect();
            return Some(MockHttpResponse::ok_json(format!(
                r#"{{"rows":[{}],"total":1001}}"#,
                rows.join(",")
            )));
        }
        Some(MockHttpResponse::ok_json(r#"{"rows":[],"total":0}"#))
    })?;

    let ep = srv.endpoint("page_tok", 88);
    assert!(cancel_and_drain_jobs(&ep, &[], Duration::from_millis(50)));
    assert!(try_fetch_active_jobs(&ep, Duration::ZERO).is_none());

    let jobs =
        try_fetch_active_jobs(&ep, Duration::from_secs(3)).ok_or("expected paginated jobs")?;
    assert_eq!(jobs.len(), 1001);
    assert_eq!(page_hits.load(Ordering::Acquire), 1);

    // HTTP 401/non-200 returns None from try_fetch_active_jobs.
    let srv_401 =
        MockHttpServer::spawn(|_| Some(MockHttpResponse::json("HTTP/1.1 401 Unauthorized", "{}")))?;
    let ep_401 = srv_401.endpoint("bad_tok", 89);
    assert!(try_fetch_active_jobs(&ep_401, Duration::from_secs(1)).is_none());

    // Close guard returns AllowClose when endpoint becomes None after user confirms.
    let ep_cell = Arc::new(Mutex::new(Some(ep)));
    let ep_clear = Arc::clone(&ep_cell);
    let outcome = evaluate_close_guard_with_provider(
        || ep_cell.lock().ok().and_then(|g| g.clone()),
        move |active| {
            assert_eq!(active.len(), 1001);
            if let Ok(mut g) = ep_clear.lock() {
                *g = None;
            }
            true
        },
        Duration::from_millis(200),
    );
    assert_eq!(outcome, CloseGuardOutcome::AllowClose);
    Ok(())
}

#[test]
fn test_f004_close_guard_preserves_confirmed_active_jobs_when_peer_status_query_fails() -> TestResult
{
    // Case 1: running query fails with 503, queued query succeeds with 1 active job.
    let srv_queued_ok = MockHttpServer::spawn(|req| {
        if req.contains("status=queued") {
            Some(MockHttpResponse::ok_json(
                r#"{"rows":[{"id":"j_queued_only","kind":"train_em","status":"queued"}],"total":1}"#,
            ))
        } else {
            Some(MockHttpResponse::json(
                "HTTP/1.1 503 Service Unavailable",
                r#"{"title":"running query failed"}"#,
            ))
        }
    })?;
    let ep_q = srv_queued_ok.endpoint("f004_tok_q", 101);
    let prompted_q = Arc::new(AtomicBool::new(false));
    let p_q = Arc::clone(&prompted_q);
    let outcome_q = evaluate_close_guard(
        Some(&ep_q),
        move |jobs| {
            p_q.store(true, Ordering::Release);
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].id, "j_queued_only");
            false
        },
        Duration::from_millis(200),
    );
    assert!(prompted_q.load(Ordering::Acquire));
    assert_eq!(outcome_q, CloseGuardOutcome::KeepOpen);

    // Case 2: queued query fails with 503, running query succeeds with 1 active job.
    let srv_running_ok = MockHttpServer::spawn(|req| {
        if req.contains("status=running") {
            Some(MockHttpResponse::ok_json(
                r#"{"rows":[{"id":"j_running_only","kind":"predict","status":"running"}],"total":1}"#,
            ))
        } else {
            Some(MockHttpResponse::json(
                "HTTP/1.1 503 Service Unavailable",
                r#"{"title":"queued query failed"}"#,
            ))
        }
    })?;
    let ep_r = srv_running_ok.endpoint("f004_tok_r", 102);
    let prompted_r = Arc::new(AtomicBool::new(false));
    let p_r = Arc::clone(&prompted_r);
    let outcome_r = evaluate_close_guard(
        Some(&ep_r),
        move |jobs| {
            p_r.store(true, Ordering::Release);
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].id, "j_running_only");
            false
        },
        Duration::from_millis(200),
    );
    assert!(prompted_r.load(Ordering::Acquire));
    assert_eq!(outcome_r, CloseGuardOutcome::KeepOpen);
    Ok(())
}
