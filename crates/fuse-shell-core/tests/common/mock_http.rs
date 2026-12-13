//! Reusable loopback mock HTTP/TCP server for `fuse-shell-core` integration tests.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![allow(dead_code)]

use fuse_shell_core::EngineEndpoint;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

/// HTTP response returned by a [`MockHttpServer`] request handler.
pub struct MockHttpResponse {
    pub status: &'static str,
    pub content_type: &'static str,
    pub body: String,
}

impl MockHttpResponse {
    pub fn ok_json(body: impl Into<String>) -> Self {
        Self {
            status: "HTTP/1.1 200 OK",
            content_type: "application/json",
            body: body.into(),
        }
    }

    pub fn json(status: &'static str, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: body.into(),
        }
    }

    pub fn text(status: &'static str, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "text/plain",
            body: body.into(),
        }
    }
}

/// Ephemeral `127.0.0.1:0` loopback server with RAII shutdown on [`Drop`].
pub struct MockHttpServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MockHttpServer {
    /// Spawn a concurrent loopback HTTP server delegating each request to `handler`.
    /// Returning `None` closes the accepted socket immediately without writing a response.
    pub fn spawn<F>(handler: F) -> io::Result<Self>
    where
        F: Fn(&str) -> Option<MockHttpResponse> + Send + Sync + 'static,
    {
        let handler = Arc::new(handler);
        Self::spawn_stream(move |mut stream, _stop| {
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            if let Some(resp) = handler(&req) {
                let raw = format!(
                    "{}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp.status,
                    resp.content_type,
                    resp.body.len(),
                    resp.body
                );
                let _ = stream.write_all(raw.as_bytes());
            }
        })
    }

    /// Spawn a loopback server that immediately drops every accepted connection.
    pub fn spawn_drop_all() -> io::Result<Self> {
        Self::spawn(|_| None)
    }

    /// Spawn a loopback server handling each accepted [`TcpStream`] on its own worker thread.
    pub fn spawn_stream<F>(handler: F) -> io::Result<Self>
    where
        F: Fn(TcpStream, Arc<AtomicBool>) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let handler = Arc::new(handler);
        let handle = std::thread::spawn(move || {
            while !stop_loop.load(Ordering::Acquire) {
                let Ok((stream, _)) = listener.accept() else {
                    break;
                };
                if stop_loop.load(Ordering::Acquire) {
                    break;
                }
                let h = Arc::clone(&handler);
                let s = Arc::clone(&stop_loop);
                std::thread::spawn(move || h(stream, s));
            }
        });
        Ok(Self {
            port,
            stop,
            handle: Some(handle),
        })
    }

    #[must_use]
    pub fn port(&self) -> u16 {
        self.port
    }

    #[must_use]
    pub fn endpoint(&self, token: impl Into<String>, pid: u32) -> EngineEndpoint {
        EngineEndpoint {
            port: self.port,
            token: token.into(),
            pid,
            base_url: format!("http://127.0.0.1:{}/api/v1", self.port),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
