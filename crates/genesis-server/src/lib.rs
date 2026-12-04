//! Clean-Sheet OpenAI-Compatible HTTP/SSE + Unix Domain Socket Server for Inkling-Genesis.

pub mod http;
pub mod protocol;
pub mod qwen4_radix_cache;
pub mod qwen4_scheduler;
pub mod scheduler;
pub mod vision_decode;

pub use http::{build_router, is_loopback_host, serve_listeners};
pub use protocol::*;
pub use qwen4_radix_cache::{Qwen4RadixCache, DEFAULT_QWEN4_RADIX_HOST_BYTES};
pub use qwen4_scheduler::{
    auto_bound_qwen4_max_concurrent, detect_qwen4_model_type, start_qwen4_scheduler,
};
pub use scheduler::{
    start_scheduler, EngineHandle, GenerateRequest, InferenceProfile, RequestPriority,
    ServerConfig, ServerTokenizer, SubmitError,
};
pub use vision_decode::{
    decode_image_bytes, decode_image_url, decode_qwen4_image_bytes, decode_qwen4_image_url,
    encode_rgb_to_png_data_uri,
};

use anyhow::{bail, Result};
use tokio::sync::oneshot;

/// Run the full blocking production server (`genesis serve`) until Ctrl+C / SIGTERM.
pub fn run_server_blocking(cfg: ServerConfig) -> Result<()> {
    if !cfg.allow_remote_unauth && !is_loopback_host(&cfg.host) {
        bail!(
            "refusing to bind unauthenticated GENESIS server to non-loopback host '{}' (use --host 127.0.0.1 or pass --allow-remote-unauth explicitly)",
            cfg.host
        );
    }
    let (handle, worker) = start_scheduler(cfg.clone())?;
    let router = build_router(handle.clone());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    let res = rt.block_on(async move {
        let host = cfg.host.clone();
        let port = cfg.port;
        let uds = cfg.unix_socket.clone();
        #[cfg(unix)]
        let shutdown = async {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .expect("failed to install SIGTERM handler");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("Received SIGINT, draining GENESIS server...");
                }
                _ = sigterm.recv() => {
                    tracing::info!("Received SIGTERM, draining GENESIS server...");
                }
            }
        };
        #[cfg(not(unix))]
        let shutdown = async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("Received shutdown signal, draining GENESIS server...");
        };
        serve_listeners(router, &host, port, uds.as_deref(), shutdown).await
    });

    handle.shutdown();
    let _ = worker.join();
    res
}

/// Spawn an in-process TCP (+ optional UDS) server for integration tests; returns
/// `(EngineHandle, shutdown_tx, server_join_handle, gpu_worker_handle)`.
pub async fn spawn_test_server(
    cfg: ServerConfig,
) -> Result<(
    EngineHandle,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<Result<()>>,
    std::thread::JoinHandle<()>,
)> {
    let mut cfg_clone = cfg.clone();
    cfg_clone.exit_on_worker_panic = false;
    let (handle, worker) = tokio::task::spawn_blocking(move || start_scheduler(cfg_clone)).await??;
    let router = build_router(handle.clone());
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let host = cfg.host.clone();
    let port = cfg.port;
    let uds = cfg.unix_socket.clone();

    let srv = tokio::spawn(async move {
        serve_listeners(router, &host, port, uds.as_deref(), async move {
            let _ = shutdown_rx.await;
        })
        .await
    });
    // Yield briefly so listeners bind before returning
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    Ok((handle, shutdown_tx, srv, worker))
}
