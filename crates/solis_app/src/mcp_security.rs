//! Security primitives for the Solis Studio MCP server and live TCP bridge:
//! - Constant-time `Authorization: Bearer <token>` and `X-API-Key` authentication
//!   (`SOLIS_API_KEY`, `SOLIS_MCP_TOKEN`, `SOLIS_LIVE_TOKEN`).
//! - Token-bucket rate limiting (`SOLIS_RATE_LIMIT`, default 120 req/s, burst 240).

use std::time::Instant;

use serde_json::Value;

/// Default sustained rate limit (requests per second) when `SOLIS_RATE_LIMIT` is unset.
pub const DEFAULT_RATE_LIMIT_RPS: f64 = 120.0;
/// Default burst multiplier over `rate_per_sec`.
const BURST_MULTIPLIER: f64 = 2.0;

/// Constant-time byte slice comparison to prevent timing side-channels on API keys / tokens.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Optional shared-secret API key / Bearer token authenticator (`Authorization: Bearer` or `X-API-Key`).
#[derive(Debug, Clone, Default)]
pub struct ApiKeyAuth {
    api_key: Option<String>,
}

impl ApiKeyAuth {
    /// Loads the first non-empty secret from `vars` (e.g. `["SOLIS_API_KEY", "SOLIS_MCP_TOKEN"]`).
    pub fn from_env_vars(vars: &[&str]) -> Self {
        let api_key = vars.iter().find_map(|var| {
            std::env::var(var)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });
        Self { api_key }
    }

    #[cfg(test)]
    pub fn with_api_key(key: impl Into<String>) -> Self {
        let k = key.into();
        Self {
            api_key: (!k.is_empty()).then_some(k),
        }
    }

    pub fn bearer_header(&self) -> Option<String> {
        self.api_key.as_ref().map(|t| format!("Bearer {t}"))
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Authenticates an incoming JSON-RPC or live bridge request via `Authorization: Bearer`
    /// or `X-API-Key` when an API key / token is configured.
    pub fn authenticate_request(&self, msg: &Value) -> Result<(), &'static str> {
        let Some(expected) = self.api_key.as_deref() else {
            return Ok(());
        };
        let supplied = extract_credential(msg)
            .ok_or("401 Unauthorized: missing Authorization Bearer token or X-API-Key")?;
        if constant_time_eq(supplied.as_bytes(), expected.as_bytes()) {
            Ok(())
        } else {
            Err("401 Unauthorized: invalid Authorization Bearer token or X-API-Key")
        }
    }
}

fn strip_bearer(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("Bearer ")
        .or_else(|| trimmed.strip_prefix("bearer "))
        .map(str::trim)
        .unwrap_or(trimmed)
}

fn find_header(obj: &Value) -> Option<&str> {
    for key in [
        "Authorization",
        "authorization",
        "X-API-Key",
        "x-api-key",
        "api_key",
        "token",
    ] {
        if let Some(v) = obj.get(key).and_then(Value::as_str) {
            return Some(strip_bearer(v));
        }
    }
    None
}

fn extract_credential(msg: &Value) -> Option<&str> {
    if let Some(c) = find_header(msg) {
        return Some(c);
    }
    if let Some(hdrs) = msg.get("headers") {
        if let Some(c) = find_header(hdrs) {
            return Some(c);
        }
    }
    if let Some(meta) = msg.get("params").and_then(|p| p.get("_meta")) {
        if let Some(c) = find_header(meta) {
            return Some(c);
        }
    }
    None
}

/// Token-bucket rate limiter protecting the MCP server and localhost TCP bridge from floods.
#[derive(Debug, Clone)]
pub struct RateLimiter {
    rate_per_sec: f64,
    burst: f64,
    tokens: f64,
    last: Instant,
}

impl Default for RateLimiter {
    fn default() -> Self {
        Self::new(
            DEFAULT_RATE_LIMIT_RPS,
            DEFAULT_RATE_LIMIT_RPS * BURST_MULTIPLIER,
        )
    }
}

impl RateLimiter {
    pub fn new(rate_per_sec: f64, burst: f64) -> Self {
        let r = rate_per_sec.clamp(1.0, 100_000.0);
        let b = burst.max(1.0);
        Self {
            rate_per_sec: r,
            burst: b,
            tokens: b,
            last: Instant::now(),
        }
    }

    pub fn from_env() -> Self {
        let rps = std::env::var("SOLIS_RATE_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 1.0)
            .unwrap_or(DEFAULT_RATE_LIMIT_RPS);
        Self::new(rps, (rps * BURST_MULTIPLIER).max(1.0))
    }

    /// Consumes one request token; returns `false` when the bucket is empty.
    pub fn check_rate_limit(&mut self) -> bool {
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last).as_secs_f64();
        self.last = now;
        self.tokens = (self.tokens + dt * self.rate_per_sec).min(self.burst);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn api_key_and_bearer_auth_accepts_valid_and_rejects_invalid() {
        let auth = ApiKeyAuth::with_api_key("secret-solis-key-42");
        assert!(auth.authenticate_request(&json!({})).is_err());
        assert!(auth
            .authenticate_request(&json!({"Authorization": "Bearer wrong-token"}))
            .is_err());
        assert!(auth
            .authenticate_request(&json!({"Authorization": "Bearer secret-solis-key-42"}))
            .is_ok());
        assert!(auth
            .authenticate_request(&json!({"X-API-Key": "secret-solis-key-42"}))
            .is_ok());
        assert!(auth
            .authenticate_request(
                &json!({"params": {"_meta": {"Authorization": "Bearer secret-solis-key-42"}}})
            )
            .is_ok());
        assert!(auth
            .authenticate_request(
                &json!({"params": {"_meta": {"x-api-key": "secret-solis-key-42"}}})
            )
            .is_ok());
    }

    #[test]
    fn rate_limiter_enforces_burst_and_refills() {
        let mut rl = RateLimiter::new(1000.0, 3.0);
        assert!(rl.check_rate_limit());
        assert!(rl.check_rate_limit());
        assert!(rl.check_rate_limit());
        assert!(!rl.check_rate_limit());
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(rl.check_rate_limit());
    }
}
