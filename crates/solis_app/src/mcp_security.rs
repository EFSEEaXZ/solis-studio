//! Security primitives for the Solis Studio MCP server and live TCP bridge:
//! - Constant-time bearer-token authentication (`SOLIS_LIVE_TOKEN` / `SOLIS_MCP_TOKEN`).
//! - Token-bucket rate limiting (`SOLIS_RATE_LIMIT`, default 120 req/s, burst 240).

use std::time::Instant;

use serde_json::Value;

/// Default sustained rate limit (requests per second) when `SOLIS_RATE_LIMIT` is unset.
pub const DEFAULT_RATE_LIMIT_RPS: f64 = 120.0;
/// Default burst multiplier over `rate_per_sec`.
const BURST_MULTIPLIER: f64 = 2.0;

/// Constant-time byte slice comparison to prevent timing side-channels on bearer tokens.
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

/// Optional shared-secret bearer token guard (`Authorization: Bearer <token>`).
#[derive(Debug, Clone, Default)]
pub struct BearerAuth {
    expected: Option<String>,
}

impl BearerAuth {
    pub fn from_env(var: &str) -> Self {
        let expected = std::env::var(var)
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        Self { expected }
    }

    #[cfg(test)]
    pub fn with_token(token: impl Into<String>) -> Self {
        let t = token.into();
        Self {
            expected: (!t.is_empty()).then_some(t),
        }
    }

    pub fn authorization_header(&self) -> Option<String> {
        self.expected.as_ref().map(|t| format!("Bearer {t}"))
    }

    /// Validates bearer credentials on a JSON-RPC or live bridge request when auth is enabled.
    pub fn verify_json(&self, msg: &Value) -> Result<(), &'static str> {
        let Some(expected) = self.expected.as_deref() else {
            return Ok(());
        };
        let supplied = extract_token(msg).ok_or("unauthorized: missing bearer token")?;
        if constant_time_eq(supplied.as_bytes(), expected.as_bytes()) {
            Ok(())
        } else {
            Err("unauthorized: invalid bearer token")
        }
    }
}

fn strip_bearer(raw: &str) -> &str {
    raw.trim()
        .strip_prefix("Bearer ")
        .or_else(|| raw.trim().strip_prefix("bearer "))
        .map(str::trim)
        .unwrap_or_else(|| raw.trim())
}

fn extract_token(msg: &Value) -> Option<&str> {
    if let Some(auth) = msg.get("authorization").and_then(Value::as_str) {
        return Some(strip_bearer(auth));
    }
    if let Some(tok) = msg.get("token").and_then(Value::as_str) {
        return Some(strip_bearer(tok));
    }
    if let Some(auth) = msg
        .get("params")
        .and_then(|p| p.get("_meta"))
        .and_then(|m| m.get("authorization"))
        .and_then(Value::as_str)
    {
        return Some(strip_bearer(auth));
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
    fn bearer_auth_accepts_valid_and_rejects_invalid() {
        let auth = BearerAuth::with_token("secret-solis-token-42");
        assert!(auth.verify_json(&json!({})).is_err());
        assert!(auth
            .verify_json(&json!({"authorization": "Bearer wrong-token"}))
            .is_err());
        assert!(auth
            .verify_json(&json!({"authorization": "Bearer secret-solis-token-42"}))
            .is_ok());
        assert!(auth
            .verify_json(&json!({"token": "secret-solis-token-42"}))
            .is_ok());
        assert!(auth
            .verify_json(
                &json!({"params": {"_meta": {"authorization": "Bearer secret-solis-token-42"}}})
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
