# Security Policy — Solis Studio

**Repository:** https://github.com/EFSEEaXZ/solis-studio

## Local MCP Security Controls

Solis Studio's MCP server (`solis mcp`) and live bridge (`solis --live-mcp`) include built-in security controls:

- **Loopback-Only Binding:** The live Studio TCP bridge binds strictly to `127.0.0.1` (never `0.0.0.0`).
- **Optional Bearer / API-Key Authentication:** Set `SOLIS_API_KEY`, `SOLIS_LIVE_TOKEN`, or `SOLIS_MCP_TOKEN` to enforce constant-time `Authorization: Bearer <token>` / `X-API-Key` verification on every MCP tool call (`401 Unauthorized` / JSON-RPC `-32001`).
- **Rate Limiting:** A token-bucket rate limiter (`SOLIS_RATE_LIMIT`, default `120` requests/second, burst `240`) guards both stdio MCP tool calls and the live TCP bridge against runaway loops and floods, returning JSON-RPC `-32029` (`rate limit exceeded`) when exceeded.
- **MCP Tool Annotations:** All 112 MCP tools declare explicit boolean `readOnlyHint`, `destructiveHint`, `idempotentHint`, and `openWorldHint` annotations per the MCP 2025-06-18 specification.
- **Memory & Panic Safety:** Workspace Clippy lints deny `unwrap_used` and `expect_used` outside tests across all 11 Rust crates.

## Reporting a Vulnerability

If you discover a security issue, please report it privately via GitHub Security Advisories at https://github.com/EFSEEaXZ/solis-studio/security/advisories/new or open an issue at https://github.com/EFSEEaXZ/solis-studio/issues.
