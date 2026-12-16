# Privacy Policy — Solis Studio

**Effective Date:** December 16, 2026  
**Project:** Solis Studio (`EFSEEaXZ/solis-studio`)  
**Repository & Homepage:** https://github.com/EFSEEaXZ/solis-studio

## 1. Local-First, Offline Execution

Solis Studio (including the interactive desktop application, CLI renderer, and Model Context Protocol (MCP) server `solis mcp` / `solis --live-mcp`) runs **100% locally on your machine**.

- **Zero Telemetry & Analytics:** Solis Studio does not collect, log, sell, or transmit usage analytics, crash reports, prompts, 3D assets, rendered images, or personally identifiable information (PII) to any external server or third party.
- **Zero Outbound Network Calls by `solis`:** The `solis` binary makes no outbound internet requests. When `--live-mcp` is enabled, it listens exclusively on the local loopback interface (`127.0.0.1`).
- **Optional Developer Script:** The repository includes an optional standalone developer helper (`tools/fetch_hdri.py`) that, only when explicitly invoked by a developer, downloads CC0 HDRI environment maps from `dl.polyhaven.org` for local rendering benchmarks. The `solis` application and MCP server never invoke this script or contact `dl.polyhaven.org`.

## 2. Data Processed Locally by MCP Tools

When connected to an AI client via MCP (`stdio` or local `127.0.0.1` bridge):

- Tool inputs (scene parameters, local file paths explicitly provided by the user/client, camera settings, and mesh edits) are processed solely in local memory and on the local filesystem at paths explicitly specified by the caller.
- Rendered PNG previews returned over MCP stdio are sent directly to your local MCP client process and nowhere else.
- Optional authentication (`SOLIS_LIVE_TOKEN` / `SOLIS_MCP_TOKEN`) and rate limiting (`SOLIS_RATE_LIMIT`) protect local sessions without storing credentials on disk.

## 3. Data Retention & User Control

Because Solis Studio operates solely on your device, all project files (`.solis`), exported assets (`.glb`), and rendered images (`.png`) remain strictly under your control on your local filesystem and can be deleted at any time.

## 4. Contact

For privacy or security questions, please open an issue at https://github.com/EFSEEaXZ/solis-studio/issues.
