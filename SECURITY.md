# Security Policy

## Supported Versions
Only the latest release (`v1.1.x`) receives security updates.

## Reporting a Vulnerability
Please **do not** open a public GitHub issue for security vulnerabilities.
Instead, use GitHub's **Security → Report a vulnerability** (Private Vulnerability Reporting) on this repository or contact the maintainer privately with steps to reproduce.

## Privacy & Local Storage Notes
- All optional API keys and OAuth tokens are stored locally using Windows DPAPI encryption (`config/`) and are never transmitted anywhere except to the service you explicitly configure.
- Reelvyn ARC contains no telemetry or analytics trackers.
