# Security Policy

## Local-First Privacy & Credential Handling

AffectLens Studio is designed with a local-first security model:

- **API Keys Stay Local**: Provider API keys configured via `.env` or the Web UI (`data/runtime_settings.json`) are never committed to Git (strictly listed in `.gitignore`).
- **Masked API Responses & Redacted Logs**: `/api/settings` returns only masked credential previews (e.g. `sk-abcde••••••••1234`), and `backend.config.safe_error()` scrubs configured secrets from exception messages before returning errors to the frontend or logs.
- **No Telemetry**: AffectLens does not phone home or collect analytics. External network requests occur only when downloading open-source model weights or calling cloud LLM/ASR/Colab APIs that you explicitly configure.
- **Video & Session Isolation**: Uploaded videos, extracted audio, face meshes, and analysis reports remain solely inside `data/sessions/` on your machine unless you explicitly trigger a cloud analysis or Google Drive backup.

## Reporting a Vulnerability

If you discover a security vulnerability (such as secret exposure, path traversal in session endpoints, or unsafe HTML export sanitization), please avoid opening a public issue with exploit details. Instead, use GitHub's **Private Vulnerability Reporting** (Security Advisories) on this repository.
