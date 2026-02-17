# gpk

Gemini + Portkey proxy. Translates Google Gemini API requests to OpenAI format and routes them through [Portkey](https://portkey.ai) — giving you fallbacks, caching, rate limits, and observability for free.

```
Gemini CLI  →  (Google format)  →  gpk  →  (OpenAI format)  →  Portkey  →  Google API
```

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv tool install .
```

This makes `gpk` available globally.

## Setup

Set the required environment variables in your shell profile (`~/.zshrc` or equivalent):

```bash
export PORTKEY_API_KEY="your-portkey-api-key"
export PORTKEY_PROVIDER="@google-prod"        # your Portkey provider slug
export GOOGLE_API_KEY="your-google-api-key"   # optional if using Portkey virtual keys
```

Then point the Gemini CLI at the proxy:

```bash
export GOOGLE_GEMINI_BASE_URL="http://localhost:8787"
```

## Usage

```bash
gpk                        # start with defaults (port 8787)
gpk -p 9000                # custom port
gpk --log-level DEBUG      # verbose logging
```

All options can be set via CLI flags or env vars. Flags take precedence.

```
-p, --port              Port to listen on         (env: PROXY_PORT, default: 8787)
--portkey-api-key       Portkey API key            (env: PORTKEY_API_KEY)
--portkey-provider      Portkey provider slug      (env: PORTKEY_PROVIDER)
--google-api-key        Google API key             (env: GOOGLE_API_KEY)
--portkey-base-url      Portkey gateway URL        (env: PORTKEY_BASE_URL)
--log-level             DEBUG/INFO/WARNING/ERROR   (env: LOG_LEVEL, default: INFO)
```
