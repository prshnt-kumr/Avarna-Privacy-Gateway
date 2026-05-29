<p align="center">
  <img src="static/avarna-logo.svg" alt="Avarna AI" width="200"/>
</p>

<h1 align="center">Avarna Privacy Gateway</h1>

<p align="center">
  <strong>Protect your data. Use any AI.</strong><br/>
  Real-time PII detection, masking, and policy enforcement for LLM API calls.
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#features">Features</a> &bull;
  <a href="#configuration">Configuration</a> &bull;
  <a href="#api-reference">API</a> &bull;
  <a href="#license">License</a>
</p>

---

## What is Avarna Privacy Gateway?

Avarna Privacy Gateway is a **drop-in proxy** that sits between your application and any LLM provider (OpenAI, Anthropic, Azure, Google, etc.). Every request is scanned for sensitive data — names, emails, phone numbers, credit cards, medical records, and 30+ other PII categories — which is automatically **masked before reaching the AI** and **unmasked when the response comes back**.

Your prompts stay private. Your AI stays useful.

```
Your App  ──▶  Avarna Gateway  ──▶  Any LLM Provider
                │                         │
                ├─ Detect PII             │
                ├─ Mask sensitive data    │
                ├─ Enforce policy         │
                │                         │
                ◀── Unmask response  ◀────┘
```

## Quick Start

### Prerequisites

- **Docker** and **Docker Compose** ([Install Docker](https://docs.docker.com/get-docker/))
- 4 GB RAM minimum (8 GB recommended)
- 5 GB disk space for containers and classifier model

### One-Command Install

```bash
git clone https://github.com/avarna-ai/privacy-gateway.git
cd privacy-gateway
chmod +x use-avarna
./use-avarna install
```

The installer will:

1. Check Docker is ready
2. Ask you to choose an installation mode (Standard, Light, or Custom)
3. Auto-generate encryption keys and database credentials
4. Build and start all containers
5. Download the classifier model
6. Print your dashboard URL when ready

**That's it.** Open `http://localhost:8090` to access the dashboard.

### Installation Modes

| Mode | What's Included | Best For |
|------|----------------|----------|
| **Standard** | PostgreSQL + Ollama + qwen2.5:7b (~5GB) | Production use, GPU with 8GB+ VRAM |
| **Light** | PostgreSQL + Ollama + qwen2.5:1.5b (~1.5GB) | Quick evaluation, CPU-only machines |
| **Custom** | Bring your own database and/or Ollama | Existing infrastructure |

### CLI Commands

```bash
./use-avarna install         # First-time setup
./use-avarna start           # Start the gateway
./use-avarna stop            # Stop the gateway
./use-avarna restart         # Restart all services
./use-avarna status          # Health check and service status
./use-avarna logs            # View all logs (Ctrl+C to exit)
./use-avarna logs gateway    # View gateway logs only
./use-avarna upgrade-model   # Switch classifier model
./use-avarna uninstall       # Stop and remove config (data preserved)
```

## How It Works

### 1. Detection (Multi-Layer)

Every message is analyzed by three detection layers running in parallel:

- **Presidio NLP** — Named entity recognition using spaCy language models
- **Pattern Registry** — Regex-based detection for structured data (credit cards, SSNs, phone numbers, custom patterns)
- **LLM Classifier** — Context-aware classification using a local Ollama model for ambiguous cases

### 2. Masking

Detected entities are replaced with reversible tokens:

```
Input:  "Schedule a call with John Smith at john@acme.com"
Masked: "Schedule a call with [PERSON_1] at [EMAIL_1]"
```

Original values are stored in an encrypted vault (AES/Fernet) and never leave your infrastructure.

### 3. Policy Enforcement

Region-specific policies control what gets masked and what passes through:

- **HIPAA** — Block SSN, mask names and medical records
- **GDPR** — Mask all personal identifiers
- **PCI-DSS** — Block credit card numbers
- **Custom** — Define your own rules per entity type

### 4. Unmasking

When the LLM responds, masked tokens in the output are replaced with the original values before your application receives the response.

## Features

### Core Privacy

- **30+ PII entity types** — Names, emails, phones, SSNs, credit cards, addresses, medical IDs, API keys, and more
- **Reversible masking** — Original data restored in responses automatically
- **Encrypted vault** — Fernet encryption (AES-128-CBC + HMAC-SHA256) for all stored sensitive data
- **Stream support** — Works with streaming responses (SSE), masking and unmasking in real-time

### Smart Classification

- **Context-aware** — Understands when "Apple" is a company vs. a fruit, "Jordan" is a name vs. a country
- **Confidence scoring** — Each detection includes a confidence level
- **Classification cache** — Repeated patterns classified once, cached in PostgreSQL
- **Dynamic Pattern Registry** — Add custom regex patterns via the dashboard without restarting

### Policy & Compliance

- **Region-based policies** — Assign HIPAA, GDPR, PCI-DSS, or custom templates per API key
- **Per-entity rules** — MASK, BLOCK, or ALLOW each entity type independently
- **Identity graph** — Track entity relationships across conversations
- **Full audit trail** — Every detection, mask, and unmask operation is logged

### Enterprise

- **OpenAI-compatible proxy** — Drop-in replacement for `/v1/chat/completions`
- **Multi-provider support** — Route to OpenAI, Anthropic, Azure OpenAI, Google, or any OpenAI-compatible endpoint
- **API key management** — Issue, rotate, and revoke keys with per-key policies
- **Horizontal scaling** — Database-backed state, stateless gateway instances
- **Database agnostic** — PostgreSQL (default), MySQL, or SQLite via SQLAlchemy
- **Setup wizard** — Guided first-time configuration through the web dashboard
- **Runtime settings** — Change classifier model, timeouts, and pipeline config without restart
- **Health diagnostics** — `/api/v1/health` endpoint with component-level status

### Dashboard

The web dashboard at `http://localhost:8090` provides:

- **Monitor** — Live request feed, mask/unmask counts, latency metrics
- **Policies** — Create and manage region-specific privacy policies
- **API Keys** — Generate and manage access keys
- **Patterns** — Add custom PII detection patterns
- **Settings** — License, connections, classifier tuning
- **Audit** — Searchable log of all PII operations

## Configuration

### Environment Variables

All configuration is in `.env` (auto-generated during install). See `.env.example` for all options.

**Key settings:**

| Variable | Default | Description |
|----------|---------|-------------|
| `GATEWAY_PORT` | `8090` | Gateway HTTP port |
| `CLASSIFIER_LLM_MODEL` | `qwen2.5:7b` | Ollama model for PII classification |
| `CLASSIFIER_LLM_TIMEOUT` | `8.0` | Classification timeout (seconds) |
| `GATEWAY_ENCRYPTION_KEY` | (auto) | Fernet key for vault encryption |
| `POSTGRES_PORT` | `5440` | PostgreSQL external port |

### Classifier Models

| Model | Size | Accuracy | Speed | Hardware |
|-------|------|----------|-------|----------|
| `qwen2.5:1.5b` | ~1.5 GB | Good | Fast | CPU friendly |
| `qwen2.5:7b` | ~4.7 GB | Best | Moderate | GPU recommended |

Upgrade anytime:

```bash
./use-avarna upgrade-model
```

### Hardware Performance Guide

Expected full round-trip performance with `qwen2.5:7b` (Q4_K_M quantization, ~4.7 GB VRAM, batch=1).
Round-trip includes: mask (detect + LLM classify) + unmask (vault lookup) + entity graph update (~30ms overhead on top of classification):

| GPU | VRAM | Bandwidth | Classification | Round-Trip | 77-Test Suite | Verdict |
|-----|------|-----------|---------------|------------|---------------|---------|
| GTX 1070 Ti | 8 GB | 256 GB/s | ~2.1s | ~2.15s | ~125s | Usable (tested) |
| RTX 3060 | 12 GB | 360 GB/s | ~1.1s | ~1.15s | ~65s | Good |
| RTX 3070 | 8 GB | 448 GB/s | ~0.9s | ~0.95s | ~52s | Good |
| RTX 4060 | 8 GB | 272 GB/s | ~0.7s | ~0.75s | ~40s | Recommended |
| RTX 4070 | 12 GB | 504 GB/s | ~0.5s | ~0.55s | ~28s | Recommended |
| RTX 4090 | 24 GB | 1008 GB/s | ~0.2s | ~0.25s | ~14s | Best |
| CPU only | — | DDR4/5 | ~8-12s | ~8-12s | ~600s+ | Use 1.5b model |

> **Note:** LLM inference on 7B models is memory-bandwidth bound. Classification dominates the round-trip; unmask (encrypted vault lookup) and entity graph (DB write) add ~30ms combined. Projections are based on measured GTX 1070 Ti results scaled by bandwidth ratio. Any GPU with 8GB+ VRAM from the last 1-2 years is recommended for production.

### Using Your Own Database

In Custom install mode, set these in `.env`:

```env
GATEWAY_DATABASE_URL=postgresql://user:pass@your-host:5432/your_db
```

The gateway uses SQLAlchemy and supports PostgreSQL, MySQL, and SQLite.

## API Reference

### Proxy Endpoint (OpenAI-Compatible)

```bash
curl http://localhost:8090/proxy/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Summarize the case for John Smith, SSN 123-45-6789"}]
  }'
```

The gateway will mask "John Smith" and "123-45-6789" before forwarding to OpenAI, then unmask any references in the response.

### Health Check

```bash
curl http://localhost:8090/api/v1/health
```

### API Keys

Create an API key through the dashboard or the API:

```bash
curl -X POST http://localhost:8090/api/v1/keys \
  -H "Content-Type: application/json" \
  -d '{"name": "my-app", "policy_id": "your-policy-id"}'
```

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  Docker Compose Stack                  │
│                                                        │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │   Privacy    │  │   Metadata   │  │  PostgreSQL   │ │
│  │   Gateway    │──│   Service    │──│  + Apache AGE │ │
│  │  (port 8090) │  │  (port 8110) │  │  (port 5440)  │ │
│  └──────┬───────┘  └──────────────┘  └──────────────┘ │
│         │                                              │
│  ┌──────┴───────┐                                     │
│  │    Ollama     │                                     │
│  │  (port 11435) │                                     │
│  └──────────────┘                                     │
└──────────────────────────────────────────────────────┘
```

- **Privacy Gateway** — Core application: proxy, masking pipeline, dashboard, API
- **Metadata Service** — REST API over PostgreSQL for entity and graph queries
- **PostgreSQL + Apache AGE** — Relational storage with graph extension for identity relationships
- **Ollama** — Local LLM inference for context-aware PII classification

## Data & Security

- All data stays on your infrastructure — nothing is sent to external services except the masked LLM requests
- Credentials are encrypted at rest using Fernet (AES-128-CBC)
- The classifier model runs locally via Ollama — no cloud dependency
- Database credentials and encryption keys are auto-generated during install
- Persistent data is stored in `./persist/` and survives container rebuilds

## Troubleshooting

**Gateway not responding after install?**

The classifier model downloads on first run. Check progress:

```bash
./use-avarna logs ollama-init
```

**Out of memory?**

Switch to the lighter model:

```bash
./use-avarna upgrade-model  # Select option 1 (qwen2.5:1.5b)
```

**Port conflict?**

Edit `.env` and change `GATEWAY_PORT`, then restart:

```bash
./use-avarna restart
```

**GPU not detected?**

The Ollama container uses GPU if available but works fine on CPU. If you see NVIDIA driver errors, either install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) or remove the `deploy.resources` section from `docker-compose.yml`.

## License

This project is licensed under the [Business Source License 1.1](LICENSE).

- **Free for**: evaluation, development, testing, academic research
- **Commercial use**: requires a license key from Avarna AI
- **Change date**: May 8, 2030 — automatically converts to Apache License 2.0
- **Trial**: 180-day evaluation period with 1 API key included

A trial license is automatically activated on first install.

### Requesting a commercial license

Visit the customer portal at **[license.avarna.co/portal](https://license.avarna.co/portal)**,
sign in with your Google account, and submit a request. You'll receive your license key
by email once it's approved (typically 1–2 business days).

The gateway phones home to `https://license.avarna.co/api/verify` once at activation
and again every 30 days. No keys are validated offline.

## Support

- **Customer portal**: [license.avarna.co/portal](https://license.avarna.co/portal) — sign in with Google
- **Issues**: [GitHub Issues](https://github.com/prshnt-kumr/Avarna-Privacy-Gateway/issues)
- **Email**: prshntkumr@gmail.com

---

<p align="center">
  Built by Avarna AI<br/>
  <sub>Protect your data. Use any AI.</sub>
</p>
