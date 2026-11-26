# Banking Chatbot Services

This repository contains independently deployable FastAPI services:

- `orchestrator`: public chat/API entry point, intended for LangGraph routing.
- `balance`: private balance-query service.
- `transfer`: private transfer workflow service.
- `cards`: sandbox card-management service.
- `fraud`: sandbox fraud-case service.
- `capabilities`: authenticated capability manifest registry, certification, and rollout service.

## Run locally

Requires Python 3.11 or newer. Create an isolated environment and install the development dependencies:

```powershell
cd C:\chatbot\chat_apis
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[orchestrator,dev]"
python -m spacy download en_core_web_lg
```

Run each service in a separate terminal after activating the virtual environment:

```powershell
python -m uvicorn services.orchestrator.main:app --reload --port 8000
python -m uvicorn services.balance.main:app --reload --port 8001
python -m uvicorn services.transfer.main:app --reload --port 8002
python -m uvicorn services.cards.main:app --reload --port 8004
python -m uvicorn services.fraud.main:app --reload --port 8005
python -m uvicorn services.mfa.main:app --reload --port 8003 --env-file .env
python -m uvicorn services.capabilities.main:app --reload --port 8006 --env-file .env
```

Each service exposes a health endpoint at its local port, for example `http://localhost:8001/health` for the balance service.

Configure `DATABASE_URL` and run `alembic upgrade head` before starting the sandbox balance or transfer services. The migration creates `sandbox_accounts` and seeds the initial checking and savings balances. When `SANDBOX_MODE=true`, `GET /balance` reads the authenticated customer's linked `account_id` from that shared PostgreSQL table; `GET /sandbox/balances/{account_id}` also reads the table after checking account entitlement. A successful transfer updates both account rows and appends its immutable `SUCCESS` record to `transfer_audit_events` in one database transaction. Seed insertion is idempotent and does not reset balances on service restarts. Outside sandbox mode, the configured production `/balance` provider remains the trusted source.

## Capability registry (EP10)

Run `alembic upgrade head` with `DATABASE_URL` configured before starting the capability registry. Registry write endpoints require a valid bearer JWT containing either `admin:capabilities` or `lob:publisher`; the capability service also requires configured NeMo Guardrails (`GEMINI_API_KEY`) and fails closed when guardrails are unavailable.

`POST /capabilities` accepts a `manifest` matching [`schemas/manifest_schema.json`](./schemas/manifest_schema.json) and 1-200 `evaluation_cases`. Each evaluation case has a `prompt`, `expected_response`, and `actual_response`. The registry runs semantic input/output guardrails on the manifest and test content, then computes deterministic normalized exact-match accuracy; only guardrail-passing versions with score >= 0.95 are certified. The `actual_response` values must come from a trusted capability test runner; the registry deliberately does not import or execute a manifest-supplied entrypoint.

Certified versions are initially assigned to the `internal_beta` cohort behind an enabled per-version feature flag, with 0% general traffic. Authenticated consumers can use `GET /capabilities/{capability_id}/route?cohort=general|internal_beta` to resolve a certified version. `POST /capabilities/{capability_id}/versions/{version}/promote` promotes only certified versions that meet the absolute score threshold and do not regress against the current production score. A rejected promotion leaves the active production version unchanged. The registry's `resolve_capability` module function applies the same routing gates for internal use.

The EP10 migration seeds the existing `check_balance`, `prepare_transfer`, and `get_recent_transactions` tools as active built-ins. The orchestrator loads certified production manifests from the capability registry store when building the graph, binds the delegated access token and authenticated account to each registered entrypoint, and exposes tools based on their manifest `routing.intents`. Entry points must resolve to decorated async functions in `services.orchestrator.agent`; manifest text cannot select arbitrary Python modules or functions. Registry database access must be configured for the orchestrator as well as the registry service.

## JWT authentication

The backend owns JWT creation and verification. Production authentication should issue a token through a trusted identity provider or backend login endpoint; the chatbot services should only validate the token and authorize access using its verified `sub` claim.

Access tokens should use the following contract:

- `sub`: verified customer identifier
- `scope`: explicit, bounded permissions for the service or workflow
- `consent`: `{ "state": "not_granted" | "not_required" | "granted", "action": "<action binding or null>" }`
- `sca`: `{ "state": "not_performed" | "not_required" | "required" | "verified" }`
- `token_kind`: `customer` or `delegated`
- `iat`: token issue time
- `exp`: expiration time
- `iss`: `banking-auth`
- `aud`: `banking-api`
- `typ`: `access`
- HS256 signature

The backend must keep `JWT_SECRET` private and use at least 32 UTF-8 bytes of randomly generated entropy. The current minimum is intentionally conservative; production deployments should use a managed secret store and rotate keys. Do not put the secret or private key in the frontend.

The orchestrator exchanges the authenticated customer token for a short-lived delegated token narrowed to the current workflow scope and forwards that context to LangGraph tools and downstream services. PDP checks reject missing scopes. Sandbox-only subject-only tokens receive the sandbox fixture scopes while `SANDBOX_MODE=true` for backward-compatible local testing; production issuers must provide each approved scope explicitly. Transfer confirmation grants consent only for the exact transfer (including amount, accounts, currency, and idempotency key); it does not create blanket consent. Human hand-off retains its separate explicit consent.

## Test chat locally

The React UI uses `.env.local` for its local endpoints. Start the balance service and orchestrator in separate PowerShell terminals. Use the same locally generated `JWT_SECRET` (at least 32 bytes) in both terminals:

```powershell
$env:SANDBOX_MODE = "true"
$env:JWT_SECRET = "<same local secret in both terminals>"
& .\.venv\Scripts\python.exe -m uvicorn services.balance.main:app --reload --port 8001
```

In the orchestrator terminal, also enable the loopback-only test login and allow the Vite origin. Set `GEMINI_API_KEY` in this terminal:

```powershell
$env:SANDBOX_MODE = "true"
$env:LOCAL_TEST_AUTH_ENABLED = "true"
$env:CORS_ALLOWED_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
$env:JWT_SECRET = "<same local secret as the balance terminal>"
$env:GEMINI_API_KEY = "<your Gemini API key>"
& .\.venv\Scripts\python.exe -c "import asyncio, uvicorn; config=uvicorn.Config('services.orchestrator.main:app', host='127.0.0.1', port=8000, loop='asyncio'); server=uvicorn.Server(config); asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)"
```

Then run the UI from `C:\chatbot\bank-chatbot_ui` with `npm run dev` and open `http://localhost:5173` (or `http://127.0.0.1:5173` when that origin is configured). Keep the UI and API on the same host name (`localhost` or `127.0.0.1`) so the browser sends the session cookie. Select **Sandbox login**, then ask “What is my balance?”. The test login issues a 30-minute HttpOnly cookie for the fixed `sandbox-checking-001` fixture account. The UI shows a 15-minute inactivity countdown, resets it after chat activity, and ends the session at expiry. The orchestrator deletes the conversation checkpoint after 15 minutes without activity. Sandbox login is available only when both sandbox and local test auth are explicitly enabled, and only to loopback clients and configured browser origins. Do not enable local test auth outside local sandbox development.

## Current scope and required integrations

The orchestrator chat API uses HS256 JWTs signed with `JWT_SECRET` (minimum 32 bytes), with issuer `banking-auth`, audience `banking-api`, and the authorized account ID in `sub`. Configure `GEMINI_API_KEY` and optionally `GEMINI_MODEL` (defaults to `gemini-3.5-flash-lite`) to enable chat. NeMo Guardrails runs Presidio input/output masking and a history-aware LLM self-check for retail banking scope, credential safety, and prompt injection before user content is passed to LangGraph. The orchestrator uses a structured LLM classification of each masked message and recent turns to route balance checks, transaction history, transfer questions, account-number requests, scam/fraud reports, and public FAQs, as well as extract relevant entities. Scam reports take a deterministic risk/distress graph path; public FAQ caching does not apply. Classified account names are matched only against accounts returned for the authenticated customer. These checks fail closed if NeMo, Presidio, a model check, or audit persistence is unavailable. Guardrail decisions are written to `security_audit_events` without storing prompt or response text. Sanitized decision events in `decision_trace_events` link user input, NLU classification/confidence, policy and routing decisions, graph/tool activity, source markers, and final responses by conversation and correlation ID. Security and decision-trace events are append-only in PostgreSQL; free text is Presidio-scanned before persistence and financial amounts/account identifiers in trace content are scrubbed. Chat checkpoints retain their separate 20-message/15-minute expiration policy and are not the immutable compliance trace. Configure `DATABASE_URL` and run `alembic upgrade head` before enabling chat; startup initializes the LangGraph PostgreSQL checkpoint tables. `POST /chat/stream` streams SSE; `/chat` accepts authenticated WebSocket messages and emits content and completion events.

Chat messages may include an optional UUID `thread_id`. If omitted, the orchestrator creates an owner-bound conversation and returns its ID in the completion event. Send that ID on later HTTP requests or after reconnecting a WebSocket to restore that conversation. The orchestrator verifies ownership against the authenticated JWT subject before reading history. Checkpoints retain at most 20 anonymized human/assistant text messages; raw tool results, credentials, and unapproved metadata are excluded. Only validated distress score/tier and human-support-request flags are retained so an accepted sandbox hand-off does not need to re-run the classifier. A recent displayed balance is retained as a text summary so the chatbot can answer follow-up questions during the active session. After 15 minutes without activity, a background sweep expires the session and deletes its entire conversation checkpoint. Resuming an expired thread starts with no prior conversation context. The sweep runs every 30 seconds. Immutable security and decision-trace audit events remain governed by their separate retention policy. Choose and document an application retention/deletion policy before relying on the checkpoint store for production conversations.

The orchestrator exports Prometheus metrics at `/metrics`; restrict network access to this endpoint to the monitoring system. All chat metric series carry `workflow` and `capability` labels. The intent accuracy metric is an authorization/tool-outcome proxy, not a labeled accuracy measure. Containment counts completed turns as resolved and hand-off/error turns as escalated. Grounding faithfulness is reported as `not_applicable` until a retrieval/grounding validation pipeline exists. Intent confidence is the classifier's model-reported score.

EP7 distress scoring and warm hand-off are sandbox-only. Each masked user turn is assessed by a structured NeMo/LLM classifier against recent conversation context; it returns a normalized score, semantic risk level, and whether the user directly requests human support rather than matching crisis phrases. Scores map to tiers at 0.4, 0.7, 0.85, and 0.95; an explicit request for a human specialist also triggers the consent offer without inflating the distress score. If classification is unavailable or malformed, the sandbox chat turn fails closed. Tier 1/2 system prompts request empathetic, simple, unhurried language; Tier 2 adds an explicit consent offer, and accepting creates one hand-off package per authenticated session. Acceptance authorizes storing the masked identity and recent transcript. `POST /hand-off/package` takes `{ "session_id": "<owner-bound chat thread UUID>" }` and only succeeds while a hand-off consent offer is pending. Package writes use PostgreSQL after the migration or an in-memory mock store when no `DATABASE_URL` is configured. The endpoint reports `delivery.status: "not_configured"`: there is no specialist desk integration, notification, assignment, or real queue. The chat session remains available, but no specialist queue position is created or retained. Tier 3/4 replies signpost crisis help using `SANDBOX_CRISIS_CONTACT_TEXT`, defaulting to the sandbox contact text in the orchestrator. Never use the sandbox contact details or database entry as production support infrastructure.

The LangGraph agent registers `check_balance`, `prepare_transfer`, and `get_recent_transactions`. The balance tool calls `GET {BALANCE_SERVICE_URL}/sandbox/balances/{JWT sub}` and forwards the user's validated bearer token. The transfer tool resolves the source and destination against the authenticated customer's linked sandbox accounts and emits a preview; it never confirms or executes the transfer. The recent-transactions tool resolves a requested account against that customer's linked sandbox accounts, forwards the bearer token, and formats returned transaction dates, amounts, merchants, and descriptions as plain-language content. These tools use the existing model tool-calling flow. `BALANCE_SERVICE_URL` defaults to `http://localhost:8001`.

The sandbox-only balance service provides `GET /accounts/{account_id}/transactions` when `SANDBOX_MODE=true`. It returns static checking and savings transaction fixtures, requires a valid bearer token and account entitlement, and accepts `limit` (1–100, default 10), `date_from`, `date_to`, and case-insensitive partial `merchant` filters. This transaction-history endpoint is mock data; sandbox account balances are read from the shared `sandbox_accounts` table.

Set `SANDBOX_MODE=true` for the balance, transfer, cards, fraud, and orchestrator services to enable their sandbox routes. After the user confirms the preview, the UI posts to the orchestrator's `POST /transfer`, which exchanges the validated customer token for a short-lived `transfer:execute` token carrying action-bound consent and the SCA state, then forwards it with the `Idempotency-Key` to `{TRANSFER_SERVICE_URL}/transfer` (default `http://localhost:8002`). The transfer service validates that both accounts belong to the authenticated customer, requires `confirmed: true`, and requires SCA at or above `HIGH_VALUE_TRANSFER_THRESHOLD` (default USD `1000.00`; comparison is inclusive). The MFA verifier returns a short-lived signed attestation bound to the customer, transfer, amount, and transaction ID; the transfer service validates it before moving funds. Missing, denied, abandoned, invalid, or unavailable SCA prevents execution and returns a safe retry-or-cancel route. Immutable transfer audit events include the PDP decision, consent state, and SCA state (never the OTP or signed token). It rejects frozen source accounts and returns the available balance with an `INSUFFICIENT_FUNDS` refusal. Set `SANDBOX_FROZEN_ACCOUNT_IDS` to a comma-separated list to mark sandbox accounts frozen during local testing. It appends `PENDING_VALIDATION` then `SUCCESS` or `FAILED` rows to PostgreSQL. The authenticated `GET /transfers/latest` route returns account IDs from the most recent successful transfer; the orchestrator resolves labels from the authenticated balance service's authorized account list for contextual chat follow-ups. Configure `DATABASE_URL` and apply the schema with `alembic upgrade head` before accepting transfers.

The MFA service is a local sandbox test verifier only. Start it with `SANDBOX_MODE=true`; it accepts the demo OTP `123456` and only allows loopback clients. It does not generate or store OTPs and must not be used outside local sandbox testing. The Cards service is also sandbox-only: authenticated user `usr_sandbox_01` owns two seeded card records in PostgreSQL. Apply migrations with `alembic upgrade head` before starting the service. `GET /sandbox/cards` lists that user's cards, while `POST /sandbox/cards/{card_id}/freeze` requires the demo OTP and a signed card/action-bound SCA attestation through `MFA_VERIFICATION_URL` before persisting the status change. `POST /sandbox/cards/{card_id}/reset` restores an owned card to `active` for sandbox testing. The orchestrator maps the sandbox login account to its card user server-side and proxies to `CARDS_SERVICE_URL` (default `http://localhost:8004`).

### Sandbox fraud reports

The `fraud` service exposes authenticated `POST /fraud/cases` only when `SANDBOX_MODE=true`. It creates an `OPEN` fraud case in PostgreSQL with an `FRD-{year}-{unique-id}` reference, masked reason, authenticated user ID, frozen card IDs, and UTC creation time. An optional `Idempotency-Key` header makes identical retries return the original case; reusing the key for a different report returns `409`. Run `alembic upgrade head` before using this endpoint. The orchestrator calls `FRAUD_SERVICE_URL` (default `http://localhost:8005`) and the cards service using the server-side sandbox account-to-card-owner mapping.

When a suspected scam is detected, LangGraph takes a deterministic, empathetic risk/distress path without asking for confirmation. It freezes the uniquely identified card, or all owned cards if no specific card is identified, using the sandbox-only `POST /sandbox/fraud/freeze` action; this linked action does not require the separate card-freeze OTP. The response includes the case reference and directs customers to the configured 24/7 emergency fraud hotline using the sandbox specialist hand-off URL (`https://albionbank.com/sandbox/fraud-support`). These mock details and no-MFA action are for sandbox use only; no production fraud or card-freeze integration is provided.

The included account balances and ledger are still in-memory sandbox fixtures, not live core-banking data. This sandbox transfer tool supports transfers between the customer's linked accounts only; external payees such as Alice require a payee directory and transfer-service contract that are not present here. Confirmation and OTP are collected by the UI and are never generated by the model. Production use still requires a trusted account-data/transfer backend; sandbox mode must not be enabled in production.

## Public FAQ cache

The orchestrator can cache public banking FAQs in Redis or Valkey. Set `REDIS_URL` (or `VALKEY_URL`) to enable the cache; the cache is otherwise a safe no-op. Cached answers use a SHA-256 key derived from the normalized question, and `FAQ_CACHE_TTL_SECONDS` controls expiration (default: 300 seconds). Public questions are limited to general informational prompts; balance, transaction history, transfer, payment, card, and other authenticated financial queries bypass the cache and call the real-time microservices.

```powershell
$env:REDIS_URL = "redis://localhost:6379/0"
$env:FAQ_CACHE_TTL_SECONDS = "300"
$env:FAQ_CACHE_PREFIX = "bank-chatbot:faq"
```

## Live Grafana dashboard

### Windows without Docker

Install Grafana using the Windows installer from [grafana.com/grafana/download](https://grafana.com/grafana/download). Install Prometheus by downloading its Windows ZIP from [prometheus.io/download](https://prometheus.io/download/) and extracting it, for example, to `C:\prometheus`.

In PowerShell from the repository root, start the orchestrator and Prometheus in separate terminals:

```powershell
python -m uvicorn services.orchestrator.main:app --reload --port 8000
```

In the Prometheus terminal, run its executable from the extracted folder, pointing it at the repo's Windows-specific scrape configuration:

```powershell
cd C:\prometheus
.\prometheus.exe --config.file=C:\chatbot\chat_apis\monitoring\prometheus-windows.yml
```

Configure Grafana to load the repository's Prometheus data source and dashboard. Run the following in an elevated PowerShell terminal after installing Grafana:

```powershell
$provisioning = Join-Path $env:ProgramFiles "GrafanaLabs\grafana\conf\provisioning"
New-Item -ItemType Directory -Force `
  (Join-Path $provisioning "datasources"), `
  (Join-Path $provisioning "dashboards")
Copy-Item .\monitoring\grafana\provisioning\windows\datasources\prometheus.yml `
  (Join-Path $provisioning "datasources\chatbot-prometheus.yml")
Copy-Item .\monitoring\grafana\provisioning\windows\dashboards\chatbot.yml `
  (Join-Path $provisioning "dashboards\chatbot.yml")
Restart-Service Grafana
```

The dashboard provider above points to `C:\chatbot\chat_apis`; change that path in `monitoring\grafana\provisioning\windows\dashboards\chatbot.yml` if the repository is located elsewhere, then copy it again and restart Grafana. Open [http://localhost:3000](http://localhost:3000) and sign in with `admin` / `admin` on first launch; Grafana will prompt you to choose a new password. Select **Chatbot → Chatbot Observability**. Check [http://localhost:9090/targets](http://localhost:9090/targets) if there is no data; `chatbot-orchestrator` should show `UP`. Graphs populate after chat turns have run and refresh every 5 seconds.

The `/metrics` endpoint is unauthenticated, so keep the orchestrator bound to localhost as shown; do not expose it publicly.

### Optional Docker setup

Alternatively, install Docker Desktop and run the monitoring stack from the repository root:

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "choose-a-strong-local-password"
docker compose up -d
```

For this option, start the orchestrator on `0.0.0.0:8000` so the Prometheus container can scrape it. Keep port 8000 restricted to a trusted local network; do not expose the unauthenticated metrics endpoint publicly. Grafana is at [http://localhost:3000](http://localhost:3000), and `docker compose down` stops the monitoring containers.