# Deploying an orchestrator

For v1.7, see [optional client LR warmup and decay](V17_WSD.md) before the first
training step. Installing it with scheduling disabled lets you turn it on later.

## What lives where

The server derives every path from `CROWDGPT_HOME`, or, when that is unset,
from the directory it is started from (its working directory). Docker starts it
in `/app` and the systemd unit in `/opt/crowdgpt`. The node key, the object
secret, `users.json` and `server.log` always go there.

A v1.7 run (the default) keeps the rest of its state in `runs/v1.7/` below that
directory, or below `CROWDGPT_DATA_ROOT` when it is set. The Docker image sets
`CROWDGPT_DATA_ROOT=/data`, so there it is `/data/runs/v1.7/`. A v1.6 run uses
the base directory itself, except that with `CROWDGPT_DATA_ROOT` set its
database and object store go to that directory. `CROWDGPT_STATE_DIR` picks another folder for the run
state, and `CROWDGPT_ORCHESTRATOR_DB` and `CROWDGPT_OBJECT_DIR` move the
database and the local object store on their own.

State that must be backed up (`<run>` is `runs/v1.7/` on v1.7, the base
directory on v1.6):

| Path | Contents |
|---|---|
| `<run>/orchestrator_state.sqlite3` (+ `-wal`, `-shm`) | rounds, pools, tickets, registry |
| `orchestrator_node_key.pem` | node identity — losing it changes the node id |
| `orchestrator_object_secret` | signs object-store URLs |
| `<run>/checkpoints/` | model and engram checkpoints, pending deltas |
| `<run>/data/` | public round records, dataset cache, object store, `bans.json` (user, client key and subnet bans, kept per run) |
| `<run>/public_log.json`, `<run>/public_events.jsonl`, `<run>/loss_history.json` | public log and loss history |
| `<run>/pending_uploads/`, `<run>/work_tmp/` | in-flight deltas (expire; safe to drop when stopped) |
| `users.json` | accounts, stats and flags |

The base directory also gets `status.json`, `leaderboard.json` and the log.

## Docker (recommended)

```bash
cp .env.example .env
# set CROWDGPT_ADMIN_SECRET and CROWDGPT_PUBLIC_URL
docker compose up -d --build
docker compose logs -f orchestrator
curl -fsS http://127.0.0.1:5006/api/stats >/dev/null && echo ok
```

The compose file needs Docker Compose 2.24 or newer (`docker compose version`),
because it loads `.env` with `required: false`. Every line of `.env` reaches the
server, including the tuning variables that are not listed in the compose file.
The entries under `environment:` take precedence and set the defaults.

The compose file mounts the named volume `crowdgpt-data` on `/data`. On v1.7
the whole run lives there (`/data/runs/v1.7/`: checkpoints, database, object
store, uploads) and survives container recreation. `users.json`, the node key,
the object secret and `server.log` are written to the working directory,
`/app`, and do **not** survive it. To keep them, point `CROWDGPT_HOME` at the
volume as well:

```yaml
# docker-compose.override.yml
services:
  orchestrator:
    environment:
      CROWDGPT_HOME: /data
```

Copy an existing `users.json` and node key into the volume before the first
start with that setting. If you use a bind mount instead of the named volume,
mount a directory, not single files, because the server replaces `users.json`
by renaming a temporary file next to it.

The image's own `/data` is owned by UID 10001; a root-owned bind mount makes
SQLite fail with `unable to open database file`.

Put a TLS reverse proxy in front of port 5006. Set `CROWDGPT_TRUSTED_PROXIES`
to the proxy range. Do not publish 5006 directly to the internet. The image
runs as UID 10001.

## systemd (no Docker)

```bash
sudo useradd --system --home /var/lib/crowdgpt --shell /usr/sbin/nologin crowdgpt
sudo mkdir -p /opt/crowdgpt /var/lib/crowdgpt /etc/crowdgpt
sudo rsync -a --exclude .git --exclude runs --exclude checkpoints --exclude data \
  --exclude pending_uploads --exclude work_tmp ./ /opt/crowdgpt/
sudo python3.12 -m venv /opt/crowdgpt/.venv
sudo /opt/crowdgpt/.venv/bin/pip install -r /opt/crowdgpt/requirements.txt
sudo /opt/crowdgpt/.venv/bin/pip install --no-deps /opt/crowdgpt
sudo cp deploy/crowdgpt-orchestrator.service /etc/systemd/system/
sudo tee /etc/crowdgpt/orchestrator.env >/dev/null <<'ENV'
CROWDGPT_ADMIN_SECRET=change-me
CROWDGPT_PUBLIC_URL=https://node.example
CROWDGPT_ORCHESTRATOR_DB=/var/lib/crowdgpt/orchestrator_state.sqlite3
CROWDGPT_OBJECT_DIR=/var/lib/crowdgpt/objects
CROWDGPT_TRUSTED_PROXIES=127.0.0.1/32
ENV
sudo chown -R crowdgpt:crowdgpt /opt/crowdgpt /var/lib/crowdgpt
sudo systemctl daemon-reload
sudo systemctl enable --now crowdgpt-orchestrator
curl -fsS http://127.0.0.1:5006/api/stats >/dev/null && echo ok
```

The unit runs as `crowdgpt` with `ProtectSystem=strict`; `ReadWritePaths`
covers both `/opt/crowdgpt` (`runs/v1.7/`, `users.json`, logs) and
`/var/lib/crowdgpt` (database, object store). If you move other state, extend
that list.

Upgrades: stop the service, `rsync` the new tree over `/opt/crowdgpt` (with the
same excludes), reinstall requirements and the package
(`pip install --no-deps /opt/crowdgpt`), copy the unit again and reload systemd,
then start it. The database migrates in place.

```bash
sudo systemctl stop crowdgpt-orchestrator
sudo rsync -a --exclude .git --exclude runs --exclude checkpoints --exclude data \
  --exclude pending_uploads --exclude work_tmp ./ /opt/crowdgpt/
sudo /opt/crowdgpt/.venv/bin/pip install -r /opt/crowdgpt/requirements.txt
sudo /opt/crowdgpt/.venv/bin/pip install --no-deps /opt/crowdgpt
sudo cp deploy/crowdgpt-orchestrator.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start crowdgpt-orchestrator
```

**Upgrading from a version before the `crowdgpt_server` package** (the unit ran
`python /opt/crowdgpt/server.py`): do the steps above, then delete the old
top-level modules, which `rsync` leaves behind and nothing uses any more:

```bash
cd /opt/crowdgpt && sudo rm -f server.py krum_stream.py anchor_runtime.py anchor_step.py \
  outer_step.py pool_policy.py public_log.py solo_check.py spk3.py token_wsd.py \
  password_recovery.py password_recovery.html && sudo rm -rf orchestrator
```

The state files in `/opt/crowdgpt` (`users.json`, `runs/`, `checkpoints/`, the node key)
stay where they are; the new unit runs the server from the same directory.
Set `CROWDGPT_HOME` to keep state somewhere else; the server logs the directory
it uses at startup. Deployment modules such as a `CROWDGPT_ANCHOR_FACTORY` kept in
`/opt/crowdgpt` stay importable through the unit's `PYTHONPATH`.

## Reachability

Trainers make outbound HTTPS requests only; the orchestrator never connects
back to them. The orchestrator needs one inbound HTTPS endpoint — a public IP
behind a reverse proxy, a tunnel, or a private mesh. TLS is not built in;
terminate it at Caddy/Nginx.

## Password recovery

Volunteers can open `/auth/reset-password` on their coordinator and request
a link using the email address they registered with. Enable recovery with
these environment variables in `.env` for Compose or in the service environment
file for systemd.

| Variable | Value |
|---|---|
| `CROWDGPT_PUBLIC_URL` | Public HTTPS base URL for recovery links |
| `CROWDGPT_SMTP_HOST` | Outbound SMTP relay hostname |
| `CROWDGPT_SMTP_PORT` | `587` by default for STARTTLS. Use `465` for implicit TLS. |
| `CROWDGPT_SMTP_FROM` | Sender mailbox authorized by the relay |
| `CROWDGPT_SMTP_USERNAME`, `CROWDGPT_SMTP_PASSWORD` | Set both for an authenticated relay |

The coordinator verifies the relay's TLS certificate. Keep relay credentials
in the deployment environment. Use a writable account-state directory so the
coordinator can replace `users.json` atomically.

Each account can have one outstanding link, valid for 30 minutes. The coordinator
stores its digest in `users.json` so the link survives a restart. Completing the
reset revokes that account's existing sessions. Users then sign in again with the
new password. The recovery page shows its availability when opened.

## Sessions

`users.json` keeps a SHA-256 of each session token, not the token. A server
upgraded from a version that stored them in clear converts them on its first
start, so nobody is logged out. After that an older `server.py` no longer
recognises the sessions: rolling back means everyone signs in again.

An account keeps its newest 50 sessions, and a new login past that ends the
oldest one. `CROWDGPT_SESSIONS_PER_ACCOUNT` changes the number, `0` removes the
limit. `POST /auth/logout` ends the session it is called with, or with
`{"others": true}` every other session of the account.

## Admin authentication

Every `/api/admin/*` endpoint (and `/api/checkpoints`) takes the secret set in
`CROWDGPT_ADMIN_SECRET`. Send it as a header:

```bash
curl -fsS -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET" \
  https://node.example/api/admin/clients
# equivalent, for proxies that inject a standard credential:
curl -fsS -H "Authorization: Bearer $CROWDGPT_ADMIN_SECRET" \
  https://node.example/api/admin/clients
```

`?secret=...` still works and is deprecated: a query string is written to every
proxy access log, the operator's browser history, the `Referer` header the page
emits, and shell history. The coordinator's own access log replaces the value
with `<redacted>`, the others don't. A header wins when both are present. If
`CROWDGPT_ADMIN_SECRET` is unset the endpoints reject every call, so an
unconfigured node has no admin surface rather than a guessable one.

## Backup

With the service stopped, copy the state paths listed above:

```bash
sudo systemctl stop crowdgpt-orchestrator
sudo rsync -a --delete /var/lib/crowdgpt/ /backup/crowdgpt/var-lib/
sudo rsync -a --delete /opt/crowdgpt/runs /opt/crowdgpt/users.json \
  /opt/crowdgpt/orchestrator_node_key.pem /opt/crowdgpt/orchestrator_object_secret \
  /backup/crowdgpt/app/
sudo systemctl start crowdgpt-orchestrator
```

On a v1.6 install, copy `/opt/crowdgpt/checkpoints` and `/opt/crowdgpt/data`
instead of `runs`. For Docker, back up the `crowdgpt-data` volume the same way.
Copying a live SQLite WAL database can produce an inconsistent snapshot, so
stop the process first.

The node key is identity: restoring it restores the node id.
