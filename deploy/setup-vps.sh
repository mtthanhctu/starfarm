#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Starfarm: one-shot VPS setup (Ubuntu/Debian). Copy the project, unzip, run this.
#
#   sudo ./deploy/setup-vps.sh                      # HTTPS on <public-ip>.sslip.io
#   sudo ./deploy/setup-vps.sh --domain farm.duckdns.org
#   sudo ./deploy/setup-vps.sh --duckdns myfarm:TOKEN   # free stable name, updates DNS
#   sudo ./deploy/setup-vps.sh --duckdns myfarm:TOKEN --no-cron  # ... without the refresh job
#   sudo ./deploy/setup-vps.sh --no-tls             # plain http://<ip>:8081 (no DNS)
#
# What it does, in order and idempotently (re-running is safe):
#   1. preflight: root, OS, ports 80/443, public IP, DNS of the chosen name
#   2. swap file when RAM < 4 GB (the image build is memory-hungry)
#   3. Docker + compose plugin (via get.docker.com) if missing
#   4. .env with random SECRET_KEY / ADMIN_PASSWORD (kept if it already exists)
#   5. deploy/Caddyfile + docker-compose.prod.yml front (HTTPS + reverse proxy)
#   6. with --duckdns: a cron job that keeps the name alive (DuckDNS drops idle names
#      after 30 days, which would silently break the site and the certificate renewal)
#   7. docker compose build + up, wait for healthy
#   8. verify https://<name>/healthz and print the login
#
# It never prints your secrets into a log file; the admin password is shown once on
# screen and kept in .env (mode 600). Nothing here installs Python packages on a host
# other than Docker itself: the application runs only inside its image.
# ---------------------------------------------------------------------------
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ---- options ---------------------------------------------------------------
DOMAIN=""                  # explicit name (real domain / duckdns subdomain)
DOMAIN_MODE="sslip"        # sslip | duckdns | custom
DUCKDNS_TOKEN=""
NO_TLS=0
NO_CRON=0
ACME_STAGING=0
ACME_EMAIL="${ACME_EMAIL:-}"
COMPOSE=(docker compose -f docker-compose.yml)

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '    \033[33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

usage() {
  # Print the header comment only: everything from line 2 up to the first separator rule.
  sed -n '2,/^# ----------/p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --domain)     DOMAIN="${2:?--domain needs a value}"; DOMAIN_MODE="custom"; shift 2 ;;
    --duckdns)    DUCKDNS_TOKEN="${2:?--duckdns needs name:token}";
                  # The DuckDNS API takes the bare subname; the site needs the FQDN.
                  _sub="${DUCKDNS_TOKEN%%:*}"; _sub="${_sub%.duckdns.org}";
                  DOMAIN="${_sub}.duckdns.org";
                  DUCKDNS_TOKEN="${DUCKDNS_TOKEN#*:}";
                  DOMAIN_MODE="duckdns"; shift 2 ;;
    --no-tls)     NO_TLS=1; shift ;;
    --no-cron)    NO_CRON=1; shift ;;
    --acme-staging) ACME_STAGING=1; shift ;;
    --email)      ACME_EMAIL="${2:?--email needs a value}"; shift 2 ;;
    -h|--help)    usage ;;
    *)            die "Unknown option: $1  (try --help)" ;;
  esac
done

# ---- 1. preflight ----------------------------------------------------------
say "Preflight"
[ "$(id -u)" -eq 0 ] || die "Run with sudo: sudo $0 $*"
ok "running as root"

[ -r /etc/os-release ] || die "Cannot read /etc/os-release; this script supports Ubuntu/Debian only."
# shellcheck disable=SC1091
. /etc/os-release
case "${ID:-}${ID_LIKE:-}" in
  *debian*|*ubuntu*) ok "OS: ${PRETTY_NAME:-$ID}" ;;
  *) die "Unsupported OS '${ID:-?}'. This script targets Ubuntu/Debian; adapt the apt steps by hand." ;;
esac

# Public IPv4, needed both for sslip.io and for the DNS check below.
PUBLIC_IP="$(curl -4 -fsS --max-time 15 https://api.ipify.org 2>/dev/null || true)"
[ -n "$PUBLIC_IP" ] || PUBLIC_IP="$(curl -4 -fsS --max-time 15 https://ipv4.icanhazip.com 2>/dev/null | tr -d '[:space:]' || true)"
[ -n "$PUBLIC_IP" ] || die "Could not determine the public IPv4 (no outbound HTTPS?). Pass nothing and check the network."

SSH_PORT="$(awk '/^Port /{print $2}' /etc/ssh/sshd_config 2>/dev/null | head -1 || true)"
SSH_PORT="${SSH_PORT:-22}"

# Ports 80/443 must be free: Caddy needs them for the ACME challenge and the site.
if [ "$NO_TLS" -eq 0 ]; then
  for p in 80 443; do
    if ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN; then
      warn "port $p is already in use: $(ss -ltnp "sport = :$p" 2>/dev/null | tail -n +2 | head -1)"
      die "Stop whatever listens on port $p (often nginx/apache) and re-run, or use --no-tls."
    fi
    ok "port $p free"
  done
fi

# Choose the public name.
if [ "$NO_TLS" -eq 1 ]; then
  SITE_NAME=""
elif [ "$DOMAIN_MODE" = "sslip" ]; then
  SITE_NAME="${PUBLIC_IP}.sslip.io"
else
  SITE_NAME="$DOMAIN"
fi

if [ -n "$SITE_NAME" ]; then
  ok "public name: $SITE_NAME"
  # `|| true`: getent exits non-zero when the name does not resolve yet, which is the
  # normal case right before DuckDNS propagates. With `set -o pipefail` that failure
  # would otherwise abort the script instead of printing the warning below.
  got="$(getent ahostsv4 "$SITE_NAME" 2>/dev/null | awk 'NR==1{print $1}' || true)"
  if [ "$got" = "$PUBLIC_IP" ]; then
    ok "DNS points at this server ($got)"
  else
    warn "DNS for $SITE_NAME is '${got:-<none>}', expected $PUBLIC_IP"
    warn "Let's Encrypt will fail until this resolves. Fix DNS and re-run."
  fi
fi

# ---- 2. swap (the PyTorch wheel install needs headroom) --------------------
say "Memory and swap"
RAM_MB="$(awk '/^MemTotal:/{print int($2/1024)}' /proc/meminfo)"
SWAP_MB="$(awk '/^SwapTotal:/{print int($2/1024)}' /proc/meminfo)"
ok "RAM ${RAM_MB} MB, swap ${SWAP_MB} MB"
if [ "$RAM_MB" -lt 4096 ] && [ "$SWAP_MB" -lt 1024 ]; then
  if [ -f /swapfile ]; then
    warn "/swapfile exists but is not active; enabling it"
    swapon /swapfile || true
  else
    warn "RAM < 4 GB and no swap: creating a 2 GB /swapfile (the build is memory-hungry)"
    fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
    swapon /swapfile
    grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  fi
  SWAP_MB="$(awk '/^SwapTotal:/{print int($2/1024)}' /proc/meminfo)"
  ok "swap now ${SWAP_MB} MB"
fi

# ---- 3. Docker -------------------------------------------------------------
say "Docker"
if have docker && docker compose version >/dev/null 2>&1; then
  ok "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo '?') with compose $(docker compose version --short 2>/dev/null)"
else
  warn "installing Docker from get.docker.com (official convenience script)"
  curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
  sh /tmp/get-docker.sh
  rm -f /tmp/get-docker.sh
  systemctl enable --now docker
  have docker && docker compose version >/dev/null 2>&1 || die "Docker install finished but 'docker compose' still missing."
  ok "docker installed"
fi

# ---- 4. .env ---------------------------------------------------------------
say "Configuration (.env)"
if [ -f .env ]; then
  ok ".env already exists: keeping SECRET_KEY and ADMIN_PASSWORD, updating deployment values"
  chmod 600 .env 2>/dev/null || true
  ADMIN_PW="$(awk -F= '/^ADMIN_PASSWORD=/{print substr($0, index($0,"=")+1)}' .env)"
else
  # stdlib only: works even if Python packages are not installed on the host.
  python3 src/cli.py env --mode production >/tmp/starfarm-env.out 2>&1 \
    || { cat /tmp/starfarm-env.out; rm -f /tmp/starfarm-env.out; die "Could not create .env"; }
  rm -f /tmp/starfarm-env.out
  ADMIN_PW="$(awk -F= '/^ADMIN_PASSWORD=/{print substr($0, index($0,"=")+1)}' .env)"
  chmod 600 .env
  ok ".env created with a random SECRET_KEY and admin password (mode 600)"
fi

# set_env KEY VALUE: replace an existing KEY= line, else append. Values may contain
# '/', ':' and '=' — that is why this is not a bare sed expression.
set_env() {
  python3 - "$1" "$2" <<'PY'
import sys
key, val = sys.argv[1], sys.argv[2]
path = ".env"
lines = open(path, encoding="utf-8").read().splitlines()
out, seen = [], False
for line in lines:
    if line.strip().startswith("#") or "=" not in line:
        out.append(line); continue
    if line.split("=", 1)[0].strip() == key:
        out.append(f"{key}={val}"); seen = True
    else:
        out.append(line)
if not seen:
    out.append(f"{key}={val}")
open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
PY
}

set_env STARFARM_ENV production
if [ "$NO_TLS" -eq 1 ]; then
  set_env COOKIE_SECURE false
  set_env STARFARM_BIND 0.0.0.0
else
  set_env COOKIE_SECURE true      # the cookie is only ever sent over HTTPS
  set_env STARFARM_BIND 127.0.0.1 # app reachable only from the proxy on this host
fi
# One uvicorn worker loads one GLiNER2 model (~1.5-2 GB RAM).
if [ "$RAM_MB" -ge 8192 ]; then set_env WORKERS 2; else set_env WORKERS 1; fi
chmod 600 .env
ok "STARFARM_ENV=production, COOKIE_SECURE=$([ $NO_TLS -eq 1 ] && echo false || echo true), WORKERS=$(awk -F= '/^WORKERS=/{print $2}' .env)"

# ---- 5. DNS + Caddyfile ----------------------------------------------------
if [ "$NO_TLS" -eq 0 ]; then
  if [ "$DOMAIN_MODE" = "duckdns" ]; then
    say "DuckDNS"
    resp="$(curl -fsS --max-time 20 \
      "https://www.duckdns.org/update?domains=${SITE_NAME%.duckdns.org}&token=${DUCKDNS_TOKEN}&ip=${PUBLIC_IP}" || true)"
    case "$resp" in
      OK) ok "DuckDNS updated $SITE_NAME -> $PUBLIC_IP" ;;
      KO) die "DuckDNS refused the update: check the subdomain and token." ;;
      *)  warn "Unexpected DuckDNS reply: '${resp:-<empty>}'" ;;
    esac
    # DuckDNS resolves over its own nameservers; give it a moment before ACME starts.
    # The command substitution keeps `|| true` inside, so a still-empty answer does not
    # trip `set -e` on the way out of the loop.
    for _ in $(seq 1 20); do
      cur="$(getent ahostsv4 "$SITE_NAME" 2>/dev/null | awk 'NR==1{print $1}' || true)"
      [ "$cur" = "$PUBLIC_IP" ] && break
      sleep 3
    done
  fi

  say "Caddy reverse proxy"
  mkdir -p deploy
  {
    # The global block is only written when it has something in it; an empty `{}` is
    # valid but noise.
    if [ -n "$ACME_EMAIL" ] || [ "$ACME_STAGING" -eq 1 ]; then
      printf '{\n'
      [ -n "$ACME_EMAIL" ] && printf '\temail %s\n' "$ACME_EMAIL"
      if [ "$ACME_STAGING" -eq 1 ]; then
        printf '\tacme_ca https://acme-staging-v02.api.letsencrypt.org/directory\n'
      fi
      printf '}\n\n'
    fi
    printf '%s {\n' "$SITE_NAME"
    printf '\tencode zstd gzip\n'
    # flush_interval -1 lets Server-Sent Events (POST /translate/stream) through
    # unbuffered; the default would batch them and delay the streaming translation.
    # Caddy already sets X-Forwarded-For / -Proto / -Host on the upstream request, and
    # uvicorn runs with --proxy-headers, so no explicit header_up is needed here.
    printf '\treverse_proxy app:8081 {\n'
    printf '\t\tflush_interval -1\n'
    printf '\t}\n}\n'
  } > deploy/Caddyfile
  ok "wrote deploy/Caddyfile for $SITE_NAME$( [ "$ACME_STAGING" -eq 1 ] && echo ' (staging CA)')"
  COMPOSE+=( -f docker-compose.prod.yml )
else
  say "No TLS"
  warn "Serving plain http://${PUBLIC_IP}:8081 . Passwords cross the network in the"
  warn "clear and COOKIE_SECURE is off. Fine for a quick look, not for real users."
fi

# ---- 6. DuckDNS keep-alive ------------------------------------------------
# DuckDNS deletes a subdomain that has not been updated for 30 days. Nothing else on the
# VPS talks to it: the one update above happens only when this script runs. So without a
# periodic update the name disappears after a month — the site goes dark AND the Let's
# Encrypt renewal (which validates over HTTP) starts failing. Refresh it daily.
#
# The cron entry lives in the root crontab (mode 600), so the subname and token are not on
# a world-readable command line. The reply is discarded: verbose output echoes the address
# being updated and the job only needs the side effect, not the text.
DUCKDNS_CRON_TAG="# starfarm-duckdns-keepalive (managed by deploy/setup-vps.sh)"
DUCKDNS_URL="https://www.duckdns.org/update"
if [ "$DOMAIN_MODE" = "duckdns" ] && [ "$NO_CRON" -eq 1 ]; then
  say "DuckDNS cron"
  warn "--no-cron: leaving the crontab alone. Remove the old job with:"
  warn "  crontab -l | grep -v 'starfarm-duckdns-keepalive' | crontab -"
  warn "DuckDNS deletes idle names after 30 days, so make sure something else updates it."
elif [ "$DOMAIN_MODE" = "duckdns" ] && [ -n "$DUCKDNS_TOKEN" ]; then
  say "DuckDNS keep-alive"
  DUCKDNS_SUB="${SITE_NAME%.duckdns.org}"
  if ! have crontab; then
    warn "crontab not found: install cron and add the job by hand, or the name expires."
  else
    # Everything below runs with `sh -c` as a bare crontab line, so the single quotes are
    # outside the command. Only the subname and token are interpolated, and DuckDNS
    # restricts both to [A-Za-z0-9.-]; anything else is refused rather than written into
    # the crontab, where a quote or a newline would turn into shell syntax.
    case "${DUCKDNS_SUB}${DUCKDNS_TOKEN}" in
      *[!A-Za-z0-9.-]*) die "Unsuspected character in the DuckDNS subname or token; refusing to write the crontab." ;;
    esac
    # A bad token comes back as HTTP 200 with the body `KO`, so `curl -f` would succeed and
    # the job would silently do nothing for 30 days until the name expired. Check the body
    # instead: with verbose=true the first line is exactly `OK` on success, `KO` otherwise.
    # It does not echo the token.
    CRON_CMD="r=\$(curl -sS --max-time 30 '${DUCKDNS_URL}?domains=${DUCKDNS_SUB}&token=${DUCKDNS_TOKEN}&verbose=true' 2>/dev/null | head -1 || true); [ \"\$r\" = OK ] || { echo \"duckdns keepalive failed for ${DUCKDNS_SUB}: \${r:-no response}\" >&2; exit 1; }"
    CRON_LINE="17 4 * * * ${CRON_CMD} ${DUCKDNS_CRON_TAG}"
    # Drop any previous job first so re-running the script (or changing the subname) never
    # leaves two entries behind. `crontab -l` exits 1 when the user has no crontab at all,
    # which is the normal first-run case.
    {
      crontab -l 2>/dev/null | grep -vF "starfarm-duckdns-keepalive" || true
      printf '%s\n' "$CRON_LINE"
    } | crontab -
    chmod 600 /var/spool/cron/crontabs/root 2>/dev/null || true
    ok "daily refresh installed (04:17, root crontab): $DUCKDNS_SUB.duckdns.org"

    # Prove the command in the crontab actually works, right now, rather than finding out
    # in 30 days. The token is passed as environment variables, not arguments, so it does
    # not show up in `ps` output while this runs.
    if DUCKDNS_SUB="$DUCKDNS_SUB" DUCKDNS_TOKEN="$DUCKDNS_TOKEN" sh -c '
         r=$(curl -sS --max-time 30 \
               "https://www.duckdns.org/update?domains=${DUCKDNS_SUB}&token=${DUCKDNS_TOKEN}&verbose=true" \
               2>/dev/null | head -1 || true)
         [ "$r" = OK ]' ; then
      ok "DuckDNS accepted the token (dry run: OK)"
    else
      warn "DuckDNS did not answer OK: the refresh job will fail every day."
      warn "Check the token with https://www.duckdns.org/spec.jsp, or delete the job:"
      warn "  crontab -l | grep -v 'starfarm-duckdns-keepalive' | crontab -"
    fi
  fi
elif have crontab && crontab -l 2>/dev/null | grep -qF "starfarm-duckdns-keepalive"; then
  # Re-run without --duckdns: the name is now served some other way, so the old job is stale.
  say "DuckDNS keep-alive"
  crontab -l 2>/dev/null | grep -vF "starfarm-duckdns-keepalive" | crontab -
  warn "removed the old DuckDNS cron job: this run did not use --duckdns"
fi

# ufw, if it is the active firewall, must let the web ports and SSH through.
if have ufw && ufw status 2>/dev/null | grep -q '^Status: active'; then
  say "Firewall (ufw is active)"
  ufw allow "$SSH_PORT"/tcp >/dev/null && ok "allowed SSH on $SSH_PORT/tcp"
  if [ "$NO_TLS" -eq 0 ]; then
    ufw allow 80/tcp >/dev/null && ufw allow 443/tcp >/dev/null && ok "allowed 80/tcp and 443/tcp"
  else
    ufw allow 8081/tcp >/dev/null && warn "allowed 8081/tcp — consider closing it once TLS is set up"
  fi
fi

# ---- 7. build and start ----------------------------------------------------
say "Building the image (first run: downloads PyTorch CPU + BGE, several minutes)"
if ! "${COMPOSE[@]}" build app; then
  die "Image build failed. If the error mentions huggingface.co, the build needs outbound
       HTTPS. Build offline with:  DOWNLOAD_MODELS=0 docker compose build app
       (Explain 'Hybrid' and Evaluate 'learned' are then disabled; NER still works)."
fi
ok "image built"

say "Starting the stack"
"${COMPOSE[@]}" up -d --remove-orphans
for i in $(seq 1 60); do
  # Same compose files as the `up` above, so this reads the right project.
  st="$("${COMPOSE[@]}" ps app --format '{{.Health}}' 2>/dev/null || true)"
  [ "$st" = "healthy" ] && break
  if [ "$i" = "60" ]; then
    "${COMPOSE[@]}" logs --tail=40 app || true
    die "app did not become healthy in 5 minutes (see the log above)."
  fi
  sleep 5
done
ok "app healthy"

# ---- 8. verify -------------------------------------------------------------
if [ "$NO_TLS" -eq 1 ]; then
  URL="http://${PUBLIC_IP}:8081"
else
  say "Waiting for the certificate (Let's Encrypt, usually under a minute)"
  URL="https://${SITE_NAME}"
  for i in $(seq 1 40); do
    if curl -fsS --max-time 10 "${URL}/healthz" >/dev/null 2>&1; then break; fi
    if [ "$i" = "40" ]; then
      "${COMPOSE[@]}" logs --tail=60 caddy || true
      die "HTTPS did not answer in ~3 minutes (Caddy log above). Common causes:
       - DNS does not point at this server yet
       - port 80 blocked by the provider's firewall (ACME needs it)
       - a Let's Encrypt rate limit: retry with --acme-staging to test the setup"
    fi
    sleep 5
  done
fi

say "Health check"
curl -fsS --max-time 10 "${URL}/healthz" && echo
ok "responding at ${URL}"

# Shown only when the keep-alive job is actually in the crontab.
CRON_NOTE=""
if have crontab && crontab -l 2>/dev/null | grep -qF "starfarm-duckdns-keepalive"; then
  CRON_NOTE="   DuckDNS  : name refreshed daily at 04:17 by a root cron job (crontab -l)"
fi

cat <<MSG

────────────────────────────────────────────────────────────────────────
 Starfarm is up.

   URL      : ${URL}
   Login    : admin
   Password : ${ADMIN_PW}
              (also in .env, which is readable only by root)
${CRON_NOTE}
 Keep that password safe — the next run will not print it again.

 Next commands (run as root, or add yourself to the docker group):
   docker compose ${COMPOSE[*]:2} logs -f app      # follow the app log
   docker compose ${COMPOSE[*]:2} ps               # status
   docker compose ${COMPOSE[*]:2} down             # stop (data is kept)
   docker compose ${COMPOSE[*]:2} up -d --build    # update after changing code

 Back up the database:   docker compose exec mongodb mongodump --archive > backup_\$(date +%F).archive

 The AI features (AI Suggest / AI Extract / Translate) call CONDUCTOR_API_BASE and
 TRANSLATE_API_BASE from .env. They work as soon as that server is reachable again;
 everything else (NER, Spaces, AgriSignal, Pipeline, Transcribe, Extract) never
 needs it. A second provider listed in CONDUCTOR_FALLBACKS takes over by itself when
 the first one cannot answer. To point them somewhere else, edit those lines and run:
   docker compose ${COMPOSE[*]:2} up -d app

 Check the LLM wiring now (it names the provider that answers, never the full key):
   docker compose ${COMPOSE[*]:2} exec app python src/cli.py llm-check
────────────────────────────────────────────────────────────────────────
MSG
