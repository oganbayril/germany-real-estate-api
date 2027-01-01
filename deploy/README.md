# Deployment

Single Hetzner VPS (Debian/Ubuntu). Everything runs as plain systemd units under
a dedicated `realestate` user at `/opt/realestate` — no Docker, matching the
other services already on the box.

```
                         ┌───────────────── VPS ─────────────────┐
   internet  ──TLS──►  Caddy (:443)  ──►  uvicorn (127.0.0.1:8000)
                         │                      │
              realestate-scrape.timer  ───►  Postgres (localhost)
              (Mon/Wed/Fri, gentle: 7 urls,  │      ▲
               120-240s delay, 14d URL cache)  │      │
              realestate-train.timer  ─────────┘      │
              (Sat, retrains → restarts API)           │
              realestate-backup.timer ─────────────────┘
              (nightly pg_dump, keep 7)
                         └────────────────────────────────────────┘
```

Everything, including the scraper, runs on the VPS. `deploy/scrape_local.ps1` +
`deploy/register_scrape_task.ps1` (a PC-side scraper over an SSH tunnel to the
VPS Postgres) still exist as a documented fallback — see "If the VPS ever gets
blocked" below — but aren't the default anymore.

## Prerequisites

1. A hostname pointed at the box: a Cloudflare A record for
   `germany-real-estate.oganbayril.com`, DNS only (not proxied), so Caddy can
   get the certificate itself. (Until 2026-11-13 the site was on DuckDNS.)
2. Firewall: allow `22`, `80`, `443` only (`ufw allow OpenSSH && ufw allow 80,443/tcp && ufw enable`).

## First install

```bash
ssh root@<host>
git clone https://github.com/oganbayril/germany-real-estate-api.git /tmp/re && bash /tmp/re/deploy/setup.sh
```

`setup.sh` (idempotent): installs Caddy + Postgres + uv, creates the `realestate`
user and `/opt/realestate/{data,models,backups}`, clones the repo, generates a DB
password into `/opt/realestate/.env` (chmod 600), creates the Postgres role +
database, `uv sync`, `alembic upgrade head`, installs and enables all units, and
installs this site into Caddy (see "Caddy layout" below).

### Caddy layout (shared box)

Other projects run on the same VPS, each with its own Caddy site, so this repo
owns **one file** and never the whole config. The box is set up with
vps-infra (a private repo), whose
`bootstrap.sh` owns the main Caddyfile:

```
/etc/caddy/Caddyfile                       import sites-enabled/*.conf   (vps-infra)
/etc/caddy/sites-enabled/realestate.conf   this site (from deploy/Caddyfile)
/etc/caddy/sites-enabled/<other>.conf      other projects' sites, never touched
```

`setup.sh` installs the site with vps-infra's `add-site` (from the PATH, or
`/root/vps-infra/bin/add-site.sh`; it stops if neither exists):
`add-site realestate deploy/Caddyfile "$RE_PUBLIC_DOMAIN"`. `add-site` writes
only `realestate.conf`, pre-creates `/var/log/caddy/realestate.log` owned by
`caddy`, runs `caddy validate` **as the caddy user** (as root it would create a
root-owned log the running Caddy cannot open), refuses if any other site would
disappear, **reloads** (never restarts: a restart with a config that cannot load
stops every site on the box) and puts the previous file back on any failure.

Moving the site to a new domain: set `RE_PUBLIC_DOMAIN` in `.env`, then
`add-site --replace-host OLD_DOMAIN realestate deploy/Caddyfile NEW_DOMAIN`
(vps-infra RUNBOOK section 8). Re-running `setup.sh` with a changed domain stops
at `add-site`, because the old host would disappear.

This repo had its own installer (`deploy/install-caddy-site.sh`) until
2026-11-13; it checked for `import sites-enabled/*` while the box uses
`import sites-enabled/*.conf`, so a re-run would have rewritten the shared main
Caddyfile. It is in git history.

Then, by hand:

```bash
sudoedit /opt/realestate/.env               # set RE_PUBLIC_DOMAIN, RE_SMTP_PASSWORD
systemctl restart realestate-api            # never restart caddy: other sites share it
curl -s https://<domain>/health
```

`realestate-scrape.timer` and `realestate-train.timer` are both enabled by
`setup.sh`. To get the first dataset + model without waiting for Monday:

```bash
systemctl start realestate-scrape.service   # ~3.5 h, gentle pacing
systemctl start realestate-train.service    # once the DB has >= RE_MIN_TRAIN_ROWS
```

## Operations

| Task | Command |
|------|---------|
| Deploy latest `main` | `bash /opt/realestate/deploy/update.sh` |
| API logs | `journalctl -u realestate-api -f` |
| Scrape now | `systemctl start realestate-scrape.service` |
| Retrain now | `systemctl start realestate-train.service` |
| Timer schedule | `systemctl list-timers 'realestate-*'` |
| Last scrape log | `journalctl -u realestate-scrape -n 100` |
| Restore a backup | `pg_restore -d 'postgresql://realestate:…@localhost/realestate' -c /opt/realestate/backups/realestate-<stamp>.dump` |

## Schedules

- **Scrape** — VPS timer, `Mon,Wed,Fri 03:00` + up to 6h jitter, `Persistent=true`
  (catches up a missed run on next boot/enable). Two runs a week until
  2026-12-23. The third run is one more session at the same pace, whose last four
  runs (#35-#38) saw no block, not a longer or faster session. Runs 48h apart
  are untested, though. If
  `block-report` shows blocks coming back, drop to `Mon,Thu` again before
  touching the delay. Deliberately gentle:
  `RE_SCRAPE_MAX_SEARCH_URLS_PER_CITY=7`, `RE_SCRAPE_DELAY_MIN_S=120` /
  `_MAX_S=240`, and the sitemap-derived URL pool is cached for
  `RE_SCRAPE_DISCOVERY_CACHE_DAYS` (14) so a routine run is ~70 real
  requests (3-4 hours), skipping the sitemap walk entirely; a run that does walk
  them takes about 45 minutes longer. The 7 is an average: cities with more
  quarters get more pages. Which pages a run opens is explained in
  `src/realestate/scraper/rotation.py`. It needs no upkeep; `data/immowelt_page_log.json`
  remembers when each page was opened and how many ads its quarter had, and the
  scrape email says how many quarters have been visited so far (all of them after
  about 4 weeks). Deleting that file only starts the round again. Delay history: 25-45s
  (through 2026-09-17, cut off after 0-7 pages most runs) → 45-90s
  (2026-10-03, up to 12 pages on 2 of 3 runs, still one full block) →
  120-240s (2026-10-12), each step a single-variable test to see whether a
  slower pace buys a longer session. Raise the caps only once runs are
  coming back `success` rather than `partial`. Since 2026-10-12 every run
  stores a per-request log in `scrape_runs.diagnostics` (status, seconds into
  the run, and for blocked responses the marker, headers and cookie names);
  `cd /opt/realestate && sudo -u realestate .venv/bin/realestate-scrape block-report`
  (from that directory, so it picks up `.env`) prints one line per run (gap since the previous run, delay, OK requests
  before the first block, minutes in) to compare what blocks correlate with.
  The scrape email also names the first block. The discovery cache lives at
  `data/immowelt_search_urls.json`; delete it to force a rebuild. It also
  rebuilds by itself when `RE_SCRAPE_CITIES` gains a city it wasn't built for.
  **Adding a city:** if it isn't in `src/realestate/cities.py` yet, add it
  there (display name + the slug Immowelt uses in its search URLs, checked
  against a real sitemap URL); then append its slug to `RE_SCRAPE_CITIES` in
  `/opt/realestate/.env`. An unknown slug fails at startup rather than
  silently scraping nothing. The city is scraped and trained on from the
  next run, and appears on the demo page once the live model has learned
  from `RE_MIN_CITY_ROWS` (150) of its listings. Scope history: 5 cities
  → 10 (Frankfurt, Stuttgart, Düsseldorf, Dresden, Hannover) on 2026-10-29,
  pages per city unchanged, after four clean runs at 120-240s. Pages per city
  5 → 7 on 2026-11-13 after four clean 10-city runs, to bring the slow new
  cities (Düsseldorf, Hannover: ~10-20 new listings a run) to 150 sooner.
  Runs #27-#30 (from 2026-11-16) then ended `partial` after 2-16 pages. Not
  the pace: the URL pool rebuilt that day had picked up `/neubau/` (new-build)
  searches, which immowelt captchas for every visitor, and one blocked URL
  ended the run. Those URLs are now skipped, and a run only stops after two
  different URLs in a row are blocked. Runs #31 and #33 (2026-11-30, 12-07)
  ended `failed` on a false alarm: a niche search listed only units of one
  new-build project, which tripped the layout-change check. Those cards no
  longer count towards it, and since 2026-12-23 one page whose cards don't
  parse is skipped; only two in a row stop the run. Run #34 (2026-12-10) was
  left `running`: an unattended systemd upgrade killed it, and the timer
  started #35 in its place. Each run now marks any run still `running` after
  12 hours as `aborted`, and the scraper turns SIGTERM (`systemctl stop`, the
  5h timeout) into an `interrupted` run instead of dying mid-write. Blocked,
  failed and interrupted runs exit non-zero, so they also show in
  `systemctl --failed`; a run that fetched no search page at all (a blocked
  sitemap) is `blocked` or `failed`, no longer `success`.
- **Retrain** — VPS, `Sat 04:00`, the morning after the week's last scrape. It first cross-validates every model type in
  `RE_TRAIN_CANDIDATES` and keeps the live type unless another is at least
  `RE_TRAIN_SWITCH_MARGIN_PTS` better city-only (MODEL_CARD.md, "Model
  selection"); the email carries the comparison table and says when the type
  switched. The next line of the email says whether condition and rented-out are
  used yet, and why (MODEL_CARD.md, "Condition and rented out"). `realestate-train` refuses if the DB has
  `< RE_MIN_TRAIN_ROWS` usable rows or the latest scrape run didn't succeed
  (`blocked` or `failed`). A block that hits *after* real listings already landed is
  recorded as `partial`, which still counts as retrain-eligible, as does an
  `interrupted` run. It also refuses
  to deploy a model whose hold-out median error (as scraped or city-only) is more than
  `RE_MAX_ERROR_REGRESSION_PTS` (default 3) points worse than the live one's:
  the live model stays and the email says why. If the regression is expected
  (new city, feature change), deploy it anyway with
  `sudo -u realestate /opt/realestate/.venv/bin/realestate-train --force` and
  `systemctl restart realestate-api`. On a successful
  retrain it restarts `realestate-api` (≈2 s blip) so the new artifact is picked up.
- **Backup** — VPS, nightly `02:30`, `pg_dump -Fc`, keeps the 7 newest. The
  password reaches `pg_dump` through `PGPASSWORD`, not its command line, and a
  dump is only renamed into place once it completes. The dumps sit on the same
  disk as the database, so they don't survive losing the VPS: copy
  `/opt/realestate/backups/` off the box too (e.g. a Hetzner Storage Box).

## If the VPS ever gets blocked

`deploy/scrape_local.ps1` + `deploy/register_scrape_task.ps1` run the scraper
from a PC instead, over an SSH tunnel to the VPS Postgres (`127.0.0.1:15432` →
`:5432`) — same idea as the `turkey-food-inflation` project's local scraper for
Şok. To switch to it: `systemctl disable --now realestate-scrape.timer` on the
VPS, then on the PC:

```powershell
Copy-Item deploy\.scrape_local.env.example deploy\.scrape_local.env
# edit it: VPS_SSH, RE_DB_PASSWORD from the VPS (grep RE_DATABASE_URL
#          /opt/realestate/.env), the email addresses and RE_SMTP_PASSWORD
#          (the shared Gmail app password)
powershell -File deploy\scrape_local.ps1            # first run
powershell -File deploy\register_scrape_task.ps1    # Mon/Wed/Fri, "start when available"
```

This was actually the setup from 2026-09-05 to 2026-09-13, believed necessary
because of a DataDome block — that turned out to mostly be a schema bug
(`expose_id` too short for real IDs, invisible on SQLite, fatal on Postgres).
Fixed, and a full gentle scrape from the VPS then ran clean once. Real
throttling did show up afterward, though, and it's inconsistent rather than
steadily improving or worsening: runs since 2026-09-17 have ranged from a full
block on request #1 to 12 pages landed before a block, with no clear pattern
by day or delay setting alone. It's stayed mild enough that the VPS keeps
landing real data on most runs (947+ listings and growing as of 2026-10-03)
rather than needing this fallback, so it's still documented but not in active
use.

`--email` sends a one-line summary via the shared Gmail app password
(`RE_SMTP_*`); a blank password disables it. A scrape that fetches pages but
parses zero listings is recorded as `blocked` (soft block), which also stops the
next retrain from running on empty data.

## Why Caddy, not nginx

This site is one small API behind one TLS certificate. Caddy obtains and
renews the certificate itself — there's no certbot, no renewal timer to rot, no
post-renew reload hook. The whole reverse-proxy + TLS + security-header +
body-size config is [one short file](Caddyfile), installed as one site file next
to the other projects' sites (see "Caddy layout" above), and needs only the stock Caddy
binary (rate limiting is done in the app with `slowapi`, so no Caddy plugins).
nginx is the more common name on a CV, but here it would add certbot and its
timer for no functional gain at this scale.

## Security notes

- **API sandboxing** — `realestate-api.service` runs as an unprivileged user with
  `ProtectSystem=strict`, `ReadWritePaths=` limited to `data/` + `models/`,
  `NoNewPrivileges`, a syscall filter, etc. The model artifact is loaded via
  `joblib` (pickle), so the process is boxed in case an artifact is ever poisoned;
  `models/` is writable only by `realestate`.
- **`.env`** is `chmod 600`, loaded via systemd `EnvironmentFile=`, never baked
  into a unit or committed.
- **Rate limits** — `slowapi`: `/predict` 30/min, `/stats` 60/min, and 240/min
  on every other route (applied by `SlowAPIMiddleware`; until 2026-12-23 that
  default wasn't enforced), per client IP.
- **Postgres** listens on localhost only; the `realestate` role is a plain
  `LOGIN` role (no superuser) scoped to its own database.
- **Scraper** only fetches `www.immowelt.de` — every request URL and redirect hop
  (robots.txt included) is checked against an allowlist before it is sent (no
  SSRF to link-local / metadata).
