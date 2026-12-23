#!/usr/bin/env bash
# Nightly pg_dump of the realestate database. Keeps the 7 most recent dumps.
#
# These stay on the VPS disk, so they cover a bad migration or a deleted
# table, not losing the box. For that, copy them off it as well (a Hetzner
# Storage Box over rsync/ssh, or restic/rclone to object storage).
set -euo pipefail

BACKUP_DIR="${RE_BACKUP_DIR:-/opt/realestate/backups}"
KEEP=7

mkdir -p "$BACKUP_DIR"

# RE_DATABASE_URL is a SQLAlchemy URL (postgresql+psycopg://user:pass@host:port/db).
# The password goes to pg_dump through PGPASSWORD, not the command line, where
# any local user could read it from `ps` / /proc/<pid>/cmdline. (setup.sh
# generates a hex password, so it needs no URL-decoding.)
pg_uri="${RE_DATABASE_URL/+psycopg/}"
scheme="${pg_uri%%://*}"
rest="${pg_uri#*://}"
if [[ "$rest" == *@* ]]; then
  creds="${rest%@*}"
  host_db="${rest##*@}"
  user="${creds%%:*}"
  if [[ "$creds" == *:* ]]; then
    export PGPASSWORD="${creds#*:}"
  fi
  pg_uri="$scheme://$user@$host_db"
fi

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="$BACKUP_DIR/realestate-$stamp.dump"
tmp="$out.partial"
trap 'rm -f -- "$tmp"' EXIT

# Written under another name and renamed once pg_dump succeeds, so a failed or
# killed dump never counts as one of the 7 kept below.
pg_dump --format=custom --file="$tmp" "$pg_uri"
mv -- "$tmp" "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"

# prune old dumps (names are realestate-<utc-timestamp>.dump; ls -t is fine here)
# shellcheck disable=SC2012
ls -1t "$BACKUP_DIR"/realestate-*.dump 2>/dev/null | tail -n "+$((KEEP + 1))" | xargs -r rm --
