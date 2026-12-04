#!/usr/bin/env bash
# Update DARG on the server: pull the latest code from GitHub, rebuild the API image only when something that goes
# into it changed, restart. Run from anywhere:
#   ./deploy/guncelle.sh            # rebuilds only when needed
#   ./deploy/guncelle.sh --build    # always rebuilds
# The web site (website/) is served by Caddy straight from the folder, so the pull alone puts it live.
# Data (documents, index, database) is not touched.
set -euo pipefail
cd "$(dirname "$0")/.."

before=$(git rev-parse HEAD)
echo "==> Kod GitHub'dan çekiliyor"
git pull --ff-only
after=$(git rev-parse HEAD)

# What goes into the image (Dockerfile, .dockerignore) and what the containers are started with.
image_changed=$(git diff --name-only "$before" "$after" -- Dockerfile .dockerignore requirements.txt src \
  data/geo data/province_cards data/query_normalization)
compose_changed=$(git diff --name-only "$before" "$after" -- docker-compose.yml)
caddy_changed=$(git diff --name-only "$before" "$after" -- deploy/Caddyfile)

if [[ "${1:-}" == "--build" || -n "$image_changed" ]]; then
  echo "==> Kutu (image) yeniden kuruluyor ve sistem yeniden başlatılıyor"
  docker compose up -d --build
  echo "==> Eski kutular temizleniyor"
  docker image prune -f >/dev/null
else
  echo "==> Kutuya giren dosyalar değişmedi; yeniden kurulum yok (web sitesi değişikliği zaten yayında)"
  docker compose up -d
fi
if [[ -n "$caddy_changed" && -z "$compose_changed" ]]; then
  echo "==> Caddy ayarı değişti; Caddy yeniden başlatılıyor"
  docker compose restart caddy
fi

echo "==> Sistemin açılması bekleniyor (modeller yükleniyor)"
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8000/saglik >/dev/null 2>&1; then
    echo "==> DARG çalışıyor: $(git log -1 --format='%h %s')"
    docker compose ps
    exit 0
  fi
  sleep 2
done
echo "!! DARG 2 dakikada açılmadı. Kayıtlara bakın: docker compose logs --tail 50 api" >&2
exit 1
