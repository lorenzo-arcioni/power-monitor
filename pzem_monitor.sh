#!/usr/bin/env bash
#
# pzem_monitor.sh — Daemon di monitoraggio potenza PZEM-004t
#
# Interroga periodicamente /api/snapshot del server pzem_server.py
# (una lettura fresca e diretta dal sensore) e, se la potenza istantanea
# supera una soglia, emette un suono di allarme.
#
# Dipendenze: curl, jq, bc
#   sudo apt install curl jq bc
#
# Uso manuale:
#   chmod +x pzem_monitor.sh
#   ./pzem_monitor.sh
#
# Per l'avvio automatico al boot vedi pzem_monitor.service (systemd).

set -uo pipefail

# ── Configurazione (personalizzabile via variabili d'ambiente) ────────────
SERVER_URL="${PZEM_SERVER_URL:-http://localhost:5000}"
ENDPOINT="${PZEM_ENDPOINT:-/api/snapshot}"        # /api/latest usa la cache, /api/snapshot fa lettura fresca
POLL_INTERVAL="${PZEM_POLL_INTERVAL:-20}"          # secondi tra una richiesta e l'altra
POWER_THRESHOLD="${PZEM_POWER_THRESHOLD:-3000}"    # Watt (soglia di allarme)
SOUND_FILE="${PZEM_SOUND_FILE:-/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga}"
LOG_FILE="${PZEM_LOG_FILE:-$HOME/.pzem_monitor.log}"
ALARM_COOLDOWN="${PZEM_ALARM_COOLDOWN:-60}"        # secondi minimi tra due allarmi consecutivi

# ── Helper ──────────────────────────────────────────────────────────────

log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG_FILE" >/dev/null
}

play_alarm() {
    if command -v paplay >/dev/null 2>&1 && [ -f "$SOUND_FILE" ]; then
        paplay "$SOUND_FILE" >/dev/null 2>&1 &
    elif command -v aplay >/dev/null 2>&1 && [ -f "$SOUND_FILE" ]; then
        aplay "$SOUND_FILE" >/dev/null 2>&1 &
    elif command -v speaker-test >/dev/null 2>&1; then
        timeout 1 speaker-test -t sine -f 1000 -l 1 >/dev/null 2>&1 &
    elif command -v beep >/dev/null 2>&1; then
        beep -f 1000 -l 500 >/dev/null 2>&1 &
    else
        # ultima spiaggia: bell del terminale (utile solo se lanciato interattivamente)
        printf '\a'
    fi
}

for dep in curl jq bc; do
    command -v "$dep" >/dev/null 2>&1 || {
        echo "Dipendenza mancante: $dep. Installa con: sudo apt install $dep" >&2
        exit 1
    }
done

log "Avvio pzem_monitor — url=${SERVER_URL}${ENDPOINT} soglia=${POWER_THRESHOLD}W intervallo=${POLL_INTERVAL}s"

last_alarm=0

# ── Loop principale ─────────────────────────────────────────────────────
while true; do
    response=$(curl -s -m 5 "${SERVER_URL}${ENDPOINT}")

    if [ -z "$response" ]; then
        log "ERRORE: nessuna risposta dal server (server offline?)"
        sleep "$POLL_INTERVAL"
        continue
    fi

    ok=$(echo "$response" | jq -r '.ok // false' 2>/dev/null)

    if [ "$ok" != "true" ]; then
        log "AVVISO: sensore non disponibile (risposta server: ok=false)"
        sleep "$POLL_INTERVAL"
        continue
    fi

    power=$(echo "$response" | jq -r '.data.power // empty' 2>/dev/null)

    if [ -z "$power" ]; then
        log "ERRORE: campo 'power' assente nella risposta"
        sleep "$POLL_INTERVAL"
        continue
    fi

    over=$(echo "$power > $POWER_THRESHOLD" | bc -l 2>/dev/null)

    if [ "$over" = "1" ]; then
        now=$(date +%s)
        if (( now - last_alarm >= ALARM_COOLDOWN )); then
            log "*** ALLARME *** potenza ${power}W > soglia ${POWER_THRESHOLD}W"
            play_alarm
            last_alarm=$now
        fi
    fi

    sleep "$POLL_INTERVAL"
done
