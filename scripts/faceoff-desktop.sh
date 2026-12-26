#!/usr/bin/env bash
# Desktop launcher for FaceOff (used by the app-menu entry).
#   faceoff-desktop.sh [profile]          start the UI if needed, open it in the browser
#   faceoff-desktop.sh --stop [profile]   stop the UI started from here
# Logs go to ${XDG_STATE_HOME:-~/.local/state}/faceoff/faceoff.log.
set -uo pipefail

stop=0
if [[ "${1:-}" == --stop ]]; then stop=1; shift; fi
profile="${1:-b580}"

repo="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
state="${XDG_STATE_HOME:-$HOME/.local/state}/faceoff"
mkdir -p "$state"
log="$state/faceoff.log"
pidfile="$state/faceoff.pid"
urlfile="$state/faceoff.url"
icon="$repo/assets/faceoff-icon.svg"

notify() { command -v notify-send >/dev/null && notify-send -a FaceOff -i "$icon" "FaceOff" "$1"; }
alive() { [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; }
responds() { curl -fs -o /dev/null --max-time 2 "$1"; }

if (( stop )); then
  if alive; then
    pid="$(cat "$pidfile")"
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
    for _ in $(seq 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null
    rm -f "$pidfile" "$urlfile"
    notify "Stopped."
  else
    rm -f "$pidfile" "$urlfile"
    notify "FaceOff is not running."
  fi
  exit 0
fi

# Already running: just bring the page up again.
if alive && [[ -f "$urlfile" ]] && responds "$(cat "$urlfile")"; then
  xdg-open "$(cat "$urlfile")" >/dev/null 2>&1 &
  exit 0
fi

# Started some other way (e.g. run-hardware.sh --ui in a terminal): reuse it.
if responds "http://127.0.0.1:7860" && curl -fs --max-time 2 "http://127.0.0.1:7860" | grep -qi faceoff; then
  xdg-open "http://127.0.0.1:7860" >/dev/null 2>&1 &
  exit 0
fi

notify "Starting… the page opens when the models are ready."
: > "$log"
# setsid: own process group, so --stop can end FaceOff and its ffmpeg children.
setsid "$repo/scripts/run-hardware.sh" "$profile" --ui >>"$log" 2>&1 < /dev/null &
echo $! > "$pidfile"

url=""
for _ in $(seq 300); do                       # up to 5 minutes for first start
  if ! alive; then
    rm -f "$pidfile"
    notify "FaceOff failed to start. See $log"
    command -v zenity >/dev/null && zenity --text-info --title="FaceOff failed to start" \
      --filename="$log" --width=900 --height=600 >/dev/null 2>&1
    exit 1
  fi
  # Gradio prints the URL it bound to (it moves to another port if 7860 is busy).
  port="$(grep -aoE 'Running on local URL: +https?://[^ ]+:[0-9]+' "$log" | tail -1 | grep -oE '[0-9]+$')"
  if [[ -n "$port" ]] && responds "http://127.0.0.1:$port"; then
    url="http://127.0.0.1:$port"
    break
  fi
  sleep 1
done

if [[ -z "$url" ]]; then
  notify "FaceOff is still starting after 5 minutes. See $log"
  exit 1
fi
echo "$url" > "$urlfile"
xdg-open "$url" >/dev/null 2>&1 &
