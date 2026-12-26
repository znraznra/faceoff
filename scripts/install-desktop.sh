#!/usr/bin/env bash
# Add FaceOff to the app menu (and the desktop) on Linux.
#   scripts/install-desktop.sh [profile]      default profile: b580
#   scripts/install-desktop.sh --uninstall
set -euo pipefail

repo="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
icons="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
entry="faceoff.desktop"

if [[ "${1:-}" == --uninstall ]]; then
  rm -f "$apps/$entry" "$desktop_dir/$entry" "$icons/faceoff.svg"
  update-desktop-database "$apps" 2>/dev/null || true
  echo "FaceOff removed from the app menu and desktop."
  exit 0
fi

profile="${1:-b580}"
if [[ ! -x "$repo/.venv-$profile/bin/python" ]]; then
  echo "Run scripts/setup-hardware.sh $profile first." >&2
  exit 1
fi

chmod +x "$repo/scripts/faceoff-desktop.sh" "$repo/scripts/run-hardware.sh"
mkdir -p "$apps" "$icons"
cp "$repo/assets/faceoff-icon.svg" "$icons/faceoff.svg"

launcher="$repo/scripts/faceoff-desktop.sh"
cat > "$apps/$entry" <<EOF
[Desktop Entry]
Type=Application
Name=FaceOff
GenericName=Face Swap
Comment=Face swapping for images, GIFs and video
Exec="$launcher" $profile
Icon=faceoff
Terminal=false
Categories=AudioVideo;Video;
Keywords=face;swap;video;
StartupNotify=false
Actions=Stop;OpenLog;

[Desktop Action Stop]
Name=Stop FaceOff
Exec="$launcher" --stop $profile

[Desktop Action OpenLog]
Name=Open log
Exec=xdg-open "${XDG_STATE_HOME:-$HOME/.local/state}/faceoff/faceoff.log"
EOF
chmod +x "$apps/$entry"
desktop-file-validate "$apps/$entry" 2>/dev/null || true
update-desktop-database "$apps" 2>/dev/null || true
gtk-update-icon-cache -f -t "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" 2>/dev/null || true

if [[ -d "$desktop_dir" ]]; then
  cp "$apps/$entry" "$desktop_dir/$entry"
  chmod +x "$desktop_dir/$entry"
  # GNOME/Nautilus only runs desktop files marked trusted.
  gio set "$desktop_dir/$entry" metadata::trusted true 2>/dev/null || true
fi

echo "FaceOff added to the app menu${desktop_dir:+ and $desktop_dir}."
