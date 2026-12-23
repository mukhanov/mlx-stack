#!/bin/bash
# MLX Stack — one command for an Apple Silicon Mac.
#
#   curl -fsSL https://github.com/mukhanov/mlx-stack/releases/latest/download/install.sh | sh
#
# Each release carries this script next to its zip; the copy in the repository
# is the source.
#
# Puts MLX Stack.app on this Mac — through Homebrew when it is installed,
# otherwise from the release zip, its SHA-256 checked — and opens it. On its
# first launch the app downloads a model that fits this Mac's memory, loads
# it and points your coding agents at it. Their configurations are backed up
# first; Tools in the app lists them and rolls the change back.
#
#   … | sh -s -- <org/model>   this model instead of the recommended one
#   … | sh -s -- --no-setup    install only: nothing is downloaded or changed
#   … | sh -s -- --no-open     leave the app closed
#   … | sh -s -- --dest <dir>  install into this folder instead of /Applications
set -euo pipefail

REPO=mukhanov/mlx-stack
APP="MLX Stack.app"
DEST=/Applications
MODEL=
SETUP=1
OPEN=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

say() { printf '  %s\n' "$*"; }
die() { printf '\nMLX Stack: %s\n' "$*" >&2; exit 1; }

# GitHub's download hosts now and then stall instead of refusing: give a
# stalled transfer up, and let curl try again.
fetch() { curl -fsSL --retry 3 --connect-timeout 20 --max-time 900 \
    --speed-limit 1024 --speed-time 30 -o "$1" "$2"; }

usage() {
  cat <<'EOF'
MLX Stack installer

  install.sh [options] [org/model]

Options:
  <org/model>    set the Mac up with this model instead of the recommended one
  --no-setup     install only: the first launch downloads and changes nothing
  --no-open      leave the app closed
  --dest <dir>   install into this folder instead of /Applications
  -h, --help     this text
EOF
}

while [ $# -gt 0 ]; do
  case $1 in
    --no-setup) SETUP=0 ;;
    --no-open) OPEN=0 ;;
    --dest) [ $# -ge 2 ] || die "--dest needs a folder"; DEST=${2%/}; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option $1 — see --help" ;;
    *) [ -z "$MODEL" ] || die "one model at a time, not $MODEL and $1"; MODEL=$1 ;;
  esac
  shift
done

[ "$(uname -s)" = Darwin ] || die "MLX Stack runs on macOS."
[ "$(uname -m)" = arm64 ] || die "MLX Stack needs Apple Silicon; this Mac has $(uname -m)."
macos=$(sw_vers -productVersion)
[ "${macos%%.*}" -ge 14 ] || die "MLX Stack needs macOS 14 or later; this Mac has $macos."
if [ -n "$MODEL" ]; then
  [[ $MODEL =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
    || die "\"$MODEL\" is not a model repository — expected org/model"
fi
if [ "$DEST" = /Applications ] && [ ! -w /Applications ]; then
  DEST="$HOME/Applications"
  say "/Applications is not writable — installing into $DEST instead."
fi

installed_version() {
  [ -f "$DEST/$APP/Contents/Info.plist" ] || return 0
  /usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' \
    "$DEST/$APP/Contents/Info.plist" 2>/dev/null || true
}

# A running copy keeps its old code in memory and its loaded model; replacing
# the bundle under it would leave the next Open showing the old version. An
# install that changes nothing leaves it alone.
quit_running() {
  # only the copy that is about to be replaced, by its full path
  running() { ps -axo command= | grep -F -- "$DEST/$APP/Contents/MacOS/MLXStack" | grep -qv grep; }
  running || return 0
  say "Quitting MLX Stack — a loaded model stops."
  osascript -e 'quit app "MLX Stack"' >/dev/null 2>&1 || true
  for _ in $(seq 1 40); do
    running || break
    sleep 0.5
  done
}

# The script ships with a release and the one-liner fetches it from the latest
# one: that release is the version to put on this Mac.
latest=$(curl -fsSL -o /dev/null -w '%{url_effective}' --retry 3 --connect-timeout 20 \
    --max-time 60 --speed-limit 1024 --speed-time 30 \
    "https://github.com/$REPO/releases/latest") \
  || die "could not ask GitHub for the latest release of $REPO"
VERSION=${latest##*/}; VERSION=${VERSION#v}
[[ $VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "could not read a release from $latest"
ARCHIVE="MLXStack-v$VERSION.zip"

say "Installing MLX Stack $VERSION"
installed=

install_from_zip() {
  local base="https://github.com/$REPO/releases/download/v$VERSION"
  quit_running
  say "Downloading $ARCHIVE"
  fetch "$tmp/$ARCHIVE" "$base/$ARCHIVE" || die "could not download $base/$ARCHIVE"
  fetch "$tmp/$ARCHIVE.sha256" "$base/$ARCHIVE.sha256" \
    || die "could not download the SHA-256 of $ARCHIVE"
  (cd "$tmp" && shasum -a 256 -c "$ARCHIVE.sha256" >/dev/null) \
    || die "$ARCHIVE does not match its SHA-256; nothing was installed"
  ditto -x -k "$tmp/$ARCHIVE" "$tmp/unpacked"
  [ -d "$tmp/unpacked/$APP" ] || die "$ARCHIVE does not contain $APP"
  mkdir -p "$DEST"
  if [ -d "$DEST/$APP" ]; then mv "$DEST/$APP" "$tmp/previous"; fi
  if ! mv "$tmp/unpacked/$APP" "$DEST/"; then
    [ -d "$tmp/previous" ] && mv "$tmp/previous" "$DEST/$APP"
    die "could not put $APP into $DEST; the previous copy is back"
  fi
  # The release is ad-hoc signed. Gatekeeper would hold it back; the
  # checksum has just been verified, so let it run, as the cask does.
  xattr -dr com.apple.quarantine "$DEST/$APP" 2>/dev/null || true
  codesign --verify --deep --strict "$DEST/$APP" \
    || die "the installed app does not match its own signature"
}

if [ "$DEST" != /Applications ]; then
  say "Installing from the release zip into $DEST."
elif ! command -v brew >/dev/null 2>&1; then
  say "Homebrew is not installed — using the release zip."
else
  # An older copy gets the new release, not an "already installed".
  verb=install
  [ -n "$(installed_version)" ] && [ "$(installed_version)" != "$VERSION" ] && verb=upgrade
  [ "$verb" = install ] || quit_running
  # The cask removes the quarantine itself, after Homebrew's own checksum check.
  if brew tap "$REPO" >"$tmp/brew.log" 2>&1 && brew trust "$REPO" >>"$tmp/brew.log" 2>&1 \
     && brew "$verb" --cask "$REPO/mlx-stack" >>"$tmp/brew.log" 2>&1; then
    installed=brew
  else
    say "Homebrew could not install it — using the release zip instead."
    sed 's/^/    /' "$tmp/brew.log" >&2
  fi
fi
if [ -z "$installed" ]; then
  install_from_zip
  installed=zip
fi

# The first launch reads ~/.mlx-stack/setup.json. A record that is already
# there is an earlier decision, and stays.
kept=0
if [ "$SETUP" = 0 ] || [ -n "$MODEL" ]; then
  if [ -e "$HOME/.mlx-stack/setup.json" ]; then
    say "Keeping the earlier first-run decision in ~/.mlx-stack/setup.json."
    kept=1
  else
    mkdir -p "$HOME/.mlx-stack"
    if [ "$SETUP" = 0 ]; then
      printf '{"outcome": "skipped", "reason": "install.sh --no-setup"}\n' \
        > "$HOME/.mlx-stack/setup.json"
    else
      printf '{"outcome": "requested", "model": "%s"}\n' "$MODEL" \
        > "$HOME/.mlx-stack/setup.json"
    fi
  fi
fi

if [ "$OPEN" = 1 ]; then
  open "$DEST/$APP" || die "installed in $DEST, but macOS would not open it"
fi

say "Installed with $installed in $DEST."
if [ "$OPEN" = 1 ]; then say "MLX Stack is opening."; else say "Open it from $DEST."; fi
if [ "$kept" = 1 ]; then
  say "First launch: as ~/.mlx-stack/setup.json says."
elif [ "$SETUP" = 0 ]; then
  say "First launch: nothing is downloaded and no configuration changes."
else
  if [ -n "$MODEL" ]; then
    say "First launch: the app downloads $MODEL, loads it, and backs up and"
  else
    say "First launch: the app downloads a model that fits this Mac, loads it, and backs up and"
  fi
  say "updates your coding agents' configurations — Tools in the app lists"
  say "them and rolls them back. Then, for example:  omp --model ollmlx/local"
fi
