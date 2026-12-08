#!/bin/sh
set -eu

VERSION=${1:-0.2.2}
export MACOSX_DEPLOYMENT_TARGET=14.0
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
APP="$ROOT/build/MLX Stack.app"
BINARY="$APP/Contents/MacOS/MLXStack"
PLIST="$APP/Contents/Info.plist"
ZIP="$ROOT/releases/MLXStack-v$VERSION.zip"
CHECKSUM="$ZIP.sha256"
UV=${UV:-$(command -v uv 2>/dev/null || true)}
[ -n "$UV" ] || {
  echo "uv is required to build the standalone app" >&2
  exit 1
}

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/bin" "$ROOT/releases"
swiftc -O -parse-as-library -target "arm64-apple-macosx$MACOSX_DEPLOYMENT_TARGET" \
  "$ROOT/Sources/MLXStack.swift" \
  "$ROOT/Sources/ModelManager.swift" \
  "$ROOT/Sources/ToolsView.swift" \
  "$ROOT/Sources/MemoryBudget.swift" \
  "$ROOT/Sources/LoadActions.swift" \
  "$ROOT/Sources/StudioModel.swift" \
  "$ROOT/Sources/StudioView.swift" \
  -o "$BINARY" -framework SwiftUI -framework AppKit
MINOS=$(vtool -show-build "$BINARY" | awk '/minos/ { print $2; exit }')
[ "$MINOS" = "$MACOSX_DEPLOYMENT_TARGET" ] || {
  echo "expected macOS $MACOSX_DEPLOYMENT_TARGET minimum, got ${MINOS:-unknown}" >&2
  exit 1
}
cp "$ROOT/Resources/Info.plist" "$PLIST"
cp "$ROOT/Resources/MLX Stack.icns" "$APP/Contents/Resources/MLX Stack.icns"
rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' \
  "$ROOT/Backend/" "$APP/Contents/Resources/backend/"
cp "$UV" "$APP/Contents/Resources/bin/uv"
cp "$ROOT/Resources/uv-LICENSE-MIT" "$APP/Contents/Resources/bin/uv-LICENSE-MIT"
chmod 755 "$APP/Contents/Resources/bin/uv"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $VERSION" "$PLIST"
codesign --force --deep --sign - "$APP"
rm -f "$ZIP"
ditto -c -k --sequesterRsrc --keepParent "$APP" "$ZIP"
(
  cd "$ROOT/releases"
  shasum -a 256 "MLXStack-v$VERSION.zip" > "MLXStack-v$VERSION.zip.sha256"
)
printf '%s\n' "$ZIP" "$CHECKSUM"
