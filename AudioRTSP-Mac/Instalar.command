#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'printf "\nPrima Enter para fechar."; read -r _' EXIT
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "Este instalador destina-se a Macs Apple Silicon (M1 ou posterior)."; exit 1
fi
if ! xcrun --find swiftc >/dev/null 2>&1; then
  echo "Instale as ferramentas Apple na janela que vai abrir e volte a executar este instalador."
  xcode-select --install || true
  exit 1
fi
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v brew >/dev/null; then
  echo "Instale primeiro o Homebrew através de https://brew.sh e volte a executar este ficheiro."
  open https://brew.sh
  exit 1
fi
brew install ffmpeg mediamtx
DEST="$HOME/Applications/AudioRTSP.app"
mkdir -p "$DEST/Contents/MacOS"
cp Info.plist "$DEST/Contents/Info.plist"
xcrun swiftc -swift-version 5 -O -target arm64-apple-macosx13.0 -framework AppKit -framework AVFoundation -framework CryptoKit AudioRTSP.swift -o "$DEST/Contents/MacOS/AudioRTSP"
codesign --force --sign - "$DEST"
echo "Instalação concluída: $DEST"
open "$DEST"
