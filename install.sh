#!/usr/bin/env bash
#
# PhysiClaw installer (macOS + Linux). Windows users: use install.ps1.
#
# Usage:
#   curl -fsSL https://physiclaw.ai/install.sh | bash
#
# Options (pass after `bash -s --`):
#   --version <v>   pin a physiclaw version (or set PHYSICLAW_VERSION)
#   --dry-run       print what would happen; make no changes
#   --help, -h      show help
#
# Environment:
#   PHYSICLAW_VERSION=0.0.3   pin a version
#   PHYSICLAW_DRY_RUN=1       same as --dry-run (handy with `curl | bash`)
#   PHYSICLAW_PYTHON=3.14     select Python (default: 3.12)
#   NO_COLOR=1                plain output
#
# Installs uv, Python, PhysiClaw and the vision model. Hardware setup is separate.

set -euo pipefail

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  B=$'\033[1m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; D=$'\033[2m'; N=$'\033[0m'
else
  B=''; G=''; Y=''; R=''; D=''; N=''
fi
info() { printf '%s%s→%s %s\n'   "$B" "$G" "$N" "$*"; }
warn() { printf '%s%s!%s %s\n'   "$B" "$Y" "$N" "$*" >&2; }
err()  { printf '%s%s✗%s %s\n'   "$B" "$R" "$N" "$*" >&2; }
die()  { err "$@"; exit 1; }

TMPFILES=()
cleanup() { local f; for f in "${TMPFILES[@]:-}"; do rm -f "$f" 2>/dev/null || true; done; }
trap cleanup EXIT

usage() {
  cat <<EOF
PhysiClaw installer (macOS + Linux)

Usage:
  curl -fsSL https://physiclaw.ai/install.sh | bash
  curl -fsSL ... | bash -s -- [options]

Options:
  --version <v>   pin a physiclaw version (or set PHYSICLAW_VERSION)
  --dry-run       print what would happen; make no changes
  --help, -h      show this help

Environment:
  PHYSICLAW_VERSION=<v>   pin a version
  PHYSICLAW_DRY_RUN=1     same as --dry-run
  PHYSICLAW_PYTHON=3.14   select Python (default: 3.12)
  NO_COLOR=1              plain output
EOF
}

VERSION="${PHYSICLAW_VERSION:-}"
INSTALL_PYTHON="${PHYSICLAW_PYTHON:-3.12}"
DRY_RUN=0
[[ "${PHYSICLAW_DRY_RUN:-}" == "1" ]] && DRY_RUN=1
# Reserve exit 2 for usage errors and exit 1 for installation failures.
usage_err() { err "$*"; usage >&2; exit 2; }
while (( $# > 0 )); do
  case "$1" in
    --version)
      [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || usage_err "--version requires a version"
      VERSION="$2"; shift 2 ;;
    --version=*)
      VERSION="${1#*=}"
      [[ -n "$VERSION" && "$VERSION" != -* ]] || usage_err "--version requires a version"
      shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *) usage_err "unknown option: $1" ;;
  esac
done
would() { printf '%s%s[dry-run]%s would %s\n' "$B" "$D" "$N" "$*"; }

case "$(uname -s)" in
  Darwin) PLATFORM=mac ;;
  Linux)  PLATFORM=linux ;;
  *) die "install.sh is for macOS and Linux. On Windows, use install.ps1 (iwr -useb <url>/install.ps1 | iex)." ;;
esac

# Pass package lists in apt, dnf, pacman order. Use dnf names for zypper and apt names
# for apk or unknown systems.
pkg_install_hint() {
  local apt="$1" dnf="$2" pacman="$3"
  if   command -v apt-get >/dev/null 2>&1; then echo "sudo apt install $apt"
  elif command -v dnf     >/dev/null 2>&1; then echo "sudo dnf install $dnf"
  elif command -v yum     >/dev/null 2>&1; then echo "sudo yum install $dnf"
  elif command -v pacman  >/dev/null 2>&1; then echo "sudo pacman -S $pacman"
  elif command -v zypper  >/dev/null 2>&1; then echo "sudo zypper install $dnf"
  elif command -v apk     >/dev/null 2>&1; then echo "sudo apk add $apt"
  else echo "sudo apt install $apt"
  fi
}

# Minimal Linux images may ship only one downloader.
fetch() {
  if   command -v curl >/dev/null 2>&1; then
    curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --retry-delay 1 --retry-connrefused -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --https-only --secure-protocol=TLSv1_2 --tries=3 --timeout=20 -O "$2" "$1"
  else
    die "need curl or wget to download the uv installer"
  fi
}

# uv drops its tool shims under ~/.local/bin.
export PATH="$HOME/.local/bin:$PATH"

# Only skills installation requires Git, so a missing executable is nonfatal.
if ! command -v git >/dev/null 2>&1; then
  if [[ "$PLATFORM" == mac ]]; then
    # Escalation: native CLT installer (ships git) → brew if already present
    # → docs warn.
    if ! xcode-select -p >/dev/null 2>&1; then
      if [[ $DRY_RUN == 1 ]]; then
        would "trigger the Xcode Command Line Tools installer (ships git)"
      else
        info "Triggering Xcode Command Line Tools installer (ships git)…"
        xcode-select --install >/dev/null 2>&1 || true
      fi
      warn "Click Install in the popup and wait ~5 min, then re-run this script."
      warn "Continuing — \`physiclaw skills install\` stays unavailable until CLT finishes."
    elif command -v brew >/dev/null 2>&1; then
      info "CLT present but git missing — installing via Homebrew…"
      if [[ $DRY_RUN == 1 ]]; then would "brew install git"; else brew install git >/dev/null; fi
    else
      warn "git not found. Run one of:"
      warn "    xcode-select --install    # macOS Command Line Tools (native)"
      warn "    brew install git          # if you install Homebrew first"
    fi
  else
    # Linux — instruct (no auto-sudo; the user opts into mutating the system).
    warn "git not found. Install it, then re-run:"
    warn "    $(pkg_install_hint git git git)"
    warn "Continuing — \`physiclaw skills install\` stays unavailable until git is on PATH."
  fi
fi

FRESH_UV=0
if ! command -v uv >/dev/null 2>&1; then
  info "Installing uv (Python + tool manager)…"
  if [[ $DRY_RUN == 1 ]]; then
    would "fetch https://astral.sh/uv/install.sh and run it"
  else
    tmp_uv="$(mktemp)"; TMPFILES+=("$tmp_uv")
    fetch https://astral.sh/uv/install.sh "$tmp_uv"
    sh "$tmp_uv"
  fi
  FRESH_UV=1
fi

# Only download Python when the selected interpreter isn't already cached.
if [[ $DRY_RUN == 1 ]]; then
  would "uv python install $INSTALL_PYTHON (if not cached)"
elif ! uv python find "$INSTALL_PYTHON" >/dev/null 2>&1; then
  info "Installing Python $INSTALL_PYTHON…"
  uv python install "$INSTALL_PYTHON" --quiet
fi

# Follow-up commands must use the same tool directory as uv's installation.
if [[ -n "${UV_TOOL_BIN_DIR:-}" ]]; then
  export PATH="$UV_TOOL_BIN_DIR:$PATH"
fi

SPEC_PLAIN="physiclaw${VERSION:+==$VERSION}"

# Refresh PyPI metadata on reinstall. Model conversion uses a separate uv environment.
info "Installing ${SPEC_PLAIN}…"
if [[ $DRY_RUN == 1 ]]; then
  would "uv tool install $SPEC_PLAIN --python $INSTALL_PYTHON --force --refresh"
else
  uv tool install "$SPEC_PLAIN" --python "$INSTALL_PYTHON" --force --refresh >/dev/null

  command -v physiclaw >/dev/null 2>&1 || {
    rc=$([[ "$PLATFORM" == mac ]] && echo "~/.zshrc" || echo "~/.bashrc")
    warn "physiclaw CLI not on PATH. Add this to $rc and open a new terminal:"
    warn "    export PATH=\"\$HOME/.local/bin:\$PATH\""
    die "Exiting."
  }
  info "Installed: $(physiclaw --version)"
fi

# OpenCV loads libGL and glib even without a GUI. Warn on minimal Linux installs and
# leave system package changes to the user.
if [[ "$PLATFORM" == linux ]] && ! ldconfig -p 2>/dev/null | grep -q 'libGL\.so\.1'; then
  warn "OpenCV needs system graphics libs that aren't installed. If you later"
  warn "see a 'libGL.so.1' import error, install them:"
  warn "    $(pkg_install_hint 'libgl1 libglib2.0-0' 'mesa-libGL glib2' 'libglvnd glib2')"
fi

info "Installing the vision model (one-time)…"
if [[ $DRY_RUN == 1 ]]; then
  would "physiclaw setup local-vision-model"
  printf '\n%s%s✓ Dry run complete.%s No changes made.\n' "$B" "$G" "$N"
  exit 0
fi
# A blocked model download can be retried independently after installation.
if ! physiclaw setup local-vision-model; then
  warn "Vision model not set up — the download or convert step failed (see above)."
  warn "physiclaw itself is installed. Re-run this once your machine can reach"
  warn "huggingface.co:"
  warn "    physiclaw setup local-vision-model"
fi

printf '\n%s%s✓ Done.%s Next steps:\n' "$B" "$G" "$N"
printf '    %sphysiclaw models key <provider>%s        add your LLM API key\n' "$B" "$N"
printf '    %sphysiclaw models use <provider/model>%s  pick the model the agent runs on\n' "$B" "$N"
printf '    %sphysiclaw doctor%s                       check your environment\n' "$B" "$N"
printf '    %sphysiclaw%s                              start the server — opens the hardware-setup wizard\n' "$B" "$N"
if [[ "$FRESH_UV" == "1" ]]; then
  printf '\n%s%s!%s Open a new terminal so uv is on PATH in your interactive shell.\n' \
    "$B" "$Y" "$N"
fi
