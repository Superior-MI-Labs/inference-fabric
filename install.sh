#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME="InferenceFabric"
DEFAULT_ROOT="${HOME}/Projects/${PROJECT_NAME}"
TARGET="${FABRIC_INSTALL_ROOT:-$DEFAULT_ROOT}"
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

log() { printf '[fabric-install] %s\n' "$*"; }
fail() { printf '[fabric-install] ERROR: %s\n' "$*" >&2; exit 1; }

command -v "$PYTHON_BIN" >/dev/null 2>&1 || fail "python3 is required"
command -v git >/dev/null 2>&1 || fail "git is required"
command -v tar >/dev/null 2>&1 || fail "tar is required"

"$PYTHON_BIN" - <<'PY' || fail "Python 3.11+ is required"
import sys
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY

mkdir -p "$(dirname "$TARGET")"

# Extracted/bundled releases cleanly replace the source tree. User state is external.
if [[ "$SOURCE" != "$TARGET" ]]; then
  if [[ -d "$TARGET/.git" ]]; then
    fail "target is a Git checkout; run $TARGET/install.sh from inside that checkout"
  fi

  STAGE="$(dirname "$TARGET")/.${PROJECT_NAME}.stage.$$"
  OLD="$(dirname "$TARGET")/.${PROJECT_NAME}.old.$$"
  rm -rf "$STAGE" "$OLD"
  mkdir -p "$STAGE"

  log "staging source"
  (
    cd "$SOURCE"
    tar \
      --exclude='./.venv' \
      --exclude='./.git' \
      --exclude='./__pycache__' \
      --exclude='./.pytest_cache' \
      -cf - .
  ) | (cd "$STAGE" && tar -xf -)

  if [[ -e "$TARGET" ]]; then
    mv "$TARGET" "$OLD"
  fi
  mv "$STAGE" "$TARGET"

  # Preserve the existing virtual environment across bundled clean-replacement
  # updates. Mutable Fabric state already lives outside the source tree.
  if [[ -d "$OLD/.venv" && ! -e "$TARGET/.venv" ]]; then
    mv "$OLD/.venv" "$TARGET/.venv"
  fi
  rm -rf "$OLD"
  SOURCE="$TARGET"
fi

cd "$TARGET"

# Git updates never destroy tracked local work.
if [[ -d .git ]]; then
  if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    fail "tracked local changes detected; refusing automatic update"
  fi
  if git remote get-url origin >/dev/null 2>&1; then
    log "checking Git repository for fast-forward updates"
    git fetch --prune origin
    BRANCH="$(git branch --show-current)"
    if [[ -n "$BRANCH" ]] && git show-ref --verify --quiet "refs/remotes/origin/$BRANCH"; then
      git merge --ff-only "origin/$BRANCH"
    fi
  fi
fi

if [[ ! -d .venv ]]; then
  log "creating virtual environment"
  "$PYTHON_BIN" -m venv .venv
fi

# Core Turn 17 still has no third-party runtime dependencies. Keep the venv
# isolated and point it at the checked-out source with a .pth file.
SITE_PACKAGES="$($TARGET/.venv/bin/python - <<'PY'
import sysconfig
print(sysconfig.get_paths()["purelib"])
PY
)"
printf '%s\n' "$TARGET/src" > "$SITE_PACKAGES/inference_fabric.pth"

chmod +x install.sh fabric

log "running tests"
.venv/bin/python -m unittest discover -s tests -v

log "running doctor"
./fabric doctor

printf '\nInference Fabric installed at:\n  %s\n\n' "$TARGET"
printf 'Start with:\n  %s/fabric status\n' "$TARGET"
