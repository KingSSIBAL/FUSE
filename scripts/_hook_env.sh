# Shared environment and binary resolution helpers for FUSE git hooks.
# Sourced by scripts/pre-commit and scripts/pre-push.

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

_add_path_dir() {
    [ -n "$1" ] || return 0
    _dir="$1"
    if command -v cygpath >/dev/null 2>&1; then
        _dir="$(cygpath -u "$_dir" 2>/dev/null || printf '%s' "$_dir")"
    fi
    [ -d "$_dir" ] || return 0
    case ":$PATH:" in
        *":$_dir:"*) ;;
        *) PATH="$_dir:$PATH" ;;
    esac
}

_add_path_dir "$HOME/.local/bin"
_add_path_dir "$HOME/.cargo/bin"
[ -n "${LOCALAPPDATA:-}" ] && _add_path_dir "$LOCALAPPDATA/pnpm"
[ -n "${APPDATA:-}" ] && _add_path_dir "$APPDATA/npm"
export PATH

_resolve_bin() {
    for _cand in "$@"; do
        if _found="$(command -v "$_cand" 2>/dev/null)"; then
            printf '%s\n' "$_found"
            return 0
        fi
    done
    printf '%s\n' "$1"
}

_ensure_dist_stub() {
    [ ! -d apps/desktop/dist ] || return 0
    _ps_bin="$(_resolve_bin powershell.exe pwsh)"
    if command -v "$_ps_bin" >/dev/null 2>&1; then
        "$_ps_bin" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "$REPO_ROOT/scripts/swarm_worktree.ps1" -Slice rust -StubOnly
        return $?
    fi
    mkdir -p apps/desktop/dist
    printf '<!doctype html><title>FUSE</title>\n' > apps/desktop/dist/index.html
}
