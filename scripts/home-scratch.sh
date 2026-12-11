# Source before launching tools that create temporary files.
if [[ ! -v HOME ]]; then export HOME=~; fi
scratch_home=$(realpath -e -- "${HOME:?expected an account home}") || return 1
case "$scratch_home" in
    /tmp|/tmp/*|/var/tmp|/var/tmp/*) echo "Expected an account home outside system temporary storage" >&2; return 1 ;;
esac
export TMPDIR="$scratch_home/.btw-tmp"
unset scratch_home
mkdir -p -m 700 -- "$TMPDIR" || return 1
[[ ! -L "$TMPDIR" && -O "$TMPDIR" && $(stat -c %a "$TMPDIR") == 700 ]] || {
    echo "Expected a private scratch directory owned by this account at $TMPDIR" >&2
    return 1
}
export TMP="$TMPDIR" TEMP="$TMPDIR" TMUX_TMPDIR="$TMPDIR"
