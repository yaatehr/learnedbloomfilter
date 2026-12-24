#!/usr/bin/env bash
# Guard hooks for this repository: pre-commit, commit-msg and pre-push.
#
#   scripts/install_hooks.sh               install (or refresh) the hooks
#   scripts/install_hooks.sh --self-test   exercise the installed hooks
#
# The installer copies this file into the hooks directory and writes three
# small stubs that call the copy, so the installed hooks do not depend on
# which branch is checked out. Run it again after editing this file.
#
# Rules enforced (they apply only to commits that are not yet reachable from
# any refs/remotes/origin/* ref, so history that is already on the remote is
# never re-examined):
#
#   1. Path allowlist. A file that a commit adds or modifies must be a regular
#      file whose path is on the allowlist in path_allowed() below. Deletions
#      are always accepted. A pure rename (100% similarity) into legacy/ is
#      accepted whatever the file is.
#   2. Remote check (pre-push). The push URL, reduced to its last two path
#      components, lower-cased, without a trailing "/" or ".git", must equal
#      ALLOWED_REPO exactly. Scheme and host are ignored.
#   3. Branch restriction (pre-push). The only remote ref that may be updated
#      is ALLOWED_REF, and it may not be deleted.
#   4. Extra checks. Every executable file found in the directories
#      pre-commit.d/, commit-msg.d/ and pre-push.d/ next to the hooks is run
#      with the arguments (and, for pre-push, the standard input) of the hook;
#      a non-zero exit status rejects the operation. If the git config key
#      lbfguard.requireextra is true, a hook whose directory holds no
#      executable fails.
#
# No rule has an exemption for any file, this one included.

set -euo pipefail
export LC_ALL=C

ALLOWED_REPO="yaatehr/learnedbloomfilter"
ALLOWED_REF="refs/heads/claude/optimistic-ramanujan-j8fol7"
MARK="lbf-guard-hook-v1"
GUARD_NAME="lbf-guard.sh"
ZERO40="0000000000000000000000000000000000000000"
TAG="lbf-guard"

say()  { printf '%s: %s\n' "$TAG" "$*" >&2; }
die()  { say "$*"; exit 1; }

# ----------------------------------------------------------------------------
# Rule 1: path allowlist
# ----------------------------------------------------------------------------

# One path component: letters, digits, "_", "." and "-", not starting with "-".
SEG='[A-Za-z0-9_.][A-Za-z0-9_.-]*'

path_allowed() {
    local p=$1
    [[ $p =~ ^(lbf|tests)/(${SEG}/)*${SEG}\.py$ ]] && return 0
    [[ $p =~ ^scripts/${SEG}\.(py|sh)$ ]] && return 0
    [[ $p =~ ^configs/(smoke|canary)\.json$ ]] && return 0
    [[ $p =~ ^cpp/(${SEG}/)*${SEG}\.(cpp|h|hpp)$ ]] && return 0
    [[ $p =~ ^cpp/(${SEG}/)*CMakeLists\.txt$ ]] && return 0
    [[ $p =~ ^(pyproject\.toml|requirements\.lock|\.gitignore|README\.md|THIRD_PARTY_NOTICES\.md)$ ]] && return 0
    [[ $p =~ ^(data|legacy)/README\.md$ ]] && return 0
    return 1
}

mode_allowed() {
    [[ $1 == 100644 || $1 == 100755 ]]
}

# Reads `git diff --raw -z -M100% --no-abbrev` records on stdin.
# $1 is a label used in messages. Returns 1 if any record is rejected.
check_raw_records() {
    local label=$1 meta src dst status newmode bad=0
    local -a f
    while IFS= read -r -d '' meta; do
        # meta is ":<oldmode> <newmode> <oldsha> <newsha> <status>"
        read -r -a f <<<"$meta"
        if [[ ${#f[@]} -ne 5 || ${f[0]} != :* ]]; then
            say "$label: cannot parse diff record '$meta'"
            return 1
        fi
        newmode=${f[1]}
        status=${f[4]}
        IFS= read -r -d '' src || { say "$label: truncated diff record"; return 1; }
        dst=$src
        case $status in
            R*|C*) IFS= read -r -d '' dst || { say "$label: truncated diff record"; return 1; } ;;
        esac
        case $status in
            D) continue ;;
            R100) [[ $dst == legacy/* ]] && continue ;;
        esac
        if ! mode_allowed "$newmode"; then
            say "$label: rejected '$dst': not a regular file (mode $newmode)"
            bad=1
            continue
        fi
        if ! path_allowed "$dst"; then
            say "$label: rejected '$dst': path is not on the allowlist"
            bad=1
        fi
    done
    return $bad
}

# Checks one commit object against rule 1.
check_commit_paths() {
    local c=$1 short nparents path mode bad=0
    short=$(git rev-parse --short "$c")
    nparents=$(git rev-list --no-walk --parents "$c" | awk '{print NF-1}')
    if [[ $nparents -le 1 ]]; then
        git diff-tree --root -r --raw -z -M100% --no-abbrev --no-commit-id "$c" \
            | check_raw_records "commit $short" || bad=1
    else
        # Merge: examine the paths whose content differs from every parent.
        # Content taken unchanged from a parent is either already on the
        # remote or belongs to another outgoing commit, which is checked
        # on its own.
        while IFS= read -r -d '' path; do
            mode=$(git ls-tree "$c" -- "$path" | awk 'NR==1{print $1}')
            [[ -z $mode ]] && continue    # deleted by the merge
            if ! mode_allowed "$mode"; then
                say "commit $short: rejected '$path': not a regular file (mode $mode)"
                bad=1
            elif ! path_allowed "$path"; then
                say "commit $short: rejected '$path': path is not on the allowlist"
                bad=1
            fi
        done < <(git diff-tree -c -r --name-only -z --no-commit-id "$c")
    fi
    return $bad
}

# ----------------------------------------------------------------------------
# Rule 2: remote check
# ----------------------------------------------------------------------------

# Prints the normalised "owner/repo" of a push URL, or nothing.
normalise_repo() {
    local u=$1 prev=""
    u=$(printf '%s' "$u" | tr '[:upper:]' '[:lower:]')
    u=${u%%\?*}
    u=${u%%#*}
    while [[ $u != "$prev" ]]; do
        prev=$u
        u=${u%/}
        u=${u%.git}
    done
    u=${u//:/\/}                       # scp-like "host:owner/repo"
    if [[ $u =~ ([^/]+)/([^/]+)$ ]]; then
        printf '%s/%s' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
    fi
}

# ----------------------------------------------------------------------------
# Rule 4: extra checks
# ----------------------------------------------------------------------------

hooks_dir() {
    local d
    d=$(git rev-parse --git-path hooks)
    (cd "$d" && pwd)
}

# run_extra <hook name> <stdin file or ""> [hook args...]
run_extra() {
    local name=$1 input=$2 dir f n=0 bad=0
    shift 2
    dir="$(hooks_dir)/$name.d"
    if [[ -d $dir ]]; then
        for f in "$dir"/*; do
            [[ -f $f && -x $f ]] || continue
            n=$((n + 1))
            if [[ -n $input ]]; then
                "$f" "$@" <"$input" || { say "$name: extra check '$(basename "$f")' failed"; bad=1; }
            else
                "$f" "$@" </dev/null || { say "$name: extra check '$(basename "$f")' failed"; bad=1; }
            fi
        done
    fi
    if [[ $n -eq 0 && $(git config --bool --get lbfguard.requireextra 2>/dev/null || true) == true ]]; then
        say "$name: lbfguard.requireextra is set but $name.d holds no executable"
        bad=1
    fi
    return $bad
}

# ----------------------------------------------------------------------------
# Hooks
# ----------------------------------------------------------------------------

hook_pre_commit() {
    local bad=0
    git diff --cached --raw -z -M100% --no-abbrev | check_raw_records "pre-commit" || bad=1
    run_extra pre-commit "" "$@" || bad=1
    [[ $bad -eq 0 ]] || die "pre-commit: commit rejected"
}

hook_commit_msg() {
    local bad=0
    [[ $# -ge 1 && -f $1 ]] || die "commit-msg: no message file"
    run_extra commit-msg "" "$@" || bad=1
    [[ $bad -eq 0 ]] || die "commit-msg: commit rejected"
}

hook_pre_push() {
    local remote=${1:-} url=${2:-} bad=0 repo input
    local local_ref local_sha remote_ref remote_sha c
    input=$(mktemp)
    # shellcheck disable=SC2064
    trap "rm -f '$input'" EXIT
    cat >"$input"

    repo=$(normalise_repo "$url")
    if [[ $repo != "$ALLOWED_REPO" ]]; then
        say "pre-push: rejected remote '$url': repository '${repo:-?}' is not '$ALLOWED_REPO'"
        bad=1
    fi

    while read -r local_ref local_sha remote_ref remote_sha; do
        [[ -z ${local_ref:-} ]] && continue
        if [[ $remote_ref != "$ALLOWED_REF" ]]; then
            say "pre-push: rejected remote ref '$remote_ref': only '$ALLOWED_REF' may be updated"
            bad=1
            continue
        fi
        if [[ $local_sha =~ ^0+$ ]]; then
            say "pre-push: rejected deletion of '$remote_ref'"
            bad=1
            continue
        fi
        if ! git cat-file -e "${local_sha}^{commit}" 2>/dev/null; then
            say "pre-push: '$local_sha' is not a commit"
            bad=1
            continue
        fi
        while read -r c; do
            [[ -z $c ]] && continue
            check_commit_paths "$c" || bad=1
        done < <(git rev-list "$local_sha" --not --remotes=origin)
    done <"$input"

    run_extra pre-push "$input" "$@" || bad=1
    [[ $bad -eq 0 ]] || die "pre-push: push rejected"
}

# ----------------------------------------------------------------------------
# Installer
# ----------------------------------------------------------------------------

install() {
    local force=${1:-} top dir self name stub
    top=$(git rev-parse --show-toplevel)
    self="$top/scripts/install_hooks.sh"
    [[ -f $self ]] || die "install: $self not found"
    dir=$(git rev-parse --git-path hooks)
    mkdir -p "$dir"
    dir=$(cd "$dir" && pwd)
    for name in pre-commit commit-msg pre-push; do
        stub="$dir/$name"
        if [[ -e $stub ]] && ! grep -q "$MARK" "$stub" && [[ $force != --force ]]; then
            die "install: $stub exists and was not written by this installer (use --force to replace it)"
        fi
    done
    cp "$self" "$dir/$GUARD_NAME"
    chmod 755 "$dir/$GUARD_NAME"
    for name in pre-commit commit-msg pre-push; do
        mkdir -p "$dir/$name.d"
        cat >"$dir/$name" <<EOF
#!/usr/bin/env bash
# $MARK (written by scripts/install_hooks.sh; do not edit)
exec "\$(dirname "\$0")/$GUARD_NAME" --hook $name "\$@"
EOF
        chmod 755 "$dir/$name"
    done
    echo "installed pre-commit, commit-msg and pre-push hooks in $dir"
}

# ----------------------------------------------------------------------------
# Self-test (never commits, never pushes, never changes the index or a ref)
# ----------------------------------------------------------------------------

ST_FAIL=0
st_ok()   { printf '  ok    %s\n' "$*"; }
st_fail() { printf '  FAIL  %s\n' "$*"; ST_FAIL=1; }

# expect_reject <description> <needle> <command...>: the command must fail and
# its output must contain the needle.
expect_reject() {
    local desc=$1 needle=$2 out rc=0
    shift 2
    out=$("$@" 2>&1) || rc=$?
    if [[ $rc -eq 0 ]]; then
        st_fail "$desc (accepted, expected rejection)"
    elif [[ $out != *"$needle"* ]]; then
        st_fail "$desc (failed, but not with '$needle'): $out"
    else
        st_ok "$desc"
    fi
}

expect_accept() {
    local desc=$1 out rc=0
    shift
    out=$("$@" 2>&1) || rc=$?
    if [[ $rc -ne 0 ]]; then
        st_fail "$desc (rejected, expected acceptance): $out"
    else
        st_ok "$desc"
    fi
}

feed_pre_push() {   # <url> <local sha> <remote ref> [<local ref>]
    printf '%s %s %s %s\n' "${4:-refs/heads/selftest}" "$2" "$3" "$ZERO40" \
        | "$ST_HOOKS/pre-push" origin "$1"
}

feed_pre_push_delete() {
    printf '(delete) %s %s %s\n' "$ZERO40" "$ALLOWED_REF" "$1" \
        | "$ST_HOOKS/pre-push" origin "https://example.invalid/$ALLOWED_REPO"
}

# Builds a dangling commit on top of HEAD that adds one file; prints its id.
# Uses a private index file, so the real index is not touched.
dangling_commit() {   # <path> <content>
    local path=$1 content=$2 blob tree idx
    idx="$ST_TMP/idx.$RANDOM"
    blob=$(printf '%s\n' "$content" | git hash-object -w --stdin)
    GIT_INDEX_FILE=$idx git read-tree HEAD
    GIT_INDEX_FILE=$idx git update-index --add --cacheinfo "100644,$blob,$path"
    tree=$(GIT_INDEX_FILE=$idx git write-tree)
    rm -f "$idx"
    git -c user.name=selftest -c user.email=selftest@example.invalid \
        commit-tree "$tree" -p HEAD -m "self-test commit" </dev/null
}

self_test() {
    local top p d url_ok pub_sha c idx
    top=$(git rev-parse --show-toplevel)
    cd "$top"
    ST_HOOKS=$(hooks_dir)
    ST_TMP=$(mktemp -d)
    local -a planted=("x.csv" "runs/a.json" "scripts/n.ipynb" "lbf/p.png" "tests/guard_selftest_ok.py")
    local -a made_dirs=()

    for p in pre-commit commit-msg pre-push; do
        [[ -x $ST_HOOKS/$p ]] && grep -q "$MARK" "$ST_HOOKS/$p" \
            || die "self-test: hook '$p' is not installed; run scripts/install_hooks.sh first"
    done
    cmp -s "$top/scripts/install_hooks.sh" "$ST_HOOKS/$GUARD_NAME" \
        || die "self-test: installed hooks differ from scripts/install_hooks.sh; run the installer again"
    for p in "${planted[@]}"; do
        [[ ! -e $p ]] || die "self-test: '$p' exists; remove it first"
        [[ -z $(git ls-files -- "$p") ]] || die "self-test: '$p' is tracked; cannot plant it"
    done

    st_cleanup() {
        local q r
        for q in "${planted[@]}"; do rm -f -- "$top/$q"; done
        for r in "${made_dirs[@]:-}"; do [[ -n $r ]] && rmdir -- "$top/$r" 2>/dev/null || true; done
        rm -rf -- "$ST_TMP"
    }
    trap st_cleanup EXIT

    echo "pre-commit (path allowlist), on a copy of the index:"
    idx="$ST_TMP/index"
    if [[ -f $(git rev-parse --git-path index) ]]; then
        cp "$(git rev-parse --git-path index)" "$idx"
    fi
    expect_accept "index as it stands passes" env GIT_INDEX_FILE="$idx" "$ST_HOOKS/pre-commit"
    for p in "${planted[@]}"; do
        d=$(dirname "$p")
        if [[ $d != . && ! -d $d ]]; then mkdir -p "$d"; made_dirs+=("$d"); fi
        case $p in
            *.png) printf '\x89PNG\r\n\x1a\n' >"$p" ;;
            *)     printf 'x = 1\n' >"$p" ;;
        esac
        GIT_INDEX_FILE=$idx git add -f -- "$p"
        if [[ $p == tests/guard_selftest_ok.py ]]; then
            expect_accept "staged '$p' is accepted" env GIT_INDEX_FILE="$idx" "$ST_HOOKS/pre-commit"
        else
            expect_reject "staged '$p' is rejected" "rejected '$p'" env GIT_INDEX_FILE="$idx" "$ST_HOOKS/pre-commit"
        fi
        GIT_INDEX_FILE=$idx git rm -q --cached -f -- "$p"
        rm -f -- "$p"
    done
    ln -s /dev/null tests/guard_selftest_ok.py
    GIT_INDEX_FILE=$idx git add -f -- tests/guard_selftest_ok.py
    expect_reject "staged symlink at an allowed path is rejected" "not a regular file" \
        env GIT_INDEX_FILE="$idx" "$ST_HOOKS/pre-commit"
    GIT_INDEX_FILE=$idx git rm -q --cached -f -- tests/guard_selftest_ok.py
    rm -f -- tests/guard_selftest_ok.py

    echo "pre-push (remote and branch), fed ref lines directly:"
    url_ok="https://example.invalid/$ALLOWED_REPO"
    pub_sha=$(git for-each-ref --count=1 --format='%(objectname)' refs/remotes/origin)
    [[ -n $pub_sha ]] || die "self-test: no refs/remotes/origin/* ref found"
    expect_accept "commit already on the remote, right repository and branch" \
        feed_pre_push "$url_ok" "$pub_sha" "$ALLOWED_REF"
    expect_accept "URL with .git and trailing slash" \
        feed_pre_push "$url_ok.git/" "$pub_sha" "$ALLOWED_REF"
    expect_accept "scp-like URL" \
        feed_pre_push "git@example.invalid:$ALLOWED_REPO.git" "$pub_sha" "$ALLOWED_REF"
    expect_accept "URL behind a proxy prefix, mixed case" \
        feed_pre_push "http://user@127.0.0.1:8080/git/$(printf '%s' "$ALLOWED_REPO" | tr '[:lower:]' '[:upper:]')" "$pub_sha" "$ALLOWED_REF"
    expect_reject "another owner/repo" "rejected remote" \
        feed_pre_push "https://example.invalid/someone/else" "$pub_sha" "$ALLOWED_REF"
    expect_reject "repository whose name only starts with the allowed name" "rejected remote" \
        feed_pre_push "$url_ok-other" "$pub_sha" "$ALLOWED_REF"
    expect_reject "same repository name under another owner" "rejected remote" \
        feed_pre_push "https://example.invalid/x${ALLOWED_REPO}" "$pub_sha" "$ALLOWED_REF"
    expect_reject "another branch" "rejected remote ref" \
        feed_pre_push "$url_ok" "$pub_sha" "refs/heads/master"
    expect_reject "branch whose name only starts with the allowed name" "rejected remote ref" \
        feed_pre_push "$url_ok" "$pub_sha" "${ALLOWED_REF}x"
    expect_reject "a tag" "rejected remote ref" \
        feed_pre_push "$url_ok" "$pub_sha" "refs/tags/v1"
    expect_reject "deletion of the allowed branch" "rejected deletion" \
        feed_pre_push_delete "$ZERO40"

    echo "pre-push (path allowlist on outgoing commits):"
    c=$(dangling_commit "tests/guard_selftest_ok.py" "x = 1")
    expect_accept "outgoing commit adding an allowed path" feed_pre_push "$url_ok" "$c" "$ALLOWED_REF"
    c=$(dangling_commit "x.csv" "a,b")
    expect_reject "outgoing commit adding x.csv" "rejected 'x.csv'" feed_pre_push "$url_ok" "$c" "$ALLOWED_REF"
    c=$(dangling_commit "runs/a.json" "{}")
    expect_reject "outgoing commit adding runs/a.json" "rejected 'runs/a.json'" feed_pre_push "$url_ok" "$c" "$ALLOWED_REF"

    echo "pre-push through 'git push --dry-run' to local scratch repositories:"
    mkdir -p "$ST_TMP/$ALLOWED_REPO.git" "$ST_TMP/someone/else.git"
    git init -q --bare "$ST_TMP/$ALLOWED_REPO.git"
    git init -q --bare "$ST_TMP/someone/else.git"
    expect_accept "dry run, right repository and branch" \
        git -c push.negotiate=false push --dry-run "$ST_TMP/$ALLOWED_REPO.git" "$pub_sha:$ALLOWED_REF"
    expect_reject "dry run, another owner/repo" "rejected remote" \
        git -c push.negotiate=false push --dry-run "$ST_TMP/someone/else.git" "$pub_sha:$ALLOWED_REF"
    expect_reject "dry run, another branch" "rejected remote ref" \
        git -c push.negotiate=false push --dry-run "$ST_TMP/$ALLOWED_REPO.git" "$pub_sha:refs/heads/other"
    [[ -z $(git --git-dir="$ST_TMP/$ALLOWED_REPO.git" for-each-ref) ]] \
        && st_ok "dry runs wrote nothing" || st_fail "a dry run wrote a ref"

    st_cleanup
    trap - EXIT
    if [[ $ST_FAIL -eq 0 ]]; then
        echo "self-test passed"
    else
        echo "self-test FAILED"
        exit 1
    fi
}

# ----------------------------------------------------------------------------

case ${1:-} in
    --hook)
        name=${2:-}
        shift 2 || die "usage: --hook <name> [args]"
        case $name in
            pre-commit) hook_pre_commit "$@" ;;
            commit-msg) hook_commit_msg "$@" ;;
            pre-push)   hook_pre_push "$@" ;;
            *) die "unknown hook '$name'" ;;
        esac
        ;;
    --self-test) self_test ;;
    ""|--force)  install "${1:-}" ;;
    *) die "usage: scripts/install_hooks.sh [--force | --self-test]" ;;
esac
