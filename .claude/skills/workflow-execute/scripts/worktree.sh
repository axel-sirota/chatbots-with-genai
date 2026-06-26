#!/usr/bin/env bash
# worktree.sh - per-video isolated worktree setup/teardown for /workflow-execute (the VIDEO model).
#
# This is the MedAssist course runner helper. One git worktree per VIDEO is the unit of isolation:
# the worktree itself is the only isolation a recorded video course needs (no backing services, no
# schema migrations, no marker files): an isolated checkout where the build agent runs /build-video,
# commits on its branch, and the master merges later. Each video's app + notebooks run standalone
# inside the worktree, so the
# shared, non-tracked bits are symlinked from the repo root (the venv, the keys, the corpus).
#
# WORKTREE PATH (must match the FROZEN runner): wave-execute.js computes the worktree as
# `${REPO}/wf/module_${MODULE}/video_${k}` and tells each build agent to `cd` there. So the worktree
# MUST live IN-REPO at <repo>/wf/module_<N>/video_<K> - NOT at a sibling <repo>-video_<K> dir. (The
# port plan's prose said "sibling"; the frozen wave-execute.js, which this pass may not edit, is
# authoritative and cd's agents into <repo>/wf/..., so we honor the runner. git worktree add
# registers that path as its own worktree, so its contents never pollute the parent repo's status.)
#
# Usage (TWO scopes):
#   MODULE scope (the build model: one worktree per MODULE, videos built SEQUENTIALLY inside it):
#     worktree.sh up   module_<N>            # create worktree + branch wf/module_<N> off main
#     worktree.sh down module_<N> [--force]  # GUARDED remove (refuses to lose unmerged work)
#     worktree.sh path module_<N>            # print the module worktree path
#   VIDEO scope (legacy per-video isolation, kept for back-compat):
#     worktree.sh up   video_<K> module_<N> [--ui]   # create worktree + branch wf/module_<N>/video_<K>
#     worktree.sh down video_<K> [--force]           # GUARDED remove
#     worktree.sh path video_<K> [module_<N>]        # print the worktree path
#
# branch       : wf/module_<N>            (module scope)  |  wf/module_<N>/video_<K> (video scope)
# worktree dir : <repo>/wf/module_<N>     (module scope)  |  <repo>/wf/module_<N>/video_<K> (video scope)
# --ui         : accepted but a harmless no-op (there is no web-next frontend in this repo).
#
# MODULE scope is what /build-module and /workflow-plan use: the worktree is created ONCE at
# card-generation time and the whole module's videos build sequentially inside it (before/app[N] ==
# after/app[N-1] byte-for-byte forbids per-video parallelism). VIDEO scope remains for any caller
# that still wants per-video isolation; the two never collide (distinct paths + branches).
set -uo pipefail

CMD="${1:?up|down|path}"
ARG2="${2:?module_<N> (module scope) or video_<K> (video scope)}"

# Detect SCOPE from arg2: "module_<N>" (no video_) => MODULE scope; "video_<K>" => VIDEO scope.
SCOPE="video"
case "$ARG2" in
  module_*|module[0-9]*) SCOPE="module" ;;
esac
# Back-compat: the rest of the script expects $VIDEO for video scope.
VIDEO="$ARG2"

# ROOT must be the MAIN worktree, NOT `git rev-parse --show-toplevel`. When this script is invoked
# from a cwd that has drifted INTO an existing linked worktree (the swarm bug we hit: agents whose cwd
# landed inside .worktrees/build-module3), --show-toplevel returns THAT linked worktree, and we would
# create the new worktree NESTED inside it AND branch from its stale HEAD. The main worktree is always
# the FIRST entry of `git worktree list --porcelain`, regardless of which worktree we are called from.
ROOT="$(git worktree list --porcelain 2>/dev/null | awk '/^worktree /{print $2; exit}')"
[ -n "$ROOT" ] && [ -d "$ROOT" ] || ROOT="$(git rev-parse --show-toplevel)"

# The base ref every new worktree branches from. Default to the integration branch (main), NOT the
# ambiguous `HEAD` of whatever repo/worktree we happen to be in - that is what gave M5 v9 / M8 v6 a
# stale base (36k-deletion divergence). Override with WORKTREE_BASE if a run needs a different base.
BASE_REF="${WORKTREE_BASE:-main}"

# ============================================================================================
# MODULE SCOPE - one worktree per MODULE (wf/module_<N>), the build model. Handled here, in full,
# before the video-scope code below; we exit after. The whole module's videos build SEQUENTIALLY
# inside this single worktree (continuity before/app[N]==after/app[N-1] forbids per-video parallel).
# Independent /build-module invocations each own a disjoint wf/module_<N>, so modules run in parallel.
# ============================================================================================
if [ "$SCOPE" = "module" ]; then
  MN="$(printf '%s' "$ARG2" | grep -oE '[0-9]+(_[0-9]+)?|[0-9]+' | head -n1)"
  # tolerate 6_5 (module 6.5): keep the underscore form used by the dir suffix (module_6_5).
  MN="$(printf '%s' "$ARG2" | sed -E 's/^module_?//')"
  [ -n "$MN" ] || { echo "could not parse a module number from '$ARG2' (expected module_<N>)" >&2; exit 2; }
  MBR="wf/module_${MN}"
  MWT="$ROOT/wf/module_${MN}"

  case "$CMD" in
    up)
      cd "$ROOT"
      mkdir -p "$ROOT/wf"
      # Idempotent: if the worktree already exists and is registered, re-ensure symlinks and exit OK.
      if git -C "$ROOT" worktree list --porcelain 2>/dev/null | grep -qx "worktree $MWT"; then
        echo ">> module worktree already exists: $MWT (branch $MBR) - re-ensuring symlinks" >&2
      else
        # Resolve the base to a CONCRETE sha in the MAIN repo (never an ambiguous HEAD - stale-base fix).
        if git -C "$ROOT" rev-parse --verify --quiet "refs/heads/$BASE_REF" >/dev/null; then
          BASE_SHA="$(git -C "$ROOT" rev-parse "$BASE_REF")"
        else
          BASE_SHA="$(git -C "$ROOT" rev-parse HEAD)"
          echo ">> WARN: base ref '$BASE_REF' not found; branching from main worktree HEAD ($BASE_SHA)" >&2
        fi
        # If the branch ref already exists (from a prior run) reuse it; else create it at BASE_SHA.
        if git -C "$ROOT" rev-parse --verify --quiet "refs/heads/$MBR" >/dev/null; then
          git -C "$ROOT" worktree add "$MWT" "$MBR" \
            || { echo "worktree add failed (path $MWT may already exist on disk - prune first)" >&2; exit 2; }
        else
          git -C "$ROOT" worktree add "$MWT" -b "$MBR" "$BASE_SHA" \
            || { echo "worktree add failed (branch $MBR or path $MWT may already exist)" >&2; exit 2; }
        fi
        # Nesting guard: the new worktree must be a DIRECT child of <root>/wf, never inside another wt.
        case "$MWT" in
          "$ROOT/wf/module_${MN}") : ;;
          *) echo "ERROR: worktree path $MWT is not under $ROOT/wf - aborting (nesting bug)" >&2; exit 2 ;;
        esac
      fi
      # Shared bits the checkout does not inherit: the venv + keys (symlinked). assets/ is TRACKED so
      # the checkout already provides it - do NOT symlink it (that creates the $WT/assets/assets nest).
      # venv: prefer a repo-root .venv; this repo has NONE - the canonical interpreter is the global
      # ~/.venv/ai-global (the `global` alias). Fall back to it so $MWT/.venv/bin/python3 resolves.
      VENV_SRC=""
      [ -e "$ROOT/.venv" ] && VENV_SRC="$ROOT/.venv"
      [ -z "$VENV_SRC" ] && [ -e "$HOME/.venv/ai-global" ] && VENV_SRC="$HOME/.venv/ai-global"
      [ -n "$VENV_SRC" ] && ln -sfn "$VENV_SRC" "$MWT/.venv"
      # keys: prefer repo-root .env; fall back to the global ~/.claude/.env (TAVILY/SERPER/OPENAI keys).
      ENV_SRC=""
      [ -e "$ROOT/.env" ] && ENV_SRC="$ROOT/.env"
      [ -z "$ENV_SRC" ] && [ -e "$HOME/.claude/.env" ] && ENV_SRC="$HOME/.claude/.env"
      [ -n "$ENV_SRC" ] && ln -sfn "$ENV_SRC" "$MWT/.env"
      ASSETS_LINKED=0
      if [ -e "$ROOT/assets" ] && [ ! -e "$MWT/assets" ]; then
        ln -sfn "$ROOT/assets" "$MWT/assets"; ASSETS_LINKED=1
      fi
      GITDIR="$(git -C "$MWT" rev-parse --git-dir)"
      mkdir -p "$GITDIR/info"
      { echo ".venv"; echo ".env"; } >> "$GITDIR/info/exclude" 2>/dev/null || true
      [ "$ASSETS_LINKED" = "1" ] && echo "assets" >> "$GITDIR/info/exclude" 2>/dev/null || true
      echo "$MWT (branch $MBR)"
      echo ">> symlinked into the worktree: .venv, .env$([ "$ASSETS_LINKED" = "1" ] && echo ', assets' || echo ' (assets already in checkout)') (shared, git-excluded)" >&2
      echo ">> run /build-module ${MN} here: it builds the module's videos SEQUENTIALLY, commit-per-video, on ${MBR}. Do NOT push or merge (the user does that)." >&2
      exit 0
      ;;
    down)
      FORCE=0; [ "${3:-}" = "--force" ] && FORCE=1
      cd "$ROOT"
      if [ ! -d "$MWT" ]; then echo "no module worktree at $MWT" >&2; exit 0; fi
      # GUARDED teardown: never silently destroy uncommitted work. The module branch is the user's to
      # keep/push, so refuse on a dirty tree unless --force; we do NOT auto-bundle here (the commits ARE
      # the durable record on wf/module_<N>; losing the worktree dir does not lose committed videos).
      if [ "$FORCE" != "1" ]; then
        DIRTY="$(git -C "$MWT" status --porcelain 2>/dev/null | grep -vE '(^| )(\.venv|\.env|assets)($|/)' || true)"
        if [ -n "$DIRTY" ]; then
          echo "REFUSING down: module worktree $MWT has uncommitted changes:" >&2
          echo "$DIRTY" >&2
          echo "  commit them on $MBR, or re-run with --force (which LOSES the uncommitted changes; committed videos on $MBR survive)." >&2
          exit 3
        fi
      fi
      git -C "$ROOT" worktree remove --force "$MWT" 2>/dev/null || echo ">> worktree remove failed for $MWT (prune may be needed)" >&2
      git -C "$ROOT" worktree prune 2>/dev/null || true
      echo "removed worktree $MWT (branch $MBR LEFT INTACT - it holds the committed videos; delete it manually only if you mean to discard them)"
      exit 0
      ;;
    path)
      echo "$MWT"
      exit 0
      ;;
    *) echo "unknown cmd: $CMD (use up|down|path)" >&2; exit 2 ;;
  esac
fi

# Pull the bare video number out of "video_<K>" (tolerate a plain number too).
VK="$(printf '%s' "$VIDEO" | grep -oE '[0-9]+' | head -n1)"
[ -n "$VK" ] || { echo "could not parse a video number from '$VIDEO' (expected video_<K>)" >&2; exit 2; }

# For down/path with only video_<K>, locate the single registered worktree at wf/module_*/video_<K>.
_resolve_wt_by_video() {
  local match="" p
  for p in "$ROOT"/wf/module_*/video_"$VK"; do
    [ -d "$p" ] && match="$p"
  done
  printf '%s' "$match"
}

case "$CMD" in
  up)
    MODULE_ARG="${3:?module_<N> (3rd arg, e.g. module_1)}"
    MK="$(printf '%s' "$MODULE_ARG" | grep -oE '[0-9]+' | head -n1)"
    [ -n "$MK" ] || { echo "could not parse a module number from '$MODULE_ARG' (expected module_<N>)" >&2; exit 2; }
    # --ui is a no-op here (no web-next app); accept it so the runner's call never errors.
    [ "${4:-}" = "--ui" ] && : "no-op: no web-next in this repo"
    BR="wf/module_${MK}/video_${VK}"
    WT="$ROOT/wf/module_${MK}/video_${VK}"
    cd "$ROOT"
    mkdir -p "$ROOT/wf/module_${MK}"
    # Resolve the base ref to a concrete commit in the MAIN repo. Prefer BASE_REF (default main); if it
    # does not exist (fresh repo with no main), fall back to the main worktree's current HEAD - which,
    # because ROOT is the main worktree, is the correct up-to-date base, not a drifted one.
    if git -C "$ROOT" rev-parse --verify --quiet "refs/heads/$BASE_REF" >/dev/null; then
      BASE_SHA="$(git -C "$ROOT" rev-parse "$BASE_REF")"
    else
      BASE_SHA="$(git -C "$ROOT" rev-parse HEAD)"
      echo ">> WARN: base ref '$BASE_REF' not found; branching from main worktree HEAD ($BASE_SHA)" >&2
    fi
    git worktree add "$WT" -b "$BR" "$BASE_SHA" \
      || { echo "worktree add failed (branch $BR or path $WT may already exist)" >&2; exit 2; }
    # Sanity: the new worktree must be a DIRECT child of the main repo's wf/, never nested inside
    # another worktree. If git resolved it elsewhere, refuse loudly rather than corrupt the layout.
    case "$WT" in
      "$ROOT/wf/module_${MK}/video_${VK}") : ;;
      *) echo "ERROR: worktree path $WT is not under the main repo $ROOT/wf - aborting (nesting bug)" >&2; exit 2 ;;
    esac
    # Shared bits the worktree does not inherit. The course app + notebooks need the venv and the
    # OpenAI/serper keys; the app/notebook find the medical corpus under assets/. All three are
    # referenced via symlink so the worktree is runnable standalone (matches the full-copy-runnable
    # intent: code is copied per video, large shared data is referenced once from repo root).
    [ -e "$ROOT/.venv" ]   && ln -sfn "$ROOT/.venv"   "$WT/.venv"
    [ -e "$ROOT/.env" ]    && ln -sfn "$ROOT/.env"    "$WT/.env"
    # assets/ is TRACKED in the repo, so the worktree checkout ALREADY contains a real assets/ dir.
    # `ln -sfn $ROOT/assets $WT/assets` would then dereference that existing dir and create the link
    # NESTED inside it ($WT/assets/assets -> ...) - the self-referential symlink bug. Only create the
    # symlink when the worktree has NO assets/ of its own (e.g. assets/ became untracked); when the
    # checkout already provides assets/ (the normal case), leave it alone - it is already correct.
    ASSETS_LINKED=0
    if [ -e "$ROOT/assets" ] && [ ! -e "$WT/assets" ]; then
      ln -sfn "$ROOT/assets" "$WT/assets"
      ASSETS_LINKED=1
    fi
    # Keep the symlinks out of the worktree git status (they are repo-root refs, not video files).
    GITDIR="$(git -C "$WT" rev-parse --git-dir)"
    mkdir -p "$GITDIR/info"
    { echo ".venv"; echo ".env"; } >> "$GITDIR/info/exclude" 2>/dev/null || true
    [ "$ASSETS_LINKED" = "1" ] && echo "assets" >> "$GITDIR/info/exclude" 2>/dev/null || true
    echo "$WT (branch $BR)"
    echo ">> symlinked into the worktree: .venv, .env$([ "$ASSETS_LINKED" = "1" ] && echo ', assets' || echo ' (assets already in checkout)') (shared, git-excluded)" >&2
    echo ">> run /build-video ${VK} here, commit on ${BR}; do NOT push or merge (the master merges)" >&2
    ;;
  down)
    FORCE=0; [ "${3:-}" = "--force" ] && FORCE=1
    cd "$ROOT"
    WT="$(_resolve_wt_by_video)"
    if [ -z "$WT" ] || [ ! -d "$WT" ]; then echo "no worktree for $VIDEO under $ROOT/wf/module_*/video_${VK}" >&2; exit 0; fi
    BR="$(git -C "$WT" rev-parse --abbrev-ref HEAD 2>/dev/null)"
    # GUARDED teardown (global no-destroy ethos): never silently destroy unmerged/dirty work.
    # Refuse unless safe, and snapshot a recoverable bundle before deleting unmerged branches.
    if [ "$FORCE" != "1" ]; then
      # Uncommitted changes? Ignore the .venv/.env/assets symlinks we created.
      DIRTY="$(git -C "$WT" status --porcelain 2>/dev/null | grep -vE '(^| )(\.venv|\.env|assets)($|/)' || true)"
      if [ -n "$DIRTY" ]; then
        echo "REFUSING down: worktree $WT has uncommitted changes:" >&2
        echo "$DIRTY" >&2
        echo "  commit them, or re-run with --force (which LOSES them)." >&2
        exit 3
      fi
      # Is the branch merged into the integration branch? Infer it from the wf/ prefix:
      # wf/module_<N>/video_<K> -> feat/module_<N> (the branch the master merges into).
      FEAT=""
      case "$BR" in
        wf/*) FEAT="feat/$(printf '%s' "${BR#wf/}" | cut -d/ -f1)" ;;
      esac
      TIP="$(git -C "$WT" rev-parse HEAD 2>/dev/null)"
      # Snapshot uses refs/heads/$BR (a ref, never a path): the worktree dir <repo>/wf/... makes a
      # bare "$BR" ambiguous to git (both a revision and an on-disk path), which fails the bundle.
      if [ -n "$FEAT" ] && git rev-parse --verify "$FEAT" >/dev/null 2>&1; then
        if ! git merge-base --is-ancestor "$TIP" "$FEAT" 2>/dev/null; then
          # not merged -> snapshot a recoverable bundle before any deletion
          SNAP="$ROOT/.worktree-snapshots"; mkdir -p "$SNAP"
          git -C "$ROOT" bundle create "$SNAP/video_${VK}-${TIP:0:8}.bundle" "refs/heads/$BR" 2>/dev/null \
            && echo ">> $BR not merged into $FEAT - snapshotted to $SNAP/video_${VK}-${TIP:0:8}.bundle" >&2
          echo "REFUSING down: $BR ($TIP) is NOT merged into $FEAT. Bundle saved. Re-run --force to discard." >&2
          exit 3
        fi
      else
        echo ">> WARN: cannot find integration branch ${FEAT:-?} to verify merge; snapshotting before delete." >&2
        SNAP="$ROOT/.worktree-snapshots"; mkdir -p "$SNAP"
        git -C "$ROOT" bundle create "$SNAP/video_${VK}-${TIP:0:8}.bundle" "refs/heads/$BR" 2>/dev/null || true
      fi
    fi
    git worktree remove --force "$WT" 2>/dev/null || echo "worktree remove failed for $WT" >&2
    [ -n "${BR:-}" ] && [ "$BR" != "HEAD" ] && git branch -D "$BR" 2>/dev/null || true
    echo "removed $WT (branch $BR)"
    ;;
  path)
    # With a module given, print the path `up` WOULD create. Else resolve an existing worktree.
    if [ -n "${3:-}" ]; then
      MK="$(printf '%s' "$3" | grep -oE '[0-9]+' | head -n1)"
      [ -n "$MK" ] && { echo "$ROOT/wf/module_${MK}/video_${VK}"; exit 0; }
    fi
    WT="$(_resolve_wt_by_video)"
    if [ -n "$WT" ]; then echo "$WT"; else
      echo "no worktree for $VIDEO (pass the module: path $VIDEO module_<N>)" >&2; exit 0
    fi
    ;;
  *) echo "unknown cmd: $CMD (use up|down|path)" >&2; exit 2;;
esac
