#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/submit_meropenem_hpc.sh [options]

Run the whole analysis as a SLURM dependency graph (or, with --local, one stage after another on
this machine, to rehearse). Run it from the login node, inside tmux or screen (it takes seconds; do
NOT sbatch it). It installs .venv from the pinned lock file, writes the run's effective
configuration, checks everything with `amr-mdag preflight`, then queues:

  0. screen      amr-mdag cascade-screen                 every ordered pair of the 42 antibiotics (seconds)
  1. analysis    amr-mdag meropenem-analysis             prevalence, bounds, sensitivity
  2. tests       amr-mdag meropenem-tests run            array: hospital x revision
  3. identify    amr-mdag meropenem-tests identify       array: hospital x revision; the general engine,
                                                         up to --search-seconds per search
  4. combine     amr-mdag meropenem-tests combine        after the tests; after the searches end, done or not
  5. design      amr-mdag measurement-design             what would make each hospital identified; the
                                                         engine confirms each cheapest plan
  6. families    amr-mdag cascade-families               each downstream drug's upstream set (seconds)
  7. family      amr-mdag family-analysis                array, one task per family
  8. fcombine    amr-mdag family-combine                 after the family tasks end, done or not
  9. nursing     amr-mdag nursing-check                  does nursing history matter where it is recorded?
 10. notebooks   scripts/build_meropenem_notebooks.py    after the analysis; after the rest end, done or not

Everything reads one configuration (config/analysis.toml, with any --input/--wide-input/--outcomes
put in its place): inputs, column names, variables left out at each hospital and why, settings. It
is written to the run folder and every job reads that copy. Every output carries the configuration's
fingerprint (which covers the inputs' size and date too); a stage is skipped only when its output
was made under this configuration (and, for the engine stages, the same search limit), so changing
anything recomputes what it changes. A job needing another's results waits for its success
(afterok); a job that only reads what exists waits for the others to end (afterany); a job whose
afterok can no longer be met is cancelled, which lets the afterany jobs behind it run.

Options:
  --config PATH           Analysis configuration. Default: config/analysis.toml
  --input PATH | --wide-input PATH | --outcomes PATH   Override the configuration's [inputs].
  --build-input           First rebuild the recovery input (`amr-mdag recovery-input`; needs raw ARMD).
  --build-wide-input      First build the 42-drug input (`amr-mdag recovery-input --drugs all`).
  --out DIR               Meropenem results. Default: reports/meropenem_analysis
  --notebooks DIR         Default: reports/meropenem_notebooks
  --screen-out DIR | --families-out DIR | --family-out DIR | --nursing-out DIR
  --sites S1,S2           Default: stanford,ecuh,utsw
  --revisions R1,R2       Default: drafted,covariates,full
  --family-tests R1,R2    Revisions the families are tested under. Default: drafted,covariates,full
  --partition NAME        Default: main
  --account NAME          SLURM account
  --python-bin PATH       Python 3.12 for .venv. Default: auto-detect
  --node-module NAME      `module load NAME` in every job (Node 18 or later). Example: nodejs/20
  --node-bin DIR          Or a directory holding `node`, prepended to PATH in every job.
  --mem GB                Default: 32         --time HH:MM:SS   Default: 04:00:00
  --identify-time HH:MM:SS  Per identify task and for the design. Default: 30:00:00
  --search-seconds N      One engine search. Default: 3600
  --unpinned              Install from pyproject.toml instead of requirements/hpc-lock.txt.
  --skip-install          Use .venv as it is.
  --skip-preflight        Do not run `amr-mdag preflight` first (not recommended).
  --skip-screen | --skip-analysis | --skip-tests | --skip-identify | --skip-design
  --skip-families | --skip-nursing | --skip-notebooks
  --force                 Recompute every stage, current or not.
  --local                 Run every stage here, in order, without SLURM (a rehearsal).
  --dry-run               Print the sbatch commands and job scripts; run nothing.
  -h, --help
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER="$(pwd)"
CONFIG="config/analysis.toml"
INPUT=""; WIDE=""; OUTCOMES=""; BUILD_INPUT=0; BUILD_WIDE=0
OUT="reports/meropenem_analysis"; NOTEBOOKS="reports/meropenem_notebooks"; SCREEN_OUT="reports/cascade_screen"
FAM_SEL="reports/cascade_families"; FAM_OUT="reports/families"; NURSING_OUT="reports/nursing_history"
SITES="stanford,ecuh,utsw"; REVISIONS="drafted,covariates,full"; FAM_TESTS="drafted,covariates,full"
PARTITION="main"; ACCOUNT=""; PYTHON_BIN=""; NODE_MODULE=""; NODE_BIN=""
MEM=32; TIME="04:00:00"; IDENTIFY_TIME="30:00:00"; SEARCH=3600
UNPINNED=0; SKIP_INSTALL=0; SKIP_PREFLIGHT=0; FORCE=0; DRY=0; LOCAL=0
SKIP_SCREEN=0; SKIP_ANALYSIS=0; SKIP_TESTS=0; SKIP_IDENTIFY=0; SKIP_DESIGN=0; SKIP_FAMILIES=0; SKIP_NURSING=0; SKIP_NOTEBOOKS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --input) INPUT="$2"; shift 2 ;;
    --wide-input) WIDE="$2"; shift 2 ;;
    --outcomes) OUTCOMES="$2"; shift 2 ;;
    --build-input) BUILD_INPUT=1; shift ;;
    --build-wide-input) BUILD_WIDE=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --notebooks) NOTEBOOKS="$2"; shift 2 ;;
    --screen-out) SCREEN_OUT="$2"; shift 2 ;;
    --families-out) FAM_SEL="$2"; shift 2 ;;
    --family-out) FAM_OUT="$2"; shift 2 ;;
    --nursing-out) NURSING_OUT="$2"; shift 2 ;;
    --sites) SITES="$2"; shift 2 ;;
    --revisions) REVISIONS="$2"; shift 2 ;;
    --family-tests) FAM_TESTS="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --node-module) NODE_MODULE="$2"; shift 2 ;;
    --node-bin) NODE_BIN="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --identify-time) IDENTIFY_TIME="$2"; shift 2 ;;
    --search-seconds) SEARCH="$2"; shift 2 ;;
    --unpinned) UNPINNED=1; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    --skip-screen) SKIP_SCREEN=1; shift ;;
    --skip-analysis) SKIP_ANALYSIS=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-identify) SKIP_IDENTIFY=1; shift ;;
    --skip-design) SKIP_DESIGN=1; shift ;;
    --skip-families) SKIP_FAMILIES=1; shift ;;
    --skip-nursing) SKIP_NURSING=1; shift ;;
    --skip-notebooks) SKIP_NOTEBOOKS=1; shift ;;
    --force) FORCE=1; shift ;;
    --local) LOCAL=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
if [[ $LOCAL -eq 1 && $DRY -eq 1 ]]; then echo "--local and --dry-run: choose one" >&2; exit 2; fi

absolute() {            # a path given relative to where the script was called -> absolute
  if [[ -z "$1" || "$1" == /* ]]; then echo "$1"; else echo "$CALLER/$1"; fi
}
if [[ "$CONFIG" != /* && -f "$CALLER/$CONFIG" ]]; then CONFIG="$CALLER/$CONFIG"; fi
INPUT="$(absolute "$INPUT")"; WIDE="$(absolute "$WIDE")"; OUTCOMES="$(absolute "$OUTCOMES")"

cd "$ROOT"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
LOGS="$ROOT/logs/meropenem"; JOBS="$LOGS/run_$RUN_ID"          # one folder per submission: its scripts, task lists, configuration
mkdir -p "$JOBS"

# ---------------------------------------------------------------- environment (login node)
if [[ -z "$PYTHON_BIN" ]]; then
  for c in /usr/bin/python3.12 "$(command -v python3.12 || true)" "$(command -v python3 || true)"; do
    if [[ -n "$c" && -x "$c" ]]; then PYTHON_BIN="$c"; break; fi
  done
fi
[[ -n "$PYTHON_BIN" ]] || { echo "no Python found; pass --python-bin" >&2; exit 2; }
VENV="$ROOT/.venv"
LOCK="$ROOT/requirements/hpc-lock.txt"
STAMP="$VENV/.amr-install-stamp"
# The tool, mgraph-explorer: a checkout next to this repository if there is one, else from GitHub.
# MGRAPH_EXPLORER may name another checkout or any pip requirement (for example a tagged release).
if [[ -z "${MGRAPH_EXPLORER:-}" ]]; then
  if [[ -f "$ROOT/../mgraph-explorer/pyproject.toml" ]]; then MGRAPH_EXPLORER="$(cd "$ROOT/../mgraph-explorer" && pwd)"
  else MGRAPH_EXPLORER="git+https://github.com/Ebenco36/mgraph_explorer@v0.5.0"; fi
fi
if [[ -d "$MGRAPH_EXPLORER" ]]; then MGRAPH_EXPLORER_SPEC="$MGRAPH_EXPLORER[analysis,server]"
else MGRAPH_EXPLORER_SPEC="mgraph-explorer[analysis,server] @ $MGRAPH_EXPLORER"; fi
hash_of() { (shasum -a 256 "$@" 2>/dev/null || sha256sum "$@") | awk '{print $1}' | tr '\n' ' '; }
if [[ $SKIP_INSTALL -eq 0 && $DRY -eq 0 ]]; then
  if [[ $UNPINNED -eq 0 && ! -f "$LOCK" ]]; then
    echo "no lock file at $LOCK: check out the full repository, or pass --unpinned" >&2; exit 2
  fi
  WANT="$(hash_of pyproject.toml) $MGRAPH_EXPLORER $( [[ $UNPINNED -eq 0 ]] && hash_of "$LOCK" || echo unpinned)"
  [[ -x "$VENV/bin/python" ]] || "$PYTHON_BIN" -m venv "$VENV"
  if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$WANT" ]]; then
    "$VENV/bin/python" -m pip install --upgrade pip
    if [[ $UNPINNED -eq 1 ]]; then
      "$VENV/bin/python" -m pip install "$MGRAPH_EXPLORER_SPEC" -e ".[notebooks]"     # the tool and the AMR application (amr-mdag)
    else
      "$VENV/bin/python" -m pip install -r "$LOCK"
      "$VENV/bin/python" -m pip install --no-deps "$MGRAPH_EXPLORER_SPEC" -e .
    fi
    echo "$WANT" > "$STAMP"
  else
    echo "environment up to date (.venv)"
  fi
fi
AMR="$VENV/bin/amr-mdag"
# A preview can use the installed CLI from the caller's environment to read its configuration.
if [[ $DRY -eq 1 && ! -x "$AMR" ]] && command -v amr-mdag >/dev/null 2>&1; then
  AMR="$(command -v amr-mdag)"
fi
[[ -x "$AMR" ]] || { echo "$AMR not found: install first (drop --skip-install)" >&2; exit 2; }

# the run's effective configuration: every job reads this copy, so every stamp agrees
OVERRIDES=()
if [[ -n "$INPUT" ]]; then OVERRIDES+=(--input "$INPUT"); fi
if [[ -n "$WIDE" ]]; then OVERRIDES+=(--wide-input "$WIDE"); fi
if [[ -n "$OUTCOMES" ]]; then OVERRIDES+=(--outcomes "$OUTCOMES"); fi
RUNCFG="$JOBS/analysis.toml"
"$AMR" config write --config "$CONFIG" "${OVERRIDES[@]+"${OVERRIDES[@]}"}" --out "$RUNCFG" > /dev/null \
  || { echo "invalid configuration: $CONFIG" >&2; exit 2; }
FP="$("$AMR" config fingerprint --config "$RUNCFG")"
INPUT="$("$AMR" config get inputs.recovery --config "$RUNCFG")"
WIDE="$("$AMR" config get inputs.wide --config "$RUNCFG")"
OUTCOMES="$("$AMR" config get inputs.outcomes --config "$RUNCFG")"
CFG_ARG="--config \"$RUNCFG\""

if [[ $SKIP_PREFLIGHT -eq 0 ]]; then
  PF=(preflight --config "$RUNCFG" --output "analysis=$OUT/summary.md" --output "graph tests=$OUT/graph_tests.md"
      --output "design=$OUT/design/design.md" --output "screen=$SCREEN_OUT/summary.md" --output "families=$FAM_SEL/summary.md"
      --output "family overview=$FAM_OUT/overview.md" --output "nursing check=$NURSING_OUT/summary.md")
  if [[ $LOCAL -eq 0 && $DRY -eq 0 ]]; then PF+=(--slurm); fi
  if [[ $SKIP_FAMILIES -eq 1 ]]; then PF+=(--skip-families); fi
  if [[ $SKIP_SCREEN -eq 1 ]]; then PF+=(--skip-screen); fi
  if [[ $BUILD_INPUT -eq 1 || $BUILD_WIDE -eq 1 ]]; then PF+=(--skip-inputs); fi
  if [[ -n "$NODE_MODULE" ]] && command -v module >/dev/null 2>&1; then module load "$NODE_MODULE"; fi
  if [[ -n "$NODE_BIN" ]]; then export PATH="$NODE_BIN:$PATH"; fi
  "$AMR" "${PF[@]}" | tee "$JOBS/preflight.txt" || { echo "pre-flight failed: fix the FAIL lines above (or --skip-preflight)" >&2; exit 2; }
fi

{ echo "run $RUN_ID"; echo "configuration $CONFIG -> $RUNCFG ($FP)"
  echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (uncommitted changes)')"
  echo "lock $( [[ -f "$LOCK" ]] && hash_of "$LOCK" || echo none)"; echo "inputs $INPUT | $WIDE | $OUTCOMES"; } > "$JOBS/manifest.txt"

NODE_SETUP=""
if [[ -n "$NODE_MODULE" ]]; then
  NODE_SETUP+='type module >/dev/null 2>&1 || { for f in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do [ -f "$f" ] && . "$f" && break; done; }'$'\n'
  NODE_SETUP+="module load $NODE_MODULE"$'\n'
fi
if [[ -n "$NODE_BIN" ]]; then NODE_SETUP+="export PATH=\"$NODE_BIN:\$PATH\""$'\n'; fi

SB=(sbatch --parsable --kill-on-invalid-dep=yes --partition="$PARTITION" --mem="${MEM}G" --time="$TIME" --cpus-per-task=4)
if [[ -n "$ACCOUNT" ]]; then SB+=(--account="$ACCOUNT"); fi

job_script() {          # name, body -> path of a job script
  local name="$1" body="$2" path="$JOBS/$1.sh"
  cat > "$path" <<EOS
#!/usr/bin/env bash
set -Eeuo pipefail
cd "$ROOT"
$NODE_SETUP
command -v node >/dev/null || { echo "node not found: pass --node-module or --node-bin" >&2; exit 3; }
source "$VENV/bin/activate"
echo "[\$(date -Is 2>/dev/null || date)] $name on \$(hostname) (configuration $FP)"
$body
echo "[\$(date -Is 2>/dev/null || date)] $name done"
EOS
  chmod +x "$path"
  echo "$path"
}

deps() {                # afterok IDs, afterany IDs -> a --dependency value (or empty)
  local ok any out=""
  ok=$(echo "$1" | tr ' ' '\n' | grep -v '^$' | paste -sd: - || true)
  any=$(echo "$2" | tr ' ' '\n' | grep -v '^$' | paste -sd: - || true)
  if [[ -n "$ok" ]]; then out="afterok:$ok"; fi
  if [[ -n "$any" ]]; then out="${out:+$out,}afterany:$any"; fi
  echo "$out"
}

FAILED_LOCAL=()
submit() {              # name, dependency (from deps), tolerant (1: a failed task does not stop a rehearsal), extra sbatch args..., script -> job id
  local name="$1" dep="$2" tolerant="$3"; shift 3
  local is_array=0 a
  for a in "$@"; do if [[ "$a" == --array=* ]]; then is_array=1; fi; done
  if [[ $LOCAL -eq 1 ]]; then
    local script="${*: -1}" n=1 i log
    for a in "$@"; do if [[ "$a" == --array=* ]]; then n=$(( ${a#--array=0-} + 1 )); fi; done
    for (( i = 0; i < n; i++ )); do
      log="$LOGS/${name}_local_${RUN_ID}_$i.out"
      echo "  running $name$( (( n > 1 )) && echo " task $i of $n")" >&2
      if (( n > 1 )); then
        if ! SLURM_ARRAY_TASK_ID=$i bash "$script" > "$log" 2>&1; then
          if [[ $tolerant -eq 1 ]]; then FAILED_LOCAL+=("$log"); echo "  task failed (carrying on, as SLURM would): $log" >&2
          else echo "stage $name failed: see $log" >&2; exit 1; fi
        fi
      elif ! bash "$script" > "$log" 2>&1; then
        if [[ $tolerant -eq 1 ]]; then FAILED_LOCAL+=("$log"); echo "  failed (carrying on, as SLURM would): $log" >&2
        else echo "stage $name failed: see $log" >&2; exit 1; fi
      fi
    done
    echo ""
    return
  fi
  local out="$LOGS/${name}_%j.out"
  if [[ $is_array -eq 1 ]]; then out="$LOGS/${name}_%A_%a.out"; fi
  local args=("${SB[@]}" --job-name="amr_$name" --output="$out")
  if [[ -n "$dep" ]]; then args+=(--dependency="$dep"); fi
  if [[ $DRY -eq 1 ]]; then
    echo "DRY: ${args[*]} $*" >&2
    echo "DRY_$name"
  else
    local id
    id="$("${args[@]}" "$@")"
    echo "${id%%;*}"                  # multi-cluster sites print id;cluster
  fi
}

current() {             # output, [tag]: does it exist, made under this configuration (and carrying the tag)?
  [[ $FORCE -eq 0 && -f "$1" ]] && grep -q "$FP" "$1" && { [[ -z "${2:-}" ]] || grep -qF "$2" "$1"; }
}
FORCE_ARG=""; if [[ $FORCE -eq 1 ]]; then FORCE_ARG="--force"; fi

# ---------------------------------------------------------------- jobs
# every stage waits for the input builds: the configuration's fingerprint covers the inputs, so a stage
# that ran before a build would carry another fingerprint than one after it
BUILD_DEPS=""
if [[ $BUILD_INPUT -eq 1 ]]; then
  S=$(job_script input "amr-mdag recovery-input --out \"$INPUT\"")
  ID=$(submit input "" 0 "$S"); BUILD_DEPS+=" $ID"; echo "input      ${ID:-done}"
fi
if [[ $BUILD_WIDE -eq 1 && $SKIP_FAMILIES -eq 0 ]]; then
  S=$(job_script wide "amr-mdag recovery-input --out \"$WIDE\" --drugs all")
  ID=$(submit wide "" 0 "$S"); BUILD_DEPS+=" $ID"; echo "wide input ${ID:-done}"
fi

SC_DEP=""
if [[ $SKIP_SCREEN -eq 0 ]]; then
  if current "$SCREEN_OUT/summary.md"; then echo "screen     current, skipped"
  else
    S=$(job_script screen "amr-mdag cascade-screen $CFG_ARG --out \"$SCREEN_OUT\"")
    SC_DEP=$(submit screen "$(deps "$BUILD_DEPS" "")" 0 "$S"); echo "screen     ${SC_DEP:-done}"
  fi
fi

AN_DEP=""
if [[ $SKIP_ANALYSIS -eq 0 ]]; then
  if current "$OUT/summary.md"; then echo "analysis   current, skipped"
  else
    S=$(job_script analysis "amr-mdag meropenem-analysis $CFG_ARG --out \"$OUT\"")
    AN_DEP=$(submit analysis "$(deps "$BUILD_DEPS" "")" 0 "$S"); echo "analysis   ${AN_DEP:-done}"
  fi
fi

IFS=, read -r -a SITE_ARR <<< "$SITES"; IFS=, read -r -a REV_ARR <<< "$REVISIONS"
TE_DEP=""; ID_DEP=""; CB_DEP=""
if [[ $SKIP_TESTS -eq 0 ]]; then
  TASKS=()
  for s in "${SITE_ARR[@]}"; do for r in "${REV_ARR[@]}"; do
    if current "$OUT/graph_tests/${s}_${r}.csv"; then echo "tests      $s $r current, skipped"; else TASKS+=("$s:$r"); fi
  done; done
  if [[ ${#TASKS[@]} -gt 0 ]]; then
    printf '%s\n' "${TASKS[@]}" > "$JOBS/tests.tasks"
    S=$(job_script tests "LINE=\$(sed -n \"\$((\${SLURM_ARRAY_TASK_ID:-0} + 1))p\" \"$JOBS/tests.tasks\")
SITE=\${LINE%%:*}; REV=\${LINE##*:}
amr-mdag meropenem-tests run $CFG_ARG --out \"$OUT\" --site \"\$SITE\" --revision \"\$REV\" $FORCE_ARG")
    TE_DEP=$(submit tests "$(deps "$BUILD_DEPS" "")" 0 --array="0-$(( ${#TASKS[@]} - 1 ))" "$S"); echo "tests      ${TE_DEP:-done} (${#TASKS[@]} tasks)"
  fi
fi
if [[ $SKIP_IDENTIFY -eq 0 ]]; then
  ITASKS=()
  for s in "${SITE_ARR[@]}"; do for r in "${REV_ARR[@]}"; do
    if current "$OUT/identification/${s}_${r}.csv" "search $SEARCH s"; then echo "identify   $s $r current, skipped"; else ITASKS+=("$s:$r"); fi
  done; done
  if [[ ${#ITASKS[@]} -gt 0 ]]; then
    printf '%s\n' "${ITASKS[@]}" > "$JOBS/identify.tasks"
    S=$(job_script identify "LINE=\$(sed -n \"\$((\${SLURM_ARRAY_TASK_ID:-0} + 1))p\" \"$JOBS/identify.tasks\")
SITE=\${LINE%%:*}; REV=\${LINE##*:}
amr-mdag meropenem-tests identify $CFG_ARG --out \"$OUT\" --site \"\$SITE\" --revision \"\$REV\" --time-limit $SEARCH $FORCE_ARG")
    ID_DEP=$(submit identify "$(deps "$BUILD_DEPS" "")" 1 --time="$IDENTIFY_TIME" --array="0-$(( ${#ITASKS[@]} - 1 ))" "$S"); echo "identify   ${ID_DEP:-done} (${#ITASKS[@]} tasks)"
  fi
fi
if [[ $SKIP_TESTS -eq 0 || $SKIP_IDENTIFY -eq 0 ]]; then
  S=$(job_script combine "amr-mdag meropenem-tests combine $CFG_ARG --out \"$OUT\"")
  CB_DEP=$(submit combine "$(deps "$TE_DEP $BUILD_DEPS" "$ID_DEP")" 0 "$S"); echo "combine    ${CB_DEP:-done}"
fi

DS_DEP=""
if [[ $SKIP_DESIGN -eq 0 ]]; then
  if [[ $SKIP_IDENTIFY -eq 1 ]]; then ENGINE_ARG=""; DESIGN_TAG="Engine: not run"; else ENGINE_ARG="--engine $SEARCH"; DESIGN_TAG="search limit $SEARCH s"; fi
  if current "$OUT/design/design.md" "$DESIGN_TAG"; then echo "design     current, skipped"
  else
    S=$(job_script design "amr-mdag measurement-design $CFG_ARG --out \"$OUT/design\" $ENGINE_ARG")
    DS_DEP=$(submit design "$(deps "$BUILD_DEPS" "")" 1 --time="$IDENTIFY_TIME" "$S"); echo "design     ${DS_DEP:-done}"
  fi
fi

FS_DEP=""; FC_DEP=""
if [[ $SKIP_FAMILIES -eq 0 ]]; then
  if current "$FAM_SEL/summary.md"; then echo "families   current, skipped"
  else
    S=$(job_script families "amr-mdag cascade-families $CFG_ARG --out \"$FAM_SEL\"")
    FS_DEP=$(submit families "$(deps "$BUILD_DEPS" "")" 0 "$S"); echo "families   ${FS_DEP:-done}"
  fi
  # one task per antibiotic at most; a task beyond the number of families exits at once, and each task
  # skips a family already done under this configuration with these test revisions (family.json)
  NDRUGS=42
  S=$(job_script family "amr-mdag family-analysis $CFG_ARG --families \"$FAM_SEL/families.csv\" --out \"$FAM_OUT\" --tests ${FAM_TESTS//,/ } $FORCE_ARG")
  FA_DEP=$(submit family "$(deps "$FS_DEP $BUILD_DEPS" "")" 1 --array="0-$(( NDRUGS - 1 ))" "$S"); echo "family     ${FA_DEP:-done} ($NDRUGS tasks)"
  S=$(job_script fcombine "amr-mdag family-combine $CFG_ARG --families \"$FAM_SEL/families.csv\" --out \"$FAM_OUT\"")
  FC_DEP=$(submit fcombine "$(deps "" "$FA_DEP")" 0 "$S"); echo "fcombine   ${FC_DEP:-done}"
fi

NC_DEP=""
if [[ $SKIP_NURSING -eq 0 ]]; then
  if [[ $SKIP_FAMILIES -eq 1 ]]; then NURSING_TAG="Families: not included"; FAM_FLAG="--families none.csv"
  else NURSING_TAG="Families: included"; FAM_FLAG="--families \"$FAM_SEL/families.csv\""; fi
  if current "$NURSING_OUT/summary.md" "$NURSING_TAG"; then echo "nursing    current, skipped"
  else
    S=$(job_script nursing "amr-mdag nursing-check $CFG_ARG $FAM_FLAG --out \"$NURSING_OUT\"")
    NC_DEP=$(submit nursing "$(deps "$FS_DEP $BUILD_DEPS" "")" 1 "$S"); echo "nursing    ${NC_DEP:-done}"
  fi
fi

if [[ $SKIP_NOTEBOOKS -eq 0 ]]; then
  FAM_ARG=""; if [[ $SKIP_FAMILIES -eq 0 ]]; then FAM_ARG="--families \"$FAM_OUT\" --families-selection \"$FAM_SEL\""; fi
  S=$(job_script notebooks "python scripts/build_meropenem_notebooks.py --config \"$RUNCFG\" --results \"$OUT\" --screen \"$SCREEN_OUT\" $FAM_ARG --out \"$NOTEBOOKS\"")
  NB_DEP=$(submit notebooks "$(deps "$AN_DEP $BUILD_DEPS" "$SC_DEP $CB_DEP $DS_DEP $FC_DEP $NC_DEP")" 0 "$S"); echo "notebooks  ${NB_DEP:-done}"
fi

echo
if [[ $LOCAL -eq 1 ]]; then
  if [[ ${#FAILED_LOCAL[@]} -gt 0 ]]; then
    echo "Rehearsal finished with ${#FAILED_LOCAL[@]} failed task(s), as SLURM would carry on past them:"; printf '  %s\n' "${FAILED_LOCAL[@]}"
  else
    echo "Rehearsal complete (configuration $FP)."
  fi
  echo "Logs: $LOGS/*_local_${RUN_ID}_*.out    Run folder: $JOBS"
elif [[ $DRY -eq 1 ]]; then
  echo "Dry run (configuration $FP): nothing submitted. Run folder: $JOBS"
else
  echo "Queued (configuration $FP). Watch with: squeue -u \$USER    Logs: $LOGS    Run folder: $JOBS"
fi
echo "Results: $OUT/summary.md, $OUT/graph_tests.md, $OUT/design/design.md, $FAM_OUT/overview.md, $NURSING_OUT/summary.md"
echo "Notebooks: $NOTEBOOKS/"
if [[ $LOCAL -eq 1 && ${#FAILED_LOCAL[@]} -gt 0 ]]; then exit 1; fi
