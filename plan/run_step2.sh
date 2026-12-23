#!/bin/zsh
set -euo pipefail
PLAN="$(cd "$(dirname "$0")" && pwd)"
SLICE="${1:-$PLAN/350-550}"

run_one() {
  local label="$1" bin="$2" m="$3" tag="$4"
  local arch="$PLAN/s2_${tag}.bin" dec="$PLAN/s2_${tag}.dec"
  echo "=== STEP 2: $label ==="
  date
  local enc_out dec_out cmp_res
  enc_out=$("$PLAN/$bin" c "$m" "$SLICE" "$arch" 2>"$PLAN/s2_${tag}_enc.stderr")
  echo "$enc_out"
  dec_out=$("$PLAN/$bin" d "$m" "$arch" "$dec" 2>"$PLAN/s2_${tag}_dec.stderr")
  echo "$dec_out"
  if cmp -s "$SLICE" "$dec"; then
    cmp_res="PASS"
    rm -f "$dec"
  else
    cmp_res="FAIL"
  fi
  echo "CMP=$cmp_res"
  python3 - "$label" "$enc_out" "$dec_out" "$cmp_res" "$PLAN/../experiments.md" <<'PY'
import sys, re, datetime
label, enc, dec, cmp_res, md = sys.argv[1:]
def get(s, k):
    m = re.search(rf'{k}=([0-9.]+)', s)
    return m.group(1) if m else "?"
arch = int(get(enc, 'arch'))
bpb = float(get(enc, 'bpb'))
es = float(get(enc, 'secs'))
ds = float(get(dec, 'secs'))
rss = max(float(get(enc, 'rss_mb')), float(get(dec, 'rss_mb')))
today = datetime.date.today().isoformat()
row = f"| {today} | `350-550` (200 MB) | {label} | {arch:,} | {bpb:.4f} | {es:.1f} | {ds:.1f} | {rss:.0f} | {cmp_res} |\n"
open(md, "a").write(row)
print("Logged:", row.strip())
PY
}

run_one "Baseline (\`m=23, ring=16MB, mtab=1x\`)" "bin_base" 23 "base"
run_one "\`m=25\` (\`ring=16MB, mtab=1x\`)" "bin_base" 25 "m25"
run_one "\`ring=256MB\` (\`m=23, mtab=1x\`)" "bin_ring256" 23 "r256"
run_one "\`ring=256MB + mtab=4x\` (\`m=23\`)" "bin_ring256_mtab4x" 23 "r256_m4x"
