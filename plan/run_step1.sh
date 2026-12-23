#!/bin/zsh
set -euo pipefail
PLAN="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:-./enwik9}"
ARCH="$PLAN/enwik9_base_m23.bin"
DEC="$PLAN/enwik9_base_m23.dec"

echo "=== STEP 1: Full 1 GB enwik9 graph baseline (m=23, ring=16MB, mtab=1x) ==="
date
ENC_OUT=$("$PLAN/bin_base" c 23 "$SRC" "$ARCH" 2>"$PLAN/step1_enc.stderr")
echo "$ENC_OUT"
DEC_OUT=$("$PLAN/bin_base" d 23 "$ARCH" "$DEC" 2>"$PLAN/step1_dec.stderr")
echo "$DEC_OUT"
if cmp -s "$SRC" "$DEC"; then
  CMP_RES="PASS"
  rm -f "$DEC"
else
  CMP_RES="FAIL"
fi
echo "CMP=$CMP_RES"
date

python3 - "$ENC_OUT" "$DEC_OUT" "$CMP_RES" "$PLAN/../experiments.md" <<'PY'
import sys, re, datetime
enc, dec, cmp_res, md = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
def get(s, k):
    m = re.search(rf'{k}=([0-9.]+)', s)
    return m.group(1) if m else "?"
arch = int(get(enc, 'arch'))
bpb = float(get(enc, 'bpb'))
es = float(get(enc, 'secs'))
ds = float(get(dec, 'secs'))
rss = max(float(get(enc, 'rss_mb')), float(get(dec, 'rss_mb')))
today = datetime.date.today().isoformat()
row = f"| {today} | `enwik9` (1 GB) | Baseline (`m=23, ring=16MB, mtab=1x`) | {arch:,} | {bpb:.4f} | {es:.1f} | {ds:.1f} | {rss:.0f} | {cmp_res} |\n"
open(md, "a").write(row)
print("Logged to experiments.md:", row.strip())
PY
