# Verified Experiment Log

Only runs with a passing `cmp` check are listed here.

- `enwik9`: full 1,000,000,000 bytes
- `350-550`: `enwik9[350,000,000 : 550,000,000]` (200,000,000 bytes; includes census-heavy pages and is not representative of full `enwik9`)

## Verified Runs

| Date | Engine | Data | Config | Archive Bytes | % of Original | bpb | Peak RSS (MB) | `cmp` |
|---|---|---|---|---:|---:|---:|---:|---|
| 2026-12-22 | Orbit v5 | `enwik9` (1 GB) | `m=24, mode=24, rate=4` | 157,259,710 | 15.726% | 1.2581 | 1,060 | PASS |
| 2026-12-22 | Orbit Graph | `enwik9` (1 GB) | `m=23, ring=16MB, mtab=1x, no neural` | 144,458,502 | 14.446% | 1.1557 | 2,802 | PASS |
| 2026-12-22 | Orbit Graph | `350-550` (200 MB) | `m=23, ring=16MB, mtab=1x, no neural` | 22,173,064 | 11.087% | 0.8869 | 1,868 | PASS |
| 2026-12-23 | Orbit Graph | `350-550` (200 MB) | `m=25, ring=16MB, mtab=1x, no neural` | 21,742,493 | 10.871% | 0.8697 | 3,216 | PASS |

Notes:
- On the `350-550` slice, `m=25` saved 430,571 bytes (1.94%) over `m=23`.
- `ring=256MB` (`m=23`) and `ring=256MB + mtab=4x` (`m=23`) are not yet verified.
