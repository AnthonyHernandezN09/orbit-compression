# Orbit

Orbit is an experimental lossless data compressor written in C++17. It explores adaptive context mixing and structural modeling and long-range prediction.

Its current engine Orbit Graph compresses the 1,000,000,000-byte `enwik9` Wikipedia corpus to 144,458,502 bytes for an 85.554% reduction with byte-for-byte verified decompression.

It runs on a single CPU core with no pretrained models and no external dictionaries.

## Architecture

Orbit includes two generations in this repo:

- Orbit v1 to v5 (`orbit-v1.cpp` to `orbit-v5.cpp`): early standalone bit-level context mixers with a match model and arithmetic coder.
- Orbit Graph (`graph/graph.cpp` and `plan/graph_exp.cpp` with `plan/runner.cpp`): splits MediaWiki XML into article metadata and category/link graph data and prose. It then encodes each stream with an adaptive bit-level context mixer and match model and arithmetic coder.

Note on what was active in the benchmarked run: Orbit Graph supports link-graph modeling but the reported `gmode=15` run disabled ordinary link extraction through its frequency thresholds. The full `enwik9` log recorded 243,427 articles and 375,443 category edges and 0 link edges.

## Full-File Benchmarks (`enwik9` 1,000,000,000 bytes)

| Engine | Archive Size | Reduction | Bits/Byte | Encode CPU Time | Decode CPU Time | Peak RSS | Verified (`cmp`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Orbit v5 | 157,259,710 B | 84.274% | 1.2581 | 55m 03s (3,302.8 s) | 48m 46s (2,926.0 s) | 1,060 MB | PASS |
| Orbit Graph | 144,458,502 B | 85.554% | 1.1557 | ~2h 08m | Pending remeasurement | 2,802 MB | PASS |

Orbit Graph produces an 8.14% smaller archive than Orbit v5 on full `enwik9`.

## Experimental Slice Benchmarks (`350-550` 200,000,000 bytes)

Warning: this 200 MB slice (`enwik9` bytes 350,000,000 to 550,000,000) is census-heavy and does not represent full `enwik9`. Do not compare slice numbers with full-file numbers.

| Engine | Config | Archive Size | Reduction | Bits/Byte | Encode Time | Decode Time | Peak RSS | Verified (`cmp`) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Orbit Graph | `m=23` `ring=16 MB` | 22,173,064 B | 88.913% | 0.8869 | 26m 49s (1,608.8 s) | Not reported | 1,868 MB | PASS |
| Orbit Graph | `m=25` `ring=16 MB` | 21,742,493 B | 89.129% | 0.8697 | 32m 44s (1,964.0 s) | 49m 41s (2,980.6 s) | 3,216 MB | PASS |

On this slice `m=25` is 430,571 bytes (1.94%) smaller than `m=23`. Full-file confirmation is still needed.

See [experiments.md](experiments.md) for the verified run log.

## Reproducibility

`enwik9` (1 GB) is not included in this repo. Download it from [mattmahoney.net](http://mattmahoney.net/dc/textdata.html).

Hardware and compilers used:
- Orbit v5: Intel Core i5-4570T with `g++ 14.2.0` (`-O3 -march=native -std=c++17`)
- Orbit Graph: Apple M5 with `clang++` (`-O3 -march=native -std=c++17`)

Build and run Orbit Graph:
```sh
g++ -O3 -march=native -std=c++17 plan/runner.cpp -o plan/bin_base
./plan/bin_base c 23 enwik9 enwik9_base_m23.bin
./plan/bin_base d 23 enwik9_base_m23.bin enwik9_base_m23.dec
cmp enwik9 enwik9_base_m23.dec && echo "EXACT MATCH"
```

Build and run Orbit v5:
```sh
g++ -O3 -march=native -std=c++17 orbit-v5.cpp -o v5
./v5 c enwik9 enwik9_v5.orb 0 1000000000 24 24 4
./v5 d enwik9_v5.orb enwik9_v5.dec
cmp enwik9 enwik9_v5.dec && echo "EXACT MATCH"
```

## Limitations

- Orbit Graph results are from a single machine.
- The `350-550` slice is census-heavy and cannot be extrapolated to full `enwik9`.
- Wall-clock times from runs with system sleep or interruption are not reported as clean CPU time.
- Current benchmarks use classical adaptive predictors. Neural prediction and other structural models are still being tested.
- Reported archive sizes exclude the decompressor executable.

## Roadmap

Active work focuses on testing larger context tables (`m=25`) and larger ring buffers and match tables on full `enwik9` along with exploring stronger structural models.

## License

MIT
