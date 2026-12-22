# Orbit

My experimental lossless bit-level compressor in C++ (`orbit-v1.cpp` through `orbit-v5.cpp`).

`v5` is an early prototype. It is just a context mixer, match model, and arithmetic coder. No PPM, no neural net, and no word dictionary yet.

## Build & Run

```sh
g++ -O3 -march=native -std=c++17 orbit-v5.cpp -o v5
```

Compress `enwik9` (1 GB, not included, grab it [here](http://mattmahoney.net/dc/textdata.html)):
```sh
./v5 c enwik9 enwik9_v5.orb 0 1000000000 24 24 4
```

Decompress and check:
```sh
./v5 d enwik9_v5.orb enwik9_v5.dec
cmp enwik9 enwik9_v5.dec && echo "EXACT MATCH"
```

## 1 GB `enwik9` Result (`v5`)

- **Size:** 157,259,710 bytes (15.73% of original / 1.258 bpb)
- **Encode time:** 55m 03s (3,302.77s) on an i5-4570T (single-threaded)
- **Decode time:** 48m 46s (2,925.96s)
- **Verification (`cmp`):** `EXACT MATCH` (1,000,000,000 bytes, lossless)

## License

MIT
