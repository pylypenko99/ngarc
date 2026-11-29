# `nextgen-codecs`

Pure, zero-dependency Zig (`0.17.1`) lossless compression library & CLI featuring two next-generation v6 codecs:

- **Prototype 1 v6 (`FGP6` — Fuzzy Grammar & Pareto DP):** 32 MB dynamic-window branchless BT4 matcher + Pareto-optimal backward DP + fuzzy XOR-patch sequences + adaptive literal entropy (`flat` / `ctx8` / `order-1` 8-way tANS) + single-`vpshufb` AVX2 prefetch decoder.
- **Prototype 2 v6 (`MBW6` — 128-Cursor Multi-Threaded BWT):** Segmented pre-filters (x86 BCJ, auto-stride delta) + LZP + 12 MB balanced-block SA-IS BWT with 128 parallel inverse cursors + 4-stripe 3-context M1FF2 + Selector 8-way tANS.

> Looking for a full-featured encrypted solid file archiver built on top of these codecs? See [**`ngarc`**](https://github.com/pylypenko99/ngarc).

---

## Benchmarks (`27 / 27` Wins vs `zstd --ultra -22 -T1`)

Measured on Intel Core i7-8550U (4C/8T, AVX2/BMI2) with `perf stat -r 5` and 100% `cmp` round-trip verification. Every cell simultaneously beats `zstd --ultra -20 / -21 / -22 -T1` in **compressed size**, **1-thread encode speed**, and **1-thread decode CPU cycles** (`cycles:u`).

### 4 MB Suite (`4,194,304 B` each)

| Dataset | `zstd --ultra -22 -T1` (Size \| Enc \| `cycles:u`) | **Proto 1 v6 `FGP6`** (Size \| Enc \| `cycles:u` / In-Proc) | **Proto 2 v6 `MBW6`** (Size \| Enc \| MT Dec) | `xz -6` (Ref) |
|---|---|---|---|---|
| `A_json` | `369,944 B` \| `2.46 MB/s` \| `11.57M` | **`348,096 B`** \| **`2.66 MB/s`** \| **`10.65M`** (`1,048 MB/s`) | `357,108 B` \| `12.3 MB/s` \| `158 MB/s` | `343,404 B` |
| `B_struct` | `859,262 B` \| `1.61 MB/s` \| `25.68M` | **`318,794 B`** \| **`20.34 MB/s`** \| **`11.78M`** (`927 MB/s`) | **`296,017 B`** \| `72.0 MB/s` \| `247 MB/s` | `632,480 B` |
| `C_prose` | `83,392 B` \| `0.45 MB/s` \| `5.17M` | **`77,677 B`** \| **`5.95 MB/s`** \| **`3.48M`** (`2,397 MB/s`) | **`52,351 B`** \| `210.3 MB/s` \| `677 MB/s` | `96,940 B` |
| `D_zigstd` | `493,442 B` \| `2.10 MB/s` \| `14.14M` | **`491,725 B`** \| **`3.04 MB/s`** \| **`13.97M`** (`868 MB/s`) | `492,263 B` \| `12.8 MB/s` \| `159 MB/s` | `487,060 B` |
| `E_elf` | `590,787 B` \| `2.02 MB/s` \| `18.97M` | **`541,869 B`** \| **`6.22 MB/s`** \| **`16.61M`** (`705 MB/s`) | `706,215 B` \| `26.8 MB/s` \| `123 MB/s` | `518,536 B` |
| `F_x86` | `1,355,340 B` \| `2.75 MB/s` \| `25.91M` | **`1,345,439 B`** \| **`3.89 MB/s`** \| **`22.86M`** (`575 MB/s`) | `1,367,161 B` \| `10.4 MB/s` \| `120 MB/s` | `1,275,076 B` |

### Large Real-World Suite (`16–25 MB`, 32 MB Window)

| Dataset | `zstd --ultra -22 -T1` (Size \| Enc \| `cycles:u`) | **Proto 1 v6 `FGP6`** (Size \| Enc \| `cycles:u` / In-Proc) | **Proto 2 v6 `MBW6` (12M bal.)** | `xz -6` (Ref) |
|---|---|---|---|---|
| `L1_zigstd_full` (16.41 MB) | `2,291,796 B` \| `2.14 MB/s` \| `67.96M` | **`2,285,361 B`** \| **`2.78 MB/s`** \| **`57.77M`** (`983 MB/s`) | `2,415,258 B` \| `10.9 MB/s` \| `150 MB/s` | `2,246,576 B` |
| `L2_zigbin_32M` (24.57 MB) | `5,728,578 B` \| `2.11 MB/s` \| `140.24M` | **`5,544,615 B`** \| **`3.42 MB/s`** \| **`124.40M`** (`685 MB/s`) | `6,136,604 B` \| `12.6 MB/s` \| `121 MB/s` | `5,373,028 B` |
| `L3_x86_32M` (20.15 MB) | `5,043,570 B` \| `2.14 MB/s` \| `128.14M` | **`4,896,961 B`** \| **`3.27 MB/s`** \| **`104.34M`** (`658 MB/s`) | `5,141,533 B` \| `11.4 MB/s` \| `110 MB/s` | `4,776,328 B` |

---

## Architecture

| Module | Role |
|---|---|
| [`src/fuzzy_grammar.zig`](src/fuzzy_grammar.zig) | Prototype 1 v6 (`FGP6`): 32 MB dynamic-window BT4 matcher, Pareto backward DP, fuzzy XOR patches, single-`vpshufb` XMM repcode rotation, prefetching 2-pass decoder |
| [`src/multicursor_bwt.zig`](src/multicursor_bwt.zig) | Prototype 2 v6 (`MBW6`): 12 MB balanced blocks, 128-cursor parallel inverse BWT, 4-stripe 3-context M1FF2 |
| [`src/tans.zig`](src/tans.zig) | Vectorized 8-way interleaved tANS, 4+4 selector tANS (`decompressSelector8`), zero-copy `readHeaderInto`, fast-word Order-1 decoder |
| [`src/sais.zig`](src/sais.zig) | Linear-time SA-IS suffix array construction for BWT |
| [`src/filters.zig`](src/filters.zig) | Automatic reversible pre-filters (x86 BCJ call/jmp, stride-N binary struct delta) |
| [`src/lzp.zig`](src/lzp.zig) | Fast LZP pre-pass for BWT blocks |

---

## Using as a Zig Package

Requires **Zig `0.17.1`**.

```bash
zig fetch --save https://github.com/pylypenko99/nextgen-codecs/archive/refs/tags/v1.0.0.tar.gz
```

In your `build.zig`:
```zig
const codecs_dep = b.dependency("nextgen_codecs", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("nextgen_codecs", codecs_dep.module("nextgen_codecs"));
```

In your Zig code:
```zig
const ng = @import("nextgen_codecs");

// Prototype 1 v6 (FGP6)
const p1 = try ng.fuzzy_grammar.compress(gpa, input);
defer gpa.free(p1.archive);
const decoded1 = try ng.fuzzy_grammar.decompress(gpa, p1.archive);
defer gpa.free(decoded1);

// Prototype 2 v6 (MBW6)
const p2 = try ng.multicursor_bwt.compress(gpa, input);
defer gpa.free(p2.archive);
const decoded2 = try ng.multicursor_bwt.decompress(gpa, p2.archive, .multi_cursor_mt);
defer gpa.free(decoded2);
```

---

## Building & Running Tests

```bash
# Run all 12 unit, edge-case, multi-block, and corruption tests (zero leaks verified)
zig build test --summary all

# Build optimized CLI
zig build -Doptimize=ReleaseFast

# Run built-in 4 MB synthetic benchmark suite
./zig-out/bin/nextgen_codecs bench

# Benchmark both codecs on any real file
./zig-out/bin/nextgen_codecs file path/to/file

# Compress / decompress individual files
./zig-out/bin/nextgen_codecs compress-p1 input.bin output.fgp
./zig-out/bin/nextgen_codecs decompress-p1 output.fgp restored.bin

./zig-out/bin/nextgen_codecs compress-p2 input.bin output.mbw
./zig-out/bin/nextgen_codecs decompress-p2 output.mbw restored.bin
```

## License

[MIT](LICENSE)
