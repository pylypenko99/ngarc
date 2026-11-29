# Compression Codecs & Solid Archiving Strategy

`ngarc` integrates both v6 lossless compression prototypes from [**`nextgen-codecs`**](https://github.com/pylypenko99/nextgen-codecs) together with an automatic `store` bypass for incompressible data.

---

## 1. Supported Codecs

### `fgp6` — Prototype 1 v6 (Fuzzy Grammar & Pareto DP)
- **Window:** Up to `32 MB` dynamic sliding window (default `ngarc` block size: `16 MiB`).
- **Pre-filters:** Automatic x86 BCJ call/jump translation and stride-N binary record delta coding.
- **Parser:** Branchless 4-byte binary-tree (`BT4`) match finder with Pareto-optimal backward dynamic programming and fuzzy XOR-patch encoding (capturing near-matches that differ by a few bytes).
- **Entropy:** Vectorized 8-way interleaved tANS with decode-cost-aware literal modes (`flat`, `ctx8`, `order-1`).
- **Decoder:** Two-pass prefetching decoder with single-`vpshufb` XMM repcode rotation, achieving **575–2,397 MB/s** single-threaded decode speed on x86_64 AVX2.
- **Best for:** General purpose archives, source code, binaries/ELF/PE executables, JSON, mixed workloads, and fast extraction.

### `mbw6` — Prototype 2 v6 (128-Cursor Multi-Threaded BWT)
- **Block Size:** Up to `12 MB` balanced blocks (default `ngarc` block size for `mbw6`/`best`: `12 MB`).
- **Pipeline:** Segmented pre-filters + LZP pre-pass + linear-time SA-IS BWT + 4-stripe 3-context M1FF2 + Selector 8-way tANS.
- **Decoder:** 128 parallel inverse-BWT cursors (`multi_cursor_mt`), delivering **110–677 MB/s** multi-threaded decode while preserving BWT-class compression ratios.
- **Best for:** Natural language prose, logs, XML/JSON/CSV, structured telemetry, and maximum ratio on text-heavy archives.

### `store` — Uncompressed Passthrough
- Stores raw block bytes verbatim with `BLAKE3-256` (and optional AEAD encryption).
- Automatically selected whenever a compressed block is not strictly smaller than the raw block, when block size `< 64 B`, or when the incompressible bypass triggers.

---

## 2. Codec Policies (`-c / --codec`)

| Policy | Default Block Size | Behavior |
|---|---:|---|
| `auto` *(default)* | `16 MiB` | Uses `store` if extension is known-incompressible or sampled Shannon entropy `> 7.90 b/B`; otherwise compresses with `fgp6` (falling back to `store` if not smaller). |
| `best` (`hybrid`) | `12 MB` | Same incompressible bypass, otherwise runs **both** `fgp6` and `mbw6` per block and writes whichever produces fewer bytes (or `store` if neither shrinks). |
| `fgp6` (`p1`, `fuzzy`) | `16 MiB` | Always tries `fgp6` (with `store` fallback if incompressible). |
| `mbw6` (`p2`, `bwt`) | `12 MB` | Always tries `mbw6` (with `store` fallback if incompressible). |
| `store` (`none`) | `16 MiB` | Always stores raw bytes without attempting compression. |

---

## 3. Solid Sorting & Incompressible Isolation

In `--solid` mode (enabled by default):
1. **Deterministic entry grouping:** Directories come first, then symlinks, then regular files sorted by:
   `(incompressible_extension, case_insensitive_extension, archive_path)`.
2. **Cross-file dictionary sharing:** Files of the same type (e.g., all `.zig`, `.c`, `.json`, `.md` files) land consecutively inside the same `12–16 MiB` block so both `FGP6` and `MBW6` exploit cross-file redundancy.
3. **Clean incompressible boundaries:** Known already-compressed extensions (`.jpg`, `.png`, `.webp`, `.avif`, `.mp4`, `.mkv`, `.mp3`, `.opus`, `.flac`, `.zip`, `.7z`, `.gz`, `.xz`, `.zst`, `.nga`, `.woff2`, etc.) flush the current compressible block before starting their own block. This avoids polluting solid compression dictionaries with random bytes and avoids wasting CPU compressing media files.
4. **Entropy probe:** Even for unknown extensions (e.g. `.bin`, `.dat`), `auto` and `best` sample up to 16 KiB across 4 offsets (start, 1/3, 2/3, end) and skip compression immediately if Shannon entropy exceeds `7.90 bits/byte`.

In `--no-solid` mode, each file gets its own block(s), trading some cross-file ratio for independent per-file random extraction.

---

## 4. Reference Codec Benchmarks

From [`nextgen-codecs`](https://github.com/pylypenko99/nextgen-codecs) (Intel Core i7-8550U, 4C/8T AVX2/BMI2, `perf stat -r 5`, 100% `cmp`-verified):

| Dataset | Size | `zstd --ultra -22 -T1` | **`FGP6`** (Size \| Enc \| 1T Dec) | **`MBW6`** (Size \| Enc \| MT Dec) |
|---|---:|---:|---|---|
| `A_json` | 4.00 MiB | `369,944 B` | **`348,096 B`** \| `2.66 MB/s` \| `1,048 MB/s` | `357,108 B` \| `12.3 MB/s` \| `158 MB/s` |
| `B_struct` | 4.00 MiB | `859,262 B` | `318,794 B` \| `20.34 MB/s` \| `927 MB/s` | **`296,017 B`** \| `72.0 MB/s` \| `247 MB/s` |
| `C_prose` | 4.00 MiB | `83,392 B` | `77,677 B` \| `5.95 MB/s` \| `2,397 MB/s` | **`52,351 B`** \| `210.3 MB/s` \| `677 MB/s` |
| `D_zigstd` | 4.00 MiB | `493,442 B` | **`491,725 B`** \| `3.04 MB/s` \| `868 MB/s` | `492,263 B` \| `12.8 MB/s` \| `159 MB/s` |
| `E_elf` | 4.00 MiB | `590,787 B` | **`541,869 B`** \| `6.22 MB/s` \| `705 MB/s` | `706,215 B` \| `26.8 MB/s` \| `123 MB/s` |
| `F_x86` | 4.00 MiB | `1,355,340 B` | **`1,345,439 B`** \| `3.89 MB/s` \| `575 MB/s` | `1,367,161 B` \| `10.4 MB/s` \| `120 MB/s` |
| `L1_zigstd_full` | 16.41 MiB | `2,291,796 B` | **`2,285,361 B`** \| `2.78 MB/s` \| `983 MB/s` | `2,415,258 B` \| `10.9 MB/s` \| `150 MB/s` |
| `L2_zigbin_32M` | 24.57 MiB | `5,728,578 B` | **`5,544,615 B`** \| `3.42 MB/s` \| `685 MB/s` | `6,136,604 B` \| `12.6 MB/s` \| `121 MB/s` |
| `L3_x86_32M` | 20.15 MiB | `5,043,570 B` | **`4,896,961 B`** \| `3.27 MB/s` \| `658 MB/s` | `5,141,533 B` \| `11.4 MB/s` \| `110 MB/s` |
