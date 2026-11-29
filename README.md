# `ngarc` — Cross-Platform Next-Gen Archiver

[![CI](https://github.com/pylypenko99/ngarc/actions/workflows/ci.yml/badge.svg)](https://github.com/pylypenko99/ngarc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/pylypenko99/ngarc)](https://github.com/pylypenko99/ngarc/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure, zero-dependency Zig (`0.17.1`) cross-platform file archiver built on [**`nextgen-codecs`**](https://github.com/pylypenko99/nextgen-codecs). Packs directories, symlinks, and multi-gigabyte files into solid or non-solid **`.nga` v1** archives with dual v6 compression (`FGP6` + `MBW6`), per-block and per-file **`BLAKE3-256`** integrity verification, and optional full-archive **`Argon2id` + `XChaCha20-Poly1305`** authenticated encryption (with zero filename leakage).

---

## Highlights

- **Dual Next-Gen Codecs ([`docs/CODECS.md`](docs/CODECS.md)):**
  - **`fgp6`** (*Prototype 1 v6*): 32 MB dynamic-window BT4 + Pareto DP + Fuzzy XOR Patch + single-`vpshufb` AVX2 prefetch decoder. Beats `zstd --ultra -22 -T1` simultaneously in size, encode speed, and 1T decode cycles (`27/27` across 4 MB & 16–25 MB suites).
  - **`mbw6`** (*Prototype 2 v6*): 12 MB balanced-block 128-cursor multi-threaded BWT + 4-stripe M1FF2 + Selector 8-way tANS — excels on prose, JSON, logs, and structured records.
  - **`auto`** *(default)*: automatically bypasses already-compressed extensions & high-entropy blocks (`> 7.90 b/B`) straight to `store`, compressing everything else with `fgp6` + automatic `store` fallback.
  - **`best`**: hybrid per-block race — runs both `fgp6` and `mbw6` and keeps the strictly smaller block.
- **Solid & Non-Solid Multi-Extent Blocks ([`docs/FORMAT.md`](docs/FORMAT.md)):**
  - In solid mode, files are sorted by `(incompressible, extension, path)` so related files share dictionary context, while incompressible media is isolated into separate `store` blocks.
  - Large files stream across multiple block extents with bounded RAM; a 1-block cache ensures solid blocks are decoded once during extraction and verification.
- **Authenticated Encryption & Integrity ([`docs/SECURITY.md`](docs/SECURITY.md)):**
  - Every data block and every individual file is verified with `BLAKE3-256`.
  - Optional password encryption uses **`Argon2id`** (default `64 MiB, t=3, p=1`, or `--kdf-fast` OWASP baseline `19 MiB, t=2, p=1`) + **`XChaCha20-Poly1305`** encrypting both all data blocks and the entire manifest — hiding filenames, sizes, timestamps, and hashes.
  - Fixed header, encryption header, block indices, and block headers are cryptographically bound into AEAD AAD.
- **Hardened Cross-Platform Extraction:**
  - Strict Zip-Slip protection (`..`, absolute paths, Windows drive prefixes, reserved device names, control chars).
  - Symlink root-escape blocking (opt-in `--unsafe-symlinks`) and symlink-parent traversal protection (`O_NOFOLLOW` / `lstat` checks on every intermediate segment and directory entry).
  - Preserves POSIX `0o777` permissions (stripped of suid/sgid), Windows `READONLY` attribute, UTC nanosecond `mtime` (applied bottom-up to directories), empty dirs, and symlinks.
- **Zero External Dependencies:** Single static/standalone binary (~0.8–1.3 MB stripped) for Linux, Windows, and macOS on both `x86_64` and `aarch64`.

---

## Prebuilt Binaries

Download from [**GitHub Releases**](https://github.com/pylypenko99/ngarc/releases/latest) (all binaries verified with `SHA256SUMS.txt`):

| Platform | Architecture | Binary |
|---|---|---|
| Linux (static musl) | `x86_64` | `ngarc-linux-x86_64` |
| Linux (static musl) | `aarch64` | `ngarc-linux-aarch64` |
| Windows | `x86_64` | `ngarc-windows-x86_64.exe` |
| Windows | `aarch64` | `ngarc-windows-aarch64.exe` |
| macOS | `x86_64` (Intel) | `ngarc-macos-x86_64` |
| macOS | `aarch64` (Apple Silicon) | `ngarc-macos-aarch64` |

---

## Quick Start

```bash
# Pack a directory (solid mode, smart auto codec)
ngarc pack backup.nga ./my_project

# Pack with hybrid best mode (races FGP6 vs MBW6 per block)
ngarc pack -c best release.nga ./src ./assets -x "*.tmp" -x ".git"

# Pack an encrypted archive using a password from an environment variable
NGARC_PW='correct-horse-battery-staple' \
  ngarc pack --password-env NGARC_PW vault.nga ./private_docs

# Or pipe password via stdin with the faster OWASP Argon2id profile
printf '%s\n' "$SECRET" | ngarc pack --password-stdin --kdf-fast vault.nga ./private_docs

# Inspect archive header (works without password even on encrypted archives!)
ngarc info vault.nga

# List entries & verify every block + file BLAKE3 checksum in memory
ngarc list backup.nga
ngarc test backup.nga

# Extract full archive or only selected paths/globs
ngarc extract backup.nga -o ./restored
ngarc extract backup.nga "*.zig" "docs" -o ./partial

# Benchmark FGP6 vs MBW6 vs best on any file
ngarc bench ./path/to/file
```

---

## CLI Reference

```
ngarc pack    <archive.nga> <paths...> [options]     (aliases: a, c, create)
ngarc extract <archive.nga> [filters...] [options]   (aliases: x, unpack)
ngarc list    <archive.nga> [filters...] [options]   (aliases: l, ls)
ngarc test    <archive.nga> [options]                (alias: t)
ngarc info    <archive.nga> [options]                (alias: i)
ngarc bench   <file>                                 Compare fgp6 vs mbw6 vs best
ngarc version | --help
```

### Pack Options
| Flag | Description |
|---|---|
| `-c, --codec <mode>` | Codec policy: `auto` *(default)*, `best`, `fgp6`, `mbw6`, `store` |
| `-b, --block-size <MB>` | Block size in MiB (`1..32`; default `16` for `fgp6`/`auto`, `12` for `mbw6`/`best`) |
| `--solid` / `--no-solid` | Enable/disable solid cross-file blocks *(default: `--solid`)* |
| `-x, --exclude <glob>` | Exclude matching paths or directory names (repeatable) |
| `--follow-symlinks` | Follow symlinks and archive targets as regular files/dirs (cycle-safe) |
| `--kdf-fast` | Use Argon2id OWASP fast baseline (`19 MiB, t=2`) instead of `64 MiB, t=3` |
| `-f, --overwrite` | Overwrite existing output archive file |

### Extract Options
| Flag | Description |
|---|---|
| `-o, --output <dir>` | Destination directory *(default: current working directory)* |
| `-f, --overwrite` | Overwrite existing destination files/symlinks (including read-only files) |
| `--no-preserve-meta` | Skip restoring permissions and modification timestamps |
| `--unsafe-symlinks` | Allow extracting symlinks pointing outside extraction root |

### Encryption & General Options
| Flag | Description |
|---|---|
| `-p, --password <pw>` | Password for encryption/decryption *(prefer env/stdin on shared hosts)* |
| `--password-env <VAR>` | Read password from environment variable `VAR` |
| `--password-stdin` | Read password from the first line of `stdin` |
| `-q, --quiet` | Minimal output |
| `-v, --verbose` | Verbose output |

---

## Building from Source

Requires **Zig `0.17.1`**. Dependencies are fetched automatically by Zig's package manager from [`nextgen-codecs`](https://github.com/pylypenko99/nextgen-codecs).

```bash
git clone https://github.com/pylypenko99/ngarc.git
cd ngarc

# Run all 12 unit & integration tests (leak-checked via std.testing.allocator)
zig build test --summary all

# Build native ReleaseFast binary -> zig-out/bin/ngarc
zig build -Doptimize=ReleaseFast

# Cross-compile all 6 stripped ReleaseFast binaries -> zig-out/releases/
zig build release-all

# Build the 7-Zip format plugin -> zig-out/7zip/nga.dll
zig build 7z
```

### 7-Zip Plugin

`nga.dll` is an out-of-process-free 7-Zip format handler: copy it into the `Formats` folder next to
`7z.exe` (`C:\Program Files\7-Zip\Formats\nga.dll`; the folder may need to be created as admin).
7-Zip (`7z.exe`, `7zFM.exe`, `7zG.exe`) then treats `.nga` as a native archive type and gains the
`nga` type switch:

```bash
7z a -tnga out.nga dir/            # create (all codecs: -mm=fgp6|mbw6|store|auto|best)
7z a -tnga -psecret out.nga dir/   # encrypt (Argon2id + XChaCha20-Poly1305)
7z l out.nga                       # list / browse in the file manager
7z t out.nga                       # BLAKE3-verified integrity test
7z x -psecret out.nga -oout/       # extract
```

Creation requires a seekable output stream (the fixed header is patched at offset 0 last), exactly
like 7-Zip's own `.7z` handler, so `7z a -so` reports "Not implemented".

7-Zip's **GUI** builds the "Method", "Solid" and "Encryption" controls from a format-name table
compiled into `CompressDialog.cpp` (7z, Zip, GZip, BZip2, xz, Tar, wim, Hash), so a stock build shows
no method list for `nga` — a GUI limitation, not a plugin one. Without patching, use the command line
above or type the switches into the dialog's **Parameters** field, which is forwarded to the handler
as `ISetProperties`: `m=mbw6`, `m=fgp6`, `m=store`, `m=best`, `s=off` (non-solid), `s=16m` (block
size). Encrypted archives can be created from the command line (`-p…`); in the GUI only extraction
prompts for a password.

To get a real dropdown, apply [`plugin/7zip/7z2600-gui-nga.patch`](plugin/7zip/7z2600-gui-nga.patch)
to the 7-Zip 26.00 sources — it adds an `nga` row with Auto / MBW6 / FGP6 / Copy, the solid block
size combo and the `XChaCha20-Poly1305` label:

```bash
git apply 7z2600-gui-nga.patch
cd CPP/7zip/UI/GUI && nmake NEW_COMPILER=1     # or build GUI.dsp in Visual Studio
# as administrator: replace only the GUI compressor
copy 7zG.exe "C:\Program Files\7-Zip\7zG.exe"
```

Both the file manager's "Add" button and Explorer's "Add to archive…" open the dialog through
`7zG.exe`, so replacing that single binary is enough (`7zFM.exe` needs no patch).

---

## Documentation

- [**`.nga` v1 Binary Format Specification**](docs/FORMAT.md) — exact byte layout, headers, block framing, extents, manifest encoding, and AEAD AAD definitions.
- [**Compression Codecs & Benchmarks**](docs/CODECS.md) — how `FGP6` and `MBW6` work, codec selection heuristics, solid sorting, and benchmark scoreboards.
- [**Security & Threat Model**](docs/SECURITY.md) — encryption details (`Argon2id` + `XChaCha20-Poly1305`), integrity guarantees, Zip-Slip & symlink defenses, and operational best practices.

---

## License

[MIT](LICENSE)
