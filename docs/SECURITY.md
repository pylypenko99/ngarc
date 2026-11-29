# Security Architecture & Threat Model

`ngarc` is designed to be safe against both **passive attackers** inspecting encrypted archives and **untrusted / malicious archives** passed to `list`, `test`, or `extract`.

---

## 1. Cryptographic Primitives & Design

All cryptography comes directly from Zig `0.17.1`'s standard library (`std.crypto`) — zero third-party crypto dependencies.

| Role | Primitive | Parameters |
|---|---|---|
| Key Derivation (KDF) | `Argon2id` | Default: `m = 64 MiB`, `t = 3`, `p = 1` (`--kdf-fast`: `m = 19 MiB`, `t = 2`, `p = 1`) |
| Authenticated Encryption | `XChaCha20-Poly1305` | 256-bit key, 192-bit nonce, 128-bit Poly1305 tag |
| Integrity Hashing | `BLAKE3-256` | Per-block raw hash, per-file content hash, plaintext manifest hash |
| Key Zeroization | `std.crypto.secureZero` | Derived key material wiped on `ArchiveReader.deinit` and `packToFile` exit |

### Authenticated Coverage (Tamper Resistance)
- **Encrypted archives:**
  - Every data block is encrypted with a unique domain-separated nonce `(DOMAIN_BLOCK=0x01, block_idx)` and authenticates `"NGA1-BLK" || block_idx || BlockHeader` as AEAD AAD. Reordering, duplicating, truncating, or altering a block header fails authentication.
  - The compressed manifest is encrypted with `(DOMAIN_MANIFEST=0x02, 0)` and authenticates `"NGA1-MAN" || FixedHeader || EncHeader || ManifestHeader` as AEAD AAD. Modifying *any* bit of the public header, salt, nonce, KDF parameters, flags, or manifest fails authentication immediately before decompression.
- **Plaintext archives:**
  - The manifest is checked against its trailing `BLAKE3-256` digest.
  - Every decompressed block is checked against its manifest `raw_blake3`, and every extracted file is streamed through a second `BLAKE3-256` check against `entry.blake3`. On mismatch, partial extracted files are automatically deleted via `errdefer`.

### Metadata Confidentiality
When encrypted, the unencrypted `FixedHeader` + `EncHeader` expose only:
- format version & flags (`solid`, `encrypted`, `has_symlinks`),
- total block count, total entry count, manifest byte offset & stored length,
- salt, base nonce, and Argon2id parameters.

All filenames, directory hierarchy, per-file sizes, permissions, timestamps, symlink targets, codec IDs, and `BLAKE3` hashes are encrypted inside the manifest and are completely hidden without the password.

---

## 2. Defenses Against Untrusted Archives

### Zip-Slip & Path Normalization (`src/path_safety.zig`)
Every archive path is validated on `open`, `verifyAll`, and `extractToDir` **before any filesystem mutation occurs**:
- Rejects empty paths, leading `/` or `\`, `.` and `..` path segments.
- Rejects NUL bytes and ASCII control characters (`< 0x20`).
- Rejects Windows drive-letter prefixes (`C:...`) and UNC paths.
- Rejects Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`, with or without extensions) when extracting on Windows.

### Symlink Attack Mitigations (`src/archive.zig`, `src/path_safety.zig`)
1. **Extraction ordering:** Entries are extracted strictly in 3 phases — **directories → regular files → symlinks** — so an archive cannot extract a symlink directory first and then write files through it.
2. **Symlink root-escape check:** By default (`allow_unsafe_symlinks = false`), any symlink whose target is absolute or walks above the extraction root (e.g., `a/link -> ../../etc/passwd`) is rejected with `UnsafeSymlinkTarget` before anything is written. Explicit opt-in requires `--unsafe-symlinks`.
3. **Pre-existing symlink-parent check:** Before creating any directory, file, or symlink, `ensureSafeParents` walks every intermediate path component under the destination directory using `statFile(..., .{ .follow_symlinks = false })` and aborts with `SymlinkParentBlocked` if any component (or the target directory itself) is a symlink.
4. **No symlink overwrite-follow:** Existing targets are checked with `.follow_symlinks = false`; with `-f/--overwrite`, an existing symlink is unlinked rather than written through.

### Resource / DoS Bounds
- **KDF parameter caps:** `EncHeader.parse` enforces `1 <= t <= 64`, `64 KiB <= m <= 2 GiB`, `1 <= p <= 64`, and `m / 8 >= p` before invoking Argon2id.
- **Size caps:** Single blocks are capped at `32 MiB`; raw manifests are capped at `128 MiB`; manifest lengths are checked against actual file size before allocation.
- **Permission sanitization:** On POSIX, restored modes are masked with `& 0o777` (stripping `setuid`, `setgid`, and `sticky` bits).
- **Cyclic symlink protection:** When packing with `--follow-symlinks`, the walker tracks active ancestor inodes and enforces a depth limit (`128`) to prevent infinite recursion on directory cycles.

---

## 3. Password Handling Best Practices

- Prefer `--password-env VAR` or `--password-stdin` over `-p <password>`: command-line arguments are visible to other local users via process listings (`ps` / `/proc`).
- Keep the default Argon2id profile (`64 MiB, t=3`) for archival backups; use `--kdf-fast` (`19 MiB, t=2`) only when lower latency or constrained RAM is needed.

---

## 4. Non-Goals & Caveats

- `ngarc` protects confidentiality and integrity at rest, **not** deniability or length-hiding (total archive size, block count, and entry count remain visible in the fixed header).
- Compression is applied *before* encryption (standard for encrypted archivers like 7z/age+tar). Do not combine attacker-controlled plaintext and secrets in the same solid encrypted block if a CRIME/BREACH-style chosen-plaintext length oracle applies to your threat model.
- `ngarc` has not undergone an independent third-party cryptographic audit.
