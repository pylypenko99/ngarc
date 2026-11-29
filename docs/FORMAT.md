# `.nga` v1 (`NGA1`) Container Format Specification

This document specifies version `1` of the `.nga` archive format implemented in [`src/archive.zig`](../src/archive.zig) and [`src/crypto.zig`](../src/crypto.zig).

All multi-byte integers are encoded in **little-endian** byte order.

---

## 1. High-Level File Layout

```text
+---------------------------------------------------------------+
| FixedHeader (32 bytes, offset 0)                              |
+---------------------------------------------------------------+
| EncHeader (68 bytes, ONLY if flags & FLAG_ENCRYPTED != 0)     |
+---------------------------------------------------------------+
| Block 0: BlockHeader (16 B) + Payload (comp or ct || tag16)   |
| Block 1: BlockHeader (16 B) + Payload                         |
| ...                                                           |
| Block N-1                                                     |
+---------------------------------------------------------------+  <- manifest_offset
| ManifestHeader (12 bytes)                                     |
| ManifestBody:                                                 |
|   Plaintext mode: comp_manifest || blake3_256(raw_manifest)   |
|   Encrypted mode: XChaCha20Poly1305(comp_manifest) || tag16   |
+---------------------------------------------------------------+
```

Design goals:
- **Single-pass streaming writer:** blocks are written sequentially without buffering the entire archive in memory; `FixedHeader` at offset `0` is patched once all blocks and the trailing manifest are finalized.
- **Zero metadata leakage when encrypted:** filenames, directory structure, sizes, timestamps, permissions, symlink targets, and content hashes live exclusively inside the encrypted manifest.
- **Fast random & selective extraction:** the manifest's `block_table` provides exact file offsets for every block, allowing selective extraction to decode only blocks referenced by matching files.

---

## 2. `FixedHeader` (32 bytes)

Located at offset `0`.

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 4 | `[4]u8` | `magic` | ASCII `"NGA1"` (`0x4E, 0x47, 0x41, 0x31`) |
| `4` | 2 | `u16` | `version` | Must be `1` |
| `6` | 2 | `u16` | `flags` | Bitmask (see below) |
| `8` | 4 | `u32` | `block_count` | Total number of data blocks (`N`) |
| `12` | 4 | `u32` | `entry_count` | Total number of manifest entries (`E`) |
| `16` | 8 | `u64` | `manifest_offset` | Byte offset of `ManifestHeader` from start of file |
| `24` | 8 | `u64` | `manifest_stored_size` | Total byte length of manifest section (`12 + body_len`) |

### `flags` Bitmask
- `0x0001` (`FLAG_ENCRYPTED`): `EncHeader` is present at offset `32`, and both data blocks and manifest are AEAD-encrypted.
- `0x0002` (`FLAG_SOLID`): Archive was packed in solid mode (files may share blocks).
- `0x0004` (`FLAG_HAS_SYMLINKS`): At least one manifest entry has `kind == symlink`.

---

## 3. `EncHeader` (68 bytes, optional)

Present immediately after `FixedHeader` (offset `32..100`) if and only if `(flags & 0x0001) != 0`.

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 32 | `[32]u8` | `salt` | CSPRNG salt for Argon2id |
| `32` | 24 | `[24]u8` | `base_nonce` | CSPRNG 192-bit base nonce for XChaCha20-Poly1305 |
| `56` | 4 | `u32` | `kdf_t` | Argon2id time cost (iterations), valid range `1..64` |
| `60` | 4 | `u32` | `kdf_m_kib` | Argon2id memory cost in KiB, valid range `64..2097152` (max 2 GiB) |
| `64` | 2 | `u16` | `kdf_p` | Argon2id parallelism lanes, valid range `1..64` and `kdf_m_kib / 8 >= kdf_p` |
| `66` | 2 | `u16` | `cipher_id` | Must be `1` (`XChaCha20-Poly1305`) |

---

## 4. Data Blocks

Each block `i` (`0 <= i < block_count`) starts at `blocks[i].file_offset` and consists of a 16-byte `BlockHeader` followed by `payload_size` bytes.

### `BlockHeader` (16 bytes)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 1 | `u8` | `codec_id` | `0 = store`, `1 = fgp6`, `2 = mbw6` |
| `1` | 3 | `[3]u8` | `reserved` | Zero bytes (`0x00, 0x00, 0x00`) |
| `4` | 4 | `u32` | `raw_size` | Uncompressed block size in bytes (`<= 32 MiB`) |
| `8` | 4 | `u32` | `comp_size` | Compressed payload size before encryption |
| `12` | 4 | `u32` | `payload_size` | On-disk payload length (`comp_size` if plain; `comp_size + 16` if encrypted) |

### Data Block Payload
- **Plaintext archive:** `comp_bytes[0..comp_size]`. After decompressing `comp_bytes` to `raw_size` bytes, the reader verifies `BLAKE3-256(raw_bytes) == blocks[i].raw_blake3`.
- **Encrypted archive:** `XChaCha20Poly1305(key, nonce, comp_bytes, aad) || tag[16]`, followed by decompression and `BLAKE3-256` verification.

---

## 5. Manifest Section

Starts at `FixedHeader.manifest_offset` and has exact total size `FixedHeader.manifest_stored_size`.

### `ManifestHeader` (12 bytes)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 1 | `u8` | `codec_id` | `0 = store`, `1 = fgp6`, `2 = mbw6` (writer uses `fgp6` with automatic `store` fallback) |
| `1` | 3 | `[3]u8` | `reserved` | Zero bytes |
| `4` | 4 | `u32` | `raw_size` | Uncompressed manifest byte length (`<= 128 MiB`) |
| `8` | 4 | `u32` | `comp_size` | Compressed manifest byte length |

### Manifest Body
- **Plaintext archive (`comp_size + 32` bytes):** `comp_manifest[0..comp_size] || BLAKE3-256(raw_manifest)[0..32]`.
- **Encrypted archive (`comp_size + 16` bytes):** `XChaCha20Poly1305(key, nonce, comp_manifest, aad) || tag[16]`.

### Uncompressed Manifest Binary Schema

```text
block_count: u32   (must equal FixedHeader.block_count)
blocks[block_count]:
    file_offset: u64
    codec_id:    u8     (0=store, 1=fgp6, 2=mbw6)
    raw_size:    u32    (<= 32 MiB)
    comp_size:   u32
    raw_blake3:  [32]u8

entry_count: u32   (must equal FixedHeader.entry_count)
entries[entry_count]:
    kind:            u8     (0=file, 1=dir, 2=symlink)
    mode:            u32    (POSIX permissions, masked to 0o777 on apply)
    mtime_ns:        i64    (UTC nanoseconds since Unix epoch 1970-01-01)
    size:            u64    (uncompressed file size in bytes; 0 for dir/symlink)
    blake3:          [32]u8 (BLAKE3-256 of file content; zeros for dir/symlink)
    path_len:        u16
    path:            [path_len]u8   (UTF-8 POSIX relative path, `/` separated)
    link_target_len: u16            (must be 0 unless kind == symlink)
    link_target:     [link_target_len]u8
    extent_count:    u32            (must be 0 unless kind == file)
    extents[extent_count]:
        block_idx:    u32
        block_offset: u32
        len:          u32
```

### Strict Validation Invariants on Open
Readers MUST reject the archive (`CorruptedManifest` / `PathTraversalNotAllowed` / etc.) if any of the following fail:
1. `block_count != FixedHeader.block_count` or `entry_count != FixedHeader.entry_count`.
2. Any block lies before `min_blk_off` (`32` or `100`) or extends past `manifest_offset`, or has `raw_size > 32 MiB`.
3. Any entry path fails relative-path validation (empty, leading `/`, `..` segment, NUL/control bytes, drive prefix).
4. Any extent references `block_idx >= block_count` or `block_offset + len > blocks[block_idx].raw_size`.
5. For any `.file` entry, `sum(ext.len) != entry.size`.
6. Trailing unconsumed bytes remain after parsing `entries[entry_count]`.

---

## 6. Nonce Derivation & AEAD AAD Construction

### Per-Domain Nonce Derivation (`192-bit`)
Given the archive's random `base_nonce[0..24]`, a 1-byte `domain` (`0x01` = data block, `0x02` = manifest), and a 64-bit `id` (`block_idx` for blocks, `0` for manifest):

```text
nonce = base_nonce
nonce[15] ^= domain
nonce[16..24] ^= little_endian_u64(id)
```

Because `base_nonce` is generated fresh per archive and `(domain, id)` is strictly unique within an archive, `(key, nonce)` is never reused.

### Associated Data (`AAD`)
- **Data block `i` (28 bytes):**
  `"NGA1-BLK" (8 B) || little_endian_u32(block_idx) (4 B) || BlockHeader[0..16] (16 B)`
- **Manifest (120 bytes):**
  `"NGA1-MAN" (8 B) || FixedHeader[0..32] (32 B) || EncHeader[0..68] (68 B) || ManifestHeader[0..12] (12 B)`

Any bit flip in `FixedHeader`, `EncHeader`, `ManifestHeader`, `BlockHeader`, block ordering, or ciphertext causes AEAD tag verification to fail immediately with `AuthenticationFailed`.
