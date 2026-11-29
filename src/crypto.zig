//! Authenticated encryption (`Argon2id` + `XChaCha20-Poly1305`) and `BLAKE3-256` integrity.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const Blake3 = std.crypto.hash.Blake3;
pub const Aead = std.crypto.aead.chacha_poly.XChaCha20Poly1305;
pub const argon2 = std.crypto.pwhash.argon2;

pub const SALT_LEN: usize = 32;
pub const NONCE_LEN: usize = Aead.nonce_length; // 24 bytes (192-bit XChaCha20 nonce)
pub const KEY_LEN: usize = Aead.key_length; // 32 bytes (256-bit key)
pub const TAG_LEN: usize = Aead.tag_length; // 16 bytes (128-bit Poly1305 tag)
pub const HASH_LEN: usize = Blake3.digest_length; // 32 bytes (256-bit BLAKE3)

pub const CIPHER_XCHACHA20_POLY1305: u16 = 1;
pub const ENC_HEADER_LEN: usize = SALT_LEN + NONCE_LEN + 4 + 4 + 2 + 2; // 68 bytes

pub const DOMAIN_BLOCK: u8 = 0x01;
pub const DOMAIN_MANIFEST: u8 = 0x02;

pub const KdfParams = struct {
    t: u32 = 3,
    m_kib: u32 = 65536, // 64 MiB
    p: u16 = 1,

    /// Strong default profile (Argon2id, 64 MiB, 3 iterations).
    pub const standard = KdfParams{ .t = 3, .m_kib = 65536, .p = 1 };
    /// Fast interactive OWASP baseline (Argon2id, 19 MiB, 2 iterations).
    pub const fast = KdfParams{ .t = 2, .m_kib = 19456, .p = 1 };
    /// Lightweight profile strictly for unit tests.
    pub const testing = KdfParams{ .t = 1, .m_kib = 256, .p = 1 };
};

pub const EncHeader = struct {
    salt: [SALT_LEN]u8,
    base_nonce: [NONCE_LEN]u8,
    kdf_t: u32,
    kdf_m_kib: u32,
    kdf_p: u16,
    cipher_id: u16 = CIPHER_XCHACHA20_POLY1305,

    pub fn initRandom(io: Io, params: KdfParams) EncHeader {
        var hdr = EncHeader{
            .salt = undefined,
            .base_nonce = undefined,
            .kdf_t = params.t,
            .kdf_m_kib = params.m_kib,
            .kdf_p = params.p,
            .cipher_id = CIPHER_XCHACHA20_POLY1305,
        };
        io.randomSecure(&hdr.salt) catch io.random(&hdr.salt);
        io.randomSecure(&hdr.base_nonce) catch io.random(&hdr.base_nonce);
        return hdr;
    }

    pub fn serialize(self: *const EncHeader) [ENC_HEADER_LEN]u8 {
        var out: [ENC_HEADER_LEN]u8 = undefined;
        @memcpy(out[0..32], &self.salt);
        @memcpy(out[32..56], &self.base_nonce);
        std.mem.writeInt(u32, out[56..60], self.kdf_t, .little);
        std.mem.writeInt(u32, out[60..64], self.kdf_m_kib, .little);
        std.mem.writeInt(u16, out[64..66], self.kdf_p, .little);
        std.mem.writeInt(u16, out[66..68], self.cipher_id, .little);
        return out;
    }

    pub fn parse(bytes: []const u8) !EncHeader {
        if (bytes.len < ENC_HEADER_LEN) return error.InvalidEncryptionHeader;
        const hdr = EncHeader{
            .salt = bytes[0..32].*,
            .base_nonce = bytes[32..56].*,
            .kdf_t = std.mem.readInt(u32, bytes[56..60], .little),
            .kdf_m_kib = std.mem.readInt(u32, bytes[60..64], .little),
            .kdf_p = std.mem.readInt(u16, bytes[64..66], .little),
            .cipher_id = std.mem.readInt(u16, bytes[66..68], .little),
        };
        if (hdr.cipher_id != CIPHER_XCHACHA20_POLY1305) return error.UnsupportedCipher;
        // Sanity caps against malicious KDF DoS parameters
        if (hdr.kdf_t < 1 or hdr.kdf_t > 64) return error.InvalidKdfParameters;
        if (hdr.kdf_m_kib < 64 or hdr.kdf_m_kib > 2 * 1024 * 1024) return error.InvalidKdfParameters;
        if (hdr.kdf_p < 1 or hdr.kdf_p > 64 or hdr.kdf_m_kib / 8 < hdr.kdf_p) return error.InvalidKdfParameters;
        return hdr;
    }
};

pub fn deriveKey(gpa: Allocator, io: Io, password: []const u8, hdr: *const EncHeader) ![KEY_LEN]u8 {
    var key: [KEY_LEN]u8 = undefined;
    try argon2.kdf(
        gpa,
        &key,
        password,
        &hdr.salt,
        .{
            .t = hdr.kdf_t,
            .m = hdr.kdf_m_kib,
            .p = @intCast(hdr.kdf_p),
        },
        .argon2id,
        io,
    );
    return key;
}

pub fn wipeKey(key: *[KEY_LEN]u8) void {
    std.crypto.secureZero(u8, key);
}

/// Derive a unique 192-bit nonce per `(domain, id)` from the archive's random `base_nonce`.
pub fn deriveNonce(base_nonce: [NONCE_LEN]u8, domain: u8, id: u64) [NONCE_LEN]u8 {
    var nonce = base_nonce;
    nonce[15] ^= domain;
    var id_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &id_bytes, id, .little);
    for (0..8) |i| {
        nonce[16 + i] ^= id_bytes[i];
    }
    return nonce;
}

/// Encrypt `plaintext` with XChaCha20-Poly1305, returning `ciphertext ++ tag[16]`.
pub fn encryptAlloc(
    gpa: Allocator,
    key: [KEY_LEN]u8,
    nonce: [NONCE_LEN]u8,
    plaintext: []const u8,
    ad: []const u8,
) Allocator.Error![]u8 {
    const out = try gpa.alloc(u8, plaintext.len + TAG_LEN);
    errdefer gpa.free(out);
    var tag: [TAG_LEN]u8 = undefined;
    Aead.encrypt(out[0..plaintext.len], &tag, plaintext, ad, nonce, key);
    @memcpy(out[plaintext.len..][0..TAG_LEN], &tag);
    return out;
}

/// Decrypt `cipher_and_tag` (`ciphertext ++ tag[16]`) with XChaCha20-Poly1305.
pub fn decryptAlloc(
    gpa: Allocator,
    key: [KEY_LEN]u8,
    nonce: [NONCE_LEN]u8,
    cipher_and_tag: []const u8,
    ad: []const u8,
) ![]u8 {
    if (cipher_and_tag.len < TAG_LEN) return error.AuthenticationFailed;
    const ct_len = cipher_and_tag.len - TAG_LEN;
    const out = try gpa.alloc(u8, ct_len);
    errdefer gpa.free(out);
    const tag: [TAG_LEN]u8 = cipher_and_tag[ct_len..][0..TAG_LEN].*;
    Aead.decrypt(out, cipher_and_tag[0..ct_len], tag, ad, nonce, key) catch {
        return error.AuthenticationFailed;
    };
    return out;
}

pub fn blake3Hash(data: []const u8) [HASH_LEN]u8 {
    var out: [HASH_LEN]u8 = undefined;
    Blake3.hash(data, &out, .{});
    return out;
}

pub fn blake3Equal(a: [HASH_LEN]u8, b: [HASH_LEN]u8) bool {
    return std.mem.eql(u8, &a, &b);
}

test "Argon2id + XChaCha20-Poly1305 round-trip detects tampering and wrong passwords" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const hdr = EncHeader.initRandom(io, KdfParams.testing);
    const raw_hdr = hdr.serialize();
    const parsed = try EncHeader.parse(&raw_hdr);
    try std.testing.expectEqualSlices(u8, &hdr.salt, &parsed.salt);
    try std.testing.expectEqualSlices(u8, &hdr.base_nonce, &parsed.base_nonce);

    var key = try deriveKey(gpa, io, "correct-horse-battery-staple", &parsed);
    defer wipeKey(&key);

    const msg = "Secret archive payload with BLAKE3 & AEAD authentication!";
    const ad = "NGA1-BLK-0";
    const nonce = deriveNonce(parsed.base_nonce, DOMAIN_BLOCK, 0);

    const ct = try encryptAlloc(gpa, key, nonce, msg, ad);
    defer gpa.free(ct);

    const dec = try decryptAlloc(gpa, key, nonce, ct, ad);
    defer gpa.free(dec);
    try std.testing.expectEqualStrings(msg, dec);

    // Tampering ciphertext must fail authentication
    ct[5] ^= 0x01;
    try std.testing.expectError(error.AuthenticationFailed, decryptAlloc(gpa, key, nonce, ct, ad));
    ct[5] ^= 0x01;

    // Tampering AAD must fail authentication
    try std.testing.expectError(error.AuthenticationFailed, decryptAlloc(gpa, key, nonce, ct, "NGA1-BLK-1"));

    // Wrong password must fail authentication
    var bad_key = try deriveKey(gpa, io, "wrong-password", &parsed);
    defer wipeKey(&bad_key);
    try std.testing.expectError(error.AuthenticationFailed, decryptAlloc(gpa, bad_key, nonce, ct, ad));
}
