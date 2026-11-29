//! Next-Generation Lossless Compression Prototypes in Zig (v6).
pub const tans = @import("tans.zig");
pub const sais = @import("sais.zig");
pub const lzp = @import("lzp.zig");
pub const filters = @import("filters.zig");
pub const fuzzy_grammar = @import("fuzzy_grammar.zig");
pub const multicursor_bwt = @import("multicursor_bwt.zig");

const std = @import("std");

test {
    std.testing.refAllDecls(@This());
}

test "comprehensive edge-case matrix across sizes and pathological patterns" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0DE_57EA_D123);
    const rng = prng.random();

    // 1. Tricky sizes around block/cursor/chunk/group boundaries
    const sizes = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 4095, 4096, 4097, 16385 };
    for (sizes) |sz| {
        const buf = try gpa.alloc(u8, sz);
        defer gpa.free(buf);
        for (buf, 0..) |*b, idx| {
            // Mix structured repetition + pseudorandom bytes
            b.* = if ((idx & 7) < 5) @intCast('a' + (idx % 11)) else rng.int(u8);
        }

        const p1 = try fuzzy_grammar.compress(gpa, buf);
        defer gpa.free(p1.archive);
        const d1 = try fuzzy_grammar.decompress(gpa, p1.archive);
        defer gpa.free(d1);
        try std.testing.expectEqualSlices(u8, buf, d1);

        const p2 = try multicursor_bwt.compress(gpa, buf);
        defer gpa.free(p2.archive);
        inline for (.{
            multicursor_bwt.DecodeMode.single_cursor_1,
            multicursor_bwt.DecodeMode.multi_cursor_1t,
            multicursor_bwt.DecodeMode.multi_cursor_mt,
        }) |mode| {
            const d2 = try multicursor_bwt.decompress(gpa, p2.archive, mode);
            defer gpa.free(d2);
            try std.testing.expectEqualSlices(u8, buf, d2);
        }
    }

    // 2. Pathological byte patterns (all-zero, all-0xFF, alternating, dense 0xE8/0xE9, stride-16 structs, pure noise)
    const pat_len: usize = 32_777;
    const pat = try gpa.alloc(u8, pat_len);
    defer gpa.free(pat);

    for (0..6) |kind| {
        switch (kind) {
            0 => @memset(pat, 0x00),
            1 => @memset(pat, 0xFF),
            2 => for (pat, 0..) |*b, i| {
                b.* = if ((i & 1) == 0) 0x00 else 0xFF;
            },
            3 => for (pat, 0..) |*b, i| {
                b.* = if (i % 5 == 0) 0xE8 else if (i % 7 == 0) 0xE9 else @truncate(i);
            },
            4 => {
                // Stride-16 binary records triggering auto-stride filter!
                var off: usize = 0;
                var ctr: u32 = 1000;
                while (off + 16 <= pat_len) : (off += 16) {
                    ctr += 7;
                    std.mem.writeInt(u32, pat[off..][0..4], ctr, .little);
                    std.mem.writeInt(u32, pat[off + 4 ..][0..4], 0xAABB0000 | (ctr & 0xF), .little);
                    @memcpy(pat[off + 8 ..][0..8], "PKT_HDR!");
                }
            },
            else => rng.bytes(pat),
        }

        const p1 = try fuzzy_grammar.compress(gpa, pat);
        defer gpa.free(p1.archive);
        const d1 = try fuzzy_grammar.decompress(gpa, p1.archive);
        defer gpa.free(d1);
        try std.testing.expectEqualSlices(u8, pat, d1);

        const p2 = try multicursor_bwt.compress(gpa, pat);
        defer gpa.free(p2.archive);
        const d2 = try multicursor_bwt.decompress(gpa, p2.archive, .multi_cursor_mt);
        defer gpa.free(d2);
        try std.testing.expectEqualSlices(u8, pat, d2);
    }
}

test "multi-block (> 4 MB) Proto 2 v6 BWT and Proto 1 v6 Fuzzy lossless round-trip" {
    const gpa = std.testing.allocator;
    // 4.25 MB forces multi-block framing in Proto 1 v6 and tests both single-block (<= 12 MB) and explicit multi-block in Proto 2 v6!
    const total: usize = 4 * 1024 * 1024 + 262_144;
    const buf = try gpa.alloc(u8, total);
    defer gpa.free(buf);

    const seed_phrase = "Multi-block lossless stress verification: Zig 0.17.1 nextgen-codecs v6!\n";
    var off: usize = 0;
    var ctr: u32 = 0;
    while (off < total) : (ctr += 1) {
        const rem = total - off;
        const n = @min(seed_phrase.len, rem);
        @memcpy(buf[off..][0..n], seed_phrase[0..n]);
        if (n >= 4) buf[off + (ctr % n)] ^= @truncate(ctr);
        off += n;
    }

    // Proto 2 v6 default (up to 12 MB single block)
    const p2 = try multicursor_bwt.compress(gpa, buf);
    defer gpa.free(p2.archive);
    const d2 = try multicursor_bwt.decompress(gpa, p2.archive, .multi_cursor_mt);
    defer gpa.free(d2);
    try std.testing.expectEqualSlices(u8, buf, d2);

    // Proto 2 v6 explicit balanced multi-block (2 MB cap -> 3 balanced blocks)
    const p2_mb = try multicursor_bwt.compressWithBlockSize(gpa, buf, 2 * 1024 * 1024);
    defer gpa.free(p2_mb.archive);
    const d2_mb = try multicursor_bwt.decompress(gpa, p2_mb.archive, .multi_cursor_mt);
    defer gpa.free(d2_mb);
    try std.testing.expectEqualSlices(u8, buf, d2_mb);

    const p1 = try fuzzy_grammar.compress(gpa, buf);
    defer gpa.free(p1.archive);
    const d1 = try fuzzy_grammar.decompress(gpa, p1.archive);
    defer gpa.free(d1);
    try std.testing.expectEqualSlices(u8, buf, d1);
}

test "truncated and corrupted archive negative handling (no panics, no leaks)" {
    const gpa = std.testing.allocator;
    const phrase = "The quick brown fox jumps over the lazy dog! ";
    const sample = try gpa.alloc(u8, phrase.len * 120);
    defer gpa.free(sample);
    for (0..120) |i| @memcpy(sample[i * phrase.len ..][0..phrase.len], phrase);

    const p1 = try fuzzy_grammar.compress(gpa, sample);
    defer gpa.free(p1.archive);
    const p2 = try multicursor_bwt.compress(gpa, sample);
    defer gpa.free(p2.archive);

    // Every truncated prefix must return a clean error (never panic, never leak!)
    const cut_points = [_]usize{ 0, 1, 4, 8, 9, 12, 13, 20, p1.archive.len / 2, p1.archive.len - 1 };
    for (cut_points) |cut| {
        if (cut < p1.archive.len) {
            if (fuzzy_grammar.decompress(gpa, p1.archive[0..cut])) |bad| {
                gpa.free(bad);
                return error.ExpectedCorruptionError;
            } else |_| {}
        }
        if (cut < p2.archive.len) {
            if (multicursor_bwt.decompress(gpa, p2.archive[0..cut], .multi_cursor_mt)) |bad| {
                gpa.free(bad);
                return error.ExpectedCorruptionError;
            } else |_| {}
        }
    }

    // Bad magic header must reject cleanly
    var bad_magic: [16]u8 = @splat(0xAA);
    try std.testing.expectError(error.InvalidFuzzyArchive, fuzzy_grammar.decompress(gpa, &bad_magic));
    try std.testing.expectError(error.InvalidMbwtArchive, multicursor_bwt.decompress(gpa, &bad_magic, .multi_cursor_mt));
}
