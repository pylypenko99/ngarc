//! Dual-Prototype Codec Dispatcher (`FGP6`, `MBW6`, `store`, `auto`, `best`).
//!
//! Wraps `nextgen_codecs` Prototype 1 v6 (`fuzzy_grammar` / `FGP6`) and
//! Prototype 2 v6 (`multicursor_bwt` / `MBW6`) with entropy-based incompressible
//! bypass and automatic `store` fallback whenever compression doesn't shrink.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ng = @import("nextgen_codecs");

pub const CodecId = enum(u8) {
    store = 0,
    fgp6 = 1,
    mbw6 = 2,

    pub fn fromByte(b: u8) ?CodecId {
        return switch (b) {
            0 => .store,
            1 => .fgp6,
            2 => .mbw6,
            else => null,
        };
    }

    pub fn name(self: CodecId) []const u8 {
        return switch (self) {
            .store => "store",
            .fgp6 => "fgp6",
            .mbw6 => "mbw6",
        };
    }
};

pub const CodecChoice = enum {
    auto,
    best,
    fgp6,
    mbw6,
    store,

    pub fn parse(s: []const u8) ?CodecChoice {
        if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(s, "best") or std.ascii.eqlIgnoreCase(s, "hybrid")) return .best;
        if (std.ascii.eqlIgnoreCase(s, "fgp6") or std.ascii.eqlIgnoreCase(s, "p1") or std.ascii.eqlIgnoreCase(s, "fuzzy")) return .fgp6;
        if (std.ascii.eqlIgnoreCase(s, "mbw6") or std.ascii.eqlIgnoreCase(s, "p2") or std.ascii.eqlIgnoreCase(s, "bwt")) return .mbw6;
        if (std.ascii.eqlIgnoreCase(s, "store") or std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "copy")) return .store;
        return null;
    }

    pub fn name(self: CodecChoice) []const u8 {
        return switch (self) {
            .auto => "auto",
            .best => "best",
            .fgp6 => "fgp6",
            .mbw6 => "mbw6",
            .store => "store",
        };
    }

    pub fn defaultBlockSize(self: CodecChoice) usize {
        return switch (self) {
            .mbw6, .best => ng.multicursor_bwt.MAX_BLOCK_SIZE, // 12 MB
            .auto, .fgp6, .store => 16 * 1024 * 1024, // 16 MB
        };
    }
};

pub const CompressedBlock = struct {
    codec: CodecId,
    data: []u8,

    pub fn deinit(self: CompressedBlock, gpa: Allocator) void {
        gpa.free(self.data);
    }
};

/// Returns true for file extensions that are almost always already compressed/encrypted.
pub fn isIncompressibleExt(ext: []const u8) bool {
    if (ext.len == 0 or ext.len > 8) return false;
    const exts = [_][]const u8{
        "jpg",  "jpeg", "png",  "webp", "avif", "heic", "gif",
        "mp4",  "mkv",  "webm", "mov",  "avi",  "m4v",
        "mp3",  "aac",  "ogg",  "opus", "flac", "m4a",
        "zip",  "7z",   "rar",  "gz",   "bz2",  "xz",   "zst",
        "lz4",  "br",   "nga",  "apk",  "jar",  "woff2",
    };
    for (exts) |e| {
        if (std.ascii.eqlIgnoreCase(ext, e)) return true;
    }
    return false;
}

/// Fast sampled Shannon entropy probe (`<= 16 KB` sampled across start/mid/end).
/// Returns true if byte distribution looks nearly uniform (> 7.90 bits/byte).
pub fn looksIncompressible(data: []const u8) bool {
    if (data.len < 4096) return false;
    var hist: [256]u32 = @splat(0);
    var sampled: usize = 0;

    const chunk: usize = 4096;
    const offsets = [_]usize{
        0,
        data.len / 3,
        (data.len * 2) / 3,
        data.len - chunk,
    };
    for (offsets) |off| {
        const end = @min(off + chunk, data.len);
        for (data[off..end]) |b| hist[b] += 1;
        sampled += end - off;
    }

    const n_f: f64 = @floatFromInt(sampled);
    var entropy: f64 = 0.0;
    for (hist) |c| {
        if (c == 0) continue;
        const p = @as(f64, @floatFromInt(c)) / n_f;
        entropy -= p * @log2(p);
    }
    return entropy > 7.90;
}

/// Compress a raw block using the chosen codec policy, automatically falling back to `.store`
/// whenever compressed size is not strictly smaller than `raw.len`.
pub fn compressBlock(
    gpa: Allocator,
    raw: []const u8,
    choice: CodecChoice,
    incompressible_hint: bool,
) Allocator.Error!CompressedBlock {
    if (raw.len == 0 or choice == .store or raw.len < 64) {
        return .{ .codec = .store, .data = try gpa.dupe(u8, raw) };
    }

    if ((choice == .auto or choice == .best) and (incompressible_hint or looksIncompressible(raw))) {
        return .{ .codec = .store, .data = try gpa.dupe(u8, raw) };
    }

    switch (choice) {
        .store => unreachable,
        .fgp6, .auto => {
            const res = try ng.fuzzy_grammar.compress(gpa, raw);
            if (res.archive.len < raw.len) {
                return .{ .codec = .fgp6, .data = res.archive };
            }
            gpa.free(res.archive);
            return .{ .codec = .store, .data = try gpa.dupe(u8, raw) };
        },
        .mbw6 => {
            const res = try ng.multicursor_bwt.compress(gpa, raw);
            if (res.archive.len < raw.len) {
                return .{ .codec = .mbw6, .data = res.archive };
            }
            gpa.free(res.archive);
            return .{ .codec = .store, .data = try gpa.dupe(u8, raw) };
        },
        .best => {
            const p1 = try ng.fuzzy_grammar.compress(gpa, raw);
            errdefer gpa.free(p1.archive);
            const p2 = try ng.multicursor_bwt.compress(gpa, raw);
            errdefer gpa.free(p2.archive);

            if (p2.archive.len < p1.archive.len and p2.archive.len < raw.len) {
                gpa.free(p1.archive);
                return .{ .codec = .mbw6, .data = p2.archive };
            }
            gpa.free(p2.archive);
            if (p1.archive.len < raw.len) {
                return .{ .codec = .fgp6, .data = p1.archive };
            }
            gpa.free(p1.archive);
            return .{ .codec = .store, .data = try gpa.dupe(u8, raw) };
        },
    }
}

/// Decompress a block payload and strictly verify it produces `expected_raw_size` bytes.
pub fn decompressBlock(
    gpa: Allocator,
    codec: CodecId,
    payload: []const u8,
    expected_raw_size: usize,
) ![]u8 {
    switch (codec) {
        .store => {
            if (payload.len != expected_raw_size) return error.CorruptedBlockSize;
            return try gpa.dupe(u8, payload);
        },
        .fgp6 => {
            const out = try ng.fuzzy_grammar.decompress(gpa, payload);
            errdefer gpa.free(out);
            if (out.len != expected_raw_size) return error.CorruptedBlockSize;
            return out;
        },
        .mbw6 => {
            const out = try ng.multicursor_bwt.decompress(gpa, payload, .multi_cursor_mt);
            errdefer gpa.free(out);
            if (out.len != expected_raw_size) return error.CorruptedBlockSize;
            return out;
        },
    }
}

test "codec dispatch round-trips store, fgp6, mbw6, auto, and best with incompressible bypass" {
    const gpa = std.testing.allocator;

    // Highly compressible text
    const phrase = "Cross-platform next-gen archiver combining FGP6 and MBW6 codecs!\n";
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    for (0..300) |_| try text.appendSlice(gpa, phrase);

    inline for (.{ CodecChoice.auto, CodecChoice.best, CodecChoice.fgp6, CodecChoice.mbw6, CodecChoice.store }) |ch| {
        const blk = try compressBlock(gpa, text.items, ch, false);
        defer blk.deinit(gpa);
        if (ch != .store) try std.testing.expect(blk.data.len * 10 < text.items.len);
        const dec = try decompressBlock(gpa, blk.codec, blk.data, text.items.len);
        defer gpa.free(dec);
        try std.testing.expectEqualSlices(u8, text.items, dec);
    }

    // Incompressible pseudorandom data must fall back cleanly to `.store`!
    var prng = std.Random.DefaultPrng.init(0xA1B2_C3D4);
    const noise = try gpa.alloc(u8, 32768);
    defer gpa.free(noise);
    prng.random().bytes(noise);

    const blk_n = try compressBlock(gpa, noise, .auto, false);
    defer blk_n.deinit(gpa);
    try std.testing.expectEqual(CodecId.store, blk_n.codec);
    const dec_n = try decompressBlock(gpa, blk_n.codec, blk_n.data, noise.len);
    defer gpa.free(dec_n);
    try std.testing.expectEqualSlices(u8, noise, dec_n);
}
