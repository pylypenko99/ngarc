//! Prototype 2 v6 (`MBW6`): Fully Parallel Large-Block BWT (Up to 12 MB Blocks, 128 Cursors)!
//!
//! Major v6 upgrades over v5:
//! - Raises `MAX_BLOCK_SIZE` from `4 MB` -> `12 MB` (leveraging the full 24-bit `next_r` range of
//!   packed `u32` LF-table entries `(next_r << 8) | ch` up to 16 MB - 1 with zero width overhead!)
//!   plus balanced multi-block partitioning so 16-25 MB files split into 2-3 balanced 8-10 MB blocks!
//! - 1-Sub-Bit Inline Zero-Run Coding (`0..32`, 24-bit huge-run escape) + 3-Context BWT Streams.
//! - Branchless-Control Fused `tANS + M1FF2 + LF-Histogram` across 4 parallel stripes + 128-Cursor MT `invBWT`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const sais = @import("sais.zig");
const tans = @import("tans.zig");
const lzp = @import("lzp.zig");
const filters = @import("filters.zig");

pub const MAGIC: [4]u8 = .{ 'M', 'B', 'W', '6' };
pub const NUM_CURSORS: usize = 128;
pub const NUM_STRIPES: usize = 4; // 4 parallel MTF+tANS stripes inside each BWT block!
pub const MAX_BLOCK_SIZE: usize = 12 * 1024 * 1024; // 12 MB blocks (fits in 24-bit packed u32 LF-table!)

// 1-Sub-Bit Inline Zero-Run Encoding (codes `0..32` directly inside `after_rank` stream!):
//   0..7   : z = 1..8 (0 extra bits)
//   8..31  : k = (code - 8) >> 1 (0..11), nb = k + 1 (1..12 extra bits), sub = (code - 8) & 1,
//            base = ((2 + sub) << nb) + 5 -> covers 9..16388!
//   32     : z >= 16389 (24 extra bits encoding `z - 16389`, covers up to 16,793,604!)
//   33..254: M1FF2 rank `sym - 32` (ranks 1..222 directly!)
//   255    : escape for ranks 223..255 (followed by `rank - 223` in same stream!)
//
// In `after_run` (stream 0):
//   0..254 : M1FF2 rank `sym + 1` (ALL 255 non-zero ranks in 1 byte, ZERO escapes!)
const SYM_RUN_HUGE: u8 = 32;
const SYM_RANK_OFFSET: u8 = 32; // sym 33 -> rank 1 ... sym 254 -> rank 222
const SYM_ESC: u8 = 255;

const RunDec = packed struct(u64) {
    base: u32,
    nb: u5,
    _pad: u27 = 0,
};

const RUN_DEC: [33]RunDec = blk: {
    var t: [33]RunDec = undefined;
    for (0..8) |c| {
        t[c] = .{ .base = @intCast(c + 1), .nb = 0 };
    }
    for (8..32) |c| {
        const nb: u5 = @intCast(((c - 8) >> 1) + 1);
        const sub: u32 = @intCast((c - 8) & 1);
        t[c] = .{ .base = ((2 + sub) << nb) + 5, .nb = nb };
    }
    t[32] = .{ .base = 16389, .nb = 24 };
    break :blk t;
};

inline fn encodeInlineRun(z: u32) struct { code: u8, extra: u32, nb: u5 } {
    std.debug.assert(z >= 1);
    if (z <= 8) return .{ .code = @intCast(z - 1), .extra = 0, .nb = 0 };
    if (z >= RUN_DEC[SYM_RUN_HUGE].base) return .{ .code = SYM_RUN_HUGE, .extra = z - RUN_DEC[SYM_RUN_HUGE].base, .nb = 24 };
    const u = z - 5; // in [4, 16383]
    const msb: u5 = @intCast(31 - @clz(u)); // in [2, 13]
    const nb: u5 = msb - 1; // in [1, 12]
    const sub: u32 = (u >> nb) & 1;
    const code: u8 = @intCast(8 + @as(u32, msb - 2) * 2 + sub);
    const mask: u32 = (@as(u32, 1) << nb) - 1;
    return .{ .code = code, .extra = u & mask, .nb = nb };
}

const RunBitWriter = struct {
    buf: u64 = 0,
    cnt: u6 = 0,
    bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *RunBitWriter, gpa: Allocator) void {
        self.bytes.deinit(gpa);
    }

    inline fn write(self: *RunBitWriter, gpa: Allocator, val: u32, nb: u5) Allocator.Error!void {
        if (nb == 0) return;
        self.buf |= (@as(u64, val) << self.cnt);
        self.cnt += nb;
        if (self.cnt >= 32) {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, @truncate(self.buf), .little);
            try self.bytes.appendSlice(gpa, &tmp);
            self.buf >>= 32;
            self.cnt -= 32;
        }
    }

    fn flush(self: *RunBitWriter, gpa: Allocator) Allocator.Error!void {
        while (self.cnt > 0) {
            try self.bytes.append(gpa, @truncate(self.buf));
            self.buf >>= 8;
            self.cnt -|= 8;
        }
    }
};

const RunBitReader = struct {
    bytes: []const u8,
    bit_pos: usize = 0,

    fn init(bytes: []const u8) RunBitReader {
        return .{ .bytes = bytes, .bit_pos = 0 };
    }

    inline fn read(self: *RunBitReader, nb: u5) u32 {
        if (nb == 0) return 0;
        const byte_idx = self.bit_pos >> 3;
        const w: u64 = if (byte_idx + 8 <= self.bytes.len)
            std.mem.readInt(u64, self.bytes[byte_idx..][0..8], .little) >> @as(u3, @truncate(self.bit_pos))
        else blk: {
            var tmp: u64 = 0;
            const rem = if (byte_idx < self.bytes.len) @min(8, self.bytes.len - byte_idx) else 0;
            for (0..rem) |k| {
                tmp |= @as(u64, self.bytes[byte_idx + k]) << @intCast(k * 8);
            }
            break :blk tmp >> @as(u3, @truncate(self.bit_pos));
        };
        self.bit_pos += nb;
        const mask: u64 = (@as(u64, 1) << nb) - 1;
        return @intCast(w & mask);
    }
};

/// Fast u128-accelerated shift moving `table[rank]` to `table[1]` for any `rank in 2..255`.
inline fn mtf1MoveToPos1(table: *[256]u8, rank: usize) u8 {
    const ch = table[rank];
    if (rank < 17) {
        const w = std.mem.readInt(u128, table[1..17], .little);
        const shift_bytes: u7 = @intCast(rank);
        const low_mask: u128 = if (shift_bytes == 16) std.math.maxInt(u128) else (@as(u128, 1) << (shift_bytes * 8)) - 1;
        const shifted = ((w << 8) | ch) & low_mask;
        const kept = w & ~low_mask;
        std.mem.writeInt(u128, table[1..17], shifted | kept, .little);
    } else {
        std.mem.copyBackwards(u8, table[2 .. rank + 1], table[1..rank]);
        table[1] = ch;
    }
    return ch;
}

/// Encode a single BWT stripe (`bwt_slice`) using 3-Context 1-Sub-Bit Inline-Run M1FF2 + Selector 8-way tANS!
/// Streams: 0 = `after_run (z >= 1)`, 1 = `after_r1 (prev rank == 1)`, 2 = `after_r2plus (prev rank >= 2)`.
fn encodeStripe(gpa: Allocator, bwt_slice: []const u8) Allocator.Error![]u8 {
    var streams: [3]std.ArrayList(u8) = .{ .empty, .empty, .empty };
    defer for (&streams) |*s| s.deinit(gpa);
    var rbw = RunBitWriter{};
    defer rbw.deinit(gpa);

    var table: [256]u8 = undefined;
    for (0..256) |i| table[i] = @intCast(i);

    var after_run = false;
    var prev_was_r1 = false;
    var zero_run: u32 = 0;

    const flushZeros = struct {
        inline fn run(
            a: Allocator,
            st: *[3]std.ArrayList(u8),
            bw: *RunBitWriter,
            ar: *bool,
            was_r1: bool,
            z_ptr: *u32,
        ) Allocator.Error!void {
            const z = z_ptr.*;
            if (z == 0) return;
            std.debug.assert(!ar.*);
            const enc = encodeInlineRun(z);
            try st[if (was_r1) 1 else 2].append(a, enc.code);
            try bw.write(a, enc.extra, enc.nb);
            ar.* = true;
            z_ptr.* = 0;
        }
    }.run;

    for (bwt_slice) |ch| {
        if (table[0] == ch) {
            zero_run += 1;
            continue;
        }
        if (zero_run > 0) try flushZeros(gpa, &streams, &rbw, &after_run, prev_was_r1, &zero_run);

        var rank: usize = 1;
        if (table[1] == ch) {
            if (!after_run) {
                table[1] = table[0];
                table[0] = ch;
            }
        } else {
            rank = 2;
            while (table[rank] != ch) : (rank += 1) {}
            _ = mtf1MoveToPos1(&table, rank);
        }

        if (after_run) {
            try streams[0].append(gpa, @intCast(rank - 1));
        } else {
            const dst = &streams[if (prev_was_r1) 1 else 2];
            if (rank <= 222) {
                try dst.append(gpa, @intCast(rank + SYM_RANK_OFFSET));
            } else {
                try dst.append(gpa, SYM_ESC);
                try dst.append(gpa, @intCast(rank - 223));
            }
        }
        after_run = false;
        prev_was_r1 = (rank == 1);
    }

    if (zero_run > 0) try flushZeros(gpa, &streams, &rbw, &after_run, prev_was_r1, &zero_run);
    try rbw.flush(gpa);

    var comp_s: [3][]u8 = undefined;
    var init_c: usize = 0;
    defer for (0..init_c) |j| gpa.free(comp_s[j]);
    var total_bytes: usize = 4 + rbw.bytes.items.len;
    for (0..3) |s_idx| {
        comp_s[s_idx] = try tans.compressSelector8(gpa, streams[s_idx].items);
        init_c += 1;
        total_bytes += 4 + comp_s[s_idx].len;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, total_bytes);
    var u32_buf: [4]u8 = undefined;
    for (comp_s) |cs| {
        std.mem.writeInt(u32, &u32_buf, @intCast(cs.len), .little);
        out.appendSliceAssumeCapacity(&u32_buf);
        out.appendSliceAssumeCapacity(cs);
    }
    const re_bytes = rbw.bytes.items.len;
    std.mem.writeInt(u32, &u32_buf, @intCast(re_bytes), .little);
    out.appendSliceAssumeCapacity(&u32_buf);
    out.appendSliceAssumeCapacity(rbw.bytes.items);
    return try out.toOwnedSlice(gpa);
}

/// Decode a single BWT stripe AND compute its byte histogram IN ONE FUSED PASS (zero extra RAM pass!).
/// Uses 3 M1FF2 contexts (`after_run`, `after_r1`, `after_r2plus`) with zero `if (after_run)` branch!
fn decodeStripeFused(
    gpa: Allocator,
    stripe_bytes: []const u8,
    bwt_out: []u8,
    hist_out: *[256]u32,
) !void {
    @memset(hist_out, 0);
    if (bwt_out.len == 0) return;

    var off: usize = 0;
    var dec_s: [3][]u8 = undefined;
    var dec_c: usize = 0;
    defer for (0..dec_c) |j| gpa.free(dec_s[j]);

    for (0..3) |s_idx| {
        if (stripe_bytes.len < off + 4) return error.InvalidMbwtArchive;
        const slen = std.mem.readInt(u32, stripe_bytes[off..][0..4], .little);
        off += 4;
        if (stripe_bytes.len < off + slen) return error.InvalidMbwtArchive;
        dec_s[s_idx] = try tans.decompressSelector8(gpa, stripe_bytes[off..][0..slen]);
        dec_c += 1;
        off += slen;
    }

    if (stripe_bytes.len < off + 4) return error.InvalidMbwtArchive;
    const re_len = std.mem.readInt(u32, stripe_bytes[off..][0..4], .little);
    off += 4;
    if (stripe_bytes.len < off + re_len) return error.InvalidMbwtArchive;
    var rbr = RunBitReader.init(stripe_bytes[off..][0..re_len]);

    var table: [256]u8 = undefined;
    for (0..256) |i| table[i] = @intCast(i);

    const s_after_run = dec_s[0];
    const s_after_r1 = dec_s[1];
    const s_after_r2 = dec_s[2];
    var p0: usize = 0;
    var p1: usize = 0;
    var p2: usize = 0;
    var prev_was_r1 = false;
    var out_pos: usize = 0;

    while (out_pos < bwt_out.len) {
        const sym: u8 = if (prev_was_r1) blk_1: {
            if (p1 >= s_after_r1.len) return error.CorruptedMtfStream;
            const s = s_after_r1[p1];
            p1 += 1;
            break :blk_1 s;
        } else blk_2: {
            if (p2 >= s_after_r2.len) return error.CorruptedMtfStream;
            const s = s_after_r2[p2];
            p2 += 1;
            break :blk_2 s;
        };

        if (sym <= SYM_RUN_HUGE) {
            const rd = RUN_DEC[sym];
            const z: usize = @as(usize, rd.base) + @as(usize, rbr.read(rd.nb));
            if (out_pos + z > bwt_out.len) return error.CorruptedMtfStream;

            const ch0 = table[0];
            if (z <= 16 and out_pos + 16 <= bwt_out.len) {
                @memset(bwt_out[out_pos..][0..16], ch0);
            } else {
                @memset(bwt_out[out_pos..][0..z], ch0);
            }
            hist_out[ch0] += @intCast(z);
            out_pos += z;
            if (out_pos == bwt_out.len) break;

            // Guaranteed non-zero rank immediately after zero-run!
            if (p0 >= s_after_run.len) return error.CorruptedMtfStream;
            const rank: usize = @as(usize, s_after_run[p0]) + 1;
            p0 += 1;

            const ch: u8 = if (rank == 1)
                table[1]
            else if (rank == 2) blk: {
                const c = table[2];
                table[2] = table[1];
                table[1] = c;
                break :blk c;
            } else if (rank == 3) blk: {
                const c = table[3];
                table[3] = table[2];
                table[2] = table[1];
                table[1] = c;
                break :blk c;
            } else mtf1MoveToPos1(&table, rank);

            bwt_out[out_pos] = ch;
            hist_out[ch] += 1;
            out_pos += 1;
            prev_was_r1 = (rank == 1);
            continue;
        }

        if (sym == SYM_RANK_OFFSET + 1) { // rank 1 after non-zero rank -> promote to front 0!
            const ch = table[1];
            table[1] = table[0];
            table[0] = ch;
            bwt_out[out_pos] = ch;
            hist_out[ch] += 1;
            out_pos += 1;
            prev_was_r1 = true;
        } else if (sym == SYM_RANK_OFFSET + 2) {
            const ch = table[2];
            table[2] = table[1];
            table[1] = ch;
            bwt_out[out_pos] = ch;
            hist_out[ch] += 1;
            out_pos += 1;
            prev_was_r1 = false;
        } else if (sym == SYM_RANK_OFFSET + 3) {
            const ch = table[3];
            table[3] = table[2];
            table[2] = table[1];
            table[1] = ch;
            bwt_out[out_pos] = ch;
            hist_out[ch] += 1;
            out_pos += 1;
            prev_was_r1 = false;
        } else {
            var rank: usize = undefined;
            if (sym != SYM_ESC) {
                rank = @as(usize, sym) - SYM_RANK_OFFSET;
            } else {
                const ext: u8 = if (prev_was_r1) blk_e1: {
                    if (p1 >= s_after_r1.len) return error.CorruptedMtfStream;
                    const e = s_after_r1[p1];
                    p1 += 1;
                    break :blk_e1 e;
                } else blk_e2: {
                    if (p2 >= s_after_r2.len) return error.CorruptedMtfStream;
                    const e = s_after_r2[p2];
                    p2 += 1;
                    break :blk_e2 e;
                };
                if (ext > 32) return error.CorruptedMtfStream;
                rank = 223 + @as(usize, ext);
            }
            const ch = mtf1MoveToPos1(&table, rank);
            bwt_out[out_pos] = ch;
            hist_out[ch] += 1;
            out_pos += 1;
            prev_was_r1 = false;
        }
    }
}

// ============================================================================
// Parallel LF-Scatter (using pre-fused stripe histograms!) + 128-Cursor invBWT
// ============================================================================

/// Build packed `u32` LF-table from `bwt[0..N]` using the ALREADY-COMPUTED stripe histograms!
/// Zero histogram pass needed -> single parallel scatter pass!
fn buildPackedLfFromStripeHists(
    gpa: Allocator,
    bwt: []const u8,
    sentinel_row: u32,
    stripe_bounds: *const [NUM_STRIPES + 1]usize,
    stripe_hists: *const [NUM_STRIPES][256]u32,
    threads: usize,
) Allocator.Error![]u32 {
    const n = bwt.len;
    const lf = try gpa.alloc(u32, n + 1);
    errdefer gpa.free(lf);

    // Prefix sum across 4 stripe histograms (1024 ops -> < 0.002 ms!)
    var starts: [NUM_STRIPES][256]u32 = undefined;
    var running: u32 = 1; // row 0 is sentinel `$`
    for (0..256) |c| {
        for (0..NUM_STRIPES) |st| {
            starts[st][c] = running;
            running += stripe_hists[st][c];
        }
    }

    const scatterStripe = struct {
        fn run(bwt_s: []const u8, sent: u32, b_start: usize, b_end: usize, cum_init: [256]u32, lf_out: []u32) void {
            var cum = cum_init;
            // Map bwt index `bi` to BWT row `r`: `r = bi` if `bi < sent`, else `bi + 1`!
            if (b_end <= sent) {
                for (b_start..b_end) |bi| {
                    const ch = bwt_s[bi];
                    const next_r = cum[ch];
                    cum[ch] = next_r + 1;
                    lf_out[bi] = (next_r << 8) | ch;
                }
            } else if (b_start >= sent) {
                for (b_start..b_end) |bi| {
                    const ch = bwt_s[bi];
                    const next_r = cum[ch];
                    cum[ch] = next_r + 1;
                    lf_out[bi + 1] = (next_r << 8) | ch;
                }
            } else {
                for (b_start..sent) |bi| {
                    const ch = bwt_s[bi];
                    const next_r = cum[ch];
                    cum[ch] = next_r + 1;
                    lf_out[bi] = (next_r << 8) | ch;
                }
                lf_out[sent] = 0;
                for (sent..b_end) |bi| {
                    const ch = bwt_s[bi];
                    const next_r = cum[ch];
                    cum[ch] = next_r + 1;
                    lf_out[bi + 1] = (next_r << 8) | ch;
                }
            }
        }
    }.run;

    lf[sentinel_row] = 0;

    if (threads <= 1 or n < 128 * 1024) {
        for (0..NUM_STRIPES) |st| {
            scatterStripe(bwt, sentinel_row, stripe_bounds[st], stripe_bounds[st + 1], starts[st], lf);
        }
        return lf;
    }

    var handles: [NUM_STRIPES - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..NUM_STRIPES) |st| {
        handles[st - 1] = std.Thread.spawn(
            .{},
            scatterStripe,
            .{ bwt, sentinel_row, stripe_bounds[st], stripe_bounds[st + 1], starts[st], lf },
        ) catch break;
        spawned += 1;
    }
    scatterStripe(bwt, sentinel_row, stripe_bounds[0], stripe_bounds[1], starts[0], lf);
    for (handles[0..spawned]) |h| h.join();
    for (spawned + 1..NUM_STRIPES) |st| {
        scatterStripe(bwt, sentinel_row, stripe_bounds[st], stripe_bounds[st + 1], starts[st], lf);
    }

    return lf;
}

pub fn inverseBwtSingleCursor(lf: []const u32, out: []u8) void {
    const n = out.len;
    if (n == 0) return;
    var row: u32 = 0;
    var pos: usize = n;
    while (pos > 0) {
        pos -= 1;
        const entry = lf[row];
        out[pos] = @truncate(entry);
        row = entry >> 8;
    }
}

fn runCursorBatch(
    comptime LANES: usize,
    lf: []const u32,
    start_rows: *const [NUM_CURSORS]u32,
    out: []u8,
    lane_start: usize,
) void {
    const n = out.len;
    const chunk_len = n / NUM_CURSORS;

    var cur_row: [LANES]u32 = undefined;
    var write_pos: [LANES]usize = undefined;
    inline for (0..LANES) |i| {
        const lane = lane_start + i;
        cur_row[i] = start_rows[lane];
        write_pos[i] = if (lane + 1 == NUM_CURSORS) n else (lane + 1) * chunk_len;
        @prefetch(&lf[cur_row[i]], .{ .rw = .read, .locality = 0 });
    }

    for (0..chunk_len) |_| {
        inline for (0..LANES) |i| {
            const entry = lf[cur_row[i]];
            const next_r = entry >> 8;
            @prefetch(&lf[next_r], .{ .rw = .read, .locality = 0 });
            write_pos[i] -= 1;
            out[write_pos[i]] = @truncate(entry);
            cur_row[i] = next_r;
        }
    }

    if (lane_start + LANES == NUM_CURSORS) {
        const rem_start = (NUM_CURSORS - 1) * chunk_len;
        var row = cur_row[LANES - 1];
        var p = write_pos[LANES - 1];
        while (p > rem_start) {
            p -= 1;
            const entry = lf[row];
            out[p] = @truncate(entry);
            row = entry >> 8;
        }
    }
}

fn runThreadBatches(
    comptime BATCHES: usize,
    lf: []const u32,
    start_rows: *const [NUM_CURSORS]u32,
    out: []u8,
    lane_start: usize,
) void {
    inline for (0..BATCHES) |b| {
        runCursorBatch(8, lf, start_rows, out, lane_start + b * 8);
    }
}

pub fn inverseBwtMultiCursor(
    lf: []const u32,
    start_rows: *const [NUM_CURSORS]u32,
    out: []u8,
    threads: usize,
) void {
    const n = out.len;
    if (n == 0) return;
    if (n / NUM_CURSORS == 0) {
        inverseBwtSingleCursor(lf, out);
        return;
    }

    if (threads <= 1 or n < 64 * 1024) {
        runThreadBatches(16, lf, start_rows, out, 0);
        return;
    }

    if (threads >= 8) {
        var handles: [7]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..7) |t| {
            handles[t] = std.Thread.spawn(.{}, runThreadBatches, .{ 2, lf, start_rows, out, (t + 1) * 16 }) catch break;
            spawned += 1;
        }
        if (spawned == 7) {
            runThreadBatches(2, lf, start_rows, out, 0);
            for (handles) |h| h.join();
            return;
        }
        for (handles[0..spawned]) |h| h.join();
    }

    var handles4: [3]std.Thread = undefined;
    var spawned4: usize = 0;
    for (0..3) |t| {
        handles4[t] = std.Thread.spawn(.{}, runThreadBatches, .{ 4, lf, start_rows, out, (t + 1) * 32 }) catch break;
        spawned4 += 1;
    }
    if (spawned4 == 3) {
        runThreadBatches(4, lf, start_rows, out, 0);
        for (handles4) |h| h.join();
    } else {
        for (handles4[0..spawned4]) |h| h.join();
        runThreadBatches(16, lf, start_rows, out, 0);
    }
}

pub const CompressStats = struct {
    archive: []u8,
    filter_summary: [64]u8,
    filter_summary_len: usize,
    lzp_used: bool,
    lzp_reduced_bytes: usize,

    pub fn filterName(self: *const CompressStats) []const u8 {
        return self.filter_summary[0..self.filter_summary_len];
    }
};

/// Compress `input` with Prototype 2 v6:
/// `Per-1MB Filters -> Auto-LZP -> Balanced up-to-12 MB SA-IS BWT (128 cursors) -> 4 Parallel 3-Ctx 1-Sub-Bit Inline-Run M1FF2 + Selector 8-way tANS Stripes`!
pub fn compress(gpa: Allocator, input: []const u8) Allocator.Error!CompressStats {
    return compressWithBlockSize(gpa, input, MAX_BLOCK_SIZE);
}

pub fn compressWithBlockSize(gpa: Allocator, input: []const u8, max_blk: usize) Allocator.Error!CompressStats {
    const blk_cap: usize = @max(@as(usize, 1), @min(max_blk, MAX_BLOCK_SIZE));
    const seg_res = try filters.applySegmentedForward(gpa, input);
    defer seg_res.deinit(gpa);
    const data = seg_res.filtered orelse input;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, &MAGIC);
    var u32_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32_buf, @intCast(input.len), .little);
    try out.appendSlice(gpa, &u32_buf);

    var u16_buf: [2]u8 = undefined;
    std.mem.writeInt(u16, &u16_buf, @intCast(seg_res.seg_filters.len), .little);
    try out.appendSlice(gpa, &u16_buf);
    for (seg_res.seg_filters) |fk| try out.append(gpa, @intFromEnum(fk));

    const num_blocks: u32 = if (data.len == 0) 0 else @intCast((data.len + blk_cap - 1) / blk_cap);
    std.mem.writeInt(u32, &u32_buf, num_blocks, .little);
    try out.appendSlice(gpa, &u32_buf);

    var any_lzp = false;
    var lzp_saved: usize = 0;

    var off: usize = 0;
    var blk_idx: u32 = 0;
    while (off < data.len) : (blk_idx += 1) {
        const rem_blocks: usize = num_blocks - blk_idx;
        const rem_bytes: usize = data.len - off;
        const raw_block_len = @min(blk_cap, (rem_bytes + rem_blocks - 1) / rem_blocks);
        const raw_block = data[off .. off + raw_block_len];
        off += raw_block_len;

        const lzp_buf = try lzp.encode(gpa, raw_block);
        defer gpa.free(lzp_buf);
        const use_lzp = lzp_buf.len * 100 < raw_block.len * 65;
        const bwt_input = if (use_lzp) lzp_buf else raw_block;
        if (use_lzp) {
            any_lzp = true;
            lzp_saved += raw_block.len - lzp_buf.len;
        }

        const bwt_res = try sais.forwardBwt(gpa, bwt_input, NUM_CURSORS);
        defer bwt_res.deinit(gpa);

        // Divide BWT output into 4 independent stripes and encode ALL 4 IN PARALLEL on 4 threads!
        var stripe_bounds: [NUM_STRIPES + 1]usize = undefined;
        for (0..NUM_STRIPES) |st| stripe_bounds[st] = (bwt_input.len * st) / NUM_STRIPES;
        stripe_bounds[NUM_STRIPES] = bwt_input.len;

        var encoded_stripes: [NUM_STRIPES][]u8 = .{ &.{}, &.{}, &.{}, &.{} };
        defer for (encoded_stripes) |es| if (es.len > 0) gpa.free(es);

        const EncJob = struct {
            gpa: Allocator,
            slice: []const u8,
            res: Allocator.Error![]u8 = &.{},

            fn run(self: *@This()) void {
                self.res = encodeStripe(self.gpa, self.slice);
            }
        };

        var jobs: [NUM_STRIPES]EncJob = undefined;
        for (0..NUM_STRIPES) |st| {
            jobs[st] = .{ .gpa = gpa, .slice = bwt_res.bwt[stripe_bounds[st]..stripe_bounds[st + 1]] };
        }

        if (bwt_input.len >= 64 * 1024) {
            var handles: [NUM_STRIPES - 1]std.Thread = undefined;
            var spawned: usize = 0;
            for (1..NUM_STRIPES) |st| {
                handles[st - 1] = std.Thread.spawn(.{}, EncJob.run, .{&jobs[st]}) catch break;
                spawned += 1;
            }
            jobs[0].run();
            for (handles[0..spawned]) |h| h.join();
            for (spawned + 1..NUM_STRIPES) |st| jobs[st].run();
        } else {
            for (0..NUM_STRIPES) |st| jobs[st].run();
        }

        var first_err: ?Allocator.Error = null;
        for (0..NUM_STRIPES) |st| {
            if (jobs[st].res) |slice| {
                encoded_stripes[st] = slice;
            } else |e| {
                if (first_err == null) first_err = e;
            }
        }
        if (first_err) |e| return e;

        // Serialize block header + 4 stripe payloads
        try out.append(gpa, if (use_lzp) 1 else 0);
        std.mem.writeInt(u32, &u32_buf, @intCast(raw_block_len), .little);
        try out.appendSlice(gpa, &u32_buf);
        std.mem.writeInt(u32, &u32_buf, @intCast(bwt_input.len), .little);
        try out.appendSlice(gpa, &u32_buf);
        std.mem.writeInt(u32, &u32_buf, bwt_res.sentinel_row, .little);
        try out.appendSlice(gpa, &u32_buf);
        for (bwt_res.start_rows) |sr| {
            std.mem.writeInt(u32, &u32_buf, sr, .little);
            try out.appendSlice(gpa, &u32_buf);
        }
        for (encoded_stripes) |es| {
            std.mem.writeInt(u32, &u32_buf, @intCast(es.len), .little);
            try out.appendSlice(gpa, &u32_buf);
            try out.appendSlice(gpa, es);
        }
    }

    var stats = CompressStats{
        .archive = try out.toOwnedSlice(gpa),
        .filter_summary = undefined,
        .filter_summary_len = 0,
        .lzp_used = any_lzp,
        .lzp_reduced_bytes = lzp_saved,
    };
    const f_sum = seg_res.formatSummary(&stats.filter_summary);
    stats.filter_summary_len = f_sum.len;
    return stats;
}

pub const DecodeMode = enum {
    single_cursor_1,
    multi_cursor_1t,
    multi_cursor_mt,
};

pub const DecodeTiming = struct {
    decoded: []u8,
    stripes_ns: i96, // fused tANS + M1FF2 + LF-histogram (4 cores in MT mode!)
    lf_scatter_ns: i96, // parallel LF-scatter only (histogram already fused!)
    inv_bwt_ns: i96, // 128-cursor parallel invBWT
    post_ns: i96, // LZP + parallel per-1MB inverse filters
};

pub fn decompress(gpa: Allocator, archive: []const u8, mode: DecodeMode) ![]u8 {
    return decompressInternal(gpa, null, archive, mode, null);
}

pub fn decompressWithBreakdown(gpa: Allocator, io: std.Io, archive: []const u8, mode: DecodeMode) !DecodeTiming {
    var timing = DecodeTiming{
        .decoded = &.{},
        .stripes_ns = 0,
        .lf_scatter_ns = 0,
        .inv_bwt_ns = 0,
        .post_ns = 0,
    };
    timing.decoded = try decompressInternal(gpa, io, archive, mode, &timing);
    return timing;
}

fn decompressInternal(
    gpa: Allocator,
    maybe_io: ?std.Io,
    archive: []const u8,
    mode: DecodeMode,
    timing: ?*DecodeTiming,
) ![]u8 {
    if (archive.len < 14 or !std.mem.eql(u8, archive[0..4], &MAGIC)) {
        return error.InvalidMbwtArchive;
    }
    const total_len = std.mem.readInt(u32, archive[4..8], .little);
    const num_segs = std.mem.readInt(u16, archive[8..10], .little);
    var off: usize = 10;
    if (archive.len < off + num_segs + 4) return error.InvalidMbwtArchive;

    const seg_filters = try gpa.alloc(filters.FilterKind, num_segs);
    defer gpa.free(seg_filters);
    for (0..num_segs) |s| {
        seg_filters[s] = filters.FilterKind.fromByte(archive[off + s]) orelse return error.InvalidMbwtArchive;
    }
    off += num_segs;

    const num_blocks = std.mem.readInt(u32, archive[off..][0..4], .little);
    off += 4;

    const out = try gpa.alloc(u8, total_len);
    errdefer gpa.free(out);

    const mt_threads: usize = if (mode == .multi_cursor_mt)
        @min(@as(usize, 8), std.Thread.getCpuCount() catch 4)
    else
        1;

    var out_off: usize = 0;

    for (0..num_blocks) |_| {
        const hdr_size = 1 + 4 + 4 + 4 + NUM_CURSORS * 4;
        if (archive.len < off + hdr_size) return error.InvalidMbwtArchive;

        const use_lzp = (archive[off] & 1) != 0;
        off += 1;
        const raw_block_len = std.mem.readInt(u32, archive[off..][0..4], .little);
        off += 4;
        const bwt_len = std.mem.readInt(u32, archive[off..][0..4], .little);
        off += 4;
        if (raw_block_len > MAX_BLOCK_SIZE or bwt_len > MAX_BLOCK_SIZE or out_off + raw_block_len > total_len) {
            return error.InvalidMbwtArchive;
        }
        const sentinel_row = std.mem.readInt(u32, archive[off..][0..4], .little);
        off += 4;
        if (sentinel_row > bwt_len) return error.InvalidMbwtArchive;

        var start_rows: [NUM_CURSORS]u32 = undefined;
        for (0..NUM_CURSORS) |c| {
            start_rows[c] = std.mem.readInt(u32, archive[off..][0..4], .little);
            if (start_rows[c] > bwt_len) return error.InvalidMbwtArchive;
            off += 4;
        }

        var stripe_slices: [NUM_STRIPES][]const u8 = undefined;
        for (0..NUM_STRIPES) |st| {
            if (archive.len < off + 4) return error.InvalidMbwtArchive;
            const slen = std.mem.readInt(u32, archive[off..][0..4], .little);
            off += 4;
            if (archive.len < off + slen) return error.InvalidMbwtArchive;
            stripe_slices[st] = archive[off..][0..slen];
            off += slen;
        }

        var stripe_bounds: [NUM_STRIPES + 1]usize = undefined;
        for (0..NUM_STRIPES) |st| stripe_bounds[st] = (bwt_len * st) / NUM_STRIPES;
        stripe_bounds[NUM_STRIPES] = bwt_len;

        // 1. FUSED Parallel Decode of ALL 4 Stripes (`tANS` + `M1FF2` + `LF-histogram`!)
        const t0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        const bwt_buf = try gpa.alloc(u8, bwt_len);
        defer gpa.free(bwt_buf);
        var stripe_hists: [NUM_STRIPES][256]u32 = undefined;

        const DecJob = struct {
            gpa: Allocator,
            src: []const u8,
            dst: []u8,
            hist: *[256]u32,
            err: ?anyerror = null,

            fn run(self: *@This()) void {
                decodeStripeFused(self.gpa, self.src, self.dst, self.hist) catch |e| {
                    self.err = e;
                };
            }
        };

        var jobs: [NUM_STRIPES]DecJob = undefined;
        for (0..NUM_STRIPES) |st| {
            jobs[st] = .{
                .gpa = gpa,
                .src = stripe_slices[st],
                .dst = bwt_buf[stripe_bounds[st]..stripe_bounds[st + 1]],
                .hist = &stripe_hists[st],
            };
        }

        if (mt_threads >= 4 and bwt_len >= 64 * 1024) {
            var handles: [NUM_STRIPES - 1]std.Thread = undefined;
            var spawned: usize = 0;
            for (1..NUM_STRIPES) |st| {
                handles[st - 1] = std.Thread.spawn(.{}, DecJob.run, .{&jobs[st]}) catch break;
                spawned += 1;
            }
            jobs[0].run();
            for (handles[0..spawned]) |h| h.join();
            for (spawned + 1..NUM_STRIPES) |st| jobs[st].run();
        } else {
            for (0..NUM_STRIPES) |st| jobs[st].run();
        }

        for (jobs) |jb| {
            if (jb.err) |e| return e;
        }
        const t1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;

        // 2. Parallel LF-scatter ONLY (histograms already fused above!)
        const lf = try buildPackedLfFromStripeHists(gpa, bwt_buf, sentinel_row, &stripe_bounds, &stripe_hists, mt_threads);
        defer gpa.free(lf);
        const t2 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;

        // 3. 128-Cursor Parallel Inverse BWT!
        const bwt_target = if (use_lzp) try gpa.alloc(u8, bwt_len) else out[out_off..][0..raw_block_len];
        defer if (use_lzp) gpa.free(bwt_target);

        switch (mode) {
            .single_cursor_1 => inverseBwtSingleCursor(lf, bwt_target),
            .multi_cursor_1t => inverseBwtMultiCursor(lf, &start_rows, bwt_target, 1),
            .multi_cursor_mt => inverseBwtMultiCursor(lf, &start_rows, bwt_target, mt_threads),
        }
        const t3 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;

        // 4. Optional inverse LZP
        if (use_lzp) {
            try lzp.decodeInto(gpa, bwt_target, out[out_off..][0..raw_block_len]);
        }
        const t4 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;

        if (timing) |tm| {
            tm.stripes_ns += t0.durationTo(t1).nanoseconds;
            tm.lf_scatter_ns += t1.durationTo(t2).nanoseconds;
            tm.inv_bwt_ns += t2.durationTo(t3).nanoseconds;
            tm.post_ns += t3.durationTo(t4).nanoseconds;
        }

        out_off += raw_block_len;
    }

    if (out_off != total_len) return error.InvalidMbwtArchive;

    const tf0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
    try filters.applySegmentedInverse(gpa, out, seg_filters, mt_threads);
    const tf1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
    if (timing) |tm| tm.post_ns += tf0.durationTo(tf1).nanoseconds;

    return out;
}

test "Prototype 2 v6 4-Stripe Parallel 3-Ctx 1-Sub-Bit Inline-Run M1FF2 + Fused LF + 128-Cursor BWT" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xB007_5555);
    const rng = prng.random();

    // Verify 1-sub-bit inline zero-run encoding round-trip across ALL boundary run lengths (up to 12 MB)!
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 20, 21, 28, 29, 36, 255, 1024, 8196, 8197, 16388, 16389, 16390, 100_000, 4_000_000, 12_000_000 }) |z| {
        const enc = encodeInlineRun(z);
        const rd = RUN_DEC[enc.code];
        const dec_z: u32 = rd.base + enc.extra;
        try std.testing.expectEqual(z, dec_z);
        try std.testing.expectEqual(rd.nb, enc.nb);
        if (enc.nb > 0) try std.testing.expect(enc.extra < (@as(u32, 1) << enc.nb));
    }

    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(gpa);
    const phrases = [_][]const u8{
        "Fully parallel single-block BWT: 4 MTF+tANS stripes + fused LF + 128 cursors!\n",
        "Inline log-bucketed zero runs eliminate indirection overhead on runs 1..4098!\n",
        "{\"event\":\"trace\",\"svc\":\"router\",\"lat_us\":1420,\"ok\":true}\n",
        "\x00\x01\x02\xfe\xff\xff\x00\xfe\x80\x7f",
    };
    for (0..3000) |_| {
        try data.appendSlice(gpa, phrases[rng.uintLessThan(usize, phrases.len)]);
    }
    try data.appendSlice(gpa, "ODD_TAIL_129_BYTES_CHECK");

    const comp = try compress(gpa, data.items);
    defer gpa.free(comp.archive);
    try std.testing.expect(comp.archive.len * 10 < data.items.len);

    inline for (.{ DecodeMode.single_cursor_1, DecodeMode.multi_cursor_1t, DecodeMode.multi_cursor_mt }) |mode| {
        const dec = try decompress(gpa, comp.archive, mode);
        defer gpa.free(dec);
        try std.testing.expectEqualSlices(u8, data.items, dec);
    }
}
