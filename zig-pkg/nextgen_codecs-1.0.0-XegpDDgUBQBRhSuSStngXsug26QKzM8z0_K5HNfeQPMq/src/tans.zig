//! Interleaved Table-Driven tANS (FSE-style) Entropy Coder — v6!
//!
//! v6 upgrades:
//! 1. **In-Place Zero-Copy `readHeaderInto` + Fast `@memset` Single-Symbol Tables**:
//!    Eliminates 8-16 KB stack copies & `memcpyFast` overhead during selector/Order-1 table setup.
//! 2. **Tight L0-Cache 4+4 Overlapped 8-Way Decode (`decompressSelector8` & `decompressInterleaved(8)`)**:
//!    Precomputes `used0` via adder tree to overlap `w1` load with `w0` decode, writes `u32` symbol quads,
//!    and keeps all 8 lane states register-resident without I-cache unroll bloat.
//! 3. **SIMD-Transposed K-means + Register-Resident `u64` MTF + `Order1LitTans` (`O1_TABLE_LOG = 11`)**:
//!    128 KB L2-resident 16-cluster adaptive Order-1 tANS with hoisted fast-word decode loop.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const TABLE_LOG: u5 = 12;
pub const TABLE_SIZE: usize = 1 << TABLE_LOG; // 4096
pub const TABLE_MASK: usize = TABLE_SIZE - 1;
const SPREAD_STEP: usize = (TABLE_SIZE >> 1) + (TABLE_SIZE >> 3) + 3; // 2563

const MODE_RAW: u8 = 0;
const MODE_CONST: u8 = 1;
const MODE_TANS: u8 = 2;

const HDR_SPARSE: u8 = 0; // [0][active_minus_1: u8][syms...][varint (freq-1)...]
const HDR_BITMASK: u8 = 1; // [1][32-byte bitmask][varint (freq-1)...]
const HDR_SPARSE_PACKED: u8 = 3; // [3][active_minus_1: u8][syms...][bit-packed freqs...]
const HDR_BITMASK_PACKED: u8 = 4; // [4][32-byte bitmask][bit-packed freqs...]

/// Bit-pack `active - 1` positive frequencies (`1..4095`) using prefix code (1b for f=1, 3b for 2..3, 5b for 4..7, 7b for 8..15, 11b for 16..79, 17b for 80..4095).
fn packFreqsInto(freq: *const [256]u16, syms: []const u8, out_buf: *[512]u8) usize {
    var buf: u64 = 0;
    var cnt: u6 = 0;
    var pos: usize = 0;

    for (syms[0 .. syms.len - 1]) |s| {
        const f: u32 = freq[s];
        var bits: u32 = undefined;
        var nb: u5 = undefined;
        if (f == 1) {
            bits = 0;
            nb = 1;
        } else if (f <= 3) {
            bits = 0b01 | ((f - 2) << 2);
            nb = 3;
        } else if (f <= 7) {
            bits = 0b011 | ((f - 4) << 3);
            nb = 5;
        } else if (f <= 15) {
            bits = 0b0111 | ((f - 8) << 4);
            nb = 7;
        } else if (f <= 79) {
            bits = 0b01111 | ((f - 16) << 5);
            nb = 11;
        } else {
            bits = 0b11111 | (f << 5);
            nb = 17;
        }
        buf |= (@as(u64, bits) << cnt);
        cnt += nb;
        while (cnt >= 8) {
            out_buf[pos] = @truncate(buf);
            pos += 1;
            buf >>= 8;
            cnt -= 8;
        }
    }
    if (cnt > 0) {
        out_buf[pos] = @truncate(buf);
        pos += 1;
    }
    return pos;
}

/// Exact byte-aligned on-demand reader for `packFreqsInto` (never over-reads a single byte!).
fn unpackFreqs(bytes: []const u8, off_ptr: *usize, syms: []const u8, freq: *[256]u16, comptime SZ: usize) !void {
    var buf: u64 = 0;
    var cnt: u6 = 0;
    var off = off_ptr.*;

    const readBit = struct {
        inline fn run(b: []const u8, o: *usize, bf: *u64, c: *u6) !u1 {
            if (c.* == 0) {
                if (o.* >= b.len) return error.InvalidTansHeader;
                bf.* = b[o.*];
                o.* += 1;
                c.* = 8;
            }
            const bit: u1 = @truncate(bf.*);
            bf.* >>= 1;
            c.* -= 1;
            return bit;
        }
    }.run;

    const readBits = struct {
        inline fn run(b: []const u8, o: *usize, bf: *u64, c: *u6, nb: u5) !u32 {
            while (c.* < nb) {
                if (o.* >= b.len) return error.InvalidTansHeader;
                bf.* |= (@as(u64, b[o.*]) << c.*);
                o.* += 1;
                c.* += 8;
            }
            const mask: u64 = (@as(u64, 1) << nb) - 1;
            const v: u32 = @intCast(bf.* & mask);
            bf.* >>= nb;
            c.* -= nb;
            return v;
        }
    }.run;

    var sum: u32 = 0;
    for (syms[0 .. syms.len - 1]) |s| {
        var ones: u8 = 0;
        while (ones < 5) {
            if ((try readBit(bytes, &off, &buf, &cnt)) == 0) break;
            ones += 1;
        }
        const f: u16 = switch (ones) {
            0 => 1,
            1 => @intCast(2 + try readBits(bytes, &off, &buf, &cnt, 1)),
            2 => @intCast(4 + try readBits(bytes, &off, &buf, &cnt, 2)),
            3 => @intCast(8 + try readBits(bytes, &off, &buf, &cnt, 3)),
            4 => @intCast(16 + try readBits(bytes, &off, &buf, &cnt, 6)),
            5 => @intCast(try readBits(bytes, &off, &buf, &cnt, 12)),
            else => unreachable,
        };
        if (f == 0 or freq[s] != 0 or sum + f >= SZ) return error.InvalidTansHeader;
        freq[s] = f;
        sum += f;
    }
    const last_sym = syms[syms.len - 1];
    if (freq[last_sym] != 0 or sum >= SZ) return error.InvalidTansHeader;
    freq[last_sym] = @intCast(SZ - sum);
    off_ptr.* = off;
}

pub const DecodeEntry = packed struct(u32) {
    new_state_base: u16, // in [0, 4095]
    symbol: u8,
    nb_bits: u8, // 0..12
};

const EncSymInfo = struct {
    freq: u16,
    offset: u16,
    threshold: u16, // freq << max_bits
    max_bits: u5,
};

// ============================================================================
// Byte-Stream ReverseBitWriter + Branchless 64-Bit ForwardBitReader
// ============================================================================

const ReverseBitWriter = struct {
    bit_buf: u64 = 0,
    bit_cnt: u6 = 0,
    bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *ReverseBitWriter, gpa: Allocator) void {
        self.bytes.deinit(gpa);
    }

    inline fn push(self: *ReverseBitWriter, gpa: Allocator, val: u32, nb: u5) Allocator.Error!void {
        if (nb == 0) return;
        self.bit_buf = (self.bit_buf << nb) | val;
        self.bit_cnt += nb;
        if (self.bit_cnt >= 32) {
            self.bit_cnt -= 32;
            const top: u32 = @truncate(self.bit_buf >> self.bit_cnt);
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, top, .big);
            try self.bytes.appendSlice(gpa, &tmp);
            if (self.bit_cnt == 0) {
                self.bit_buf = 0;
            } else {
                self.bit_buf &= (@as(u64, 1) << self.bit_cnt) - 1;
            }
        }
    }

    fn flushWholeBytes(self: *ReverseBitWriter, gpa: Allocator) Allocator.Error!void {
        while (self.bit_cnt >= 8) {
            self.bit_cnt -= 8;
            try self.bytes.append(gpa, @truncate(self.bit_buf >> self.bit_cnt));
        }
        if (self.bit_cnt == 0) {
            self.bit_buf = 0;
        } else {
            self.bit_buf &= (@as(u64, 1) << self.bit_cnt) - 1;
        }
    }

    /// Append `[skip_bits: u8 (0..7)][reversed bytes...]` to `out`.
    /// Enables 2-instruction `u64 >> (bit_pos & 7)` zero-branch decoding!
    fn writeTo(self: *const ReverseBitWriter, out: *std.ArrayList(u8), gpa: Allocator) Allocator.Error!void {
        const has_rem = self.bit_cnt > 0;
        try out.ensureUnusedCapacity(gpa, 1 + @as(usize, @intFromBool(has_rem)) + self.bytes.items.len);
        if (has_rem) {
            const skip: u3 = @intCast(8 - @as(u8, self.bit_cnt));
            out.appendAssumeCapacity(skip);
            out.appendAssumeCapacity(@truncate(self.bit_buf << skip));
        } else {
            out.appendAssumeCapacity(0);
        }
        var i: usize = self.bytes.items.len;
        while (i > 0) {
            i -= 1;
            out.appendAssumeCapacity(self.bytes.items[i]);
        }
    }
};

pub const ForwardBitReader = struct {
    bytes: []const u8,
    bit_pos: usize,

    pub fn init(skip_bits: u3, bytes: []const u8) ForwardBitReader {
        return .{
            .bytes = bytes,
            .bit_pos = skip_bits,
        };
    }

    pub inline fn hasFastWord(self: *const ForwardBitReader) bool {
        return (self.bit_pos >> 3) + 8 <= self.bytes.len;
    }

    /// 2-instruction 57..64-bit peek (`mov` + `shrx`) when `hasFastWord()` is true!
    pub inline fn peekFast(self: *const ForwardBitReader) u64 {
        const w = std.mem.readInt(u64, self.bytes[self.bit_pos >> 3 ..][0..8], .little);
        return w >> @as(u3, @truncate(self.bit_pos));
    }

    /// Safe tail peek when within 7 bytes of EOF.
    pub fn peekSafe(self: *const ForwardBitReader) u64 {
        if (self.hasFastWord()) return self.peekFast();
        const byte_idx = self.bit_pos >> 3;
        var w: u64 = 0;
        const rem = if (byte_idx < self.bytes.len) @min(8, self.bytes.len - byte_idx) else 0;
        for (0..rem) |k| {
            w |= @as(u64, self.bytes[byte_idx + k]) << @intCast(k * 8);
        }
        return w >> @as(u3, @truncate(self.bit_pos));
    }

    pub inline fn popSafe(self: *ForwardBitReader, nb: u5) u16 {
        const w = self.peekSafe();
        self.bit_pos += nb;
        const mask: u64 = (@as(u64, 1) << nb) - 1;
        return @intCast(w & mask);
    }
};

// ============================================================================
// Standard 12-bit tANS Table (Encoder + Decode-Only Fast Reader)
// ============================================================================

fn makeStateDecLut(comptime LOG: u5) [(@as(usize, 1) << LOG) * 2]u32 {
    @setEvalBranchQuota(100_000);
    const SZ: usize = @as(usize, 1) << LOG;
    var lut: [SZ * 2]u32 = undefined;
    lut[0] = 0;
    for (1..SZ * 2) |ns| {
        const high_bit: u5 = @intCast(31 - @clz(@as(u32, @intCast(ns))));
        const nb_bits: u5 = LOG - high_bit;
        const base: u16 = @intCast((@as(u32, @intCast(ns)) << nb_bits) - SZ);
        lut[ns] = @as(u32, base) | (@as(u32, nb_bits) << 24);
    }
    return lut;
}

const TANS12_STATE_LUT: [TABLE_SIZE * 2]u32 = makeStateDecLut(TABLE_LOG);

const TansDecTable = struct {
    decode: [TABLE_SIZE]DecodeEntry,

    fn buildFromNormalizedInto(freq: *const [256]u16, syms: []const u8, out_table: *TansDecTable) void {
        var table_symbol: [TABLE_SIZE]u8 = undefined;
        var pos: usize = 0;

        for (syms) |s| {
            var rem: usize = freq[s];
            while (rem >= 4) : (rem -= 4) {
                table_symbol[pos] = s;
                const p1 = (pos + SPREAD_STEP) & TABLE_MASK;
                table_symbol[p1] = s;
                const p2 = (p1 + SPREAD_STEP) & TABLE_MASK;
                table_symbol[p2] = s;
                const p3 = (p2 + SPREAD_STEP) & TABLE_MASK;
                table_symbol[p3] = s;
                pos = (p3 + SPREAD_STEP) & TABLE_MASK;
            }
            while (rem > 0) : (rem -= 1) {
                table_symbol[pos] = s;
                pos = (pos + SPREAD_STEP) & TABLE_MASK;
            }
        }

        var sym_next: [256]u16 = freq.*;
        const out_u32: *[TABLE_SIZE]u32 = @ptrCast(&out_table.decode);
        for (0..TABLE_SIZE) |x| {
            const s = table_symbol[x];
            const ns = sym_next[s];
            sym_next[s] = ns + 1;
            out_u32[x] = TANS12_STATE_LUT[ns] | (@as(u32, s) << 16);
        }
    }

    fn readHeaderInto(bytes: []const u8, out_table: *TansDecTable) !usize {
        if (bytes.len < 2) return error.InvalidTansHeader;
        const kind = bytes[0];
        var off: usize = 1;

        var active_syms: [256]u8 = undefined;
        var active: usize = 0;

        if (kind == HDR_SPARSE or kind == HDR_SPARSE_PACKED) {
            active = @as(usize, bytes[off]) + 1;
            off += 1;
            if (active < 2 or bytes.len < off + active) return error.InvalidTansHeader;
            @memcpy(active_syms[0..active], bytes[off..][0..active]);
            off += active;
        } else if (kind == HDR_BITMASK or kind == HDR_BITMASK_PACKED) {
            if (bytes.len < off + 32) return error.InvalidTansHeader;
            const mask = bytes[off..][0..32];
            off += 32;
            for (0..256) |s| {
                if ((mask[s >> 3] & (@as(u8, 1) << @intCast(s & 7))) != 0) {
                    active_syms[active] = @intCast(s);
                    active += 1;
                }
            }
            if (active < 2) return error.InvalidTansHeader;
        } else {
            return error.InvalidTansHeader;
        }

        var freq: [256]u16 = @splat(0);
        if (kind == HDR_SPARSE_PACKED or kind == HDR_BITMASK_PACKED) {
            try unpackFreqs(bytes, &off, active_syms[0..active], &freq, TABLE_SIZE);
        } else {
            var sum: u32 = 0;
            for (active_syms[0 .. active - 1]) |s| {
                if (off >= bytes.len) return error.InvalidTansHeader;
                const b0 = bytes[off];
                off += 1;
                var v: u16 = b0 & 0x7F;
                if ((b0 & 0x80) != 0) {
                    if (off >= bytes.len) return error.InvalidTansHeader;
                    v |= @as(u16, bytes[off]) << 7;
                    off += 1;
                }
                const f: u16 = v + 1;
                if (freq[s] != 0 or sum + f >= TABLE_SIZE) return error.InvalidTansHeader;
                freq[s] = f;
                sum += f;
            }

            const last_sym = active_syms[active - 1];
            if (freq[last_sym] != 0 or sum >= TABLE_SIZE) return error.InvalidTansHeader;
            freq[last_sym] = @intCast(TABLE_SIZE - sum);
        }

        buildFromNormalizedInto(&freq, active_syms[0..active], out_table);
        return off;
    }
};

pub const TansTable = struct {
    freq: [256]u16,
    decode: [TABLE_SIZE]DecodeEntry,
    enc_sym: [256]EncSymInfo,
    enc_state: [TABLE_SIZE]u16,

    /// Normalize raw counts to sum to `TABLE_SIZE == 4096`.
    /// Returns `null` if input has `<= 1` distinct byte value.
    pub fn buildFromCounts(counts: *const [256]u64) ?TansTable {
        var total: u64 = 0;
        var active: u32 = 0;
        for (counts) |c| {
            total += c;
            if (c > 0) active += 1;
        }
        if (active <= 1) return null;

        var freq: [256]u16 = @splat(0);
        var sum: u32 = 0;
        const tot_f: f64 = @floatFromInt(total);
        const sz_f: f64 = @floatFromInt(TABLE_SIZE);
        for (counts, 0..) |c, i| {
            if (c == 0) continue;
            const ideal = @as(f64, @floatFromInt(c)) * sz_f / tot_f;
            const f: u16 = @intCast(@max(@as(u32, 1), @as(u32, @intFromFloat(@round(ideal)))));
            freq[i] = f;
            sum += f;
        }
        // Exact KL-divergence marginal adjustment to hit `sum == TABLE_SIZE` without shrinking common symbols!
        while (sum > TABLE_SIZE) {
            var best_s: usize = 0;
            var best_loss: f64 = std.math.inf(f64);
            for (0..256) |s| {
                if (freq[s] > 1) {
                    const loss = @as(f64, @floatFromInt(counts[s])) / (@as(f64, @floatFromInt(freq[s])) - 0.5);
                    if (loss < best_loss) {
                        best_loss = loss;
                        best_s = s;
                    }
                }
            }
            freq[best_s] -= 1;
            sum -= 1;
        }
        while (sum < TABLE_SIZE) {
            var best_s: usize = 0;
            var best_gain: f64 = -1.0;
            for (0..256) |s| {
                if (counts[s] > 0) {
                    const gain = @as(f64, @floatFromInt(counts[s])) / (@as(f64, @floatFromInt(freq[s])) + 0.5);
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_s = s;
                    }
                }
            }
            freq[best_s] += 1;
            sum += 1;
        }

        return buildFromNormalized(&freq);
    }

    pub fn buildFromNormalized(freq: *const [256]u16) TansTable {
        var table: TansTable = undefined;
        table.freq = freq.*;

        var table_symbol: [TABLE_SIZE]u8 = undefined;
        var pos: usize = 0;
        var sym_offset: [256]u16 = undefined;
        var cur_off: u16 = 0;

        for (0..256) |s| {
            sym_offset[s] = cur_off;
            const f = freq[s];
            if (f == 0) {
                table.enc_sym[s] = .{ .freq = 0, .offset = 0, .threshold = 0, .max_bits = 0 };
                continue;
            }
            cur_off += f;
            for (0..f) |_| {
                table_symbol[pos] = @intCast(s);
                pos = (pos + SPREAD_STEP) & TABLE_MASK;
            }

            const high_bit: u5 = @intCast(31 - @clz(@as(u32, f)));
            const max_bits: u5 = TABLE_LOG - high_bit;
            table.enc_sym[s] = .{
                .freq = f,
                .offset = sym_offset[s],
                .threshold = @intCast(@as(u32, f) << max_bits),
                .max_bits = max_bits,
            };
        }
        std.debug.assert(cur_off == TABLE_SIZE);

        var sym_next: [256]u16 = freq.*;
        for (0..TABLE_SIZE) |x| {
            const s = table_symbol[x];
            const next_state = sym_next[s];
            sym_next[s] = next_state + 1;

            const high_bit: u5 = @intCast(31 - @clz(@as(u32, next_state)));
            const nb_bits: u5 = TABLE_LOG - high_bit;
            const base: u16 = @intCast((@as(u32, next_state) << nb_bits) - TABLE_SIZE);

            table.decode[x] = .{
                .new_state_base = base,
                .symbol = s,
                .nb_bits = @intCast(nb_bits),
            };

            const slot = @as(usize, sym_offset[s]) + @as(usize, next_state - freq[s]);
            table.enc_state[slot] = @intCast(x);
        }

        return table;
    }

    pub fn writeHeader(self: *const TansTable, out: *std.ArrayList(u8), gpa: Allocator) Allocator.Error!void {
        var active_syms: [256]u8 = undefined;
        var active: usize = 0;
        for (self.freq, 0..) |f, i| {
            if (f > 0) {
                active_syms[active] = @intCast(i);
                active += 1;
            }
        }
        std.debug.assert(active >= 2);

        var packed_buf: [512]u8 = undefined;
        const packed_len = packFreqsInto(&self.freq, active_syms[0..active], &packed_buf);
        var varint_len: usize = 0;
        for (active_syms[0 .. active - 1]) |s| {
            varint_len += if (self.freq[s] - 1 < 128) 1 else 2;
        }
        const use_packed = packed_len < varint_len;

        if (active <= 31) {
            try out.append(gpa, if (use_packed) HDR_SPARSE_PACKED else HDR_SPARSE);
            try out.append(gpa, @intCast(active - 1));
            try out.appendSlice(gpa, active_syms[0..active]);
        } else {
            try out.append(gpa, if (use_packed) HDR_BITMASK_PACKED else HDR_BITMASK);
            var mask: [32]u8 = @splat(0);
            for (active_syms[0..active]) |s| {
                mask[s >> 3] |= @as(u8, 1) << @intCast(s & 7);
            }
            try out.appendSlice(gpa, &mask);
        }

        if (use_packed) {
            try out.appendSlice(gpa, packed_buf[0..packed_len]);
        } else {
            for (active_syms[0 .. active - 1]) |s| {
                const v: u16 = self.freq[s] - 1;
                if (v < 128) {
                    try out.append(gpa, @intCast(v));
                } else {
                    try out.append(gpa, @intCast((v & 0x7F) | 0x80));
                    try out.append(gpa, @intCast(v >> 7));
                }
            }
        }
    }
};

/// Compress `input` using `K`-way interleaved tANS (`K = 4` or `K = 8`).
pub fn compressInterleaved(comptime K: usize, gpa: Allocator, input: []const u8) Allocator.Error![]u8 {
    comptime std.debug.assert(K == 4 or K == 8);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    if (input.len == 0) {
        try out.ensureTotalCapacity(gpa, 5);
        out.appendAssumeCapacity(MODE_RAW);
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, 0, .little);
        out.appendSliceAssumeCapacity(&lb);
        return try out.toOwnedSlice(gpa);
    }

    var counts: [256]u64 = @splat(0);
    for (input) |b| counts[b] += 1;

    const maybe_table = TansTable.buildFromCounts(&counts);
    if (maybe_table == null) {
        try out.ensureTotalCapacity(gpa, 6);
        out.appendAssumeCapacity(MODE_CONST);
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, @intCast(input.len), .little);
        out.appendSliceAssumeCapacity(&lb);
        out.appendAssumeCapacity(input[0]);
        return try out.toOwnedSlice(gpa);
    }

    const table = maybe_table.?;
    var bw = ReverseBitWriter{};
    defer bw.deinit(gpa);

    var states: [K]u16 = @splat(0);
    var i: usize = input.len;
    while (i > 0) {
        i -= 1;
        const lane = i % K;
        const sym = input[i];
        const info = table.enc_sym[sym];
        const y: u32 = @as(u32, TABLE_SIZE) + @as(u32, states[lane]);
        const nb_bits: u5 = if (y >= info.threshold) info.max_bits else info.max_bits - 1;
        const mask: u32 = (@as(u32, 1) << nb_bits) - 1;
        try bw.push(gpa, y & mask, nb_bits);
        const next_state: u32 = y >> nb_bits;
        states[lane] = table.enc_state[@as(usize, info.offset) + @as(usize, next_state - info.freq)];
    }
    try bw.flushWholeBytes(gpa);

    var hdr_tmp: std.ArrayList(u8) = .empty;
    defer hdr_tmp.deinit(gpa);
    try table.writeHeader(&hdr_tmp, gpa);

    const tans_total = 5 + hdr_tmp.items.len + K * 2 + 2 + bw.bytes.items.len;
    if (tans_total >= 5 + input.len) {
        try out.ensureTotalCapacity(gpa, 5 + input.len);
        out.appendAssumeCapacity(MODE_RAW);
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, @intCast(input.len), .little);
        out.appendSliceAssumeCapacity(&lb);
        out.appendSliceAssumeCapacity(input);
        return try out.toOwnedSlice(gpa);
    }

    try out.ensureTotalCapacity(gpa, tans_total);
    out.appendAssumeCapacity(MODE_TANS);
    var lb: [4]u8 = undefined;
    std.mem.writeInt(u32, &lb, @intCast(input.len), .little);
    out.appendSliceAssumeCapacity(&lb);
    out.appendSliceAssumeCapacity(hdr_tmp.items);

    for (states) |st| {
        var sb: [2]u8 = undefined;
        std.mem.writeInt(u16, &sb, st, .little);
        out.appendSliceAssumeCapacity(&sb);
    }
    try bw.writeTo(&out, gpa);
    return try out.toOwnedSlice(gpa);
}

fn estimateHistBits(counts: *const [256]u64, total: u64, comptime K: usize) f64 {
    if (total == 0) return 40.0;
    var active: usize = 0;
    var entropy: f64 = 0.0;
    const tot_f: f64 = @floatFromInt(total);
    var big_syms: usize = 0;
    for (counts) |c| {
        if (c == 0) continue;
        active += 1;
        const cf: f64 = @floatFromInt(c);
        entropy += cf * @log2(tot_f / cf);
        if (c * 32 > total) big_syms += 1;
    }
    if (active <= 1) return 48.0;
    const sym_list_bytes: usize = if (active <= 31) 2 + active else 33;
    const freq_bytes: usize = (active - 1) + big_syms;
    const header_bits: f64 = @floatFromInt((5 + 4 + K * 2 + 2 + sym_list_bytes + freq_bytes) * 8);
    return @min(entropy + header_bits, @as(f64, @floatFromInt((5 + 4 + total) * 8)));
}

pub fn compressAdaptive(
    comptime K: usize,
    gpa: Allocator,
    input: []const u8,
    base_chunk_size: usize,
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var u32_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32_buf, @intCast(input.len), .little);
    try out.appendSlice(gpa, &u32_buf);

    if (input.len == 0) {
        std.mem.writeInt(u32, &u32_buf, 0, .little);
        try out.appendSlice(gpa, &u32_buf);
        return try out.toOwnedSlice(gpa);
    }

    const Span = struct { start: usize, end: usize };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(gpa);

    var cur_start: usize = 0;
    var cur_end: usize = @min(base_chunk_size, input.len);
    var cur_h: [256]u64 = @splat(0);
    for (input[cur_start..cur_end]) |b| cur_h[b] += 1;
    var cur_cost = estimateHistBits(&cur_h, cur_end - cur_start, K);

    var next_start: usize = cur_end;
    while (next_start < input.len) {
        const next_end = @min(next_start + base_chunk_size, input.len);
        var next_h: [256]u64 = @splat(0);
        for (input[next_start..next_end]) |b| next_h[b] += 1;
        const next_cost = estimateHistBits(&next_h, next_end - next_start, K);

        var merged_h: [256]u64 = undefined;
        for (0..256) |s| merged_h[s] = cur_h[s] + next_h[s];
        const merged_cost = estimateHistBits(&merged_h, next_end - cur_start, K);

        if (merged_cost <= cur_cost + next_cost and (next_end - cur_start) <= 256 * 1024) {
            cur_end = next_end;
            cur_h = merged_h;
            cur_cost = merged_cost;
        } else {
            try spans.append(gpa, .{ .start = cur_start, .end = cur_end });
            cur_start = next_start;
            cur_end = next_end;
            cur_h = next_h;
            cur_cost = next_cost;
        }
        next_start = next_end;
    }
    try spans.append(gpa, .{ .start = cur_start, .end = cur_end });

    std.mem.writeInt(u32, &u32_buf, @intCast(spans.items.len), .little);
    try out.appendSlice(gpa, &u32_buf);

    for (spans.items) |sp| {
        const comp = try compressInterleaved(K, gpa, input[sp.start..sp.end]);
        defer gpa.free(comp);
        std.mem.writeInt(u32, &u32_buf, @intCast(comp.len), .little);
        try out.appendSlice(gpa, &u32_buf);
        try out.appendSlice(gpa, comp);
    }

    return try out.toOwnedSlice(gpa);
}

pub fn decompressAdaptive(comptime K: usize, gpa: Allocator, compressed: []const u8) ![]u8 {
    if (compressed.len < 8) return error.InvalidTansStream;
    const orig_len = std.mem.readInt(u32, compressed[0..4], .little);
    const num_chunks = std.mem.readInt(u32, compressed[4..8], .little);

    const out = try gpa.alloc(u8, orig_len);
    errdefer gpa.free(out);

    var off: usize = 8;
    var out_pos: usize = 0;
    for (0..num_chunks) |_| {
        if (compressed.len < off + 4) return error.InvalidTansStream;
        const clen = std.mem.readInt(u32, compressed[off..][0..4], .little);
        off += 4;
        if (compressed.len < off + clen) return error.InvalidTansStream;
        const chunk_slice = compressed[off..][0..clen];
        const chunk_orig = try peekOrigLen(chunk_slice);
        if (out_pos + chunk_orig > orig_len) return error.InvalidTansStream;
        try decompressInterleavedInto(K, chunk_slice, out[out_pos..][0..chunk_orig]);
        out_pos += chunk_orig;
        off += clen;
    }
    if (out_pos != orig_len) return error.InvalidTansStream;
    return out;
}

pub fn decompressInterleaved(comptime K: usize, gpa: Allocator, compressed: []const u8) ![]u8 {
    comptime std.debug.assert(K == 4 or K == 8);
    if (compressed.len < 5) return error.InvalidTansStream;
    const orig_len = std.mem.readInt(u32, compressed[1..5], .little);
    const out = try gpa.alloc(u8, orig_len);
    errdefer gpa.free(out);
    try decompressInterleavedInto(K, compressed, out);
    return out;
}

pub fn decompressInterleavedInto(comptime K: usize, compressed: []const u8, out: []u8) !void {
    comptime std.debug.assert(K == 4 or K == 8);
    if (compressed.len < 5) return error.InvalidTansStream;

    const mode = compressed[0];
    const orig_len = std.mem.readInt(u32, compressed[1..5], .little);
    if (out.len != orig_len) return error.InvalidOutputLength;

    switch (mode) {
        MODE_RAW => {
            if (compressed.len != 5 + orig_len) return error.InvalidTansStream;
            @memcpy(out, compressed[5..]);
            return;
        },
        MODE_CONST => {
            if (compressed.len != 6) return error.InvalidTansStream;
            @memset(out, compressed[5]);
            return;
        },
        MODE_TANS => {},
        else => return error.InvalidTansStream,
    }

    var dec_table: TansDecTable = undefined;
    const hdr_consumed = try TansDecTable.readHeaderInto(compressed[5..], &dec_table);
    const decode_table = &dec_table.decode;
    var off: usize = 5 + hdr_consumed;

    if (compressed.len < off + K * 2 + 1) return error.InvalidTansStream;

    var states: [K]u16 = undefined;
    for (0..K) |lane| {
        states[lane] = std.mem.readInt(u16, compressed[off..][0..2], .little);
        if (states[lane] >= TABLE_SIZE) return error.InvalidTansState;
        off += 2;
    }

    const skip_raw = compressed[off];
    if (skip_raw >= 8) return error.InvalidTansStream;
    off += 1;

    var br = ForwardBitReader.init(@intCast(skip_raw), compressed[off..]);

    var i: usize = 0;
    const full_end = orig_len - (orig_len % K);
    if (K == 8) {
        const br_bytes = br.bytes;
        var bit_pos = br.bit_pos;
        // Fast 64-byte group batches: hoist `hasFastWord` ONCE per 64 symbols (max 64*12/8 + 8 = 104 B),
        // tight 4+4 overlapped loop (fits in L0 uop cache, zero `states` stack spills)!
        while (i + 64 <= full_end and (bit_pos >> 3) + 104 <= br_bytes.len) {
            const grp_end = i + 64;
            while (i < grp_end) : (i += 8) {
                const e0 = decode_table[states[0]];
                const e1 = decode_table[states[1]];
                const e2 = decode_table[states[2]];
                const e3 = decode_table[states[3]];
                const nb0: u5 = @intCast(e0.nb_bits);
                const nb1: u5 = @intCast(e1.nb_bits);
                const nb2: u5 = @intCast(e2.nb_bits);
                const nb3: u5 = @intCast(e3.nb_bits);
                const used0: usize = (@as(usize, nb0) + @as(usize, nb1)) + (@as(usize, nb2) + @as(usize, nb3));
                const bp1 = bit_pos + used0;

                var w0 = std.mem.readInt(u64, br_bytes[bit_pos >> 3 ..][0..8], .little) >> @as(u3, @truncate(bit_pos));
                var w1 = std.mem.readInt(u64, br_bytes[bp1 >> 3 ..][0..8], .little) >> @as(u3, @truncate(bp1));

                const syms_lo: u32 =
                    @as(u32, e0.symbol) |
                    (@as(u32, e1.symbol) << 8) |
                    (@as(u32, e2.symbol) << 16) |
                    (@as(u32, e3.symbol) << 24);
                std.mem.writeInt(u32, out[i..][0..4], syms_lo, .little);

                states[0] = e0.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb0) - 1)));
                w0 >>= nb0;
                states[1] = e1.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb1) - 1)));
                w0 >>= nb1;
                states[2] = e2.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb2) - 1)));
                w0 >>= nb2;
                states[3] = e3.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb3) - 1)));

                const e4 = decode_table[states[4]];
                const e5 = decode_table[states[5]];
                const e6 = decode_table[states[6]];
                const e7 = decode_table[states[7]];
                const nb4: u5 = @intCast(e4.nb_bits);
                const nb5: u5 = @intCast(e5.nb_bits);
                const nb6: u5 = @intCast(e6.nb_bits);
                const nb7: u5 = @intCast(e7.nb_bits);
                bit_pos = bp1 + ((@as(usize, nb4) + @as(usize, nb5)) + (@as(usize, nb6) + @as(usize, nb7)));

                const syms_hi: u32 =
                    @as(u32, e4.symbol) |
                    (@as(u32, e5.symbol) << 8) |
                    (@as(u32, e6.symbol) << 16) |
                    (@as(u32, e7.symbol) << 24);
                std.mem.writeInt(u32, out[i + 4 ..][0..4], syms_hi, .little);

                states[4] = e4.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb4) - 1)));
                w1 >>= nb4;
                states[5] = e5.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb5) - 1)));
                w1 >>= nb5;
                states[6] = e6.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb6) - 1)));
                w1 >>= nb6;
                states[7] = e7.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb7) - 1)));
            }
        }
        br.bit_pos = bit_pos;
    }
    while (i < full_end) : (i += K) {
        var entries: [K]DecodeEntry = undefined;
        inline for (0..K) |lane| {
            entries[lane] = decode_table[states[lane]];
        }

        if (K == 4) {
            // 4 * 12 = 48 <= 57 bits -> ONE single 2-instruction `peekFast()`!
            var w = if (br.hasFastWord()) br.peekFast() else br.peekSafe();
            var used: usize = 0;
            inline for (0..4) |lane| {
                const nb: u5 = @intCast(entries[lane].nb_bits);
                out[i + lane] = entries[lane].symbol;
                states[lane] = entries[lane].new_state_base + @as(u16, @intCast(w & ((@as(u64, 1) << nb) - 1)));
                w >>= nb;
                used += nb;
            }
            br.bit_pos += used;
        } else {
            var w0 = if (br.hasFastWord()) br.peekFast() else br.peekSafe();
            var used0: usize = 0;
            inline for (0..4) |lane| {
                const nb: u5 = @intCast(entries[lane].nb_bits);
                out[i + lane] = entries[lane].symbol;
                states[lane] = entries[lane].new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb) - 1)));
                w0 >>= nb;
                used0 += nb;
            }
            br.bit_pos += used0;

            var w1 = if (br.hasFastWord()) br.peekFast() else br.peekSafe();
            var used1: usize = 0;
            inline for (4..8) |lane| {
                const nb: u5 = @intCast(entries[lane].nb_bits);
                out[i + lane] = entries[lane].symbol;
                states[lane] = entries[lane].new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb) - 1)));
                w1 >>= nb;
                used1 += nb;
            }
            br.bit_pos += used1;
        }
    }

    var lane: usize = 0;
    while (i < orig_len) : ({
        i += 1;
        lane += 1;
    }) {
        const e = decode_table[states[lane]];
        out[i] = e.symbol;
        states[lane] = e.new_state_base + br.popSafe(@intCast(e.nb_bits));
    }
}

pub fn peekOrigLen(compressed: []const u8) !usize {
    if (compressed.len < 5) return error.InvalidTansStream;
    return std.mem.readInt(u32, compressed[1..5], .little);
}

// ============================================================================
// Parameterized Cluster-Sparse Table (`LOG = 11` for Selector8, `LOG = 10` for Order-1!)
// ============================================================================

const SEL_HDR_SPARSE: u8 = 0;
const SEL_HDR_BITMASK: u8 = 1;
const SEL_HDR_SINGLE: u8 = 2;

fn SparseDecTable(comptime LOG: u5) type {
    const SZ: usize = 1 << LOG;
    const MASK: usize = SZ - 1;
    const STEP: usize = (SZ >> 1) + (SZ >> 3) + 3;
    const STATE_LUT: [SZ * 2]u32 = makeStateDecLut(LOG);

    return struct {
        const Self = @This();
        decode: [SZ]DecodeEntry,

        fn buildFromNormalizedInto(freq: *const [256]u16, syms: []const u8, out_table: *Self) void {
            var table_symbol: [SZ]u8 = undefined;
            var pos: usize = 0;

            for (syms) |s| {
                var rem: usize = freq[s];
                while (rem >= 4) : (rem -= 4) {
                    table_symbol[pos] = s;
                    const p1 = (pos + STEP) & MASK;
                    table_symbol[p1] = s;
                    const p2 = (p1 + STEP) & MASK;
                    table_symbol[p2] = s;
                    const p3 = (p2 + STEP) & MASK;
                    table_symbol[p3] = s;
                    pos = (p3 + STEP) & MASK;
                }
                while (rem > 0) : (rem -= 1) {
                    table_symbol[pos] = s;
                    pos = (pos + STEP) & MASK;
                }
            }

            var sym_next: [256]u16 = freq.*;
            const out_u32: *[SZ]u32 = @ptrCast(&out_table.decode);
            for (0..SZ) |x| {
                const s = table_symbol[x];
                const ns = sym_next[s];
                sym_next[s] = ns + 1;
                out_u32[x] = STATE_LUT[ns] | (@as(u32, s) << 16);
            }
        }

        fn readHeaderInto(bytes: []const u8, out_table: *Self) !usize {
            if (bytes.len < 2) return error.InvalidTansHeader;
            const kind = bytes[0];
            var off: usize = 1;

            if (kind == SEL_HDR_SINGLE) {
                const sym = bytes[1];
                for (&out_table.decode, 0..) |*e, x| {
                    e.* = .{
                        .new_state_base = @intCast(x),
                        .symbol = sym,
                        .nb_bits = 0,
                    };
                }
                return 2;
            }

            var freq: [256]u16 = @splat(0);
            var syms: [256]u8 = undefined;
            var active: usize = 0;
            if (kind == SEL_HDR_SPARSE or kind == HDR_SPARSE_PACKED) {
                active = @as(usize, bytes[off]) + 1;
                off += 1;
                if (active < 2 or bytes.len < off + active) return error.InvalidTansHeader;
                @memcpy(syms[0..active], bytes[off..][0..active]);
                off += active;
            } else if (kind == SEL_HDR_BITMASK or kind == HDR_BITMASK_PACKED) {
                if (bytes.len < off + 32) return error.InvalidTansHeader;
                const mask = bytes[off..][0..32];
                off += 32;
                for (0..256) |s| {
                    if ((mask[s >> 3] & (@as(u8, 1) << @intCast(s & 7))) != 0) {
                        syms[active] = @intCast(s);
                        active += 1;
                    }
                }
                if (active < 2) return error.InvalidTansHeader;
            } else {
                return error.InvalidTansHeader;
            }

            if (kind == HDR_SPARSE_PACKED or kind == HDR_BITMASK_PACKED) {
                try unpackFreqs(bytes, &off, syms[0..active], &freq, SZ);
            } else {
                var sum: u32 = 0;
                for (syms[0 .. active - 1]) |s| {
                    if (off >= bytes.len) return error.InvalidTansHeader;
                    const b0 = bytes[off];
                    off += 1;
                    var v: u16 = b0 & 0x7F;
                    if ((b0 & 0x80) != 0) {
                        if (off >= bytes.len) return error.InvalidTansHeader;
                        v |= @as(u16, bytes[off]) << 7;
                        off += 1;
                    }
                    const f: u16 = v + 1;
                    if (freq[s] != 0 or sum + f >= SZ) return error.InvalidTansHeader;
                    freq[s] = f;
                    sum += f;
                }
                const last_sym = syms[active - 1];
                if (freq[last_sym] != 0 or sum >= SZ) return error.InvalidTansHeader;
                freq[last_sym] = @intCast(SZ - sum);
            }
            buildFromNormalizedInto(&freq, syms[0..active], out_table);
            return off;
        }
    };
}

fn SparseEncTable(comptime LOG: u5) type {
    const SZ: usize = 1 << LOG;
    const MASK: usize = SZ - 1;
    const STEP: usize = (SZ >> 1) + (SZ >> 3) + 3;

    return struct {
        const Self = @This();
        freq: [256]u16,
        enc_sym: [256]EncSymInfo,
        enc_state: [SZ]u16,

        fn buildClusterSparse(counts: *const [256]u64) Self {
            var total: u64 = 0;
            var active: u32 = 0;
            var last_sym: u8 = 0;
            for (0..256) |s| {
                if (counts[s] > 0) {
                    active += 1;
                    total += counts[s];
                    last_sym = @intCast(s);
                }
            }
            std.debug.assert(active >= 1);

            var freq: [256]u16 = @splat(0);
            if (active == 1) {
                freq[last_sym] = @intCast(SZ);
                return buildFromNormalized(&freq);
            }

            var sum: u32 = 0;
            const tot_f: f64 = @floatFromInt(total);
            const sz_f: f64 = @floatFromInt(SZ);
            for (0..256) |s| {
                if (counts[s] == 0) continue;
                const ideal = @as(f64, @floatFromInt(counts[s])) * sz_f / tot_f;
                const f: u16 = @intCast(@max(@as(u32, 1), @as(u32, @intFromFloat(@round(ideal)))));
                freq[s] = f;
                sum += f;
            }
            // Exact KL-divergence marginal adjustment (eliminates the `1 + c*(SZ-active)/total` mass-shrinkage bug!)
            while (sum > SZ) {
                var best_s: usize = 0;
                var best_loss: f64 = std.math.inf(f64);
                for (0..256) |s| {
                    if (freq[s] > 1) {
                        const loss = @as(f64, @floatFromInt(counts[s])) / (@as(f64, @floatFromInt(freq[s])) - 0.5);
                        if (loss < best_loss) {
                            best_loss = loss;
                            best_s = s;
                        }
                    }
                }
                freq[best_s] -= 1;
                sum -= 1;
            }
            while (sum < SZ) {
                var best_s: usize = 0;
                var best_gain: f64 = -1.0;
                for (0..256) |s| {
                    if (counts[s] > 0) {
                        const gain = @as(f64, @floatFromInt(counts[s])) / (@as(f64, @floatFromInt(freq[s])) + 0.5);
                        if (gain > best_gain) {
                            best_gain = gain;
                            best_s = s;
                        }
                    }
                }
                freq[best_s] += 1;
                sum += 1;
            }
            return buildFromNormalized(&freq);
        }

        fn buildFromNormalized(freq: *const [256]u16) Self {
            var table: Self = undefined;
            table.freq = freq.*;

            var table_symbol: [SZ]u8 = undefined;
            var pos: usize = 0;
            var sym_offset: [256]u16 = undefined;
            var cur_off: u16 = 0;

            for (0..256) |s| {
                sym_offset[s] = cur_off;
                const f = freq[s];
                if (f == 0) {
                    table.enc_sym[s] = .{ .freq = 0, .offset = 0, .threshold = 0, .max_bits = 0 };
                    continue;
                }
                cur_off += f;
                for (0..f) |_| {
                    table_symbol[pos] = @intCast(s);
                    pos = (pos + STEP) & MASK;
                }
                const high_bit: u5 = @intCast(31 - @clz(@as(u32, f)));
                const max_bits: u5 = LOG - high_bit;
                table.enc_sym[s] = .{
                    .freq = f,
                    .offset = sym_offset[s],
                    .threshold = @intCast(@as(u32, f) << max_bits),
                    .max_bits = max_bits,
                };
            }
            std.debug.assert(cur_off == SZ);

            var sym_next: [256]u16 = freq.*;
            for (0..SZ) |x| {
                const s = table_symbol[x];
                const next_state = sym_next[s];
                sym_next[s] = next_state + 1;
                const slot = @as(usize, sym_offset[s]) + @as(usize, next_state - freq[s]);
                table.enc_state[slot] = @intCast(x);
            }
            return table;
        }

        fn writeHeader(self: *const Self, out: *std.ArrayList(u8), gpa: Allocator) Allocator.Error!void {
            var syms: [256]u8 = undefined;
            var active: usize = 0;
            for (self.freq, 0..) |f, s| {
                if (f > 0) {
                    syms[active] = @intCast(s);
                    active += 1;
                }
            }
            std.debug.assert(active >= 1);

            if (active == 1) {
                try out.append(gpa, SEL_HDR_SINGLE);
                try out.append(gpa, syms[0]);
                return;
            }
            var packed_buf: [512]u8 = undefined;
            const packed_len = packFreqsInto(&self.freq, syms[0..active], &packed_buf);
            var varint_len: usize = 0;
            for (syms[0 .. active - 1]) |s| {
                varint_len += if (self.freq[s] - 1 < 128) 1 else 2;
            }
            const use_packed = packed_len < varint_len;

            if (active <= 31) {
                try out.append(gpa, if (use_packed) HDR_SPARSE_PACKED else SEL_HDR_SPARSE);
                try out.append(gpa, @intCast(active - 1));
                try out.appendSlice(gpa, syms[0..active]);
            } else {
                try out.append(gpa, if (use_packed) HDR_BITMASK_PACKED else SEL_HDR_BITMASK);
                var mask: [32]u8 = @splat(0);
                for (syms[0..active]) |s| mask[s >> 3] |= @as(u8, 1) << @intCast(s & 7);
                try out.appendSlice(gpa, &mask);
            }
            if (use_packed) {
                try out.appendSlice(gpa, packed_buf[0..packed_len]);
            } else {
                for (syms[0 .. active - 1]) |s| {
                    const v: u16 = self.freq[s] - 1;
                    if (v < 128) {
                        try out.append(gpa, @intCast(v));
                    } else {
                        try out.append(gpa, @intCast((v & 0x7F) | 0x80));
                        try out.append(gpa, @intCast(v >> 7));
                    }
                }
            }
        }
    };
}

// ============================================================================
// Multi-Table Selector 8-way tANS (SIMD K-means + Single-Table Fallback!)
// ============================================================================

pub const SEL_TABLE_LOG: u5 = 11;
pub const SEL_TABLE_SIZE: usize = 1 << SEL_TABLE_LOG; // 2048 -> optimal precision across 256-symbol alphabets
pub const SEL_GROUP_SIZE: usize = 64;
pub const SEL_MAX_TABLES: usize = 8;

const SelEncTable = SparseEncTable(SEL_TABLE_LOG);
const SelDecTable = SparseDecTable(SEL_TABLE_LOG);

/// Compress `input` with Cluster-Sparse Multi-Table Selector 8-way tANS (up to 8 L2-resident tables!).
/// Automatically falls back to single-table 8-way tANS whenever single-table is smaller!
pub fn compressSelector8(gpa: Allocator, input: []const u8) Allocator.Error![]u8 {
    if (input.len < 4096) {
        const fb = try compressInterleaved(8, gpa, input);
        defer gpa.free(fb);
        const out = try gpa.alloc(u8, 1 + fb.len);
        out[0] = 0;
        @memcpy(out[1..], fb);
        return out;
    }

    var global_counts: [256]u64 = @splat(0);
    for (input) |b| global_counts[b] += 1;
    var active_len: usize = 0;
    for (global_counts) |c| {
        if (c > 0) active_len += 1;
    }
    if (active_len <= 1) {
        const fb = try compressInterleaved(8, gpa, input);
        defer gpa.free(fb);
        const out = try gpa.alloc(u8, 1 + fb.len);
        out[0] = 0;
        @memcpy(out[1..], fb);
        return out;
    }

    // Fast entropy check: estimate single-table size FIRST!
    const single_est_bytes: usize = @intFromFloat(@ceil(estimateHistBits(&global_counts, input.len, 8) / 8.0));

    const num_groups = (input.len + SEL_GROUP_SIZE - 1) / SEL_GROUP_SIZE;
    const init_tables: usize = if (input.len < 8192) 2 else if (input.len < 24576) 4 else SEL_MAX_TABLES;

    // Transposed SIMD cost table: `sym_cost_t[sym]` holds costs for ALL 8 tables in ONE 128-bit vector!
    const Vec8 = @Vector(8, u16);
    const Vec8u32 = @Vector(8, u32);
    var sym_cost_t: [256]Vec8 = @splat(@splat(240));

    const updateClusterCosts = struct {
        fn run(cnts: *const [SEL_MAX_TABLES][256]u64, c_t: *[256]Vec8, n_t: usize) void {
            var denoms: [SEL_MAX_TABLES]f64 = @splat(20.48);
            for (0..n_t) |t| {
                var tot: u64 = 0;
                for (cnts[t]) |c| tot += c;
                denoms[t] = @as(f64, @floatFromInt(tot)) + 20.48;
            }
            for (0..256) |s| {
                var arr: [8]u16 = @splat(60000);
                for (0..n_t) |t| {
                    const num: f64 = @as(f64, @floatFromInt(cnts[t][s])) + 0.08;
                    const bits = @log2(denoms[t] / num);
                    arr[t] = @intCast(std.math.clamp(@as(u32, @intFromFloat(@round(bits * 16.0))), 1, 240));
                }
                c_t[s] = arr;
            }
        }
    }.run;

    var cluster_counts: [SEL_MAX_TABLES][256]u64 = @splat(@splat(0));
    for (0..init_tables) |t| {
        const seg_start = (input.len * t) / init_tables;
        const seg_end = (input.len * (t + 1)) / init_tables;
        for (input[seg_start..seg_end]) |b| cluster_counts[t][b] += 1;
    }
    updateClusterCosts(&cluster_counts, &sym_cost_t, init_tables);

    // 7 fast SIMD K-means iterations over 64-byte groups!
    const selectors = try gpa.alloc(u8, num_groups);
    defer gpa.free(selectors);

    for (0..7) |iter| {
        for (0..init_tables) |t| @memset(&cluster_counts[t], 0);

        for (0..num_groups) |g| {
            const g_start = g * SEL_GROUP_SIZE;
            const g_end = @min(g_start + SEL_GROUP_SIZE, input.len);
            const grp = input[g_start..g_end];

            var acc: Vec8u32 = @splat(0);
            for (grp) |b| acc += sym_cost_t[b];

            const sc: [8]u32 = acc;
            var best_t: u8 = 0;
            var best_c: u32 = std.math.maxInt(u32);
            const prev_sel: u8 = if (iter > 0 and g > 0) selectors[g - 1] else 255;
            for (0..init_tables) |t| {
                var c = sc[t];
                if (t == prev_sel) c -|= 12;
                if (c < best_c) {
                    best_c = c;
                    best_t = @intCast(t);
                }
            }
            selectors[g] = best_t;
            for (grp) |b| cluster_counts[best_t][b] += 1;
        }
        updateClusterCosts(&cluster_counts, &sym_cost_t, init_tables);
    }

    // Compact away empty clusters & build EXACT KL-optimal cluster-sparse tables!
    var remap: [SEL_MAX_TABLES]u8 = @splat(0);
    const tables = try gpa.alloc(SelEncTable, init_tables);
    defer gpa.free(tables);
    var num_tables: usize = 0;
    for (0..init_tables) |t| {
        var tot: u64 = 0;
        for (cluster_counts[t]) |c| tot += c;
        if (tot == 0) continue;
        remap[t] = @intCast(num_tables);
        tables[num_tables] = SelEncTable.buildClusterSparse(&cluster_counts[t]);
        num_tables += 1;
    }
    for (selectors) |*s| s.* = remap[s.*];

    if (num_tables <= 1) {
        const fb = try compressInterleaved(8, gpa, input);
        defer gpa.free(fb);
        const out = try gpa.alloc(u8, 1 + fb.len);
        out[0] = 0;
        @memcpy(out[1..], fb);
        return out;
    }

    // MTF-encode selector sequence (`0..num_tables-1`) and compress it with 4-way tANS!
    const sel_mtf = try gpa.alloc(u8, num_groups);
    defer gpa.free(sel_mtf);
    var mtf_tbl: [SEL_MAX_TABLES]u8 = undefined;
    for (0..num_tables) |t| mtf_tbl[t] = @intCast(t);
    for (selectors, 0..) |sel, g| {
        var r: usize = 0;
        while (mtf_tbl[r] != sel) : (r += 1) {}
        sel_mtf[g] = @intCast(r);
        if (r > 0) {
            std.mem.copyBackwards(u8, mtf_tbl[1 .. r + 1], mtf_tbl[0..r]);
            mtf_tbl[0] = sel;
        }
    }
    const comp_selectors = try compressInterleaved(4, gpa, sel_mtf);
    defer gpa.free(comp_selectors);

    // Encode ALL symbols backwards into ONE shared 8-way interleaved ReverseBitWriter!
    var bw = ReverseBitWriter{};
    defer bw.deinit(gpa);
    var states: [8]u16 = @splat(0);

    var g: usize = num_groups;
    while (g > 0) {
        g -= 1;
        const tbl = &tables[selectors[g]];
        const g_start = g * SEL_GROUP_SIZE;
        const g_end = @min(g_start + SEL_GROUP_SIZE, input.len);
        var i: usize = g_end;
        while (i > g_start) {
            i -= 1;
            const lane = i & 7;
            const sym = input[i];
            const info = tbl.enc_sym[sym];
            const y: u32 = @as(u32, SEL_TABLE_SIZE) + @as(u32, states[lane]);
            const nb_bits: u5 = if (y >= info.threshold) info.max_bits else info.max_bits - 1;
            const mask: u32 = (@as(u32, 1) << nb_bits) - 1;
            try bw.push(gpa, y & mask, nb_bits);
            const next_state: u32 = y >> nb_bits;
            states[lane] = tbl.enc_state[@as(usize, info.offset) + @as(usize, next_state - info.freq)];
        }
    }
    try bw.flushWholeBytes(gpa);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, 1);
    var u32_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32_buf, @intCast(input.len), .little);
    try out.appendSlice(gpa, &u32_buf);
    try out.append(gpa, @intCast(num_tables));

    for (0..num_tables) |t| {
        try tables[t].writeHeader(&out, gpa);
    }

    std.mem.writeInt(u32, &u32_buf, @intCast(comp_selectors.len), .little);
    try out.appendSlice(gpa, &u32_buf);
    try out.appendSlice(gpa, comp_selectors);

    for (states) |st| {
        var sb: [2]u8 = undefined;
        std.mem.writeInt(u16, &sb, st, .little);
        try out.appendSlice(gpa, &sb);
    }
    try bw.writeTo(&out, gpa);

    // Strict check: if single-table is within 48 bytes or smaller, prefer single-table (smaller AND faster decode!)
    if (out.items.len + 48 >= 1 + single_est_bytes) {
        const fb = try compressInterleaved(8, gpa, input);
        defer gpa.free(fb);
        if (1 + fb.len <= out.items.len + 32) {
            out.deinit(gpa);
            const single_out = try gpa.alloc(u8, 1 + fb.len);
            single_out[0] = 0;
            @memcpy(single_out[1..], fb);
            return single_out;
        }
    }

    return try out.toOwnedSlice(gpa);
}

/// Decompress Cluster-Sparse Multi-Table Selector 8-way tANS!
pub fn decompressSelector8(gpa: Allocator, compressed: []const u8) ![]u8 {
    if (compressed.len < 2) return error.InvalidTansStream;
    if (compressed[0] == 0) {
        return decompressInterleaved(8, gpa, compressed[1..]);
    }
    if (compressed[0] != 1 or compressed.len < 6) return error.InvalidTansStream;

    const orig_len = std.mem.readInt(u32, compressed[1..5], .little);
    const num_tables: usize = compressed[5];
    if (num_tables == 0 or num_tables > SEL_MAX_TABLES) return error.InvalidTansStream;

    var off: usize = 6;
    var tables_buf: [SEL_MAX_TABLES]SelDecTable = undefined;
    const tables = tables_buf[0..num_tables];
    for (0..num_tables) |t| {
        off += try SelDecTable.readHeaderInto(compressed[off..], &tables[t]);
    }

    if (compressed.len < off + 4) return error.InvalidTansStream;
    const sel_len = std.mem.readInt(u32, compressed[off..][0..4], .little);
    off += 4;
    if (compressed.len < off + sel_len) return error.InvalidTansStream;
    const sel_slice = compressed[off..][0..sel_len];
    off += sel_len;

    const num_groups = (orig_len + SEL_GROUP_SIZE - 1) / SEL_GROUP_SIZE;
    const sel_orig = try peekOrigLen(sel_slice);
    if (sel_orig != num_groups) return error.InvalidTansStream;

    var sel_stack: [4096]u8 = undefined;
    const sel_heap: ?[]u8 = if (num_groups > sel_stack.len) try gpa.alloc(u8, num_groups) else null;
    defer if (sel_heap) |h| gpa.free(h);
    const sel_mtf: []u8 = sel_heap orelse sel_stack[0..num_groups];
    try decompressInterleavedInto(4, sel_slice, sel_mtf);

    // Register-resident `u64` MTF inverse (zero `memmove` calls, 4 instructions per switch!)
    var mtf_reg: u64 = 0x0706050403020100;
    for (sel_mtf) |*r_ptr| {
        const r: usize = r_ptr.*;
        if (r >= num_tables) return error.InvalidTansStream;
        const shift: u6 = @intCast(r * 8);
        const sel: u8 = @truncate(mtf_reg >> shift);
        if (r > 0) {
            const low_mask: u64 = (@as(u64, 1) << shift) - 1;
            const keep_high: u64 = mtf_reg & ~((low_mask << 8) | 0xFF);
            mtf_reg = keep_high | ((mtf_reg & low_mask) << 8) | sel;
        }
        r_ptr.* = sel;
    }

    if (compressed.len < off + 16 + 1) return error.InvalidTansStream;
    var states: [8]u16 = undefined;
    for (0..8) |lane| {
        states[lane] = std.mem.readInt(u16, compressed[off..][0..2], .little);
        if (states[lane] >= SEL_TABLE_SIZE) return error.InvalidTansState;
        off += 2;
    }
    const skip_raw = compressed[off];
    if (skip_raw >= 8) return error.InvalidTansStream;
    off += 1;

    var br = ForwardBitReader.init(@intCast(skip_raw), compressed[off..]);

    const out = try gpa.alloc(u8, orig_len);
    errdefer gpa.free(out);

    // Hot 8-way interleaved decode: hoist fast-word check ONCE per 64-byte group (max 64*11/8 + 8 = 96 bytes)!
    const br_bytes = br.bytes;
    var bit_pos = br.bit_pos;
    for (sel_mtf, 0..) |sel, g| {
        const tbl = &tables[sel].decode;
        const g_start = g * SEL_GROUP_SIZE;
        const g_end = @min(g_start + SEL_GROUP_SIZE, orig_len);
        const g_len = g_end - g_start;

        if (g_len == SEL_GROUP_SIZE and (bit_pos >> 3) + 96 <= br_bytes.len) {
            // Tight 4+4 overlapped group loop: fits in L0 uop cache, zero `states` stack spills!
            var i: usize = g_start;
            while (i < g_end) : (i += 8) {
                const e0 = tbl[states[0]];
                const e1 = tbl[states[1]];
                const e2 = tbl[states[2]];
                const e3 = tbl[states[3]];
                const nb0: u5 = @intCast(e0.nb_bits);
                const nb1: u5 = @intCast(e1.nb_bits);
                const nb2: u5 = @intCast(e2.nb_bits);
                const nb3: u5 = @intCast(e3.nb_bits);
                const used0: usize = (@as(usize, nb0) + @as(usize, nb1)) + (@as(usize, nb2) + @as(usize, nb3));
                const bp1 = bit_pos + used0;

                var w0 = std.mem.readInt(u64, br_bytes[bit_pos >> 3 ..][0..8], .little) >> @as(u3, @truncate(bit_pos));
                var w1 = std.mem.readInt(u64, br_bytes[bp1 >> 3 ..][0..8], .little) >> @as(u3, @truncate(bp1));

                const syms_lo: u32 =
                    @as(u32, e0.symbol) |
                    (@as(u32, e1.symbol) << 8) |
                    (@as(u32, e2.symbol) << 16) |
                    (@as(u32, e3.symbol) << 24);
                std.mem.writeInt(u32, out[i..][0..4], syms_lo, .little);

                states[0] = e0.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb0) - 1)));
                w0 >>= nb0;
                states[1] = e1.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb1) - 1)));
                w0 >>= nb1;
                states[2] = e2.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb2) - 1)));
                w0 >>= nb2;
                states[3] = e3.new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb3) - 1)));

                const e4 = tbl[states[4]];
                const e5 = tbl[states[5]];
                const e6 = tbl[states[6]];
                const e7 = tbl[states[7]];
                const nb4: u5 = @intCast(e4.nb_bits);
                const nb5: u5 = @intCast(e5.nb_bits);
                const nb6: u5 = @intCast(e6.nb_bits);
                const nb7: u5 = @intCast(e7.nb_bits);
                bit_pos = bp1 + ((@as(usize, nb4) + @as(usize, nb5)) + (@as(usize, nb6) + @as(usize, nb7)));

                const syms_hi: u32 =
                    @as(u32, e4.symbol) |
                    (@as(u32, e5.symbol) << 8) |
                    (@as(u32, e6.symbol) << 16) |
                    (@as(u32, e7.symbol) << 24);
                std.mem.writeInt(u32, out[i + 4 ..][0..4], syms_hi, .little);

                states[4] = e4.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb4) - 1)));
                w1 >>= nb4;
                states[5] = e5.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb5) - 1)));
                w1 >>= nb5;
                states[6] = e6.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb6) - 1)));
                w1 >>= nb6;
                states[7] = e7.new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb7) - 1)));
            }
            continue;
        }

        br.bit_pos = bit_pos;
        var i: usize = g_start;
        const full_end = g_end - (g_len & 7);
        while (i < full_end) : (i += 8) {
            var entries: [8]DecodeEntry = undefined;
            inline for (0..8) |lane| {
                entries[lane] = tbl[states[lane]];
            }
            var w0 = if (br.hasFastWord()) br.peekFast() else br.peekSafe();
            var used0: usize = 0;
            inline for (0..4) |lane| {
                const nb: u5 = @intCast(entries[lane].nb_bits);
                out[i + lane] = entries[lane].symbol;
                states[lane] = entries[lane].new_state_base + @as(u16, @intCast(w0 & ((@as(u64, 1) << nb) - 1)));
                w0 >>= nb;
                used0 += nb;
            }
            br.bit_pos += used0;

            var w1 = if (br.hasFastWord()) br.peekFast() else br.peekSafe();
            var used1: usize = 0;
            inline for (4..8) |lane| {
                const nb: u5 = @intCast(entries[lane].nb_bits);
                out[i + lane] = entries[lane].symbol;
                states[lane] = entries[lane].new_state_base + @as(u16, @intCast(w1 & ((@as(u64, 1) << nb) - 1)));
                w1 >>= nb;
                used1 += nb;
            }
            br.bit_pos += used1;
        }

        var lane: usize = 0;
        while (i < g_end) : ({
            i += 1;
            lane += 1;
        }) {
            const e = tbl[states[lane]];
            out[i] = e.symbol;
            states[lane] = e.new_state_base + br.popSafe(@intCast(e.nb_bits));
        }
        bit_pos = br.bit_pos;
    }

    return out;
}

// ============================================================================
// Adaptive 16-Cluster Order-1 Context-Switched tANS (`O1_TABLE_LOG = 10`)!
// - Zero selector stream! Switches context table on EVERY literal via `ctx_map[prev_byte]`.
// - 16 tables * 4 KB = 64 KB (fits completely in L2 cache!).
// - Fused zero-allocation decode directly inside an LZ decoder!
// ============================================================================

pub const O1_TABLE_LOG: u5 = 11;
pub const O1_TABLE_SIZE: usize = 1 << O1_TABLE_LOG; // 2048 -> 8 KB/table (16 tables = 128 KB, fits in L2!)
pub const O1_MAX_TABLES: usize = 16;

const O1EncTable = SparseEncTable(O1_TABLE_LOG);
const O1DecTable = SparseDecTable(O1_TABLE_LOG);

/// Compress literal stream `(syms[i], prevs[i])` using Adaptive Order-1 tANS (auto-selecting 8 vs 16 clusters!).
pub fn compressOrder1(gpa: Allocator, syms: []const u8, prevs: []const u8) Allocator.Error![]u8 {
    std.debug.assert(syms.len == prevs.len);
    const n = syms.len;

    if (n < 512) {
        const fb = try compressInterleaved(8, gpa, syms);
        defer gpa.free(fb);
        const out = try gpa.alloc(u8, 1 + fb.len);
        out[0] = 0;
        @memcpy(out[1..], fb);
        return out;
    }

    if (n >= 16384) {
        const c8 = try compressOrder1WithK(gpa, syms, prevs, 8);
        const c16 = try compressOrder1WithK(gpa, syms, prevs, 16);
        if (c8.len <= c16.len) {
            gpa.free(c16);
            return c8;
        }
        gpa.free(c8);
        return c16;
    }
    return compressOrder1WithK(gpa, syms, prevs, if (n < 4096) 4 else 8);
}

fn compressOrder1WithK(gpa: Allocator, syms: []const u8, prevs: []const u8, k_cap: usize) Allocator.Error![]u8 {
    const n = syms.len;

    // 1. Build 256 x 256 co-occurrence matrix in one linear pass (< 0.3 ms!)
    const co = try gpa.alloc(u32, 256 * 256);
    defer gpa.free(co);
    @memset(co, 0);
    var row_tot: [256]u32 = @splat(0);
    for (syms, prevs) |s, p| {
        co[@as(usize, p) * 256 + s] += 1;
        row_tot[p] += 1;
    }

    // Collect active `prev` rows sorted by weight descending
    const RowRef = struct { p: u8, tot: u32 };
    var active_rows: [256]RowRef = undefined;
    var num_active: usize = 0;
    for (0..256) |p| {
        if (row_tot[p] > 0) {
            active_rows[num_active] = .{ .p = @intCast(p), .tot = row_tot[p] };
            num_active += 1;
        }
    }

    const k_target: usize = @min(num_active, k_cap);
    if (k_target <= 1) {
        const fb = try compressInterleaved(8, gpa, syms);
        defer gpa.free(fb);
        const out = try gpa.alloc(u8, 1 + fb.len);
        out[0] = 0;
        @memcpy(out[1..], fb);
        return out;
    }

    std.mem.sort(RowRef, active_rows[0..num_active], {}, struct {
        fn desc(_: void, a: RowRef, b: RowRef) bool {
            return a.tot > b.tot;
        }
    }.desc);

    // 2. Initialize K cluster seeds with the K heaviest `prev` bytes!
    var cluster_counts: [O1_MAX_TABLES][256]u64 = @splat(@splat(0));
    var cluster_costs: [O1_MAX_TABLES][256]u16 = undefined;
    var ctx_map: [256]u8 = @splat(0);

    for (0..k_target) |t| {
        const p = active_rows[t].p;
        ctx_map[p] = @intCast(t);
        const row = co[@as(usize, p) * 256 ..][0..256];
        for (0..256) |s| cluster_counts[t][s] = row[s];
    }

    const updateCosts = struct {
        fn run(cnts: *const [O1_MAX_TABLES][256]u64, costs: *[O1_MAX_TABLES][256]u16, k: usize) void {
            for (0..k) |t| {
                var tot: u64 = 0;
                for (cnts[t]) |c| tot += c;
                const denom: f64 = @as(f64, @floatFromInt(tot)) + 16.0;
                for (0..256) |s| {
                    const num: f64 = @as(f64, @floatFromInt(cnts[t][s])) + 0.0625;
                    const bits = @log2(denom / num);
                    costs[t][s] = @intCast(std.math.clamp(@as(u32, @intFromFloat(@round(bits * 16.0))), 1, 256));
                }
            }
        }
    }.run;

    updateCosts(&cluster_counts, &cluster_costs, k_target);

    // 3. 8 iterations of fast row-level KL-divergence K-means (<= 256 rows -> < 2 ms!)
    for (0..8) |_| {
        for (0..k_target) |t| @memset(&cluster_counts[t], 0);
        for (active_rows[0..num_active]) |rr| {
            const row = co[@as(usize, rr.p) * 256 ..][0..256];
            var best_t: u8 = 0;
            var best_c: u64 = std.math.maxInt(u64);
            for (0..k_target) |t| {
                var c: u64 = 0;
                for (0..256) |s| {
                    const cnt = row[s];
                    if (cnt > 0) c += @as(u64, cnt) * cluster_costs[t][s];
                }
                if (c < best_c) {
                    best_c = c;
                    best_t = @intCast(t);
                }
            }
            ctx_map[rr.p] = best_t;
            for (0..256) |s| cluster_counts[best_t][s] += row[s];
        }
        updateCosts(&cluster_counts, &cluster_costs, k_target);
    }

    // 4. Compact non-empty clusters & build O1_TABLE_LOG=10 sparse encoder tables
    var remap: [O1_MAX_TABLES]u8 = @splat(0);
    var tables: [O1_MAX_TABLES]O1EncTable = undefined;
    var num_tables: usize = 0;
    for (0..k_target) |t| {
        var tot: u64 = 0;
        for (cluster_counts[t]) |c| tot += c;
        if (tot == 0) continue;
        remap[t] = @intCast(num_tables);
        tables[num_tables] = O1EncTable.buildClusterSparse(&cluster_counts[t]);
        num_tables += 1;
    }
    for (&ctx_map) |*m| m.* = remap[m.*];

    if (num_tables <= 1) {
        const fb = try compressInterleaved(8, gpa, syms);
        defer gpa.free(fb);
        const out = try gpa.alloc(u8, 1 + fb.len);
        out[0] = 0;
        @memcpy(out[1..], fb);
        return out;
    }

    // 5. Encode backwards into ONE single 1-way context-switched bitstream (ZERO selector stream!)
    var bw = ReverseBitWriter{};
    defer bw.deinit(gpa);
    var state: u16 = 0;

    var i: usize = n;
    while (i > 0) {
        i -= 1;
        const tbl = &tables[ctx_map[prevs[i]]];
        const info = tbl.enc_sym[syms[i]];
        const y: u32 = @as(u32, O1_TABLE_SIZE) + @as(u32, state);
        const nb_bits: u5 = if (y >= info.threshold) info.max_bits else info.max_bits - 1;
        const mask: u32 = (@as(u32, 1) << nb_bits) - 1;
        try bw.push(gpa, y & mask, nb_bits);
        const next_state: u32 = y >> nb_bits;
        state = tbl.enc_state[@as(usize, info.offset) + @as(usize, next_state - info.freq)];
    }
    try bw.flushWholeBytes(gpa);

    // Format mode=1: [1][orig_len: u32][num_tables: u8][ctx_map_packed: 128 B][tables...][state: u16][rem_cnt: u8][rem_bits: u8][bytes...]
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, 1);
    var u32_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32_buf, @intCast(n), .little);
    try out.appendSlice(gpa, &u32_buf);
    try out.append(gpa, @intCast(num_tables));

    var packed_map: [128]u8 = undefined;
    for (0..128) |j| {
        packed_map[j] = (ctx_map[j * 2] & 0xF) | ((ctx_map[j * 2 + 1] & 0xF) << 4);
    }
    try out.appendSlice(gpa, &packed_map);

    for (0..num_tables) |t| {
        try tables[t].writeHeader(&out, gpa);
    }
    var st_buf: [2]u8 = undefined;
    std.mem.writeInt(u16, &st_buf, state, .little);
    try out.appendSlice(gpa, &st_buf);
    try bw.writeTo(&out, gpa);

    // Compare against single-table 8-way tANS (keep whichever is smaller!)
    var global_counts: [256]u64 = @splat(0);
    for (syms) |b| global_counts[b] += 1;
    const single_est: usize = @intFromFloat(@ceil(estimateHistBits(&global_counts, n, 8) / 8.0));
    if (out.items.len >= 1 + single_est) {
        const fb = try compressInterleaved(8, gpa, syms);
        defer gpa.free(fb);
        if (1 + fb.len <= out.items.len) {
            out.deinit(gpa);
            const s_out = try gpa.alloc(u8, 1 + fb.len);
            s_out[0] = 0;
            @memcpy(s_out[1..], fb);
            return s_out;
        }
    }

    return try out.toOwnedSlice(gpa);
}

/// Fused zero-allocation Order-1 Literal Decoder (decodes straight into LZ output buffer!).
pub const Order1Decoder = struct {
    mode: u8,
    remaining: usize,
    // Mode 0 fallback buffer
    flat_buf: ?[]u8 = null,
    flat_pos: usize = 0,
    // Mode 1 fused Order-1 tANS state
    ctx_map: [256]u8 = @splat(0),
    tables: []O1DecTable = &.{}, // heap-allocated only for `num_tables` (4..64 KB!)
    state: u16 = 0,
    br: ForwardBitReader = ForwardBitReader.init(0, &.{}),

    pub fn init(gpa: Allocator, compressed: []const u8) !Order1Decoder {
        if (compressed.len < 2) return error.InvalidTansStream;
        const mode = compressed[0];
        if (mode == 0) {
            const buf = try decompressInterleaved(8, gpa, compressed[1..]);
            return .{
                .mode = 0,
                .remaining = buf.len,
                .flat_buf = buf,
            };
        }
        if (mode != 1 or compressed.len < 1 + 4 + 1 + 128) return error.InvalidTansStream;

        const orig_len = std.mem.readInt(u32, compressed[1..5], .little);
        const num_tables: usize = compressed[5];
        if (num_tables == 0 or num_tables > O1_MAX_TABLES) return error.InvalidTansStream;

        var ctx_map: [256]u8 = undefined;
        const packed_map = compressed[6..][0..128];
        for (0..128) |j| {
            const c0 = packed_map[j] & 0xF;
            const c1 = packed_map[j] >> 4;
            if (c0 >= num_tables or c1 >= num_tables) return error.InvalidTansStream;
            ctx_map[j * 2] = c0;
            ctx_map[j * 2 + 1] = c1;
        }

        const tables = try gpa.alloc(O1DecTable, num_tables);
        errdefer gpa.free(tables);
        var off: usize = 134;
        for (0..num_tables) |t| {
            off += try O1DecTable.readHeaderInto(compressed[off..], &tables[t]);
        }

        if (compressed.len < off + 3) return error.InvalidTansStream;
        const state = std.mem.readInt(u16, compressed[off..][0..2], .little);
        if (state >= O1_TABLE_SIZE) return error.InvalidTansState;
        off += 2;

        const skip_raw = compressed[off];
        if (skip_raw >= 8) return error.InvalidTansStream;
        off += 1;

        const br = ForwardBitReader.init(@intCast(skip_raw), compressed[off..]);

        return .{
            .mode = 1,
            .remaining = orig_len,
            .ctx_map = ctx_map,
            .tables = tables,
            .state = state,
            .br = br,
        };
    }

    pub fn deinit(self: *Order1Decoder, gpa: Allocator) void {
        if (self.flat_buf) |b| gpa.free(b);
        if (self.tables.len > 0) gpa.free(self.tables);
    }

    /// Decode `count` consecutive literals straight into `dst[0..count]` given initial `prev_byte`!
    pub inline fn decodeRun(self: *Order1Decoder, dst: []u8, init_prev: u8) !void {
        const count = dst.len;
        if (count > self.remaining) return error.InvalidTansStream;
        self.remaining -= count;

        if (self.mode == 0) {
            const fb = self.flat_buf.?;
            @memcpy(dst, fb[self.flat_pos..][0..count]);
            self.flat_pos += count;
            return;
        }

        var prev_b = init_prev;
        var st = self.state;
        const tables = self.tables.ptr;
        const cmap = &self.ctx_map;
        const br_bytes = self.br.bytes;
        var bit_pos = self.br.bit_pos;

        var i: usize = 0;
        if ((bit_pos >> 3) + count * 2 + 8 <= br_bytes.len) {
            while (i < count) : (i += 1) {
                const e = tables[cmap[prev_b]].decode[st];
                const b = e.symbol;
                const nb: u5 = @intCast(e.nb_bits);
                const w = std.mem.readInt(u64, br_bytes[bit_pos >> 3 ..][0..8], .little) >> @as(u3, @truncate(bit_pos));
                bit_pos += nb;
                st = e.new_state_base + @as(u16, @intCast(w & ((@as(u64, 1) << nb) - 1)));
                dst[i] = b;
                prev_b = b;
            }
            self.br.bit_pos = bit_pos;
            self.state = st;
            return;
        }

        self.br.bit_pos = bit_pos;
        while (i < count) : (i += 1) {
            const e = tables[cmap[prev_b]].decode[st];
            const b = e.symbol;
            const nb: u5 = @intCast(e.nb_bits);
            const w = if (self.br.hasFastWord()) self.br.peekFast() else self.br.peekSafe();
            self.br.bit_pos += nb;
            st = e.new_state_base + @as(u16, @intCast(w & ((@as(u64, 1) << nb) - 1)));
            dst[i] = b;
            prev_b = b;
        }
        self.state = st;
    }
};

test "Multi-Table Selector 8-way tANS beats single table on rapidly switching contexts" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7777_8888_1234);
    const rng = prng.random();

    const buf = try gpa.alloc(u8, 32_773);
    defer gpa.free(buf);
    var pos: usize = 0;
    var phase: usize = 0;
    while (pos < buf.len) : (phase += 1) {
        const end = @min(pos + 128, buf.len);
        const base: u8 = @intCast((phase % 4) * 40);
        for (buf[pos..end]) |*b| {
            b.* = base + @as(u8, @intCast(rng.uintLessThan(u32, 6)));
        }
        pos = end;
    }

    const single = try compressInterleaved(8, gpa, buf);
    defer gpa.free(single);
    const sel = try compressSelector8(gpa, buf);
    defer gpa.free(sel);

    try std.testing.expect(sel.len + 5000 < single.len);

    const dec = try decompressSelector8(gpa, sel);
    defer gpa.free(dec);
    try std.testing.expectEqualSlices(u8, buf, dec);

    // Regression: mix constant 64B groups (`SEL_HDR_SINGLE`) with multi-symbol groups to verify state preservation!
    var mixed: [16_384]u8 = undefined;
    for (0..mixed.len) |i| {
        mixed[i] = if ((i / 128) % 2 == 0) 0x42 else @intCast(rng.uintLessThan(u32, 32));
    }
    const sel_m = try compressSelector8(gpa, &mixed);
    defer gpa.free(sel_m);
    const dec_m = try decompressSelector8(gpa, sel_m);
    defer gpa.free(dec_m);
    try std.testing.expectEqualSlices(u8, &mixed, dec_m);
}

test "v6 Adaptive 16-Cluster Order-1 Context-Switched tANS beats Order-0 and decodes exact" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x0101_5555_AAAA);
    const rng = prng.random();

    // Strong Order-1 Markov chain: each prev byte determines a narrow next-byte alphabet!
    const n: usize = 32_771;
    const syms = try gpa.alloc(u8, n);
    defer gpa.free(syms);
    const prevs = try gpa.alloc(u8, n);
    defer gpa.free(prevs);

    var prev: u8 = 0;
    for (0..n) |i| {
        prevs[i] = prev;
        const group = prev & 15;
        const next: u8 = group * 13 + @as(u8, @intCast(rng.uintLessThan(u32, 2)));
        syms[i] = next;
        prev = next;
    }

    const single = try compressInterleaved(8, gpa, syms);
    defer gpa.free(single);
    const o1 = try compressOrder1(gpa, syms, prevs);
    defer gpa.free(o1);

    // Order-1 must crush Order-0 by a massive margin!
    try std.testing.expect(o1.len * 2 < single.len);

    var dec = try Order1Decoder.init(gpa, o1);
    defer dec.deinit(gpa);
    const out = try gpa.alloc(u8, n);
    defer gpa.free(out);
    try dec.decodeRun(out, 0);
    try std.testing.expectEqualSlices(u8, syms, out);
}

test "v2 compact headers & adaptive chunk-merged tANS round-trip" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5555_AAAA_9999);
    const rng = prng.random();

    const buf = try gpa.alloc(u8, 32768);
    defer gpa.free(buf);
    for (buf[0..16384]) |*b| {
        b.* = if (rng.uintLessThan(u32, 10) < 8) 'A' else 'B';
    }
    for (buf[16384..]) |*b| {
        b.* = @intCast(rng.uintLessThan(u32, 200));
    }

    const single = try compressInterleaved(8, gpa, buf);
    defer gpa.free(single);
    const adapt = try compressAdaptive(8, gpa, buf, 4096);
    defer gpa.free(adapt);

    try std.testing.expect(adapt.len + 1500 < single.len);

    const dec_a = try decompressAdaptive(8, gpa, adapt);
    defer gpa.free(dec_a);
    try std.testing.expectEqualSlices(u8, buf, dec_a);

    const dec_s = try decompressInterleaved(8, gpa, single);
    defer gpa.free(dec_s);
    try std.testing.expectEqualSlices(u8, buf, dec_s);
}
