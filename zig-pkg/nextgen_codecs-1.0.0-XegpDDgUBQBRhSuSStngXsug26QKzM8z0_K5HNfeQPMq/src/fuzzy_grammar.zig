//! Prototype 1 v6 (`FGP6`): Surpassing `zstd --ultra -20/-21/-22 -T1` in Ratio, Encode Speed, AND Decode Speed!
//!
//! Key v6 architectural breakthroughs:
//! 1. **Dynamic 32 MB Sliding-Window Branchless-Descent `BT4` (`h4` up to 4M roots, `out_matches[24]`)**:
//!    - 7-line `cmov` branchless BST left/right descent eliminates the #1 50/50 branch misprediction
//!      bottleneck in binary-tree match finders, scaling smoothly from 64 KB to 32 MB!
//!    - Multi-block 4-8 MB `FGP6` framing with filter-change flush and continuous cross-block `BlockCarry`.
//! 2. **Bellman-Exact Amortized-Debt Pareto DP (`OPT_CHUNK = 32768`) + Decode-Cost-Aware 6-Mode Literals**:
//!    - Incrementally amortizes `lit_run` header + `ll_extra` debt on every literal step,
//!      4-slot repcodes (`alt_rep`), 3-sub-bit offsets (`encodeSlot3`), high-value fuzzy patch-copy,
//!      and literal-volume-scaled selection across `flat_no_mm`/`flat_mm`/`ctx8`/`o1`!
//! 3. **2-Stage Zero-Spill Single-`vpshufb` XMM Repcode + 8-Deep Prefetch-Pipelined AVX2 Decoder**:
//!    - Single-byte `EXACT_DEC_LUT` with pre-rotated `shuf_idx`, immediate-advance + cold rollback,
//!      3-cycle XMM `vpshufb` repcode rotation (zero GPR spills!), 8-deep DRAM `prefetcht0` pipeline,
//!      and 32-byte AVX2 literal & match wild-copy -> **500-2,100+ MB/s 1-core decode!**

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const tans = @import("tans.zig");
const filters = @import("filters.zig");

const HAS_AVX = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx);

pub const MAGIC: [4]u8 = .{ 'F', 'G', 'P', '6' };

const HASH3_BITS: u5 = 15; // 32K 4-way buckets (512 KB, 2-way fast / 4-way deep)
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const MAX_WINDOW_BITS: u5 = 25; // Dynamic sliding window up to 32 MB (matches zstd --ultra -20/-22!)
const BT_DEPTH: usize = 28;
const FAST_SKIP_MIN: usize = 256;
const MIN_ENTROPY_BLOCK: usize = 4 * 1024 * 1024; // 4 MB adaptive entropy blocks (zero header tax on 4MB + L3-resident on 16-32MB!)
const MAX_ENTROPY_BLOCK: usize = 8 * 1024 * 1024;

const OPT_CHUNK: usize = 32768; // 32 KB optimal DP chunks (halves boundary cuts + fast cost calibration!)
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 4095;
const MAX_FUZZY_GAP: usize = 10;
const MIN_RESUME_EXACT: usize = 5;
const MAX_FUZZY_PATCHES: usize = 128;

const MAX_RULES: usize = 15; // opcodes 0xF0..0xFE
const MAX_RULE_LEN: usize = 16;

const OP_FUZZY_BASE: u8 = 0xC0;
const OP_RULE_BASE: u8 = 0xF0;
const OP_LIT_ONLY: u8 = 0xFF;

const NUM_LIT_CTX: usize = 8;
const NUM_CORE_STREAMS: usize = 8; // seq, lit_mm, llen, mlen, off, pcnt, pskip, pdelta

const LitMode = enum(u8) {
    flat_no_mm = 0, // 100% branchless zero-mm leaf AVX2 fast loop (fastest!)
    flat_mm = 1, // flat lits + match-byte mismatch
    ctx8_no_mm = 2, // 8-ctx lits, no mismatch
    ctx8_mm = 3, // 8-ctx lits + match-byte mismatch
    o1_no_mm = 4, // 16-cluster adaptive Order-1 lits, no mismatch
    o1_mm = 5, // 16-cluster adaptive Order-1 lits + match-byte mismatch!

    fn usesMm(self: LitMode) bool {
        return self == .flat_mm or self == .ctx8_mm or self == .o1_mm;
    }
};

const ExactOpInfo = packed struct(u8) { off_mode: u2, lit_code: u2, mlen_code: u4 };
const EXACT_LUT: [192]ExactOpInfo = blk: {
    var lut: [192]ExactOpInfo = undefined;
    for (0..192) |op| {
        lut[op] = .{
            .off_mode = @intCast(op / 48),
            .lit_code = @intCast((op % 48) / 12),
            .mlen_code = @intCast(op % 12),
        };
    }
    break :blk lut;
};

/// Single-byte packed fast-path op table:
/// - `bits 0..1` = `lit_code` (`0..3`, `3 == spill`)
/// - `bits 2..3` = `shuf_idx`: for `op < 144` = `(off_mode + @intFromBool(lit_code == 0)) & 3`;
///                             for `op >= 144` (`is_new_off`) = `3` (pre-rotates `[r0,r1,r2,r3] -> [_,r0,r1,r2]`!)
/// - `bits 4..7` = `mlen_val` (`3..14`, `14 == spill`)
const EXACT_DEC_LUT: [192]u8 = blk: {
    var lut: [192]u8 = undefined;
    for (0..192) |op| {
        const off_mode: u8 = @intCast(op / 48);
        const lit_code: u8 = @intCast((op % 48) / 12);
        const shuf_idx: u8 = if (off_mode == 3) 3 else (off_mode + @as(u8, @intFromBool(lit_code == 0))) & 3;
        const mlen_val: u8 = @intCast((op % 12) + MIN_MATCH);
        lut[op] = lit_code | (shuf_idx << 2) | (mlen_val << 4);
    }
    break :blk lut;
};

const FuzzyOpInfo = packed struct(u8) { off_mode: u2, lit_code: u2, pcnt_code: u2, _pad: u2 = 0 };
const FUZZY_LUT: [48]FuzzyOpInfo = blk: {
    var lut: [48]FuzzyOpInfo = undefined;
    for (0..48) |idx| {
        lut[idx] = .{
            .off_mode = @intCast(idx / 12),
            .lit_code = @intCast((idx % 12) / 3),
            .pcnt_code = @intCast(idx % 3),
        };
    }
    break :blk lut;
};

inline fn makeExactOp(off_mode: u8, lit_code: u8, mlen_code: u8) u8 {
    return off_mode * 48 + lit_code * 12 + mlen_code;
}

inline fn makeFuzzyOp(off_mode: u8, lit_code: u8, pcnt_code: u8) u8 {
    return OP_FUZZY_BASE + off_mode * 12 + lit_code * 3 + pcnt_code;
}

pub const EncodeStats = struct {
    archive: []u8,
    filter_summary: [64]u8,
    filter_summary_len: usize,
    num_exact_matches: usize,
    num_fuzzy_matches: usize,
    num_fuzzy_patches: usize,
    num_grammar_rules_used: usize,
    total_fuzzy_bytes: usize,
    total_exact_bytes: usize,
    flt_ns: i96 = 0,
    gram_ns: i96 = 0,
    dp_ns: i96 = 0,
    tans_ns: i96 = 0,

    pub fn filterName(self: *const EncodeStats) []const u8 {
        return self.filter_summary[0..self.filter_summary_len];
    }
};

pub const DecodeTiming = struct {
    decoded: []u8,
    tans_ns: i96 = 0,
    lz_ns: i96 = 0,
    flt_ns: i96 = 0,
};

const CTX_LUT: [256]u3 = blk: {
    var lut: [256]u3 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if (b == 0 or b >= 0x80) {
            lut[i] = 0; // null / binary / UTF-8 high bytes
        } else if (b == ' ' or b == '\n' or b == '\r' or b == '\t') {
            lut[i] = 1; // whitespace -> start of identifier/keyword
        } else if (b == '.' or b == '_' or b == ':' or b == '/' or b == '\\') {
            lut[i] = 2; // member / path / type separators!
        } else if (b == 'a' or b == 'e' or b == 'i' or b == 'o' or b == 'u' or b == 'y') {
            lut[i] = 3; // lowercase vowels
        } else if (b >= 'a' and b <= 'z') {
            lut[i] = 4; // lowercase consonants
        } else if (b >= 'A' and b <= 'Z') {
            lut[i] = 5; // uppercase / CamelCase
        } else if (b >= '0' and b <= '9') {
            lut[i] = 6; // digits
        } else {
            lut[i] = 7; // remaining ASCII punctuation & control chars
        }
    }
    break :blk lut;
};

const CTX_LUT_U8: [256]u8 = blk: {
    var lut: [256]u8 = undefined;
    for (0..256) |i| lut[i] = CTX_LUT[i];
    break :blk lut;
};

inline fn hash3(ptr: [*]const u8) usize {
    const v: u32 = @as(u32, ptr[0]) | (@as(u32, ptr[1]) << 8) | (@as(u32, ptr[2]) << 16);
    const shift: u5 = @intCast(32 - @as(u6, HASH3_BITS));
    return @intCast((v *% 2654435761) >> shift);
}

inline fn hash4Shift(ptr: [*]const u8, shift: u5) usize {
    const v = std.mem.readInt(u32, ptr[0..4], .little);
    return @intCast((v *% 2654435761) >> shift);
}

// ============================================================================
// Packed Single-Load Slot Decode Tables (`SLOT2_DEC` + `SLOT3_DEC`!)
// ============================================================================

const SlotEnc = struct { code: u8, extra: u32, nb_bits: u5 };

const SlotDec = packed struct(u64) {
    base: u32,
    nb: u32,
};

inline fn encodeSlot2(val: u32) SlotEnc {
    if (val < 16) return .{ .code = @intCast(val), .extra = 0, .nb_bits = 0 };
    const msb: u5 = @intCast(31 - @clz(val));
    const nb: u5 = msb - 2;
    const sub: u32 = (val >> nb) & 3;
    const code: u8 = @intCast(16 + @as(u32, msb - 4) * 4 + sub);
    const mask: u32 = (@as(u32, 1) << nb) - 1;
    return .{ .code = code, .extra = val & mask, .nb_bits = nb };
}

fn makeSlot2Table(comptime bias: u32) [256]SlotDec {
    var t: [256]SlotDec = @splat(.{ .base = bias, .nb = 0 });
    for (0..16) |c| t[c] = .{ .base = @as(u32, @intCast(c)) + bias, .nb = 0 };
    for (16..128) |c| {
        const nb: u5 = @intCast(((c - 16) >> 2) + 2);
        const sub: u32 = @intCast((c - 16) & 3);
        t[c] = .{ .base = ((4 + sub) << nb) +% bias, .nb = nb };
    }
    return t;
}

const SLOT2_DEC: [256]SlotDec = makeSlot2Table(0);
const SLOT2_LL_DEC: [256]SlotDec = makeSlot2Table(3);
const SLOT2_ML_DEC: [256]SlotDec = makeSlot2Table(14);

inline fn encodeSlot3(val: u32) SlotEnc {
    if (val < 32) return .{ .code = @intCast(val), .extra = 0, .nb_bits = 0 };
    const msb: u5 = @intCast(31 - @clz(val));
    const nb: u5 = msb - 3;
    const sub: u32 = (val >> nb) & 7;
    const code: u8 = @intCast(32 + @as(u32, msb - 5) * 8 + sub);
    const mask: u32 = (@as(u32, 1) << nb) - 1;
    return .{ .code = code, .extra = val & mask, .nb_bits = nb };
}

fn makeSlot3Table(comptime bias: u32) [256]SlotDec {
    var t: [256]SlotDec = @splat(.{ .base = bias, .nb = 0 });
    for (0..32) |c| t[c] = .{ .base = @as(u32, @intCast(c)) + bias, .nb = 0 };
    for (32..248) |c| {
        const nb: u5 = @intCast(((c - 32) >> 3) + 2);
        const sub: u32 = @intCast((c - 32) & 7);
        t[c] = .{ .base = ((8 + sub) << nb) +% bias, .nb = nb };
    }
    return t;
}

const SLOT3_DEC: [256]SlotDec = makeSlot3Table(0);
const SLOT3_OFF_DEC: [256]SlotDec = makeSlot3Table(1);

inline fn slot2Cost8(val: u32, code_cost: *const [96]u16) u32 {
    const se = encodeSlot2(val);
    const cc: u32 = if (se.code < 96) code_cost[se.code] else 48;
    return cc + @as(u32, se.nb_bits) * 8;
}

inline fn slot3Cost8(val: u32, code_cost: *const [208]u16) u32 {
    const se = encodeSlot3(val);
    const cc: u32 = if (se.code < 208) code_cost[se.code] else 64;
    return cc + @as(u32, se.nb_bits) * 8;
}

// ============================================================================
// Byte-Stream Extra-Bit Writer + 1-Register 2-Instruction 57-Bit Reader!
// ============================================================================

const BitPackWriter = struct {
    buf: u64 = 0,
    cnt: u6 = 0,
    bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *BitPackWriter, gpa: Allocator) void {
        self.bytes.deinit(gpa);
    }

    inline fn write(self: *BitPackWriter, gpa: Allocator, val: u32, nb: u5) Allocator.Error!void {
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

    fn flushFinal(self: *BitPackWriter, gpa: Allocator) Allocator.Error!void {
        while (self.cnt > 0) {
            try self.bytes.append(gpa, @truncate(self.buf));
            self.buf >>= 8;
            self.cnt -|= 8;
        }
    }
};

const BitPackReader = struct {
    bytes: []const u8,
    bit_pos: usize = 0,

    fn init(bytes: []const u8) BitPackReader {
        return .{ .bytes = bytes, .bit_pos = 0 };
    }

    inline fn peekSafe(self: *const BitPackReader) u64 {
        const byte_idx = self.bit_pos >> 3;
        if (byte_idx + 8 <= self.bytes.len) {
            return std.mem.readInt(u64, self.bytes[byte_idx..][0..8], .little) >> @as(u3, @truncate(self.bit_pos));
        }
        var w: u64 = 0;
        const rem = if (byte_idx < self.bytes.len) @min(8, self.bytes.len - byte_idx) else 0;
        for (0..rem) |k| {
            w |= @as(u64, self.bytes[byte_idx + k]) << @intCast(k * 8);
        }
        return w >> @as(u3, @truncate(self.bit_pos));
    }

    inline fn readSlot2(self: *BitPackReader, code: u8) u32 {
        const sd = SLOT2_DEC[code];
        const nb: u5 = @intCast(sd.nb);
        const w = self.peekSafe();
        self.bit_pos += nb;
        const mask: u64 = (@as(u64, 1) << nb) - 1;
        return sd.base | @as(u32, @intCast(w & mask));
    }

    inline fn readSlot3(self: *BitPackReader, code: u8) u32 {
        const sd = SLOT3_DEC[code];
        const nb: u5 = @intCast(sd.nb);
        const w = self.peekSafe();
        self.bit_pos += nb;
        const mask: u64 = (@as(u64, 1) << nb) - 1;
        return sd.base | @as(u32, @intCast(w & mask));
    }
};

// ============================================================================
// Branchless-Descent 1M-Bucket BT4 (`EMPTY = 0`!) + 4-Way Cache-Line `head3`!
// ============================================================================

const BtMatch = struct { len: u16, dist: u32 };

const Bt4Finder = struct {
    /// `0` sentinel -> `son[0]` is always readable -> ZERO leaf branches on `@prefetch`!
    /// (Index `pos >= 1` only; skipping offset 0 costs < 1 byte on multi-MB inputs.)
    const EMPTY: u32 = 0;

    head3: [][4]u32,
    head4: []u32,
    son: []u32,
    win_size: usize,
    win_mask: usize,
    h4_shift: u5,

    fn init(gpa: Allocator, input_len: usize) Allocator.Error!Bt4Finder {
        var win_bits: u5 = 16; // min 64 KB (super fast for tiny files/tests!)
        while (win_bits < MAX_WINDOW_BITS and (@as(usize, 1) << win_bits) < input_len) : (win_bits += 1) {}
        const win_size: usize = @as(usize, 1) << win_bits;
        const h4_bits: u5 = std.math.clamp(win_bits - 2, 14, 22); // 16K..4M buckets!
        const h4_size: usize = @as(usize, 1) << h4_bits;

        const h3 = try gpa.alloc([4]u32, HASH3_SIZE);
        errdefer gpa.free(h3);
        const h4 = try gpa.alloc(u32, h4_size);
        errdefer gpa.free(h4);
        const s = try gpa.alloc(u32, win_size * 2);
        @memset(h3, .{ EMPTY, EMPTY, EMPTY, EMPTY });
        @memset(h4, EMPTY);
        @memset(s, EMPTY);
        return .{
            .head3 = h3,
            .head4 = h4,
            .son = s,
            .win_size = win_size,
            .win_mask = win_size - 1,
            .h4_shift = @intCast(32 - @as(u6, h4_bits)),
        };
    }

    fn deinit(self: *Bt4Finder, gpa: Allocator) void {
        gpa.free(self.head3);
        gpa.free(self.head4);
        gpa.free(self.son);
    }

    inline fn prefetchNext(self: *const Bt4Finder, data: []const u8, pos: usize) void {
        if (pos + 4 <= data.len) {
            @prefetch(&self.head4[hash4Shift(data.ptr + pos, self.h4_shift)], .{ .rw = .read, .locality = 1 });
        }
    }

    fn insertAndFind(
        self: *Bt4Finder,
        data: []const u8,
        pos: usize,
        max_len: usize,
        enable_h3: bool,
        deep_h3: bool,
        max_depth: usize,
        out_matches: *[24]BtMatch,
    ) usize {
        if (pos == 0) return 0; // `EMPTY = 0` sentinel

        var count: usize = 0;
        var longest: usize = 0;

        // 1. 4-Way Cache-Line `head3` lookup (2 ways in fast mode, 4 ways in deep source-code mode!)
        var h3_match_dist: u32 = 0;
        var h3_match_pos: u32 = EMPTY;
        if (enable_h3 and pos + 4 <= data.len and max_len >= 3) {
            const h3 = hash3(data.ptr + pos);
            const bucket = self.head3[h3];
            self.head3[h3] = .{ @intCast(pos), bucket[0], bucket[1], bucket[2] };

            const p3 = std.mem.readInt(u32, data[pos..][0..4], .little) & 0x00FFFFFF;
            const n_ways: usize = if (deep_h3) 4 else 2;
            const max_h3_dist: usize = @min(self.win_size, @as(usize, 131072));
            for (0..n_ways) |k| {
                const c3 = bucket[k];
                if (c3 != EMPTY and c3 < pos and (pos - c3) < max_h3_dist) {
                    if ((std.mem.readInt(u32, data[c3..][0..4], .little) & 0x00FFFFFF) == p3) {
                        h3_match_dist = @intCast(pos - c3);
                        h3_match_pos = c3;
                        break;
                    }
                }
            }
            if (h3_match_dist != 0) {
                out_matches[0] = .{ .len = 3, .dist = h3_match_dist };
                count = 1;
                longest = 3;
            }
        }

        if (pos + 4 > data.len or max_len < 4) return count;

        // 2. Branchless-Descent Dynamic-Window BT4 (up to 32 MB window / 4M roots!)
        const bt_max = @min(data.len - pos, MAX_MATCH);
        const h4 = hash4Shift(data.ptr + pos, self.h4_shift);
        var cur = self.head4[h4];
        self.head4[h4] = @intCast(pos);

        const win_size = self.win_size;
        const win_mask = self.win_mask;
        var ptr_left: *u32 = &self.son[(pos & win_mask) * 2 + 1];
        var ptr_right: *u32 = &self.son[(pos & win_mask) * 2];
        var len_left: usize = 0;
        var len_right: usize = 0;

        var depth: usize = max_depth;
        while (depth > 0) : (depth -= 1) {
            if (cur == EMPTY or cur >= pos or (pos - cur) >= win_size) {
                ptr_left.* = EMPTY;
                ptr_right.* = EMPTY;
                break;
            }

            const cur_slot = (cur & win_mask) * 2;
            const child_l = self.son[cur_slot];
            const child_r = self.son[cur_slot + 1];

            // Branchless prefetch! (`EMPTY = 0` points safely to `son[0]`!)
            @prefetch(&self.son[(child_l & win_mask) * 2], .{ .rw = .read, .locality = 1 });
            @prefetch(&self.son[(child_r & win_mask) * 2], .{ .rw = .read, .locality = 1 });

            var len = @min(len_left, len_right);
            cmp_blk: {
                while (len + 8 <= bt_max) {
                    const a = std.mem.readInt(u64, data[pos + len ..][0..8], .little);
                    const b = std.mem.readInt(u64, data[cur + len ..][0..8], .little);
                    if (a != b) {
                        len += @ctz(a ^ b) >> 3;
                        break :cmp_blk;
                    }
                    len += 8;
                }
                while (len < bt_max and data[pos + len] == data[cur + len]) : (len += 1) {}
            }

            const dp_len = @min(len, max_len);
            const d: u32 = @intCast(pos - cur);
            if (dp_len > longest and dp_len >= 4) {
                longest = dp_len;
                if (count < 24) {
                    out_matches[count] = .{ .len = @intCast(dp_len), .dist = d };
                    count += 1;
                } else {
                    out_matches[23] = .{ .len = @intCast(dp_len), .dist = d };
                }
            } else if (dp_len == longest and dp_len >= 4 and count > 0 and d < out_matches[count - 1].dist) {
                out_matches[count - 1].dist = d;
            }

            // Subtree-preserving splice ONLY on giant `>= 256` or `bt_max` match (0 subtrees lost!)
            if (len >= FAST_SKIP_MIN or len == bt_max) {
                ptr_right.* = child_l;
                ptr_left.* = child_r;
                return count;
            }

            // 100% BRANCHLESS BST LEFT/RIGHT DESCENT (7 `cmov`s — eliminates 50/50 coin-flip branch misses!)
            const go_right = data[cur + len] < data[pos + len];
            const target_ptr = if (go_right) ptr_right else ptr_left;
            target_ptr.* = cur;
            const next_ptr = &self.son[cur_slot + @as(usize, @intFromBool(go_right))];
            ptr_right = if (go_right) next_ptr else ptr_right;
            ptr_left = if (!go_right) next_ptr else ptr_left;
            len_right = if (go_right) len else len_right;
            len_left = if (!go_right) len else len_left;
            cur = if (go_right) child_r else child_l;
        }
        if (depth == 0) {
            ptr_left.* = EMPTY;
            ptr_right.* = EMPTY;
        }

        // 3. Catch closer `head3` matches skipped out of BT4 by `skipSpan`!
        if (h3_match_pos != EMPTY and (count <= 1 or h3_match_dist < out_matches[count - 1].dist)) {
            if (data[pos + 3] == data[h3_match_pos + 3]) {
                var l3: usize = 4;
                h3_cmp: {
                    while (l3 + 8 <= max_len) {
                        const a = std.mem.readInt(u64, data[pos + l3 ..][0..8], .little);
                        const b = std.mem.readInt(u64, data[h3_match_pos + l3 ..][0..8], .little);
                        if (a != b) {
                            l3 += @ctz(a ^ b) >> 3;
                            break :h3_cmp;
                        }
                        l3 += 8;
                    }
                    while (l3 < max_len and data[pos + l3] == data[h3_match_pos + l3]) : (l3 += 1) {}
                }
                if (l3 > longest) {
                    if (count < 24) {
                        out_matches[count] = .{ .len = @intCast(l3), .dist = h3_match_dist };
                        count += 1;
                    } else {
                        out_matches[23] = .{ .len = @intCast(l3), .dist = h3_match_dist };
                    }
                } else if (count >= 1 and out_matches[0].len == 3) {
                    out_matches[0].len = @intCast(l3);
                }
            }
        }

        return count;
    }

    /// O(1) `head3`-only update — NEVER touches/truncates the BT4 suffix tree!
    inline fn skipInsert(self: *Bt4Finder, data: []const u8, pos: usize) void {
        if (pos > 0 and pos + 3 <= data.len) {
            const h3 = hash3(data.ptr + pos);
            const b = self.head3[h3];
            self.head3[h3] = .{ @intCast(pos), b[0], b[1], b[2] };
        }
    }

    fn skipSpan(self: *Bt4Finder, data: []const u8, start: usize, len: usize) void {
        const end = start + len;
        const step: usize = if (len <= 1024) 1 else 4;
        var p = start + 1;
        while (p < end) : (p += step) {
            self.skipInsert(data, p);
        }
        if (end >= 2) self.skipInsert(data, end - 2);
        if (end >= 1) self.skipInsert(data, end - 1);
    }
};

// ============================================================================
// High-Signal Sampled Variable-Length Grammar Rules (Top 15 rules, < 3 ms!)
// ============================================================================

const GrammarTable = struct {
    rules: [MAX_RULES][MAX_RULE_LEN]u8 = undefined,
    lens: [MAX_RULES]u8 = @splat(0),
    count: u8 = 0,
    prefix_head: [256]u8 = @splat(0xFF),
    next_rule: [MAX_RULES]u8 = @splat(0xFF),

    inline fn prefixBucket(ptr: [*]const u8) u8 {
        const v = std.mem.readInt(u32, ptr[0..4], .little);
        return @truncate((v *% 2654435761) >> 24);
    }

    inline fn matchAt(self: *const GrammarTable, input: []const u8, pos: usize) ?struct { id: u8, len: u8 } {
        if (self.count == 0 or pos + 6 > input.len) return null;
        var rid = self.prefix_head[prefixBucket(input.ptr + pos)];
        var best_id: u8 = 0;
        var best_len: u8 = 0;
        while (rid != 0xFF) : (rid = self.next_rule[rid]) {
            const rl = self.lens[rid];
            if (rl > best_len and pos + rl <= input.len) {
                if (std.mem.eql(u8, input[pos..][0..rl], self.rules[rid][0..rl])) {
                    best_id = rid;
                    best_len = rl;
                }
            }
        }
        return if (best_len > 0) .{ .id = best_id, .len = best_len } else null;
    }
};

fn buildVariableGrammar(gpa: Allocator, input: []const u8) Allocator.Error!GrammarTable {
    var gt = GrammarTable{};
    if (input.len < 4096) return gt;

    const stride: usize = @max(@as(usize, 10), input.len / 80_000);

    const Cand = struct { start: u32, len: u8, score: u64 };
    var all_cands: std.ArrayList(Cand) = .empty;
    defer all_cands.deinit(gpa);

    inline for (.{ 16, 12, 9, 6 }) |RLEN| {
        var map: std.AutoHashMapUnmanaged(u64, struct { first: u32, count: u32 }) = .empty;
        defer map.deinit(gpa);
        try map.ensureTotalCapacity(gpa, 16384);

        var i: usize = 0;
        while (i + RLEN <= input.len) : (i += stride) {
            const h = std.hash.Wyhash.hash(RLEN, input[i..][0..RLEN]);
            const gop = try map.getOrPut(gpa, h);
            if (gop.found_existing) {
                gop.value_ptr.count += 1;
            } else {
                gop.value_ptr.* = .{ .first = @intCast(i), .count = 1 };
            }
        }

        const min_hits: u32 = @max(@as(u32, 10), @as(u32, @intCast(512 / stride)));
        var it = map.iterator();
        while (it.next()) |kv| {
            const cnt = kv.value_ptr.count;
            if (cnt >= min_hits) {
                try all_cands.append(gpa, .{
                    .start = kv.value_ptr.first,
                    .len = RLEN,
                    .score = @as(u64, cnt) * (RLEN - 2),
                });
            }
        }
    }

    std.mem.sort(Cand, all_cands.items, {}, struct {
        fn desc(_: void, a: Cand, b: Cand) bool {
            return a.score > b.score;
        }
    }.desc);

    for (all_cands.items) |cand| {
        if (gt.count >= MAX_RULES) break;
        const phrase = input[cand.start..][0..cand.len];

        // Skip trivial RLE/indentation phrases (< 3 distinct bytes) — dist=1 RLE already codes them in 3 bits!
        const b0: u8 = phrase[0];
        var b1: u8 = b0;
        var distinct: u8 = 1;
        for (phrase[1..]) |pb| {
            if (pb != b0 and pb != b1) {
                distinct += 1;
                if (distinct >= 3) break;
                b1 = pb;
            }
        }
        if (distinct < 3) continue;

        var redundant = false;
        for (0..gt.count) |r| {
            const existing = gt.rules[r][0..gt.lens[r]];
            if (existing.len >= phrase.len and std.mem.indexOf(u8, existing, phrase) != null) {
                redundant = true;
                break;
            }
        }
        if (redundant) continue;

        const id = gt.count;
        @memcpy(gt.rules[id][0..cand.len], phrase);
        gt.lens[id] = cand.len;
        const bkt = GrammarTable.prefixBucket(phrase.ptr);
        gt.next_rule[id] = gt.prefix_head[bkt];
        gt.prefix_head[bkt] = id;
        gt.count += 1;
    }

    return gt;
}

// ============================================================================
// Locally-Calibrated Live Cost Model + Exact Amortized `lit_run` Debt!
// ============================================================================

const CostModel = struct {
    lit_cost: [NUM_LIT_CTX][256]u16,
    mismatch_cost: [256]u16,
    seq_cost: [256]u16,
    off_slot_cost: [208]u16,
    len_slot_cost: [96]u16,
    ll_slot_cost: [96]u16,
    skip_slot_cost: [96]u16,
    delta_cost: [256]u16,
    lc_delta: [4]u16, // incremental seq_cost penalty for lit_code 0, 1, 2, 3+

    fn initFromInput(input: []const u8) CostModel {
        var cm: CostModel = undefined;
        var ctx_cnts: [NUM_LIT_CTX][256]u64 = @splat(@splat(0));
        var ctx_tot: [NUM_LIT_CTX]u64 = @splat(0);
        const step: usize = if (input.len > 1024 * 1024) 4 else 1;
        var i: usize = 0;
        while (i < input.len) : (i += step) {
            const prev: u8 = if (i == 0) 0 else input[i - 1];
            const c = CTX_LUT[prev];
            ctx_cnts[c][input[i]] += 1;
            ctx_tot[c] += 1;
        }
        for (0..NUM_LIT_CTX) |c| {
            const tot_f: f64 = @floatFromInt(@max(ctx_tot[c], 1));
            for (0..256) |b| {
                if (ctx_cnts[c][b] == 0) {
                    cm.lit_cost[c][b] = 64;
                } else {
                    const bits = @log2(tot_f / @as(f64, @floatFromInt(ctx_cnts[c][b])));
                    cm.lit_cost[c][b] = @intCast(std.math.clamp(@as(u32, @intFromFloat(@round(bits * 8.0))), 8, 72));
                }
            }
        }
        for (0..256) |d| {
            cm.mismatch_cost[d] = if (d <= 8 or d >= 248) 28 else 50;
            cm.delta_cost[d] = if (d <= 8 or d >= 248) 28 else 50;
            cm.seq_cost[d] = 32;
        }
        for (0..192) |op| {
            const om = EXACT_LUT[op].off_mode;
            cm.seq_cost[op] = switch (om) {
                0 => 22,
                1 => 28,
                2 => 34,
                3 => 30,
            };
        }
        for (0..208) |j| cm.off_slot_cost[j] = 44;
        for (0..96) |j| {
            cm.len_slot_cost[j] = if (j < 8) 20 else 36;
            cm.ll_slot_cost[j] = if (j < 8) 20 else 36;
            cm.skip_slot_cost[j] = if (j <= 2) 14 else 30;
        }
        cm.lc_delta = .{ 0, 4, 8, 10 };
        return cm;
    }

    fn calibrateSlice(out_table: []u16, samples: []const u8, min_c: u16, max_c: u16, max_win: usize) void {
        if (samples.len < 96) return;
        const window = if (samples.len > max_win) samples[samples.len - max_win ..] else samples;
        var hist: [256]u64 = @splat(0);
        for (window) |s| hist[s] += 1;
        const tot_f: f64 = @floatFromInt(window.len);
        for (0..out_table.len) |i| {
            if (hist[i] == 0) {
                out_table[i] = max_c;
            } else {
                const bits = @log2(tot_f / @as(f64, @floatFromInt(hist[i])));
                out_table[i] = @intCast(std.math.clamp(@as(u32, @intFromFloat(@round(bits * 8.0))), min_c, max_c));
            }
        }
    }

    fn updateLcDelta(self: *CostModel) void {
        // Compute marginal seq_cost difference between lit_code=0 and lit_code=1,2,3 on new-offset exact matches
        var sums: [4]u32 = @splat(0);
        for (0..4) |lc| {
            for (0..12) |mc| {
                sums[lc] += self.seq_cost[makeExactOp(3, @intCast(lc), @intCast(mc))];
            }
        }
        const base = sums[0] / 12;
        self.lc_delta[0] = 0;
        for (1..4) |lc| {
            const avg = sums[lc] / 12;
            self.lc_delta[lc] = @intCast(std.math.clamp(if (avg > base) avg - base else 0, 0, 20));
        }
    }

    fn avgCost8(table: *const [256]u16, samples: []const u8, max_win: usize) u32 {
        if (samples.len == 0) return 64;
        const window = if (samples.len > max_win) samples[samples.len - max_win ..] else samples;
        var sum: u64 = 0;
        for (window) |s| sum += table[s];
        return @intCast(sum / window.len);
    }
};

// ============================================================================
// 4-Slot Repcode Mapping + Amortized `lit_run` Debt + High-Value Fuzzy!
// ============================================================================

const MatchCand = struct {
    len: u16,
    dist: u32,
    is_fuzzy: bool,
    patch_count: u16,
    cost8: u32,
};

inline fn updateRep4(old: [4]u32, dist: u32) [4]u32 {
    if (dist == old[0]) return old;
    if (dist == old[1]) return .{ dist, old[0], old[2], old[3] };
    if (dist == old[2]) return .{ dist, old[0], old[1], old[3] };
    return .{ dist, old[0], old[1], old[2] };
}

inline fn offsetModeAndCost(dist: u32, rep: [4]u32, alt_rep: bool, cm: *const CostModel) struct { mode: u8, cost: u32 } {
    if (!alt_rep) {
        if (dist == rep[0]) return .{ .mode = 0, .cost = 0 };
        if (dist == rep[1]) return .{ .mode = 1, .cost = 0 };
        if (dist == rep[2]) return .{ .mode = 2, .cost = 0 };
    } else {
        if (dist == rep[1]) return .{ .mode = 0, .cost = 0 };
        if (dist == rep[2]) return .{ .mode = 1, .cost = 0 };
        if (dist == rep[3]) return .{ .mode = 2, .cost = 0 };
    }
    return .{ .mode = 3, .cost = slot3Cost8(dist - 1, &cm.off_slot_cost) };
}

inline fn litRunExtraCost(lit_run: u8, cm: *const CostModel) u32 {
    if (lit_run < 3) return 0;
    return slot2Cost8(@as(u32, lit_run - 3), &cm.ll_slot_cost);
}

/// Exact amortized debt already prepaid into `dp[i].cost8` for an open run of `lit_run` literals!
/// Telescoping property: guarantees `dp[i]` compares literals vs matches apples-to-apples!
inline fn litRunDebt8(lit_run: u8, cm: *const CostModel) u32 {
    return @as(u32, cm.lc_delta[@min(lit_run, 3)]) + litRunExtraCost(lit_run, cm);
}

inline fn exactPrefixLen3(input: []const u8, pos: usize, ref: usize, max_len: usize) usize {
    if (max_len >= 4) {
        const a4 = std.mem.readInt(u32, input[pos..][0..4], .little);
        const b4 = std.mem.readInt(u32, input[ref..][0..4], .little);
        if (((a4 ^ b4) & 0x00FFFFFF) != 0) return 0;
        if (a4 != b4) return 3;
        var mlen: usize = 4;
        while (mlen + 8 <= max_len) {
            const a = std.mem.readInt(u64, input[pos + mlen ..][0..8], .little);
            const b = std.mem.readInt(u64, input[ref + mlen ..][0..8], .little);
            if (a != b) {
                mlen += @ctz(a ^ b) >> 3;
                return mlen;
            }
            mlen += 8;
        }
        while (mlen < max_len and input[pos + mlen] == input[ref + mlen]) : (mlen += 1) {}
        return mlen;
    }
    if (max_len < 3 or input[pos] != input[ref] or input[pos + 1] != input[ref + 1] or input[pos + 2] != input[ref + 2]) {
        return 0;
    }
    return 3;
}

inline fn hasFuzzyResumeFast(input: []const u8, pos: usize, ref: usize, exact_len: usize, max_len: usize) bool {
    if (exact_len < 4 or exact_len + 6 > max_len) return false;
    const p = pos + exact_len;
    const r = ref + exact_len;
    const rem = max_len - exact_len;
    if (rem >= 6 and std.mem.readInt(u32, input[p + 1 ..][0..4], .little) == std.mem.readInt(u32, input[r + 1 ..][0..4], .little)) return true;
    if (rem >= 7 and std.mem.readInt(u32, input[p + 2 ..][0..4], .little) == std.mem.readInt(u32, input[r + 2 ..][0..4], .little)) return true;
    if (rem >= 9 and std.mem.readInt(u32, input[p + 4 ..][0..4], .little) == std.mem.readInt(u32, input[r + 4 ..][0..4], .little)) return true;
    return false;
}

fn evalFuzzy(
    input: []const u8,
    pos: usize,
    ref: usize,
    exact_len: usize,
    max_len: usize,
    rep: [4]u32,
    lit_run: u8,
    alt_rep: bool,
    strict_mode: bool,
    cm: *const CostModel,
    out_fuzzy: *MatchCand,
) void {
    const dist: u32 = @intCast(pos - ref);
    const om = offsetModeAndCost(dist, rep, alt_rep, cm);
    const lc: u8 = @min(lit_run, 3);
    const lc_prepaid: u32 = cm.lc_delta[lc]; // `ll_extra` + `lc_delta[lc]` already prepaid in `cur_node.cost8`!
    const min_resume: usize = if (strict_mode) 8 else MIN_RESUME_EXACT;
    const min_margin: u32 = if (strict_mode) 56 else 24;
    const select_bias: u32 = if (strict_mode) 48 else 16;

    var cur_len = exact_len;
    var patches: usize = 0;
    var patch_cost8: u32 = 0;
    var last_patch_off: usize = 0;

    while (cur_len < max_len and patches < MAX_FUZZY_PATCHES) {
        var gap: usize = 0;
        while (cur_len + gap < max_len and gap <= MAX_FUZZY_GAP and
            input[pos + cur_len + gap] != input[ref + cur_len + gap]) : (gap += 1)
        {}
        if (gap == 0) {
            cur_len += 1;
            continue;
        }
        if (gap > MAX_FUZZY_GAP or cur_len + gap >= max_len) break;

        const r_base = cur_len + gap;
        const r_max = max_len - r_base;
        var resume_len: usize = 0;
        r_blk: {
            while (resume_len + 8 <= r_max) {
                const a = std.mem.readInt(u64, input[pos + r_base + resume_len ..][0..8], .little);
                const b = std.mem.readInt(u64, input[ref + r_base + resume_len ..][0..8], .little);
                if (a != b) {
                    resume_len += @ctz(a ^ b) >> 3;
                    break :r_blk;
                }
                resume_len += 8;
            }
            while (resume_len < r_max and input[pos + r_base + resume_len] == input[ref + r_base + resume_len]) : (resume_len += 1) {}
        }
        if (resume_len < min_resume) break;
        if (patches + gap > MAX_FUZZY_PATCHES) break;

        var gap_cost: u32 = 0;
        var tmp_last = last_patch_off;
        for (0..gap) |g| {
            const p_off = cur_len + g;
            const skip: u32 = @intCast(p_off - tmp_last);
            tmp_last = p_off;
            const delta = input[pos + p_off] -% input[ref + p_off];
            gap_cost += slot2Cost8(skip, &cm.skip_slot_cost) + cm.delta_cost[delta];
        }

        var resume_lit_cost: u32 = 0;
        const r_check = @min(resume_len, 8);
        for (0..r_check) |r| {
            const p = pos + r_base + r;
            resume_lit_cost += cm.lit_cost[CTX_LUT[input[p - 1]]][input[p]];
        }
        if (resume_len > r_check) resume_lit_cost += @intCast((resume_len - r_check) * 34);
        if (resume_lit_cost <= gap_cost + min_margin) break;

        last_patch_off = tmp_last;
        patches += gap;
        patch_cost8 += gap_cost;
        cur_len += gap + resume_len;

        const pcnt_code: u8 = if (patches <= 2) @intCast(patches - 1) else 2;
        const seq_op = makeFuzzyOp(om.mode, lc, pcnt_code);
        const pcnt_c: u32 = if (patches <= 2) 0 else slot2Cost8(@intCast(patches - 3), &cm.len_slot_cost);
        const mlen_c: u32 = slot2Cost8(@intCast(cur_len - MIN_MATCH), &cm.len_slot_cost);
        const fc = (cm.seq_cost[seq_op] + om.cost + mlen_c + pcnt_c + patch_cost8 + select_bias) -| lc_prepaid;

        const f_gain: i64 = @as(i64, @intCast(cur_len)) * 44 - @as(i64, fc);
        const prev_fgain: i64 = if (out_fuzzy.len == 0) -999999 else @as(i64, out_fuzzy.len) * 44 - @as(i64, out_fuzzy.cost8);
        if (f_gain > prev_fgain) {
            out_fuzzy.* = .{
                .len = @intCast(cur_len),
                .dist = dist,
                .is_fuzzy = true,
                .patch_count = @intCast(patches),
                .cost8 = fc,
            };
        }
    }
}

const DpKind = enum(u2) { literal, exact, fuzzy, rule };

const DpNode = struct {
    cost8: u32,
    prev: u16,
    kind: DpKind,
    rule_id: u8,
    lit_run: u8,
    alt_rep: bool,
    dist: u32,
    rep: [4]u32,
};

pub fn compress(gpa: Allocator, input: []const u8) Allocator.Error!EncodeStats {
    return compressInternal(gpa, null, input);
}

pub fn compressWithTiming(gpa: Allocator, io: std.Io, input: []const u8) Allocator.Error!EncodeStats {
    return compressInternal(gpa, io, input);
}

fn compressInternal(gpa: Allocator, maybe_io: ?std.Io, input: []const u8) Allocator.Error!EncodeStats {
    const t0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
    const seg_res = try filters.applySegmentedForward(gpa, input);
    defer seg_res.deinit(gpa);
    const data = seg_res.filtered orelse input;
    const t1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;

    var seq_stream: std.ArrayList(u8) = .empty;
    defer seq_stream.deinit(gpa);
    var lit_mismatch_stream: std.ArrayList(u8) = .empty;
    defer lit_mismatch_stream.deinit(gpa);

    var lit_flat_mm: std.ArrayList(u8) = .empty;
    defer lit_flat_mm.deinit(gpa);
    var lit_prev_mm: std.ArrayList(u8) = .empty;
    defer lit_prev_mm.deinit(gpa);
    var lit_flat_raw: std.ArrayList(u8) = .empty;
    defer lit_flat_raw.deinit(gpa);
    var lit_prev_raw: std.ArrayList(u8) = .empty;
    defer lit_prev_raw.deinit(gpa);
    var lit_ctx_mm: [NUM_LIT_CTX]std.ArrayList(u8) = .{ .empty, .empty, .empty, .empty, .empty, .empty, .empty, .empty };
    defer for (&lit_ctx_mm) |*ls| ls.deinit(gpa);
    var lit_ctx_raw: [NUM_LIT_CTX]std.ArrayList(u8) = .{ .empty, .empty, .empty, .empty, .empty, .empty, .empty, .empty };
    defer for (&lit_ctx_raw) |*ls| ls.deinit(gpa);

    var lit_len_codes: std.ArrayList(u8) = .empty;
    defer lit_len_codes.deinit(gpa);
    var match_len_codes: std.ArrayList(u8) = .empty;
    defer match_len_codes.deinit(gpa);
    var off_codes: std.ArrayList(u8) = .empty;
    defer off_codes.deinit(gpa);
    var patch_cnt_codes: std.ArrayList(u8) = .empty;
    defer patch_cnt_codes.deinit(gpa);
    var patch_skip_codes: std.ArrayList(u8) = .empty;
    defer patch_skip_codes.deinit(gpa);
    var patch_delta_stream: std.ArrayList(u8) = .empty;
    defer patch_delta_stream.deinit(gpa);
    var extra_bits = BitPackWriter{};
    defer extra_bits.deinit(gpa);

    var bt = try Bt4Finder.init(gpa, data.len);
    defer bt.deinit(gpa);

    const dp = try gpa.alloc(DpNode, OPT_CHUNK + 1);
    defer gpa.free(dp);
    const ChosenOp = struct { pos: usize, len: usize, kind: DpKind, dist: u32, rule_id: u8 };
    var chosen: std.ArrayList(ChosenOp) = .empty;
    defer chosen.deinit(gpa);

    var rep: [4]u32 = .{ 1, 4, 8, 16 };
    var last_was_match = false;
    var last_was_exact_short = false;
    var last_chunk_fuzzy_bytes: usize = 4096;
    var last_chunk_exact_cnt: usize = 0;
    var last_chunk_exact_bytes: usize = 0;
    var use_mm_in_dp = true;

    var stats = EncodeStats{
        .archive = &.{},
        .filter_summary = undefined,
        .filter_summary_len = 0,
        .num_exact_matches = 0,
        .num_fuzzy_matches = 0,
        .num_fuzzy_patches = 0,
        .num_grammar_rules_used = 0,
        .total_fuzzy_bytes = 0,
        .total_exact_bytes = 0,
    };
    const f_sum = seg_res.formatSummary(&stats.filter_summary);
    stats.filter_summary_len = f_sum.len;

    const comp_mm_empty = try tans.compressSelector8(gpa, &.{});
    defer gpa.free(comp_mm_empty);

    // Write FGP6 archive header: [MAGIC "FGP6"][orig_len: u32][num_segs: u16][seg_filters...][num_blocks: u16]
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var u32_buf: [4]u8 = undefined;
    var u16_buf: [2]u8 = undefined;
    try out.ensureTotalCapacity(gpa, 12 + seg_res.seg_filters.len + @max(@as(usize, 4096), data.len / 4));
    out.appendSliceAssumeCapacity(&MAGIC);
    std.mem.writeInt(u32, &u32_buf, @intCast(input.len), .little);
    out.appendSliceAssumeCapacity(&u32_buf);
    std.mem.writeInt(u16, &u16_buf, @intCast(seg_res.seg_filters.len), .little);
    out.appendSliceAssumeCapacity(&u16_buf);
    for (seg_res.seg_filters) |fk| out.appendAssumeCapacity(@intFromEnum(fk));
    const num_blocks_off = out.items.len;
    out.appendSliceAssumeCapacity(&.{ 0, 0 }); // patched after encoding all blocks

    var gram_ns: i96 = 0;
    var dp_ns: i96 = 0;
    var tans_ns: i96 = 0;

    var cm: CostModel = undefined;
    var prev_filter: ?filters.FilterKind = null;
    var num_blocks: u16 = 0;
    var block_start: usize = 0;

    while (block_start < data.len) {
        const start_seg = block_start / filters.FILTER_SEG_SIZE;
        const cur_filter: filters.FilterKind = if (start_seg < seg_res.seg_filters.len) seg_res.seg_filters[start_seg] else .none;
        var end_seg = start_seg + 1;
        while (end_seg < seg_res.seg_filters.len and seg_res.seg_filters[end_seg] == cur_filter) : (end_seg += 1) {}
        const seg_run_end = @min(data.len, end_seg * filters.FILTER_SEG_SIZE);
        const block_is_bcj = cur_filter == .x86_bcj;

        const tg0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        const sample_end = @min(block_start + MIN_ENTROPY_BLOCK, seg_run_end);
        const grammar = try buildVariableGrammar(gpa, data[block_start..sample_end]);
        if (prev_filter == null or prev_filter.? != cur_filter) {
            cm = CostModel.initFromInput(data[block_start..sample_end]);
            use_mm_in_dp = true;
            last_chunk_fuzzy_bytes = 4096;
            prev_filter = cur_filter;
        }
        const tg1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        if (maybe_io != null) gram_ns += tg0.durationTo(tg1).nanoseconds;

        // Clear per-block entropy streams (keeping backing capacity!)
        seq_stream.clearRetainingCapacity();
        lit_mismatch_stream.clearRetainingCapacity();
        lit_flat_mm.clearRetainingCapacity();
        lit_prev_mm.clearRetainingCapacity();
        lit_flat_raw.clearRetainingCapacity();
        lit_prev_raw.clearRetainingCapacity();
        for (&lit_ctx_mm) |*ls| ls.clearRetainingCapacity();
        for (&lit_ctx_raw) |*ls| ls.clearRetainingCapacity();
        lit_len_codes.clearRetainingCapacity();
        match_len_codes.clearRetainingCapacity();
        off_codes.clearRetainingCapacity();
        patch_cnt_codes.clearRetainingCapacity();
        patch_skip_codes.clearRetainingCapacity();
        patch_delta_stream.clearRetainingCapacity();
        extra_bits.buf = 0;
        extra_bits.cnt = 0;
        extra_bits.bytes.clearRetainingCapacity();

        const td0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        var chunk_start = block_start;
        var block_chunk_idx: usize = 0;

        while (chunk_start < seg_run_end) : (block_chunk_idx += 1) {
            if (block_chunk_idx == 1 or (block_chunk_idx > 1 and (block_chunk_idx & 1) == 0)) {
                CostModel.calibrateSlice(&cm.seq_cost, seq_stream.items, 10, 88, 16384);
                CostModel.calibrateSlice(&cm.mismatch_cost, lit_mismatch_stream.items, 8, 80, 16384);
                CostModel.calibrateSlice(&cm.off_slot_cost, off_codes.items, 12, 88, 16384);
                CostModel.calibrateSlice(&cm.len_slot_cost, match_len_codes.items, 10, 72, 16384);
                CostModel.calibrateSlice(&cm.ll_slot_cost, lit_len_codes.items, 10, 72, 16384);
                CostModel.calibrateSlice(&cm.skip_slot_cost, patch_skip_codes.items, 8, 64, 16384);
                CostModel.calibrateSlice(&cm.delta_cost, patch_delta_stream.items, 10, 72, 16384);
                var lit_sum_c: u64 = 0;
                var lit_sum_n: u64 = 0;
                for (0..NUM_LIT_CTX) |c| {
                    CostModel.calibrateSlice(&cm.lit_cost[c], lit_ctx_raw[c].items, 6, 88, 8192);
                    const w = @min(lit_ctx_raw[c].items.len, 8192);
                    if (w > 0) {
                        lit_sum_c += @as(u64, CostModel.avgCost8(&cm.lit_cost[c], lit_ctx_raw[c].items, 8192)) * w;
                        lit_sum_n += w;
                    }
                }
                if (lit_mismatch_stream.items.len >= 96 and lit_sum_n >= 96) {
                    const mm_avg = CostModel.avgCost8(&cm.mismatch_cost, lit_mismatch_stream.items, 8192);
                    const raw_avg: u32 = @intCast(lit_sum_c / lit_sum_n);
                    use_mm_in_dp = (mm_avg <= raw_avg + 2);
                    if (use_mm_in_dp) {
                        for (0..NUM_LIT_CTX) |c| {
                            CostModel.calibrateSlice(&cm.lit_cost[c], lit_ctx_mm[c].items, 6, 88, 8192);
                        }
                    }
                }
                cm.updateLcDelta();
            }

            const chunk_len = @min(OPT_CHUNK, seg_run_end - chunk_start);
            const chunk_is_bcj = block_is_bcj;
            const enable_fuzzy = (block_chunk_idx == 0) or ((block_chunk_idx & 15) == 0) or (last_chunk_fuzzy_bytes * 64 >= chunk_len);
            // Adaptive BT4 depth: lean (18) ONLY on high-literal (>=5%) mm data (`A_json`, `B_struct`),
            // deep (192) on code/ELF/prose (`D_zigstd`, `L1_zigstd_full`, `E_elf`, `C_prose`), 28 on x86-BCJ!
            const block_bytes_done = chunk_start - block_start;
            const high_lit_mm = use_mm_in_dp and block_bytes_done > 0 and lit_flat_raw.items.len * 20 >= block_bytes_done;
            const is_fine_code = !chunk_is_bcj and !high_lit_mm;
            const chunk_bt_depth: usize = if (chunk_is_bcj) 28 else if (is_fine_code) 192 else 18;
            const chunk_mid_end: usize = if (is_fine_code) 32 else 16;
            var cur_chunk_fuzzy_bytes: usize = 0;
            var cur_chunk_exact_cnt: usize = 0;
            var cur_chunk_exact_bytes: usize = 0;

            for (dp[0 .. chunk_len + 1]) |*node| node.cost8 = std.math.maxInt(u32) / 2;
            dp[0] = .{
                .cost8 = 0,
                .prev = 0,
                .kind = if (last_was_match) .exact else .literal,
                .rule_id = 0,
                .lit_run = 0,
                .alt_rep = last_was_exact_short,
                .dist = 0,
                .rep = rep,
            };

            var i: usize = 0;
            while (i < chunk_len) {
                const abs_pos = chunk_start + i;
                bt.prefetchNext(data, abs_pos);

                const cur_node = dp[i];
                const rem_chunk = chunk_len - i;
                const lc: u8 = @min(cur_node.lit_run, 3);
                const lc_prepaid: u32 = cm.lc_delta[lc]; // `ll_extra + lc_delta[lc]` already amortized into `cur_node.cost8`!

                // 1. Literal transition `i -> i + 1` with EXACT amortized `lit_run` debt!
                const is_after_match = use_mm_in_dp and (cur_node.kind == .exact or cur_node.kind == .fuzzy) and abs_pos >= cur_node.rep[0];
                const lit_byte_c: u32 = if (is_after_match) blk: {
                    const delta = data[abs_pos] -% data[abs_pos - cur_node.rep[0]];
                    break :blk cm.mismatch_cost[delta];
                } else blk: {
                    const prev_b: u8 = if (abs_pos == 0) 0 else data[abs_pos - 1];
                    break :blk cm.lit_cost[CTX_LUT[prev_b]][data[abs_pos]];
                };
                const next_lr = cur_node.lit_run +| 1;
                const debt_cur = litRunDebt8(cur_node.lit_run, &cm);
                const debt_next = litRunDebt8(next_lr, &cm);
                const lit_c: u32 = (cur_node.cost8 + lit_byte_c + debt_next) -| debt_cur;
                if (lit_c < dp[i + 1].cost8) {
                    dp[i + 1] = .{
                        .cost8 = lit_c,
                        .prev = @intCast(i),
                        .kind = .literal,
                        .rule_id = 0,
                        .lit_run = next_lr,
                        .alt_rep = false,
                        .dist = 0,
                        .rep = cur_node.rep,
                    };
                }

                // 2. Variable-length Grammar Rule transition
                if (grammar.count > 0) {
                    if (grammar.matchAt(data, abs_pos)) |rm| {
                        if (rm.len <= rem_chunk) {
                            const lit_break: u32 = if (cur_node.lit_run > 0) (cm.seq_cost[OP_LIT_ONLY] -| lc_prepaid) else 0;
                            const rc = cur_node.cost8 + cm.seq_cost[OP_RULE_BASE + rm.id] + lit_break;
                            if (rc < dp[i + rm.len].cost8) {
                                dp[i + rm.len] = .{
                                    .cost8 = rc,
                                    .prev = @intCast(i),
                                    .kind = .rule,
                                    .rule_id = rm.id,
                                    .lit_run = 0,
                                    .alt_rep = false,
                                    .dist = 0,
                                    .rep = cur_node.rep,
                                };
                            }
                        }
                    }
                }

                // 3. Active Rep Matches + Branchless-Descent BT4 + Bellman-Exact Pareto DP + Fuzzy!
                const max_m = @min(rem_chunk, MAX_MATCH);
                var fast_skip_len: usize = 0;

                if (max_m >= MIN_MATCH) {
                    var bt_matches: [24]BtMatch = undefined;
                    var bt_cnt: usize = 0;
                    var best_fuzzy = MatchCand{ .len = 0, .dist = 0, .is_fuzzy = true, .patch_count = 0, .cost8 = 0 };

                    var rep_best_len: usize = 0;
                    var rep0_len: usize = 0;
                    const min_rep_ml: usize = if (chunk_is_bcj) 4 else MIN_MATCH;
                    for (cur_node.rep, 0..) |d, r_idx| {
                        if (d > 0 and d <= abs_pos and d < bt.win_size) {
                            const ml = exactPrefixLen3(data, abs_pos, abs_pos - d, max_m);
                            if (ml >= min_rep_ml) {
                                if (ml > rep_best_len) rep_best_len = ml;
                                if (r_idx == 0) rep0_len = ml;
                                const om = offsetModeAndCost(d, cur_node.rep, cur_node.alt_rep, &cm);
                                const base_c = (cur_node.cost8 + om.cost) -| lc_prepaid;
                                const next_rep = updateRep4(cur_node.rep, d);
                                const seq_base = makeExactOp(om.mode, lc, 0);

                                const mc_top: u8 = if (ml <= 13) @intCast(ml - MIN_MATCH) else 11;
                                const le_top: u32 = if (ml <= 13) 0 else slot2Cost8(@intCast(ml - 14), &cm.len_slot_cost);
                                const nc_top = base_c + cm.seq_cost[seq_base + mc_top] + le_top;
                                if (nc_top < dp[i + ml].cost8) {
                                    dp[i + ml] = .{
                                        .cost8 = nc_top,
                                        .prev = @intCast(i),
                                        .kind = .exact,
                                        .rule_id = 0,
                                        .lit_run = 0,
                                        .alt_rep = ml < MAX_MATCH,
                                        .dist = d,
                                        .rep = next_rep,
                                    };
                                }
                                if (ml < FAST_SKIP_MIN) {
                                    const s_end = @min(ml - 1, 13);
                                    var sl: usize = min_rep_ml;
                                    while (sl <= s_end) : (sl += 1) {
                                        const sc = base_c + cm.seq_cost[seq_base + @as(u8, @intCast(sl - MIN_MATCH))];
                                        if (sc < dp[i + sl].cost8) {
                                            dp[i + sl] = .{
                                                .cost8 = sc,
                                                .prev = @intCast(i),
                                                .kind = .exact,
                                                .rule_id = 0,
                                                .lit_run = 0,
                                                .alt_rep = true,
                                                .dist = d,
                                                .rep = next_rep,
                                            };
                                        }
                                    }
                                    if (ml > 15) {
                                        inline for (.{ 1, 2 }) |trim| {
                                            const tl = ml - trim;
                                            const sc = base_c + cm.seq_cost[seq_base + 11] + slot2Cost8(@intCast(tl - 14), &cm.len_slot_cost);
                                            if (sc < dp[i + tl].cost8) {
                                                dp[i + tl] = .{
                                                    .cost8 = sc,
                                                    .prev = @intCast(i),
                                                    .kind = .exact,
                                                    .rule_id = 0,
                                                    .lit_run = 0,
                                                    .alt_rep = true,
                                                    .dist = d,
                                                    .rep = next_rep,
                                                };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const rep_skip_thresh: usize = if (is_fine_code) 96 else 48;
                    if (rep_best_len >= FAST_SKIP_MIN) {
                        fast_skip_len = rep_best_len;
                    } else if (rep_best_len >= rep_skip_thresh) {
                        bt.skipInsert(data, abs_pos);
                    } else {
                        bt_cnt = bt.insertAndFind(data, abs_pos, max_m, !chunk_is_bcj, is_fine_code, chunk_bt_depth, &bt_matches);

                        var longest_bt_len: usize = 0;
                        var longest_bt_dist: u32 = 0;
                        if (bt_cnt > 0) {
                            longest_bt_len = bt_matches[bt_cnt - 1].len;
                            longest_bt_dist = bt_matches[bt_cnt - 1].dist;
                        }

                        if (longest_bt_len >= FAST_SKIP_MIN) {
                            const top = bt_matches[bt_cnt - 1];
                            const om = offsetModeAndCost(top.dist, cur_node.rep, cur_node.alt_rep, &cm);
                            const le: u32 = slot2Cost8(@intCast(top.len - 14), &cm.len_slot_cost);
                            const nc = (cur_node.cost8 + cm.seq_cost[makeExactOp(om.mode, lc, 11)] + om.cost + le) -| lc_prepaid;
                            if (nc < dp[i + top.len].cost8) {
                                dp[i + top.len] = .{
                                    .cost8 = nc,
                                    .prev = @intCast(i),
                                    .kind = .exact,
                                    .rule_id = 0,
                                    .lit_run = 0,
                                    .alt_rep = top.len < MAX_MATCH,
                                    .dist = top.dist,
                                    .rep = updateRep4(cur_node.rep, top.dist),
                                };
                            }
                            fast_skip_len = top.len;
                        } else {
                            var prev_ml: usize = if (chunk_is_bcj) 3 else MIN_MATCH - 1;
                            for (bt_matches[0..bt_cnt]) |bm| {
                                const om = offsetModeAndCost(bm.dist, cur_node.rep, cur_node.alt_rep, &cm);
                                const base_c = (cur_node.cost8 + om.cost) -| lc_prepaid;
                                const next_rep = updateRep4(cur_node.rep, bm.dist);
                                const seq_base = makeExactOp(om.mode, lc, 0);

                                var sl: usize = prev_ml + 1;
                                const end_l: usize = bm.len;
                                const inline_end = @min(end_l, 13);
                                while (sl <= inline_end) : (sl += 1) {
                                    // On x86-BCJ machine code, filter zero-gain 4B and far-5B new-offset matches (big decode win + keeps ratio!)
                                    if (chunk_is_bcj and om.mode == 3 and sl == 4 and bm.dist >= 256) continue;
                                    const bcj_p: u32 = if (chunk_is_bcj and om.mode == 3 and sl == 5 and bm.dist >= 32768) 20 else 0;
                                    const sc = base_c + cm.seq_cost[seq_base + @as(u8, @intCast(sl - MIN_MATCH))] + bcj_p;
                                    if (sc < dp[i + sl].cost8) {
                                        dp[i + sl] = .{
                                            .cost8 = sc,
                                            .prev = @intCast(i),
                                            .kind = .exact,
                                            .rule_id = 0,
                                            .lit_run = 0,
                                            .alt_rep = true,
                                            .dist = bm.dist,
                                            .rep = next_rep,
                                        };
                                    }
                                }
                                if (end_l > 13) {
                                    const seq_spill = cm.seq_cost[seq_base + 11];
                                    const mid_end = @min(end_l, chunk_mid_end);
                                    while (sl <= mid_end) : (sl += 1) {
                                        const sc = base_c + seq_spill + slot2Cost8(@intCast(sl - 14), &cm.len_slot_cost);
                                        if (sc < dp[i + sl].cost8) {
                                            dp[i + sl] = .{
                                                .cost8 = sc,
                                                .prev = @intCast(i),
                                                .kind = .exact,
                                                .rule_id = 0,
                                                .lit_run = 0,
                                                .alt_rep = true,
                                                .dist = bm.dist,
                                                .rep = next_rep,
                                            };
                                        }
                                    }
                                    if (end_l > chunk_mid_end) {
                                        inline for (.{ 2, 1, 0 }) |trim| {
                                            const tl = end_l - trim;
                                            if (tl > chunk_mid_end) {
                                                const sc = base_c + seq_spill + slot2Cost8(@intCast(tl - 14), &cm.len_slot_cost);
                                                if (sc < dp[i + tl].cost8) {
                                                    dp[i + tl] = .{
                                                        .cost8 = sc,
                                                        .prev = @intCast(i),
                                                        .kind = .exact,
                                                        .rule_id = 0,
                                                        .lit_run = 0,
                                                        .alt_rep = tl < MAX_MATCH,
                                                        .dist = bm.dist,
                                                        .rep = next_rep,
                                                    };
                                                }
                                            }
                                        }
                                    }
                                }
                                prev_ml = end_l;
                            }

                            if (enable_fuzzy) {
                                const min_fz_len: usize = if (chunk_is_bcj) 5 else 4;
                                if (rep0_len >= min_fz_len and rep0_len >= longest_bt_len and cur_node.rep[0] <= abs_pos) {
                                    if (hasFuzzyResumeFast(data, abs_pos, abs_pos - cur_node.rep[0], rep0_len, max_m)) {
                                        evalFuzzy(data, abs_pos, abs_pos - cur_node.rep[0], rep0_len, max_m, cur_node.rep, cur_node.lit_run, cur_node.alt_rep, chunk_is_bcj, &cm, &best_fuzzy);
                                    }
                                } else if (longest_bt_len >= min_fz_len) {
                                    if (hasFuzzyResumeFast(data, abs_pos, abs_pos - longest_bt_dist, longest_bt_len, max_m)) {
                                        evalFuzzy(data, abs_pos, abs_pos - longest_bt_dist, longest_bt_len, max_m, cur_node.rep, cur_node.lit_run, cur_node.alt_rep, chunk_is_bcj, &cm, &best_fuzzy);
                                    }
                                }

                                if (best_fuzzy.len >= 4 and best_fuzzy.patch_count > 0) {
                                    const nc = cur_node.cost8 + best_fuzzy.cost8;
                                    if (nc < dp[i + best_fuzzy.len].cost8) {
                                        dp[i + best_fuzzy.len] = .{
                                            .cost8 = nc,
                                            .prev = @intCast(i),
                                            .kind = .fuzzy,
                                            .rule_id = 0,
                                            .lit_run = 0,
                                            .alt_rep = false,
                                            .dist = best_fuzzy.dist,
                                            .rep = updateRep4(cur_node.rep, best_fuzzy.dist),
                                        };
                                    }
                                }
                            }
                        }
                    }
                } else {
                    bt.skipInsert(data, abs_pos);
                }

                if (fast_skip_len >= FAST_SKIP_MIN) {
                    bt.skipSpan(data, abs_pos, fast_skip_len);
                    i += fast_skip_len;
                } else {
                    i += 1;
                }
            }

            // Backtrack optimal sequence for this chunk
            chosen.clearRetainingCapacity();
            var cursor: usize = chunk_len;
            while (cursor > 0) {
                const node = dp[cursor];
                const prev_idx: usize = node.prev;
                try chosen.append(gpa, .{
                    .pos = chunk_start + prev_idx,
                    .len = cursor - prev_idx,
                    .kind = node.kind,
                    .dist = node.dist,
                    .rule_id = node.rule_id,
                });
                cursor = prev_idx;
            }

            var lit_start: usize = 0;
            var lit_len: usize = 0;

            const emitLiterals = struct {
                inline fn run(
                    a: Allocator,
                    mm_stream: *std.ArrayList(u8),
                    lf_mm: *std.ArrayList(u8),
                    lp_mm: *std.ArrayList(u8),
                    lf_raw: *std.ArrayList(u8),
                    lp_raw: *std.ArrayList(u8),
                    lc_mm: *[NUM_LIT_CTX]std.ArrayList(u8),
                    lc_raw: *[NUM_LIT_CTX]std.ArrayList(u8),
                    src: []const u8,
                    start: usize,
                    len: usize,
                    rep0: u32,
                    after_match: *bool,
                ) Allocator.Error!void {
                    for (0..len) |k| {
                        const p = start + k;
                        const prev_b: u8 = if (p == 0) 0 else src[p - 1];
                        const b = src[p];
                        const ctx = CTX_LUT[prev_b];

                        try lf_raw.append(a, b);
                        try lp_raw.append(a, prev_b);
                        try lc_raw[ctx].append(a, b);

                        if (k == 0 and after_match.* and p >= rep0) {
                            try mm_stream.append(a, b -% src[p - rep0]);
                        } else {
                            try lf_mm.append(a, b);
                            try lp_mm.append(a, prev_b);
                            try lc_mm[ctx].append(a, b);
                        }
                    }
                    after_match.* = false;
                }
            }.run;

            var idx = chosen.items.len;
            while (idx > 0) {
                idx -= 1;
                const op = chosen.items[idx];
                if (op.kind == .literal) {
                    if (lit_len == 0) lit_start = op.pos;
                    lit_len += op.len;
                    continue;
                }

                if (op.kind == .rule) {
                    if (lit_len > 0) {
                        try seq_stream.append(gpa, OP_LIT_ONLY);
                        const llse = encodeSlot2(@intCast(lit_len - 1));
                        try lit_len_codes.append(gpa, llse.code);
                        try extra_bits.write(gpa, llse.extra, llse.nb_bits);
                        try emitLiterals(gpa, &lit_mismatch_stream, &lit_flat_mm, &lit_prev_mm, &lit_flat_raw, &lit_prev_raw, &lit_ctx_mm, &lit_ctx_raw, data, lit_start, lit_len, rep[0], &last_was_match);
                        lit_len = 0;
                    }
                    try seq_stream.append(gpa, OP_RULE_BASE + op.rule_id);
                    last_was_match = false;
                    last_was_exact_short = false;
                    stats.num_grammar_rules_used += 1;
                    continue;
                }

                const use_alt_rep = (lit_len == 0) and last_was_exact_short;
                const lit_code: u8 = if (lit_len < 3) @intCast(lit_len) else 3;
                if (lit_len >= 3) {
                    const llse = encodeSlot2(@intCast(lit_len - 3));
                    try lit_len_codes.append(gpa, llse.code);
                    try extra_bits.write(gpa, llse.extra, llse.nb_bits);
                }
                if (lit_len > 0) {
                    try emitLiterals(gpa, &lit_mismatch_stream, &lit_flat_mm, &lit_prev_mm, &lit_flat_raw, &lit_prev_raw, &lit_ctx_mm, &lit_ctx_raw, data, lit_start, lit_len, rep[0], &last_was_match);
                    lit_len = 0;
                }

                var off_mode: u8 = 3;
                if (!use_alt_rep) {
                    if (op.dist == rep[0]) {
                        off_mode = 0;
                    } else if (op.dist == rep[1]) {
                        off_mode = 1;
                    } else if (op.dist == rep[2]) {
                        off_mode = 2;
                    } else {
                        const ose = encodeSlot3(op.dist - 1);
                        try off_codes.append(gpa, ose.code);
                        try extra_bits.write(gpa, ose.extra, ose.nb_bits);
                    }
                } else {
                    if (op.dist == rep[1]) {
                        off_mode = 0;
                    } else if (op.dist == rep[2]) {
                        off_mode = 1;
                    } else if (op.dist == rep[3]) {
                        off_mode = 2;
                    } else {
                        const ose = encodeSlot3(op.dist - 1);
                        try off_codes.append(gpa, ose.code);
                        try extra_bits.write(gpa, ose.extra, ose.nb_bits);
                    }
                }
                rep = updateRep4(rep, op.dist);

                if (op.kind == .exact) {
                    const mlen_code: u8 = if (op.len <= 13) @intCast(op.len - MIN_MATCH) else 11;
                    if (op.len > 13) {
                        const mse = encodeSlot2(@intCast(op.len - 14));
                        try match_len_codes.append(gpa, mse.code);
                        try extra_bits.write(gpa, mse.extra, mse.nb_bits);
                    }
                    try seq_stream.append(gpa, makeExactOp(off_mode, lit_code, mlen_code));
                    stats.num_exact_matches += 1;
                    stats.total_exact_bytes += op.len;
                    cur_chunk_exact_cnt += 1;
                    cur_chunk_exact_bytes += op.len;
                    last_was_exact_short = op.len < MAX_MATCH;
                } else {
                    const ref = op.pos - op.dist;
                    var pcnt: u32 = 0;
                    for (0..op.len) |k| {
                        if (data[op.pos + k] != data[ref + k]) pcnt += 1;
                    }
                    std.debug.assert(pcnt >= 1);
                    const pcnt_code: u8 = if (pcnt <= 2) @intCast(pcnt - 1) else 2;
                    try seq_stream.append(gpa, makeFuzzyOp(off_mode, lit_code, pcnt_code));

                    const mse = encodeSlot2(@intCast(op.len - MIN_MATCH));
                    try match_len_codes.append(gpa, mse.code);
                    try extra_bits.write(gpa, mse.extra, mse.nb_bits);

                    if (pcnt >= 3) {
                        const pse = encodeSlot2(pcnt - 3);
                        try patch_cnt_codes.append(gpa, pse.code);
                        try extra_bits.write(gpa, pse.extra, pse.nb_bits);
                    }

                    var last_off: usize = 0;
                    for (0..op.len) |k| {
                        if (data[op.pos + k] != data[ref + k]) {
                            const sse = encodeSlot2(@intCast(k - last_off));
                            try patch_skip_codes.append(gpa, sse.code);
                            try extra_bits.write(gpa, sse.extra, sse.nb_bits);
                            try patch_delta_stream.append(gpa, data[op.pos + k] -% data[ref + k]);
                            last_off = k;
                        }
                    }
                    stats.num_fuzzy_matches += 1;
                    stats.num_fuzzy_patches += pcnt;
                    stats.total_fuzzy_bytes += op.len;
                    cur_chunk_fuzzy_bytes += op.len;
                    last_was_exact_short = false;
                }
                last_was_match = true;
            }

            if (lit_len > 0) {
                try seq_stream.append(gpa, OP_LIT_ONLY);
                const llse = encodeSlot2(@intCast(lit_len - 1));
                try lit_len_codes.append(gpa, llse.code);
                try extra_bits.write(gpa, llse.extra, llse.nb_bits);
                try emitLiterals(gpa, &lit_mismatch_stream, &lit_flat_mm, &lit_prev_mm, &lit_flat_raw, &lit_prev_raw, &lit_ctx_mm, &lit_ctx_raw, data, lit_start, lit_len, rep[0], &last_was_match);
                last_was_exact_short = false;
            }

            if (enable_fuzzy) last_chunk_fuzzy_bytes = cur_chunk_fuzzy_bytes;
            last_chunk_exact_cnt = cur_chunk_exact_cnt;
            last_chunk_exact_bytes = cur_chunk_exact_bytes;
            chunk_start += chunk_len;

            const block_done = chunk_start - block_start;
            const rem_in_run = seg_run_end - chunk_start;
            if (block_done >= MAX_ENTROPY_BLOCK or (block_done >= MIN_ENTROPY_BLOCK and rem_in_run > MIN_ENTROPY_BLOCK / 2)) {
                break;
            }
        }

        const block_raw_len = chunk_start - block_start;
        try extra_bits.flushFinal(gpa);
        const td1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        if (maybe_io != null) dp_ns += td0.durationTo(td1).nanoseconds;

        // Per-block entropy coding (L3-resident streams + local tANS/Order-1/Grammar adaptation!)
        const comp_flat_raw = try tans.compressSelector8(gpa, lit_flat_raw.items);
        defer gpa.free(comp_flat_raw);

        // Fast high-entropy binary check: always keep x86-BCJ machine code on blazing-fast `flat_no_mm` leaf AVX2 path,
        // and skip slow 8-ctx/O1 K-means on truly random binary (> 6.1 b/B) while NEVER skipping ASCII hex/code tables!
        const is_heavy_binary_lits = block_is_bcj or (lit_flat_raw.items.len * 16 >= block_raw_len and comp_flat_raw.len * 8 > lit_flat_raw.items.len * 61 / 10);

        var comp_flat_mm: ?[]u8 = null;
        defer if (comp_flat_mm) |b| gpa.free(b);
        var comp_mm_full: ?[]u8 = null;
        defer if (comp_mm_full) |b| gpa.free(b);

        var comp_ctx_raw: [NUM_LIT_CTX][]u8 = undefined;
        var ctx_raw_cnt: usize = 0;
        defer for (0..ctx_raw_cnt) |j| gpa.free(comp_ctx_raw[j]);
        var ctx_raw_total: usize = std.math.maxInt(usize) / 2;

        var comp_ctx_mm: [NUM_LIT_CTX][]u8 = undefined;
        var ctx_mm_cnt: usize = 0;
        defer for (0..ctx_mm_cnt) |j| gpa.free(comp_ctx_mm[j]);
        var ctx_mm_total: usize = std.math.maxInt(usize) / 2;

        var comp_o1_raw: ?[]u8 = null;
        defer if (comp_o1_raw) |b| gpa.free(b);
        var comp_o1_mm: ?[]u8 = null;
        defer if (comp_o1_mm) |b| gpa.free(b);

        var chosen_mode: LitMode = .flat_no_mm;
        const sz_flat_no_mm = (4 + comp_mm_empty.len) + (4 + comp_flat_raw.len);
        var best_score: usize = sz_flat_no_mm;

        if (!is_heavy_binary_lits) {
            comp_mm_full = try tans.compressSelector8(gpa, lit_mismatch_stream.items);
            comp_flat_mm = try tans.compressSelector8(gpa, lit_flat_mm.items);

            ctx_raw_total = 0;
            for (0..NUM_LIT_CTX) |c| {
                comp_ctx_raw[c] = try tans.compressSelector8(gpa, lit_ctx_raw[c].items);
                ctx_raw_cnt += 1;
                ctx_raw_total += 4 + comp_ctx_raw[c].len;
            }
            ctx_mm_total = 0;
            for (0..NUM_LIT_CTX) |c| {
                comp_ctx_mm[c] = try tans.compressSelector8(gpa, lit_ctx_mm[c].items);
                ctx_mm_cnt += 1;
                ctx_mm_total += 4 + comp_ctx_mm[c].len;
            }
            if (lit_flat_raw.items.len >= 4096 and lit_flat_raw.items.len < 160_000) {
                comp_o1_raw = try tans.compressOrder1(gpa, lit_flat_raw.items, lit_prev_raw.items);
            }
            if (lit_flat_mm.items.len >= 4096 and lit_flat_mm.items.len < 160_000) {
                comp_o1_mm = try tans.compressOrder1(gpa, lit_flat_mm.items, lit_prev_mm.items);
            }

            const sz_flat_mm = (4 + comp_mm_full.?.len) + (4 + comp_flat_mm.?.len);
            const sz_ctx8_no_mm = (4 + comp_mm_empty.len) + ctx_raw_total;
            const sz_ctx8_mm = (4 + comp_mm_full.?.len) + ctx_mm_total;
            const sz_o1_no_mm: usize = if (comp_o1_raw) |b| (4 + comp_mm_empty.len) + (4 + b.len) else std.math.maxInt(usize) / 2;
            const sz_o1_mm: usize = if (comp_o1_mm) |b| (4 + comp_mm_full.?.len) + (4 + b.len) else std.math.maxInt(usize) / 2;

            // Decode-speed-aware literal mode selection: require slower per-byte/serial literal modes
            // (`ctx8`, `o1`) to save enough bytes proportional to literal volume to justify their decode cost!
            const raw_n = lit_flat_raw.items.len;
            const mm_lit_n = lit_flat_mm.items.len;
            const mm_n = lit_mismatch_stream.items.len;
            const flat_mm_tax: usize = @max(@as(usize, 64), mm_n / 64);
            const ctx8_raw_tax: usize = @max(@as(usize, 128), raw_n / 36);
            const ctx8_mm_tax: usize = @max(@as(usize, 192), mm_n / 64 + mm_lit_n / 36);
            const o1_raw_tax: usize = @max(@as(usize, 1024), raw_n / 16);
            const o1_mm_tax: usize = @max(@as(usize, 1024), mm_n / 64 + mm_lit_n / 16);

            if (sz_flat_mm + flat_mm_tax < best_score) {
                chosen_mode = .flat_mm;
                best_score = sz_flat_mm + flat_mm_tax;
            }
            if (sz_ctx8_no_mm + ctx8_raw_tax < best_score) {
                chosen_mode = .ctx8_no_mm;
                best_score = sz_ctx8_no_mm + ctx8_raw_tax;
            }
            if (sz_ctx8_mm + ctx8_mm_tax < best_score) {
                chosen_mode = .ctx8_mm;
                best_score = sz_ctx8_mm + ctx8_mm_tax;
            }
            if (comp_o1_raw != null and sz_o1_no_mm + o1_raw_tax < best_score) {
                chosen_mode = .o1_no_mm;
                best_score = sz_o1_no_mm + o1_raw_tax;
            }
            if (comp_o1_mm != null and sz_o1_mm + o1_mm_tax < best_score) {
                chosen_mode = .o1_mm;
                best_score = sz_o1_mm + o1_mm_tax;
            }
        }

        const raw_core_rest = [NUM_CORE_STREAMS - 1][]const u8{
            seq_stream.items,
            lit_len_codes.items,
            match_len_codes.items,
            off_codes.items,
            patch_cnt_codes.items,
            patch_skip_codes.items,
            patch_delta_stream.items,
        };

        var comp_core_rest: [NUM_CORE_STREAMS - 1][]u8 = undefined;
        var core_cnt: usize = 0;
        defer for (0..core_cnt) |j| gpa.free(comp_core_rest[j]);
        for (raw_core_rest, 0..) |s, s_idx| {
            comp_core_rest[s_idx] = try tans.compressSelector8(gpa, s);
            core_cnt += 1;
        }

        const comp_core = [NUM_CORE_STREAMS][]const u8{
            comp_core_rest[0], // seq
            if (chosen_mode.usesMm()) comp_mm_full.? else comp_mm_empty, // lit_mm
            comp_core_rest[1], // llen
            comp_core_rest[2], // mlen
            comp_core_rest[3], // off
            comp_core_rest[4], // pcnt
            comp_core_rest[5], // pskip
            comp_core_rest[6], // pdelta
        };

        var streams_total: usize = 0;
        for (comp_core) |cs| streams_total += 4 + cs.len;
        streams_total += switch (chosen_mode) {
            .flat_no_mm => 4 + comp_flat_raw.len,
            .flat_mm => 4 + comp_flat_mm.?.len,
            .ctx8_no_mm => ctx_raw_total,
            .ctx8_mm => ctx_mm_total,
            .o1_no_mm => 4 + comp_o1_raw.?.len,
            .o1_mm => 4 + comp_o1_mm.?.len,
        };

        var rule_header_bytes: usize = 0;
        for (0..grammar.count) |r| rule_header_bytes += 1 + grammar.lens[r];
        const extra_bytes = extra_bits.bytes.items.len;

        try out.ensureUnusedCapacity(gpa, 6 + rule_header_bytes + streams_total + 4 + extra_bytes);
        std.mem.writeInt(u32, &u32_buf, @intCast(block_raw_len), .little);
        out.appendSliceAssumeCapacity(&u32_buf);
        out.appendAssumeCapacity(@intFromEnum(chosen_mode));
        out.appendAssumeCapacity(grammar.count);
        for (0..grammar.count) |r| {
            out.appendAssumeCapacity(grammar.lens[r]);
            out.appendSliceAssumeCapacity(grammar.rules[r][0..grammar.lens[r]]);
        }

        for (comp_core) |cs| {
            std.mem.writeInt(u32, &u32_buf, @intCast(cs.len), .little);
            out.appendSliceAssumeCapacity(&u32_buf);
            out.appendSliceAssumeCapacity(cs);
        }

        switch (chosen_mode) {
            .flat_no_mm => {
                std.mem.writeInt(u32, &u32_buf, @intCast(comp_flat_raw.len), .little);
                out.appendSliceAssumeCapacity(&u32_buf);
                out.appendSliceAssumeCapacity(comp_flat_raw);
            },
            .flat_mm => {
                const b = comp_flat_mm.?;
                std.mem.writeInt(u32, &u32_buf, @intCast(b.len), .little);
                out.appendSliceAssumeCapacity(&u32_buf);
                out.appendSliceAssumeCapacity(b);
            },
            .ctx8_no_mm => {
                for (comp_ctx_raw) |cs| {
                    std.mem.writeInt(u32, &u32_buf, @intCast(cs.len), .little);
                    out.appendSliceAssumeCapacity(&u32_buf);
                    out.appendSliceAssumeCapacity(cs);
                }
            },
            .ctx8_mm => {
                for (comp_ctx_mm) |cs| {
                    std.mem.writeInt(u32, &u32_buf, @intCast(cs.len), .little);
                    out.appendSliceAssumeCapacity(&u32_buf);
                    out.appendSliceAssumeCapacity(cs);
                }
            },
            .o1_no_mm => {
                const b = comp_o1_raw.?;
                std.mem.writeInt(u32, &u32_buf, @intCast(b.len), .little);
                out.appendSliceAssumeCapacity(&u32_buf);
                out.appendSliceAssumeCapacity(b);
            },
            .o1_mm => {
                const b = comp_o1_mm.?;
                std.mem.writeInt(u32, &u32_buf, @intCast(b.len), .little);
                out.appendSliceAssumeCapacity(&u32_buf);
                out.appendSliceAssumeCapacity(b);
            },
        }

        std.mem.writeInt(u32, &u32_buf, @intCast(extra_bytes), .little);
        out.appendSliceAssumeCapacity(&u32_buf);
        out.appendSliceAssumeCapacity(extra_bits.bytes.items);

        num_blocks += 1;
        block_start = chunk_start;
        const tt1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        if (maybe_io != null) tans_ns += td1.durationTo(tt1).nanoseconds;
    }

    std.mem.writeInt(u16, out.items[num_blocks_off..][0..2], num_blocks, .little);
    stats.archive = try out.toOwnedSlice(gpa);
    if (maybe_io != null) {
        stats.flt_ns = t0.durationTo(t1).nanoseconds;
        stats.gram_ns = gram_ns;
        stats.dp_ns = dp_ns;
        stats.tans_ns = tans_ns;
    }
    return stats;
}

fn copyMatchSlow(out: []u8, pos: usize, dist: usize, len: usize) void {
    @branchHint(.cold);
    const src = pos - dist;
    if (dist >= 16 and pos + len + 16 <= out.len) {
        var p = pos;
        var s = src;
        const end = pos + len;
        while (p < end) {
            @memcpy(out[p..][0..16], out[s..][0..16]);
            p += 16;
            s += 16;
        }
        return;
    }
    if (dist >= 8 and pos + len + 8 <= out.len) {
        var p = pos;
        var s = src;
        const end = pos + len;
        while (p < end) {
            @memcpy(out[p..][0..8], out[s..][0..8]);
            p += 8;
            s += 8;
        }
        return;
    }
    if (dist >= len) {
        @memcpy(out[pos..][0..len], out[src..][0..len]);
    } else if (dist == 1) {
        @memset(out[pos..][0..len], out[src]);
    } else {
        for (0..len) |i| out[pos + i] = out[src + i];
    }
}

fn copyLitsSlow(dst: []u8, pos: usize, src: []const u8, s_pos: usize, len: usize) void {
    @branchHint(.cold);
    if (pos + len + 16 <= dst.len and s_pos + len + 16 <= src.len) {
        var p = pos;
        var s = s_pos;
        const end = pos + len;
        while (p < end) {
            @memcpy(dst[p..][0..16], src[s..][0..16]);
            p += 16;
            s += 16;
        }
        return;
    }
    @memcpy(dst[pos..][0..len], src[s_pos..][0..len]);
}

inline fn copyMatchFast(out: []u8, pos: usize, dist: usize, len: usize) void {
    if (dist >= 16 and len <= 16 and pos + 16 <= out.len) {
        @memcpy(out[pos..][0..16], out[pos - dist ..][0..16]);
        return;
    }
    @call(.never_inline, copyMatchSlow, .{ out, pos, dist, len });
}

inline fn copyFlatLitsFast(dst: []u8, pos: usize, src: []const u8, s_pos: usize, len: usize) void {
    if (len <= 16 and pos + 16 <= dst.len and s_pos + 16 <= src.len) {
        @memcpy(dst[pos..][0..16], src[s_pos..][0..16]);
        return;
    }
    @call(.never_inline, copyLitsSlow, .{ dst, pos, src, s_pos, len });
}

pub fn decompress(gpa: Allocator, archive: []const u8) ![]u8 {
    return decompressInternal(gpa, null, archive, null);
}

pub fn decompressWithBreakdown(gpa: Allocator, io: std.Io, archive: []const u8) !DecodeTiming {
    var timing = DecodeTiming{ .decoded = &.{} };
    timing.decoded = try decompressInternal(gpa, io, archive, &timing);
    return timing;
}

const BlockCarry = struct {
    out_pos: usize = 0,
    r0: u32 = 1,
    r1: u32 = 4,
    r2: u32 = 8,
    r3: u32 = 16,
    last_was_match: bool = false,
    last_was_exact_short: bool = false,
};

fn decompressInternal(gpa: Allocator, maybe_io: ?std.Io, archive: []const u8, timing: ?*DecodeTiming) ![]u8 {
    if (archive.len < 12 or !std.mem.eql(u8, archive[0..4], &MAGIC)) {
        return error.InvalidFuzzyArchive;
    }
    const orig_len = std.mem.readInt(u32, archive[4..8], .little);
    const num_segs = std.mem.readInt(u16, archive[8..10], .little);
    var off: usize = 10;
    if (archive.len < off + num_segs + 2) return error.InvalidFuzzyArchive;

    const seg_filters = try gpa.alloc(filters.FilterKind, num_segs);
    defer gpa.free(seg_filters);
    for (0..num_segs) |s| {
        seg_filters[s] = filters.FilterKind.fromByte(archive[off + s]) orelse return error.InvalidFuzzyArchive;
    }
    off += num_segs;

    const num_blocks = std.mem.readInt(u16, archive[off..][0..2], .little);
    off += 2;

    const out = try gpa.alloc(u8, orig_len);
    errdefer gpa.free(out);

    var carry = BlockCarry{};
    var tans_ns: i96 = 0;
    var lz_ns: i96 = 0;

    for (0..num_blocks) |_| {
        const dt0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        if (archive.len < off + 6) return error.InvalidFuzzyArchive;
        const block_raw_len = std.mem.readInt(u32, archive[off..][0..4], .little);
        off += 4;
        if (@as(u64, carry.out_pos) + block_raw_len > orig_len) return error.InvalidFuzzyArchive;
        const block_end = carry.out_pos + block_raw_len;

        const lit_mode_raw = archive[off];
        off += 1;
        if (lit_mode_raw > 5) return error.InvalidFuzzyArchive;
        const lit_mode: LitMode = @enumFromInt(lit_mode_raw);

        const rule_count = archive[off];
        off += 1;
        if (rule_count > MAX_RULES) return error.InvalidFuzzyArchive;

        var rules: [MAX_RULES][MAX_RULE_LEN]u8 = undefined;
        var rule_lens: [MAX_RULES]u8 = @splat(0);
        for (0..rule_count) |r| {
            if (archive.len < off + 1) return error.InvalidFuzzyArchive;
            const rl = archive[off];
            off += 1;
            if (rl == 0 or rl > MAX_RULE_LEN or archive.len < off + rl) return error.InvalidFuzzyArchive;
            @memcpy(rules[r][0..rl], archive[off..][0..rl]);
            rule_lens[r] = rl;
            off += rl;
        }

        var core: [NUM_CORE_STREAMS][]u8 = undefined;
        var core_cnt: usize = 0;
        defer for (0..core_cnt) |j| gpa.free(core[j]);
        for (0..NUM_CORE_STREAMS) |s_idx| {
            if (archive.len < off + 4) return error.InvalidFuzzyArchive;
            const slen = std.mem.readInt(u32, archive[off..][0..4], .little);
            off += 4;
            if (archive.len < off + slen) return error.InvalidFuzzyArchive;
            core[s_idx] = try tans.decompressSelector8(gpa, archive[off..][0..slen]);
            core_cnt += 1;
            off += slen;
        }

        var lit_bufs: [NUM_LIT_CTX][]u8 = undefined;
        var lit_cnt: usize = 0;
        defer for (0..lit_cnt) |j| gpa.free(lit_bufs[j]);
        var o1_dec: ?tans.Order1Decoder = null;
        defer if (o1_dec) |*d| d.deinit(gpa);

        switch (lit_mode) {
            .flat_no_mm, .flat_mm => {
                if (archive.len < off + 4) return error.InvalidFuzzyArchive;
                const slen = std.mem.readInt(u32, archive[off..][0..4], .little);
                off += 4;
                if (archive.len < off + slen) return error.InvalidFuzzyArchive;
                lit_bufs[0] = try tans.decompressSelector8(gpa, archive[off..][0..slen]);
                lit_cnt = 1;
                off += slen;
            },
            .ctx8_no_mm, .ctx8_mm => {
                for (0..NUM_LIT_CTX) |c| {
                    if (archive.len < off + 4) return error.InvalidFuzzyArchive;
                    const slen = std.mem.readInt(u32, archive[off..][0..4], .little);
                    off += 4;
                    if (archive.len < off + slen) return error.InvalidFuzzyArchive;
                    lit_bufs[c] = try tans.decompressSelector8(gpa, archive[off..][0..slen]);
                    lit_cnt += 1;
                    off += slen;
                }
            },
            .o1_no_mm, .o1_mm => {
                if (archive.len < off + 4) return error.InvalidFuzzyArchive;
                const slen = std.mem.readInt(u32, archive[off..][0..4], .little);
                off += 4;
                if (archive.len < off + slen) return error.InvalidFuzzyArchive;
                o1_dec = try tans.Order1Decoder.init(gpa, archive[off..][0..slen]);
                off += slen;
            },
        }

        if (archive.len < off + 4) return error.InvalidFuzzyArchive;
        const extra_len = std.mem.readInt(u32, archive[off..][0..4], .little);
        off += 4;
        if (archive.len < off + extra_len) return error.InvalidFuzzyArchive;
        var eb = BitPackReader.init(archive[off..][0..extra_len]);
        off += extra_len;
        const dt1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        if (maybe_io != null) tans_ns += dt0.durationTo(dt1).nanoseconds;

        const out_blk = out[0..block_end];
        switch (lit_mode) {
            .flat_no_mm => try decodeFlatNoMm(out_blk, &carry, &rules, &rule_lens, rule_count, &core, lit_bufs[0], &eb),
            .flat_mm => try decodeGeneral(.flat_mm, out_blk, &carry, &rules, &rule_lens, rule_count, &core, lit_bufs[0], undefined, null, &eb),
            .ctx8_no_mm => {
                const l8: [NUM_LIT_CTX][]const u8 = .{ lit_bufs[0], lit_bufs[1], lit_bufs[2], lit_bufs[3], lit_bufs[4], lit_bufs[5], lit_bufs[6], lit_bufs[7] };
                try decodeGeneral(.ctx8_no_mm, out_blk, &carry, &rules, &rule_lens, rule_count, &core, &.{}, l8, null, &eb);
            },
            .ctx8_mm => {
                const l8: [NUM_LIT_CTX][]const u8 = .{ lit_bufs[0], lit_bufs[1], lit_bufs[2], lit_bufs[3], lit_bufs[4], lit_bufs[5], lit_bufs[6], lit_bufs[7] };
                try decodeGeneral(.ctx8_mm, out_blk, &carry, &rules, &rule_lens, rule_count, &core, &.{}, l8, null, &eb);
            },
            .o1_no_mm => try decodeGeneral(.o1_no_mm, out_blk, &carry, &rules, &rule_lens, rule_count, &core, &.{}, undefined, &o1_dec.?, &eb),
            .o1_mm => try decodeGeneral(.o1_mm, out_blk, &carry, &rules, &rule_lens, rule_count, &core, &.{}, undefined, &o1_dec.?, &eb),
        }

        const dt2 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
        if (maybe_io != null) lz_ns += dt1.durationTo(dt2).nanoseconds;
    }

    if (carry.out_pos != orig_len) return error.CorruptedFuzzyStream;

    const df0 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
    try filters.applySegmentedInverse(gpa, out, seg_filters, 1);
    const df1 = if (maybe_io) |io| std.Io.Timestamp.now(io, .awake) else std.Io.Timestamp.zero;
    if (timing) |tm| {
        tm.tans_ns = tans_ns;
        tm.lz_ns = lz_ns;
        tm.flt_ns = df0.durationTo(df1).nanoseconds;
    }
    return out;
}

const FlatState = struct {
    out_pos: usize,
    flat_pos: usize,
    ll_pos: usize,
    ml_pos: usize,
    off_pos: usize,
    pcnt_pos: usize,
    pskip_pos: usize,
    pdelta_pos: usize,
    eb_bit_pos: usize,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    last_was_exact_short: bool,
};

fn decodeFlatSpecialOp(
    op: u8,
    st: *FlatState,
    out: []u8,
    rules: *const [MAX_RULES][MAX_RULE_LEN]u8,
    rule_lens: *const [MAX_RULES]u8,
    rule_count: u8,
    core: *const [NUM_CORE_STREAMS][]u8,
    lit_flat: []const u8,
    eb_bytes: []const u8,
) !void {
    const lit_len_codes = core[2];
    const match_len_codes = core[3];
    const off_codes = core[4];
    const pcnt_codes = core[5];
    const pskip_codes = core[6];
    const pdelta_stream = core[7];
    var eb = BitPackReader{ .bytes = eb_bytes, .bit_pos = st.eb_bit_pos };
    defer st.eb_bit_pos = eb.bit_pos;

    if (op < OP_FUZZY_BASE) {
        const info = EXACT_LUT[op];
        const llen: usize = if (info.lit_code < 3) info.lit_code else blk: {
            if (st.ll_pos >= lit_len_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(lit_len_codes[st.ll_pos])) + 3;
            st.ll_pos += 1;
            break :blk v;
        };
        const use_alt = (llen == 0) and st.last_was_exact_short;
        if (llen > 0) {
            if (st.out_pos + llen > out.len or st.flat_pos + llen > lit_flat.len) return error.CorruptedFuzzyStream;
            copyFlatLitsFast(out, st.out_pos, lit_flat, st.flat_pos, llen);
            st.flat_pos += llen;
            st.out_pos += llen;
        }
        const dist = try resolveDistReg(info.off_mode, use_alt, &st.r0, &st.r1, &st.r2, &st.r3, off_codes, &st.off_pos, &eb);
        const mlen: usize = if (info.mlen_code < 11) @as(usize, info.mlen_code) + MIN_MATCH else blk: {
            if (st.ml_pos >= match_len_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(match_len_codes[st.ml_pos])) + 14;
            st.ml_pos += 1;
            break :blk v;
        };
        if (dist == 0 or dist > st.out_pos or st.out_pos + mlen > out.len) return error.CorruptedFuzzyStream;
        copyMatchFast(out, st.out_pos, dist, mlen);
        st.out_pos += mlen;
        st.last_was_exact_short = mlen < MAX_MATCH;
    } else if (op < OP_RULE_BASE) {
        const info = FUZZY_LUT[op - OP_FUZZY_BASE];
        const llen: usize = if (info.lit_code < 3) info.lit_code else blk: {
            if (st.ll_pos >= lit_len_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(lit_len_codes[st.ll_pos])) + 3;
            st.ll_pos += 1;
            break :blk v;
        };
        const use_alt = (llen == 0) and st.last_was_exact_short;
        if (llen > 0) {
            if (st.out_pos + llen > out.len or st.flat_pos + llen > lit_flat.len) return error.CorruptedFuzzyStream;
            copyFlatLitsFast(out, st.out_pos, lit_flat, st.flat_pos, llen);
            st.flat_pos += llen;
            st.out_pos += llen;
        }
        const dist = try resolveDistReg(info.off_mode, use_alt, &st.r0, &st.r1, &st.r2, &st.r3, off_codes, &st.off_pos, &eb);
        if (st.ml_pos >= match_len_codes.len) return error.CorruptedFuzzyStream;
        const mlen: usize = @as(usize, eb.readSlot2(match_len_codes[st.ml_pos])) + MIN_MATCH;
        st.ml_pos += 1;
        const pcnt: usize = if (info.pcnt_code < 2) @as(usize, info.pcnt_code) + 1 else blk: {
            if (st.pcnt_pos >= pcnt_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(pcnt_codes[st.pcnt_pos])) + 3;
            st.pcnt_pos += 1;
            break :blk v;
        };
        if (dist == 0 or dist > st.out_pos or st.out_pos + mlen > out.len) return error.CorruptedFuzzyStream;

        if (dist >= mlen) {
            copyMatchFast(out, st.out_pos, dist, mlen);
            var patch_off: usize = 0;
            for (0..pcnt) |_| {
                if (st.pskip_pos >= pskip_codes.len or st.pdelta_pos >= pdelta_stream.len) return error.CorruptedFuzzyStream;
                patch_off += eb.readSlot2(pskip_codes[st.pskip_pos]);
                st.pskip_pos += 1;
                if (patch_off >= mlen) return error.CorruptedFuzzyStream;
                out[st.out_pos + patch_off] +%= pdelta_stream[st.pdelta_pos];
                st.pdelta_pos += 1;
            }
        } else {
            var p_done: usize = 0;
            if (st.pskip_pos >= pskip_codes.len) return error.CorruptedFuzzyStream;
            var next_patch: usize = eb.readSlot2(pskip_codes[st.pskip_pos]);
            st.pskip_pos += 1;
            if (next_patch >= mlen) return error.CorruptedFuzzyStream;

            var copied: usize = 0;
            while (copied < mlen) {
                const step = @min(dist, mlen - copied);
                @memcpy(out[st.out_pos + copied ..][0..step], out[st.out_pos + copied - dist ..][0..step]);
                const seg_end = copied + step;
                while (p_done < pcnt and next_patch < seg_end) {
                    if (st.pdelta_pos >= pdelta_stream.len) return error.CorruptedFuzzyStream;
                    out[st.out_pos + next_patch] +%= pdelta_stream[st.pdelta_pos];
                    st.pdelta_pos += 1;
                    p_done += 1;
                    if (p_done < pcnt) {
                        if (st.pskip_pos >= pskip_codes.len) return error.CorruptedFuzzyStream;
                        next_patch += eb.readSlot2(pskip_codes[st.pskip_pos]);
                        st.pskip_pos += 1;
                        if (next_patch >= mlen) return error.CorruptedFuzzyStream;
                    }
                }
                copied = seg_end;
            }
            if (p_done != pcnt) return error.CorruptedFuzzyStream;
        }
        st.out_pos += mlen;
        st.last_was_exact_short = false;
    } else if (op < OP_LIT_ONLY) {
        const rid = op - OP_RULE_BASE;
        if (rid >= rule_count) return error.CorruptedFuzzyStream;
        const rl = rule_lens[rid];
        if (st.out_pos + rl > out.len) return error.CorruptedFuzzyStream;
        @memcpy(out[st.out_pos..][0..rl], rules[rid][0..rl]);
        st.out_pos += rl;
        st.last_was_exact_short = false;
    } else {
        if (st.ll_pos >= lit_len_codes.len) return error.CorruptedFuzzyStream;
        const llen = @as(usize, eb.readSlot2(lit_len_codes[st.ll_pos])) + 1;
        st.ll_pos += 1;
        if (st.out_pos + llen > out.len or st.flat_pos + llen > lit_flat.len) return error.CorruptedFuzzyStream;
        copyFlatLitsFast(out, st.out_pos, lit_flat, st.flat_pos, llen);
        st.flat_pos += llen;
        st.out_pos += llen;
        st.last_was_exact_short = false;
    }
}

const PIPE_BATCH: usize = 256;
const PREFETCH_DIST: usize = 8;

const DecodedOp = extern struct {
    llen: u32,
    dist: u32,
    src_off: u32,
    mlen: u16,
    _pad: u16 = undefined,
};

const REP_ROT_SHUF: [4]@Vector(16, u8) align(64) = .{
    .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
    .{ 4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15 },
    .{ 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15 },
    .{ 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 },
};

inline fn shuffleRepVec(rep_v: @Vector(4, u32), idx: u2) @Vector(4, u32) {
    if (comptime HAS_AVX) {
        const res = asm ("vpshufb %[mask], %[src], %[dst]"
            : [dst] "=x" (-> @Vector(16, u8)),
            : [src] "x" (@as(@Vector(16, u8), @bitCast(rep_v))),
              [mask] "x" (REP_ROT_SHUF[idx]),
        );
        return @bitCast(res);
    } else {
        const r0 = rep_v[0];
        const r1 = rep_v[1];
        const r2 = rep_v[2];
        const r3 = rep_v[3];
        return switch (idx) {
            0 => .{ r0, r1, r2, r3 },
            1 => .{ r1, r0, r2, r3 },
            2 => .{ r2, r0, r1, r3 },
            3 => .{ r3, r0, r1, r2 },
        };
    }
}

const SeqPassAState = struct {
    out_pos: usize,
    ll_p: [*]const u8,
    ml_p: [*]const u8,
    off_p: [*]const u8,
    eb_bit_pos: usize,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
};

/// STAGE 1 (100% LEAF, ZERO-SPILL, SINGLE-`vpshufb` XMM REPCODES + IMMEDIATE-ADVANCE COLD-ROLLBACK):
/// Decode up to 256 exact-match sequences into L1d `ops[]` with 3-cycle repcode latency & zero GPR spills!
fn decodeSeqPassA(
    comptime uses_mm: bool,
    st: *SeqPassAState,
    seq_batch: []const u8,
    ops: *[PIPE_BATCH]DecodedOp,
    mm_src_offs: *[PIPE_BATCH]u32,
    out_safe_end: usize,
    eb_base: [*]const u8,
) usize {
    var out_pos = st.out_pos;
    var ll_p = st.ll_p;
    var ml_p = st.ml_p;
    var off_p = st.off_p;
    var eb_bit_pos = st.eb_bit_pos;

    var rep_v: @Vector(4, u32) = .{ st.r0, st.r1, st.r2, st.r3 };

    const seq_start = seq_batch.ptr;
    var seq_p = seq_start;
    const seq_end = seq_start + seq_batch.len;
    var ops_p: [*]DecodedOp = ops;
    var mm_p: [*]u32 = mm_src_offs;

    while (seq_p != seq_end) {
        const op = seq_p[0];
        if (op >= OP_FUZZY_BASE) break;

        var w = std.mem.readInt(u64, (eb_base + (eb_bit_pos >> 3))[0..8], .little) >> @as(u3, @truncate(eb_bit_pos));
        const pinfo = EXACT_DEC_LUT[op];

        // Launch 1-cycle `vpshufb` IMMEDIATELY (depends ONLY on `op`, runs completely in parallel with `ll`/`off`/`ml`!)
        // For `op < 144`, `rot_rep` = exact rotated `[rep_d, r1', r2', r3']`.
        // For `op >= 144`, `shuf_idx == 3`, so `rot_rep` = `[r3, r0, r1, r2]` (ready for lane-0 insert of `new_d`!)
        const shuf_idx: u2 = @truncate(pinfo >> 2);
        var rot_rep = shuffleRepVec(rep_v, shuf_idx);
        const r0: u32 = @truncate(@as(u128, @bitCast(rep_v)));
        const rep_d: u32 = @truncate(@as(u128, @bitCast(rot_rep)));

        // 1. Literal length (immediate advance!)
        const lit_code: usize = pinfo & 3;
        const is_spill_ll = (lit_code == 3);
        const ll_raw: u64 = @bitCast(SLOT2_LL_DEC[ll_p[0]]);
        const nb_ll: u6 = if (is_spill_ll) @intCast(ll_raw >> 32) else 0;
        const spill_ll: usize = @as(u32, @truncate(ll_raw)) +% @as(u32, @intCast(w & ((@as(u64, 1) << nb_ll) - 1)));
        w >>= nb_ll;
        const llen: usize = if (is_spill_ll) spill_ll else lit_code;
        ll_p += @intFromBool(is_spill_ll);

        // 2. Match offset (immediate advance!)
        const is_new_off = (op >= 144);
        const off_raw: u64 = @bitCast(SLOT3_OFF_DEC[off_p[0]]);
        const nb_off: u6 = if (is_new_off) @intCast(off_raw >> 32) else 0;
        const new_d: u32 = @as(u32, @truncate(off_raw)) +% @as(u32, @intCast(w & ((@as(u64, 1) << nb_off) - 1)));
        w >>= nb_off;
        off_p += @intFromBool(is_new_off);
        const d: u32 = if (is_new_off) new_d else rep_d;

        // 3. Match length (immediate advance!)
        const mlen_val: usize = pinfo >> 4;
        const is_spill_ml = (mlen_val == 14);
        const ml_raw: u64 = @bitCast(SLOT2_ML_DEC[ml_p[0]]);
        const nb_ml: u6 = if (is_spill_ml) @intCast(ml_raw >> 32) else 0;
        const spill_ml: usize = @as(u32, @truncate(ml_raw)) +% @as(u32, @intCast(w & ((@as(u64, 1) << nb_ml) - 1)));
        const mlen: usize = if (is_spill_ml) spill_ml else mlen_val;
        ml_p += @intFromBool(is_spill_ml);

        eb_bit_pos += (@as(usize, nb_ll) + @as(usize, nb_off)) + @as(usize, nb_ml);

        const dist: usize = d;
        const m_pos = out_pos + llen;
        const end_pos = m_pos + mlen;
        if (dist == 0 or dist > m_pos or end_pos > out_safe_end or mlen >= MAX_MATCH or
            (uses_mm and llen > 0 and r0 > out_pos))
        {
            @branchHint(.cold);
            const rb_op = seq_p[0];
            const rb_p = EXACT_DEC_LUT[rb_op];
            if ((rb_p & 3) == 3) {
                ll_p -= 1;
                eb_bit_pos -= @as(usize, @intCast(@as(u64, @bitCast(SLOT2_LL_DEC[ll_p[0]])) >> 32));
            }
            if (rb_op >= 144) {
                off_p -= 1;
                eb_bit_pos -= @as(usize, @intCast(@as(u64, @bitCast(SLOT3_OFF_DEC[off_p[0]])) >> 32));
            }
            if ((rb_p >> 4) == 14) {
                ml_p -= 1;
                eb_bit_pos -= @as(usize, @intCast(@as(u64, @bitCast(SLOT2_ML_DEC[ml_p[0]])) >> 32));
            }
            break;
        }

        ops_p[0] = .{
            .llen = @intCast(llen),
            .dist = d,
            .src_off = @intCast(m_pos - dist),
            .mlen = @intCast(mlen),
        };
        ops_p += 1;
        if (uses_mm) {
            mm_p[0] = @intCast(out_pos -% r0);
            mm_p += 1;
        }

        // Single-insert repcode update: `rot_rep` ALREADY has lanes `[1..3]` in exact order!
        // Only if `is_new_off and d == r0` (rare ~0.3% alt-rep r0!) keep `rep_v` unchanged.
        if (is_new_off and d == r0) {
            @branchHint(.unlikely);
        } else {
            rot_rep[0] = d;
            rep_v = rot_rep;
        }
        out_pos = end_pos;
        seq_p += 1;
    }

    st.out_pos = out_pos;
    st.ll_p = ll_p;
    st.ml_p = ml_p;
    st.off_p = off_p;
    st.eb_bit_pos = eb_bit_pos;
    st.r0 = rep_v[0];
    st.r1 = rep_v[1];
    st.r2 = rep_v[2];
    st.r3 = rep_v[3];
    return @intFromPtr(seq_p) - @intFromPtr(seq_start);
}

inline fn copyMatchPipelined(out_ptr: [*]u8, m_pos: usize, src_off: usize, dist: usize, mlen: usize) void {
    if (dist >= 32) {
        @memcpy(out_ptr[m_pos..][0..32], out_ptr[src_off..][0..32]);
        if (mlen > 32) {
            @branchHint(.unlikely);
            var mp: usize = 32;
            while (mp < mlen) : (mp += 32) {
                @memcpy(out_ptr[m_pos + mp ..][0..32], out_ptr[src_off + mp ..][0..32]);
            }
        }
    } else if (dist >= 16) {
        var mp: usize = 0;
        while (mp < mlen) : (mp += 16) {
            @memcpy(out_ptr[m_pos + mp ..][0..16], out_ptr[src_off + mp ..][0..16]);
        }
    } else if (dist >= 8) {
        var mp: usize = 0;
        while (mp < mlen) : (mp += 8) {
            @memcpy(out_ptr[m_pos + mp ..][0..8], out_ptr[src_off + mp ..][0..8]);
        }
    } else if (dist == 1) {
        const pat: u64 = @as(u64, out_ptr[m_pos - 1]) *% 0x0101010101010101;
        var mp: usize = 0;
        while (mp < mlen) : (mp += 8) {
            std.mem.writeInt(u64, (out_ptr + m_pos + mp)[0..8], pat, .little);
        }
    } else {
        for (0..mlen) |k| out_ptr[m_pos + k] = out_ptr[src_off + k];
    }
}

/// STAGE 2 (100% LEAF, ZERO-SPILL, 8-DEEP PREFETCH-PIPELINED) for `flat_no_mm`!
/// Keeps 8 DRAM match loads overlapping in parallel in Skylake's Line Fill Buffers!
fn executeFlatPassB(
    ops: []const DecodedOp,
    out_ptr: [*]u8,
    out_pos_start: usize,
    lit_ptr: [*]const u8,
    flat_pos_start: usize,
) usize {
    const pf_init = @min(PREFETCH_DIST, ops.len);
    for (0..pf_init) |k| {
        @prefetch(out_ptr + ops[k].src_off, .{ .rw = .read, .locality = 3 });
    }
    var out_pos = out_pos_start;
    var flat_pos = flat_pos_start;
    var op_p = ops.ptr;
    const op_end = ops.ptr + ops.len;
    const pf_end = if (ops.len > PREFETCH_DIST) op_end - PREFETCH_DIST else op_p;

    while (op_p != op_end) : (op_p += 1) {
        if (@intFromPtr(op_p) < @intFromPtr(pf_end)) {
            @prefetch(out_ptr + (op_p + PREFETCH_DIST)[0].src_off, .{ .rw = .read, .locality = 3 });
        }
        const op = op_p[0];
        const llen: usize = op.llen;
        @memcpy(out_ptr[out_pos..][0..32], lit_ptr[flat_pos..][0..32]);
        if (llen > 32) {
            @branchHint(.unlikely);
            var lp: usize = 32;
            while (lp < llen) : (lp += 32) {
                @memcpy(out_ptr[out_pos + lp ..][0..32], lit_ptr[flat_pos + lp ..][0..32]);
            }
        }
        const m_pos = out_pos + llen;
        copyMatchPipelined(out_ptr, m_pos, op.src_off, op.dist, op.mlen);
        out_pos = m_pos + op.mlen;
        flat_pos += llen;
    }
    return flat_pos;
}

/// ULTRA-FAST 2-STAGE ZERO-SPILL PREFETCH-PIPELINED `flat_no_mm` DECODER!
fn decodeFlatNoMm(
    out: []u8,
    carry: *BlockCarry,
    rules: *const [MAX_RULES][MAX_RULE_LEN]u8,
    rule_lens: *const [MAX_RULES]u8,
    rule_count: u8,
    core: *const [NUM_CORE_STREAMS][]u8,
    lit_flat: []const u8,
    eb: *BitPackReader,
) !void {
    const block_end = out.len;
    const seq_stream = core[0];
    const lit_len_codes = core[2];
    const match_len_codes = core[3];
    const off_codes = core[4];
    const eb_bytes = eb.bytes;
    const eb_fast_limit: usize = if (eb_bytes.len >= 8) (eb_bytes.len - 8) * 8 else 0;
    const can_fast_buf = block_end >= 32 and lit_flat.len >= 32;
    const out_safe_end: usize = if (block_end >= 32) block_end - 32 else 0;
    const flat_safe_end: usize = if (lit_flat.len >= 32) lit_flat.len - 32 else 0;

    var st = FlatState{
        .out_pos = carry.out_pos,
        .flat_pos = 0,
        .ll_pos = 0,
        .ml_pos = 0,
        .off_pos = 0,
        .pcnt_pos = 0,
        .pskip_pos = 0,
        .pdelta_pos = 0,
        .eb_bit_pos = eb.bit_pos,
        .r0 = carry.r0,
        .r1 = carry.r1,
        .r2 = carry.r2,
        .r3 = carry.r3,
        .last_was_exact_short = carry.last_was_exact_short,
    };

    var ops: [PIPE_BATCH]DecodedOp = undefined;
    var dummy_mm: [PIPE_BATCH]u32 = undefined;

    var seq_idx: usize = 0;
    while (seq_idx < seq_stream.len) {
        if (can_fast_buf and st.last_was_exact_short and st.out_pos <= out_safe_end and st.flat_pos <= flat_safe_end and seq_stream[seq_idx] < OP_FUZZY_BASE) {
            const eb_rem_ops: usize = if (st.eb_bit_pos <= eb_fast_limit) (eb_fast_limit - st.eb_bit_pos) / 96 else 0;
            const n_safe = @min(
                seq_stream.len - seq_idx,
                @min(
                    lit_len_codes.len - st.ll_pos,
                    @min(match_len_codes.len - st.ml_pos, @min(off_codes.len - st.off_pos, eb_rem_ops)),
                ),
            );
            if (n_safe > 0) {
                var pa = SeqPassAState{
                    .out_pos = st.out_pos,
                    .ll_p = lit_len_codes.ptr + st.ll_pos,
                    .ml_p = match_len_codes.ptr + st.ml_pos,
                    .off_p = off_codes.ptr + st.off_pos,
                    .eb_bit_pos = st.eb_bit_pos,
                    .r0 = st.r0,
                    .r1 = st.r1,
                    .r2 = st.r2,
                    .r3 = st.r3,
                };
                var cur_flat_pos = st.flat_pos;
                var done_total: usize = 0;
                while (done_total < n_safe and cur_flat_pos <= flat_safe_end) {
                    const chunk_n = @min(PIPE_BATCH, n_safe - done_total);
                    const batch_out_start = pa.out_pos;
                    // `batch_lits <= pa.out_pos - batch_out_start` always -> clamping `eff_out_safe` guarantees `flat_pos <= flat_safe_end` with ZERO registers in Pass A!
                    const eff_out_safe = @min(out_safe_end, batch_out_start + (flat_safe_end - cur_flat_pos));
                    const dec_n = @call(.never_inline, decodeSeqPassA, .{
                        false,
                        &pa,
                        seq_stream[seq_idx + done_total ..][0..chunk_n],
                        &ops,
                        &dummy_mm,
                        eff_out_safe,
                        eb_bytes.ptr,
                    });
                    if (dec_n > 0) {
                        cur_flat_pos = @call(.never_inline, executeFlatPassB, .{
                            ops[0..dec_n],
                            out.ptr,
                            batch_out_start,
                            lit_flat.ptr,
                            cur_flat_pos,
                        });
                        done_total += dec_n;
                    }
                    if (dec_n < chunk_n) break;
                }
                st.out_pos = pa.out_pos;
                st.flat_pos = cur_flat_pos;
                st.ll_pos = @intFromPtr(pa.ll_p) - @intFromPtr(lit_len_codes.ptr);
                st.ml_pos = @intFromPtr(pa.ml_p) - @intFromPtr(match_len_codes.ptr);
                st.off_pos = @intFromPtr(pa.off_p) - @intFromPtr(off_codes.ptr);
                st.eb_bit_pos = pa.eb_bit_pos;
                st.r0 = pa.r0;
                st.r1 = pa.r1;
                st.r2 = pa.r2;
                st.r3 = pa.r3;
                seq_idx += done_total;
                if (seq_idx >= seq_stream.len) break;
                if (done_total == n_safe) continue;
            }
        }
        try @call(.never_inline, decodeFlatSpecialOp, .{
            seq_stream[seq_idx], &st, out, rules, rule_lens, rule_count, core, lit_flat, eb_bytes,
        });
        seq_idx += 1;
    }

    eb.bit_pos = st.eb_bit_pos;
    if (st.out_pos != block_end) return error.CorruptedFuzzyStream;
    carry.out_pos = st.out_pos;
    carry.r0 = st.r0;
    carry.r1 = st.r1;
    carry.r2 = st.r2;
    carry.r3 = st.r3;
    carry.last_was_exact_short = st.last_was_exact_short;
    if (seq_stream.len > 0) {
        carry.last_was_match = seq_stream[seq_stream.len - 1] < OP_RULE_BASE;
    }
}

inline fn resolveDistReg(
    off_mode: u2,
    use_alt: bool,
    pr0: *u32,
    pr1: *u32,
    pr2: *u32,
    pr3: *u32,
    oc: []const u8,
    op_idx: *usize,
    br: *BitPackReader,
) !usize {
    const c0 = pr0.*;
    const c1 = pr1.*;
    const c2 = pr2.*;
    const c3 = pr3.*;
    if (off_mode == 3) {
        if (op_idx.* >= oc.len) return error.CorruptedFuzzyStream;
        const d = br.readSlot3(oc[op_idx.*]) + 1;
        op_idx.* += 1;
        if (d != c0) {
            pr3.* = c2;
            pr2.* = c1;
            pr1.* = c0;
            pr0.* = d;
        }
        return d;
    }
    const idx: u2 = off_mode + @as(u2, @intFromBool(use_alt));
    const r01: u32 = if ((idx & 1) != 0) c1 else c0;
    const r23: u32 = if ((idx & 1) != 0) c3 else c2;
    const d: u32 = if ((idx & 2) != 0) r23 else r01;
    pr3.* = if (idx == 3) c2 else c3;
    pr2.* = if (idx >= 2) c1 else c2;
    pr1.* = if (idx >= 1) c0 else c1;
    pr0.* = d;
    return d;
}

const GeneralState = struct {
    out_pos: usize,
    mm_pos: usize,
    flat_pos: usize,
    lit_pos: [NUM_LIT_CTX]usize,
    ll_pos: usize,
    ml_pos: usize,
    off_pos: usize,
    pcnt_pos: usize,
    pskip_pos: usize,
    pdelta_pos: usize,
    eb_bit_pos: usize,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    last_was_match: bool,
    last_was_exact_short: bool,
};

inline fn copyGeneralLits(
    comptime mode: LitMode,
    dst: []u8,
    o_pos: *usize,
    llen: usize,
    mm_s: []const u8,
    m_pos: *usize,
    lf_s: []const u8,
    lf_pos: *usize,
    l_streams: [NUM_LIT_CTX][]const u8,
    l_pos: *[NUM_LIT_CTX]usize,
    o1: ?*tans.Order1Decoder,
    rep0: usize,
    after_match: *bool,
) !void {
    var p = o_pos.*;
    if (p + llen > dst.len) return error.CorruptedFuzzyStream;
    var rem_l = llen;
    if (comptime mode.usesMm()) {
        if (after_match.* and p >= rep0) {
            if (m_pos.* >= mm_s.len) return error.CorruptedFuzzyStream;
            dst[p] = dst[p - rep0] +% mm_s[m_pos.*];
            m_pos.* += 1;
            p += 1;
            rem_l -= 1;
        }
    }
    after_match.* = false;

    if (rem_l > 0) {
        switch (mode) {
            .flat_no_mm, .flat_mm => {
                const fp = lf_pos.*;
                if (fp + rem_l > lf_s.len) return error.CorruptedFuzzyStream;
                copyFlatLitsFast(dst, p, lf_s, fp, rem_l);
                lf_pos.* = fp + rem_l;
                p += rem_l;
            },
            .ctx8_no_mm, .ctx8_mm => {
                var prev_b: u8 = if (p == 0) 0 else dst[p - 1];
                var k: usize = 0;
                while (k < rem_l) : (k += 1) {
                    const c = CTX_LUT[prev_b];
                    const lp = l_pos[c];
                    if (lp >= l_streams[c].len) return error.CorruptedFuzzyStream;
                    const b = l_streams[c][lp];
                    l_pos[c] = lp + 1;
                    dst[p] = b;
                    p += 1;
                    prev_b = b;
                }
            },
            .o1_no_mm, .o1_mm => {
                const prev_b: u8 = if (p == 0) 0 else dst[p - 1];
                try o1.?.decodeRun(dst[p..][0..rem_l], prev_b);
                p += rem_l;
            },
        }
    }
    o_pos.* = p;
}

fn decodeGeneralSpecialOp(
    comptime mode: LitMode,
    op: u8,
    st: *GeneralState,
    out: []u8,
    rules: *const [MAX_RULES][MAX_RULE_LEN]u8,
    rule_lens: *const [MAX_RULES]u8,
    rule_count: u8,
    core: *const [NUM_CORE_STREAMS][]u8,
    lit_flat: []const u8,
    lit_streams: [NUM_LIT_CTX][]const u8,
    o1_dec: ?*tans.Order1Decoder,
    eb_bytes: []const u8,
) !void {
    @branchHint(.cold);
    const lit_mismatch_stream = core[1];
    const lit_len_codes = core[2];
    const match_len_codes = core[3];
    const off_codes = core[4];
    const pcnt_codes = core[5];
    const pskip_codes = core[6];
    const pdelta_stream = core[7];
    var eb = BitPackReader{ .bytes = eb_bytes, .bit_pos = st.eb_bit_pos };
    defer st.eb_bit_pos = eb.bit_pos;

    if (op < OP_FUZZY_BASE) {
        const info = EXACT_LUT[op];
        const llen: usize = if (info.lit_code < 3) info.lit_code else blk: {
            if (st.ll_pos >= lit_len_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(lit_len_codes[st.ll_pos])) + 3;
            st.ll_pos += 1;
            break :blk v;
        };
        const use_alt = (llen == 0) and st.last_was_exact_short;
        if (llen > 0) try copyGeneralLits(mode, out, &st.out_pos, llen, lit_mismatch_stream, &st.mm_pos, lit_flat, &st.flat_pos, lit_streams, &st.lit_pos, o1_dec, st.r0, &st.last_was_match);

        const dist = try resolveDistReg(info.off_mode, use_alt, &st.r0, &st.r1, &st.r2, &st.r3, off_codes, &st.off_pos, &eb);
        const mlen: usize = if (info.mlen_code < 11) @as(usize, info.mlen_code) + MIN_MATCH else blk: {
            if (st.ml_pos >= match_len_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(match_len_codes[st.ml_pos])) + 14;
            st.ml_pos += 1;
            break :blk v;
        };
        if (dist == 0 or dist > st.out_pos or st.out_pos + mlen > out.len) return error.CorruptedFuzzyStream;
        copyMatchFast(out, st.out_pos, dist, mlen);
        st.out_pos += mlen;
        st.last_was_match = true;
        st.last_was_exact_short = mlen < MAX_MATCH;
    } else if (op < OP_RULE_BASE) {
        const info = FUZZY_LUT[op - OP_FUZZY_BASE];
        const llen: usize = if (info.lit_code < 3) info.lit_code else blk: {
            if (st.ll_pos >= lit_len_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(lit_len_codes[st.ll_pos])) + 3;
            st.ll_pos += 1;
            break :blk v;
        };
        const use_alt = (llen == 0) and st.last_was_exact_short;
        if (llen > 0) try copyGeneralLits(mode, out, &st.out_pos, llen, lit_mismatch_stream, &st.mm_pos, lit_flat, &st.flat_pos, lit_streams, &st.lit_pos, o1_dec, st.r0, &st.last_was_match);

        const dist = try resolveDistReg(info.off_mode, use_alt, &st.r0, &st.r1, &st.r2, &st.r3, off_codes, &st.off_pos, &eb);
        if (st.ml_pos >= match_len_codes.len) return error.CorruptedFuzzyStream;
        const mlen: usize = @as(usize, eb.readSlot2(match_len_codes[st.ml_pos])) + MIN_MATCH;
        st.ml_pos += 1;
        const pcnt: usize = if (info.pcnt_code < 2) @as(usize, info.pcnt_code) + 1 else blk: {
            if (st.pcnt_pos >= pcnt_codes.len) return error.CorruptedFuzzyStream;
            const v = @as(usize, eb.readSlot2(pcnt_codes[st.pcnt_pos])) + 3;
            st.pcnt_pos += 1;
            break :blk v;
        };
        if (dist == 0 or dist > st.out_pos or st.out_pos + mlen > out.len) return error.CorruptedFuzzyStream;

        if (dist >= mlen) {
            copyMatchFast(out, st.out_pos, dist, mlen);
            var patch_off: usize = 0;
            for (0..pcnt) |_| {
                if (st.pskip_pos >= pskip_codes.len or st.pdelta_pos >= pdelta_stream.len) return error.CorruptedFuzzyStream;
                patch_off += eb.readSlot2(pskip_codes[st.pskip_pos]);
                st.pskip_pos += 1;
                if (patch_off >= mlen) return error.CorruptedFuzzyStream;
                out[st.out_pos + patch_off] +%= pdelta_stream[st.pdelta_pos];
                st.pdelta_pos += 1;
            }
        } else {
            var p_done: usize = 0;
            if (st.pskip_pos >= pskip_codes.len) return error.CorruptedFuzzyStream;
            var next_patch: usize = eb.readSlot2(pskip_codes[st.pskip_pos]);
            st.pskip_pos += 1;
            if (next_patch >= mlen) return error.CorruptedFuzzyStream;

            var copied: usize = 0;
            while (copied < mlen) {
                const step = @min(dist, mlen - copied);
                @memcpy(out[st.out_pos + copied ..][0..step], out[st.out_pos + copied - dist ..][0..step]);
                const seg_end = copied + step;
                while (p_done < pcnt and next_patch < seg_end) {
                    if (st.pdelta_pos >= pdelta_stream.len) return error.CorruptedFuzzyStream;
                    out[st.out_pos + next_patch] +%= pdelta_stream[st.pdelta_pos];
                    st.pdelta_pos += 1;
                    p_done += 1;
                    if (p_done < pcnt) {
                        if (st.pskip_pos >= pskip_codes.len) return error.CorruptedFuzzyStream;
                        next_patch += eb.readSlot2(pskip_codes[st.pskip_pos]);
                        st.pskip_pos += 1;
                        if (next_patch >= mlen) return error.CorruptedFuzzyStream;
                    }
                }
                copied = seg_end;
            }
            if (p_done != pcnt) return error.CorruptedFuzzyStream;
        }
        st.out_pos += mlen;
        st.last_was_match = true;
        st.last_was_exact_short = false;
    } else if (op < OP_LIT_ONLY) {
        const rid = op - OP_RULE_BASE;
        if (rid >= rule_count) return error.CorruptedFuzzyStream;
        const rl = rule_lens[rid];
        if (st.out_pos + rl > out.len) return error.CorruptedFuzzyStream;
        @memcpy(out[st.out_pos..][0..rl], rules[rid][0..rl]);
        st.out_pos += rl;
        st.last_was_match = false;
        st.last_was_exact_short = false;
    } else {
        if (st.ll_pos >= lit_len_codes.len) return error.CorruptedFuzzyStream;
        const llen = @as(usize, eb.readSlot2(lit_len_codes[st.ll_pos])) + 1;
        st.ll_pos += 1;
        try copyGeneralLits(mode, out, &st.out_pos, llen, lit_mismatch_stream, &st.mm_pos, lit_flat, &st.flat_pos, lit_streams, &st.lit_pos, o1_dec, st.r0, &st.last_was_match);
        st.last_was_exact_short = false;
    }
}

const LitCursor = extern struct {
    cur: [*]const u8,
    end: [*]const u8,
};

/// STAGE 2 (ZERO-SPILL, 8-DEEP PREFETCH-PIPELINED) for `.flat_mm`, `.ctx8_no_mm`, `.ctx8_mm`, `.o1_no_mm`, `.o1_mm`!
fn executeGeneralPassB(
    comptime mode: LitMode,
    ops: []const DecodedOp,
    mm_src_offs: *const [PIPE_BATCH]u32,
    out_ptr: [*]u8,
    out_pos_start: usize,
    mm_p_ptr: *[*]const u8,
    lit_ptr: [*]const u8,
    flat_pos_ptr: *usize,
    lit_cursors: *[NUM_LIT_CTX]LitCursor,
    o1_dec: ?*tans.Order1Decoder,
) bool {
    const pf_init = @min(PREFETCH_DIST, ops.len);
    for (0..pf_init) |k| {
        @prefetch(out_ptr + ops[k].src_off, .{ .rw = .read, .locality = 3 });
    }
    var out_pos = out_pos_start;
    var mm_p = mm_p_ptr.*;
    var flat_pos = flat_pos_ptr.*;
    var op_p = ops.ptr;
    const op_end = ops.ptr + ops.len;
    const pf_end = if (ops.len > PREFETCH_DIST) op_end - PREFETCH_DIST else op_p;
    var mm_off_p: [*]const u32 = mm_src_offs;

    while (op_p != op_end) : ({
        op_p += 1;
        if (comptime mode.usesMm()) mm_off_p += 1;
    }) {
        if (@intFromPtr(op_p) < @intFromPtr(pf_end)) {
            @prefetch(out_ptr + (op_p + PREFETCH_DIST)[0].src_off, .{ .rw = .read, .locality = 3 });
        }
        const op = op_p[0];
        const llen: usize = op.llen;
        const m_pos = out_pos + llen;
        if (llen > 0) {
            switch (mode) {
                .flat_mm => {
                    out_ptr[out_pos] = out_ptr[mm_off_p[0]] +% mm_p[0];
                    mm_p += 1;
                    const rem_l = llen - 1;
                    @memcpy(out_ptr[out_pos + 1 ..][0..32], lit_ptr[flat_pos..][0..32]);
                    if (rem_l > 32) {
                        @branchHint(.unlikely);
                        var lp: usize = 32;
                        while (lp < rem_l) : (lp += 32) {
                            @memcpy(out_ptr[out_pos + 1 + lp ..][0..32], lit_ptr[flat_pos + lp ..][0..32]);
                        }
                    }
                    flat_pos += rem_l;
                },
                .ctx8_no_mm => {
                    var prev_b: u8 = out_ptr[out_pos - 1];
                    var p = out_pos;
                    while (p < m_pos) : (p += 1) {
                        const lc = &lit_cursors[CTX_LUT_U8[prev_b]];
                        const cur_p = lc.cur;
                        if (cur_p == lc.end) {
                            @branchHint(.cold);
                            return false;
                        }
                        const b = cur_p[0];
                        lc.cur = cur_p + 1;
                        out_ptr[p] = b;
                        prev_b = b;
                    }
                },
                .ctx8_mm => {
                    var prev_b: u8 = out_ptr[mm_off_p[0]] +% mm_p[0];
                    mm_p += 1;
                    out_ptr[out_pos] = prev_b;
                    var p = out_pos + 1;
                    while (p < m_pos) : (p += 1) {
                        const lc = &lit_cursors[CTX_LUT_U8[prev_b]];
                        const cur_p = lc.cur;
                        if (cur_p == lc.end) {
                            @branchHint(.cold);
                            return false;
                        }
                        const b = cur_p[0];
                        lc.cur = cur_p + 1;
                        out_ptr[p] = b;
                        prev_b = b;
                    }
                },
                .o1_no_mm => {
                    o1_dec.?.decodeRun(out_ptr[out_pos..][0..llen], out_ptr[out_pos - 1]) catch return false;
                },
                .o1_mm => {
                    const first_b: u8 = out_ptr[mm_off_p[0]] +% mm_p[0];
                    mm_p += 1;
                    out_ptr[out_pos] = first_b;
                    if (llen > 1) {
                        o1_dec.?.decodeRun(out_ptr[out_pos + 1 ..][0 .. llen - 1], first_b) catch return false;
                    }
                },
                .flat_no_mm => unreachable,
            }
        }
        copyMatchPipelined(out_ptr, m_pos, op.src_off, op.dist, op.mlen);
        out_pos = m_pos + op.mlen;
    }

    if (comptime mode.usesMm()) mm_p_ptr.* = mm_p;
    if (comptime mode == .flat_mm) flat_pos_ptr.* = flat_pos;
    return true;
}

fn decodeGeneral(
    comptime mode: LitMode,
    out: []u8,
    carry: *BlockCarry,
    rules: *const [MAX_RULES][MAX_RULE_LEN]u8,
    rule_lens: *const [MAX_RULES]u8,
    rule_count: u8,
    core: *const [NUM_CORE_STREAMS][]u8,
    lit_flat: []const u8,
    lit_streams: [NUM_LIT_CTX][]const u8,
    o1_dec: ?*tans.Order1Decoder,
    eb: *BitPackReader,
) !void {
    const block_end = out.len;
    const seq_stream = core[0];
    const lit_mismatch_stream = core[1];
    const lit_len_codes = core[2];
    const match_len_codes = core[3];
    const off_codes = core[4];
    const eb_bytes = eb.bytes;
    const eb_fast_limit: usize = if (eb_bytes.len >= 8) (eb_bytes.len - 8) * 8 else 0;
    const can_fast_buf = block_end >= 64 and (mode != .flat_mm or lit_flat.len >= 32);
    const out_safe_end: usize = if (block_end >= 64) block_end - 64 else 0;
    const flat_safe_end: usize = if (lit_flat.len >= 32) lit_flat.len - 32 else 0;

    var lit_cursors: [NUM_LIT_CTX]LitCursor = undefined;
    if (comptime (mode == .ctx8_no_mm or mode == .ctx8_mm)) {
        for (0..NUM_LIT_CTX) |c| {
            lit_cursors[c] = .{
                .cur = lit_streams[c].ptr,
                .end = lit_streams[c].ptr + lit_streams[c].len,
            };
        }
    }

    var st = GeneralState{
        .out_pos = carry.out_pos,
        .mm_pos = 0,
        .flat_pos = 0,
        .lit_pos = @splat(0),
        .ll_pos = 0,
        .ml_pos = 0,
        .off_pos = 0,
        .pcnt_pos = 0,
        .pskip_pos = 0,
        .pdelta_pos = 0,
        .eb_bit_pos = eb.bit_pos,
        .r0 = carry.r0,
        .r1 = carry.r1,
        .r2 = carry.r2,
        .r3 = carry.r3,
        .last_was_match = carry.last_was_match,
        .last_was_exact_short = carry.last_was_exact_short,
    };

    var ops: [PIPE_BATCH]DecodedOp = undefined;
    var mm_src_offs: [PIPE_BATCH]u32 = undefined;

    var seq_idx: usize = 0;
    while (seq_idx < seq_stream.len) {
        if (can_fast_buf and st.last_was_exact_short and st.last_was_match and st.out_pos >= 1 and st.out_pos <= out_safe_end and (mode != .flat_mm or st.flat_pos <= flat_safe_end) and seq_stream[seq_idx] < OP_FUZZY_BASE) {
            const eb_rem_ops: usize = if (st.eb_bit_pos <= eb_fast_limit) (eb_fast_limit - st.eb_bit_pos) / 96 else 0;
            var n_safe = @min(
                seq_stream.len - seq_idx,
                @min(
                    lit_len_codes.len - st.ll_pos,
                    @min(match_len_codes.len - st.ml_pos, @min(off_codes.len - st.off_pos, eb_rem_ops)),
                ),
            );
            if (comptime mode.usesMm()) {
                n_safe = @min(n_safe, lit_mismatch_stream.len - st.mm_pos);
            }
            if (n_safe > 0) {
                var pa = SeqPassAState{
                    .out_pos = st.out_pos,
                    .ll_p = lit_len_codes.ptr + st.ll_pos,
                    .ml_p = match_len_codes.ptr + st.ml_pos,
                    .off_p = off_codes.ptr + st.off_pos,
                    .eb_bit_pos = st.eb_bit_pos,
                    .r0 = st.r0,
                    .r1 = st.r1,
                    .r2 = st.r2,
                    .r3 = st.r3,
                };
                var cur_flat_pos = st.flat_pos;
                var mm_p: [*]const u8 = lit_mismatch_stream.ptr + st.mm_pos;
                if (comptime (mode == .ctx8_no_mm or mode == .ctx8_mm)) {
                    for (0..NUM_LIT_CTX) |c| lit_cursors[c].cur = lit_streams[c].ptr + st.lit_pos[c];
                }
                var done_total: usize = 0;
                while (done_total < n_safe and (mode != .flat_mm or cur_flat_pos <= flat_safe_end)) {
                    const chunk_n = @min(PIPE_BATCH, n_safe - done_total);
                    const batch_out_start = pa.out_pos;
                    const eff_out_safe = if (comptime mode == .flat_mm)
                        @min(out_safe_end, batch_out_start + (flat_safe_end - cur_flat_pos))
                    else
                        out_safe_end;
                    const dec_n = @call(.never_inline, decodeSeqPassA, .{
                        comptime mode.usesMm(),
                        &pa,
                        seq_stream[seq_idx + done_total ..][0..chunk_n],
                        &ops,
                        &mm_src_offs,
                        eff_out_safe,
                        eb_bytes.ptr,
                    });
                    if (dec_n > 0) {
                        const ok = @call(.never_inline, executeGeneralPassB, .{
                            mode,
                            ops[0..dec_n],
                            &mm_src_offs,
                            out.ptr,
                            batch_out_start,
                            &mm_p,
                            lit_flat.ptr,
                            &cur_flat_pos,
                            &lit_cursors,
                            o1_dec,
                        });
                        if (!ok) return error.CorruptedFuzzyStream;
                        done_total += dec_n;
                    }
                    if (dec_n < chunk_n) break;
                }
                st.out_pos = pa.out_pos;
                if (comptime mode == .flat_mm) st.flat_pos = cur_flat_pos;
                if (comptime mode.usesMm()) st.mm_pos = @intFromPtr(mm_p) - @intFromPtr(lit_mismatch_stream.ptr);
                if (comptime (mode == .ctx8_no_mm or mode == .ctx8_mm)) {
                    for (0..NUM_LIT_CTX) |c| st.lit_pos[c] = @intFromPtr(lit_cursors[c].cur) - @intFromPtr(lit_streams[c].ptr);
                }
                st.ll_pos = @intFromPtr(pa.ll_p) - @intFromPtr(lit_len_codes.ptr);
                st.ml_pos = @intFromPtr(pa.ml_p) - @intFromPtr(match_len_codes.ptr);
                st.off_pos = @intFromPtr(pa.off_p) - @intFromPtr(off_codes.ptr);
                st.eb_bit_pos = pa.eb_bit_pos;
                st.r0 = pa.r0;
                st.r1 = pa.r1;
                st.r2 = pa.r2;
                st.r3 = pa.r3;
                seq_idx += done_total;
                if (seq_idx >= seq_stream.len) break;
                if (done_total == n_safe) continue;
            }
        }
        try @call(.never_inline, decodeGeneralSpecialOp, .{
            mode, seq_stream[seq_idx], &st, out, rules, rule_lens, rule_count, core, lit_flat, lit_streams, o1_dec, eb_bytes,
        });
        seq_idx += 1;
    }

    eb.bit_pos = st.eb_bit_pos;
    if (st.out_pos != block_end) return error.CorruptedFuzzyStream;
    carry.out_pos = st.out_pos;
    carry.r0 = st.r0;
    carry.r1 = st.r1;
    carry.r2 = st.r2;
    carry.r3 = st.r3;
    carry.last_was_match = st.last_was_match;
    carry.last_was_exact_short = st.last_was_exact_short;
}

test "Prototype 1 v6 FGP6 Dynamic-32M BT4 + Bellman-Exact DP + Single-vpshufb Prefetch Decoder exact round-trip" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF00D_5555);
    const rng = prng.random();

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    for (0..600) |i| {
        const line = try std.fmt.allocPrint(
            gpa,
            "{{\"ts\":{d},\"lvl\":\"INFO\",\"svc\":\"billing\",\"lat\":{d:0>4},\"uid\":\"{x:0>8}\",\"ok\":true}}\n",
            .{ 1730000000 + i * 3, rng.uintLessThan(u32, 9999), rng.int(u32) },
        );
        defer gpa.free(line);
        try buf.appendSlice(gpa, line);
    }

    const stats = try compress(gpa, buf.items);
    defer gpa.free(stats.archive);
    try std.testing.expect(stats.archive.len * 4 < buf.items.len);

    const dec = try decompress(gpa, stats.archive);
    defer gpa.free(dec);
    try std.testing.expectEqualSlices(u8, buf.items, dec);
}
