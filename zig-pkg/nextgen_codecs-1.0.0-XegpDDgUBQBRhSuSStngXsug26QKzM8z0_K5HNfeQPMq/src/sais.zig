//! Linear-Time O(N) SA-IS (Suffix Array Induced Sorting) for Cyclic BWT Construction.
//!
//! Computes the exact Burrows-Wheeler Transform (BWT) and K evenly spaced multi-cursor
//! starting row indices in O(N) time with zero quadratic worst cases.
//!
//! To compute the cyclic BWT of `input[0..N]` cleanly via standard sentinel SA-IS:
//! We run SA-IS on the doubled string `T = input ++ input` (wait: doubling would cost 2x,
//! instead we run SA-IS directly on `input` with cyclic comparison? No — careful!).
//!
//! Even cleaner and exact:
//! Append a unique smallest sentinel `$` (virtually value 0, with bytes shifted +1 -> 1..256).
//! Wait: standard sentinel BWT (`input ++ "$"`) is a bijective permutation of `N + 1` symbols
//! whose inverse LF-mapping is IDENTICAL to cyclic BWT!
//! Even better: storing the 1 sentinel position (`sentinel_row`) lets us drop the `$` symbol
//! from the `N`-byte output stream OR simply keep `N + 1`?
//! Actually: dropping `$` (recording `sentinel_row: u32`) keeps the BWT stream strictly 256-byte
//! alphabet of exact length `N`, and `LF` skips `sentinel_row` trivially!
//!
//! Let's verify sentinel-BWT multi-cursor inverse:
//! - Suffix `i in [0, N]` starts at `input[i..N]` followed by `$` (where suffix `N` is `"$"` at row 0!).
//! - For every row `r in 1..N` (where `SA[r] = p in 0..N-1`):
//!   - If `p > 0`: `L[r] = input[p - 1]`, and `LF[r]` is row of suffix `p - 1`!
//!   - If `p == 0`: `L[r] = '$'`, so `r == sentinel_row`!
//! - Wait: row `0` has `SA[0] = N` (`"$"`), so `L[0] = input[N - 1]`, and `LF[0]` is row of `N - 1`!
//! - Notice that starting from `row = row_of(end_pos)` and stepping `LF` backwards `chunk_len` times
//!   walks `end_pos - 1, end_pos - 2, ..., start_pos` — NEVER touching `sentinel_row` except after
//!   writing `input[0]`!
//! - So `bwt_out[0..N]` contains EVERY byte of `input` (all rows EXCEPT `sentinel_row`, or replacing
//!   `sentinel_row` with `0` and noting `sentinel_row`), and ALL K cursors work identically in 100% O(N)!

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const BwtResult = struct {
    /// BWT bytes of length `N` (exact permutation of `input`, with sentinel `$` omitted).
    bwt: []u8,
    /// Row index in `[0, N]` where `$` appeared (`SA[sentinel_row] == 0`).
    sentinel_row: u32,
    /// `K` starting rows in `[0, N]` for K-way parallel inverse BWT decoding.
    /// Cursor `c` decodes `input[c * chunk .. (c + 1) * chunk]` backwards starting from `start_rows[c]`.
    start_rows: []u32,

    pub fn deinit(self: BwtResult, gpa: Allocator) void {
        gpa.free(self.bwt);
        gpa.free(self.start_rows);
    }
};

/// Compute linear-time O(N) sentinel-BWT and `K` parallel cursor starting rows.
pub fn forwardBwt(gpa: Allocator, input: []const u8, num_cursors: usize) Allocator.Error!BwtResult {
    const n = input.len;
    const cursors = try gpa.alloc(u32, num_cursors);
    errdefer gpa.free(cursors);
    @memset(cursors, 0);
    const bwt = try gpa.alloc(u8, n);
    errdefer gpa.free(bwt);

    if (n == 0) {
        @memset(cursors, 0);
        return .{ .bwt = bwt, .sentinel_row = 0, .start_rows = cursors };
    }

    // Build integer string `s[0 .. n + 1]` where `s[i] = input[i] + 1` (1..256) and `s[n] = 0` (`$`).
    const m = n + 1;
    const s = try gpa.alloc(u32, m);
    defer gpa.free(s);
    for (input, 0..) |b, i| s[i] = @as(u32, b) + 1;
    s[n] = 0;

    const sa = try gpa.alloc(u32, m);
    defer gpa.free(sa);

    try sais(gpa, s, sa, 257);

    // Build `bwt[0..n]` omitting the single `$` at `SA[r] == 0` (`sentinel_row`),
    // and capture the K starting rows for parallel chunk decoding!
    const chunk_len = n / num_cursors;
    var sentinel_row: u32 = 0;
    var out_idx: usize = 0;

    // Precompute target suffix positions for each cursor `c in 0..K`:
    // Cursor `c < K - 1` covers `[c * chunk_len, (c + 1) * chunk_len)`, starts at suffix `(c + 1) * chunk_len`.
    // Cursor `K - 1` covers `[(K - 1) * chunk_len, n)`, starts at suffix `n` (which is always row `0`!).
    for (sa, 0..) |pos, r| {
        if (pos == 0) {
            sentinel_row = @intCast(r);
        } else {
            bwt[out_idx] = input[pos - 1];
            out_idx += 1;
        }

        if (chunk_len > 0 and pos > 0 and pos < n and pos % chunk_len == 0) {
            const c = (pos / chunk_len) - 1;
            if (c + 1 < num_cursors) {
                cursors[c] = @intCast(r);
            }
        }
    }
    // Last cursor starts at suffix `n` (`"$"`), which is ALWAYS `SA[0] == n` -> row 0!
    std.debug.assert(sa[0] == n);
    cursors[num_cursors - 1] = 0;
    std.debug.assert(out_idx == n);

    return .{
        .bwt = bwt,
        .sentinel_row = sentinel_row,
        .start_rows = cursors,
    };
}

/// Core SA-IS algorithm (Nong, Zhang, Chan 2009) on `s[0..n]` with unique smallest `s[n-1] == 0`
/// and alphabet size `k` (`s[i] < k`). Outputs suffix array into `sa[0..n]` in O(n) time.
fn sais(gpa: Allocator, s: []const u32, sa: []u32, k: usize) Allocator.Error!void {
    const n = s.len;
    if (n == 0) return;
    if (n == 1) {
        sa[0] = 0;
        return;
    }
    if (n == 2) {
        sa[0] = 1;
        sa[1] = 0;
        return;
    }

    // 1. Classify suffixes as S-type (true) or L-type (false).
    const is_s = try gpa.alloc(bool, n);
    defer gpa.free(is_s);
    is_s[n - 1] = true; // sentinel is always S-type
    var i: usize = n - 1;
    while (i > 0) {
        i -= 1;
        if (s[i] < s[i + 1]) {
            is_s[i] = true;
        } else if (s[i] > s[i + 1]) {
            is_s[i] = false;
        } else {
            is_s[i] = is_s[i + 1];
        }
    }

    // Bucket counts & boundaries
    const counts = try gpa.alloc(u32, k);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (s) |ch| counts[ch] += 1;

    const bkt = try gpa.alloc(u32, k);
    defer gpa.free(bkt);

    // 2. Place all LMS (Left-Most S-type) suffixes at the ends of their buckets.
    const EMPTY: u32 = std.math.maxInt(u32);
    @memset(sa, EMPTY);
    getBucketEnds(counts, bkt);

    for (1..n) |pos| {
        if (isLms(is_s, pos)) {
            const ch = s[pos];
            bkt[ch] -= 1;
            sa[bkt[ch]] = @intCast(pos);
        }
    }

    // 3. Induced sort LMS substrings.
    induceSort(s, sa, is_s, counts, bkt);

    // 4. Compact sorted LMS suffixes into `sa[0..n1]`.
    var n1: usize = 0;
    for (sa) |pos| {
        if (isLms(is_s, pos)) {
            sa[n1] = pos;
            n1 += 1;
        }
    }

    // 5. Assign lexicographical names to LMS substrings in `sa[n1..n]`.
    @memset(sa[n1..], EMPTY);
    var name: u32 = 0;
    var prev: u32 = EMPTY;
    for (0..n1) |j| {
        const pos = sa[j];
        var diff = false;
        if (prev == EMPTY) {
            diff = true;
        } else {
            var d: usize = 0;
            while (true) : (d += 1) {
                if (s[pos + d] != s[prev + d] or is_s[pos + d] != is_s[prev + d]) {
                    diff = true;
                    break;
                }
                if (d > 0 and (isLms(is_s, pos + d) or isLms(is_s, prev + d))) {
                    break;
                }
            }
        }
        if (diff) {
            name += 1;
            prev = pos;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    // Compact reduced string `s1` into tail of `sa` (or dedicated slice for clarity & safety).
    const s1 = try gpa.alloc(u32, n1);
    defer gpa.free(s1);
    var j_out: usize = 0;
    for (sa[n1..]) |val| {
        if (val != EMPTY) {
            s1[j_out] = val;
            j_out += 1;
        }
    }
    std.debug.assert(j_out == n1);

    // 6. Solve reduced problem (directly if all names unique, else recursively).
    const sa1 = sa[0..n1];
    if (name < n1) {
        try sais(gpa, s1, sa1, name);
    } else {
        for (s1, 0..) |v, idx| sa1[v] = @intCast(idx);
    }

    // 7. Map sorted LMS indices back to original positions in `s1` (reusing `s1` buffer!).
    j_out = 0;
    for (1..n) |pos| {
        if (isLms(is_s, pos)) {
            s1[j_out] = @intCast(pos);
            j_out += 1;
        }
    }
    for (0..n1) |idx| {
        sa1[idx] = s1[sa1[idx]];
    }

    // 8. Final induced sort placing sorted LMS suffixes at bucket ends.
    @memset(sa[n1..], EMPTY);
    getBucketEnds(counts, bkt);
    var k_idx: usize = n1;
    while (k_idx > 0) {
        k_idx -= 1;
        const pos = sa[k_idx];
        sa[k_idx] = EMPTY;
        const ch = s[pos];
        bkt[ch] -= 1;
        sa[bkt[ch]] = pos;
    }

    induceSort(s, sa, is_s, counts, bkt);
}

inline fn isLms(is_s: []const bool, pos: usize) bool {
    return pos > 0 and is_s[pos] and !is_s[pos - 1];
}

inline fn getBucketHeads(counts: []const u32, bkt: []u32) void {
    var sum: u32 = 0;
    for (counts, 0..) |c, i| {
        bkt[i] = sum;
        sum += c;
    }
}

inline fn getBucketEnds(counts: []const u32, bkt: []u32) void {
    var sum: u32 = 0;
    for (counts, 0..) |c, i| {
        sum += c;
        bkt[i] = sum;
    }
}

fn induceSort(s: []const u32, sa: []u32, is_s: []const bool, counts: []const u32, bkt: []u32) void {
    const EMPTY: u32 = std.math.maxInt(u32);
    const n = s.len;

    // Pass 1 (left -> right): induce L-type suffixes at bucket heads.
    getBucketHeads(counts, bkt);
    for (0..n) |i| {
        const pos = sa[i];
        if (pos != EMPTY and pos > 0 and !is_s[pos - 1]) {
            const ch = s[pos - 1];
            sa[bkt[ch]] = pos - 1;
            bkt[ch] += 1;
        }
    }

    // Pass 2 (right -> left): induce S-type suffixes at bucket ends.
    getBucketEnds(counts, bkt);
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        const pos = sa[i];
        if (pos != EMPTY and pos > 0 and is_s[pos - 1]) {
            const ch = s[pos - 1];
            bkt[ch] -= 1;
            sa[bkt[ch]] = pos - 1;
        }
    }
}

test "SA-IS forwardBwt matches naive suffix sort on pathological strings" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        "banana",
        "mississippi",
        "aaaaaaaaaaaa",
        "abababababababab",
        "a",
        "ab",
        "ba",
        "\x00\xff\x00\xff\x00\x00\xff\xff\x01\x02\x00",
        "The quick brown fox jumps over the lazy dog! The quick brown fox!",
    };

    for (cases) |input| {
        const res = try forwardBwt(gpa, input, 4);
        defer res.deinit(gpa);

        // Naive O(N^2 log N) sentinel suffix sort reference
        const m = input.len + 1;
        const sa_ref = try gpa.alloc(usize, m);
        defer gpa.free(sa_ref);
        for (0..m) |i| sa_ref[i] = i;

        std.mem.sort(usize, sa_ref, input, struct {
            fn lt(txt: []const u8, a: usize, b: usize) bool {
                var i = a;
                var j = b;
                while (i < txt.len and j < txt.len) : ({
                    i += 1;
                    j += 1;
                }) {
                    if (txt[i] != txt[j]) return txt[i] < txt[j];
                }
                return i > j; // shorter suffix hits `$` first -> strictly smaller!
            }
        }.lt);

        var out_idx: usize = 0;
        for (sa_ref, 0..) |pos, r| {
            if (pos == 0) {
                try std.testing.expectEqual(@as(u32, @intCast(r)), res.sentinel_row);
            } else {
                try std.testing.expectEqual(input[pos - 1], res.bwt[out_idx]);
                out_idx += 1;
            }
        }
    }
}
