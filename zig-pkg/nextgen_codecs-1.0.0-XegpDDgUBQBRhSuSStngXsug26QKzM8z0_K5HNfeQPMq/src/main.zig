//! CLI & Benchmark Suite for Next-Gen Lossless Compression Prototypes v6 (Zig 0.17.1).
//!
//! Commands:
//!   bench                           Run benchmarks on 3 synthetic 4 MB datasets (default)
//!   file <path>                     Benchmark both prototypes on any real file on disk
//!   compress-p1 <in> <out.fgp>      Compress a file with Prototype 1 v6 (Fuzzy Grammar, FGP6)
//!   decompress-p1 <in.fgp> <out>    Decompress a `.fgp` file
//!   compress-p2 <in> <out.mbw>      Compress a file with Prototype 2 v6 (128-Cursor BWT, MBW6)
//!   decompress-p2 <in.mbw> <out>    Decompress a `.mbw` file (multi-threaded large-block)

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const ng = @import("nextgen_codecs");
const fuzzy = ng.fuzzy_grammar;
const mbwt = ng.multicursor_bwt;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var stdout_buf: [8192]u8 = undefined;
    var stdout_file_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_file_writer.interface;

    if (args.len >= 3 and std.mem.eql(u8, args[1], "file")) {
        const data = try Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(data);
        try benchDataset(gpa, io, out, args[2], data);
    } else if (args.len == 4 and std.mem.eql(u8, args[1], "compress-p1")) {
        const data = try Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(data);
        const t0 = Io.Timestamp.now(io, .awake);
        const enc = try fuzzy.compress(gpa, data);
        defer gpa.free(enc.archive);
        const t1 = Io.Timestamp.now(io, .awake);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = enc.archive });
        try out.print("[Proto 1 v6] {s} -> {s}: {d} -> {d} B ({d:.2}%) | filter={s} | {d:.1} MB/s\n", .{
            args[2], args[3], data.len, enc.archive.len, pct(enc.archive.len, data.len),
            enc.filterName(), mbPerSec(data.len, t0.durationTo(t1).nanoseconds),
        });
    } else if (args.len == 4 and std.mem.eql(u8, args[1], "decompress-p1")) {
        const archive = try Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(archive);
        const t0 = Io.Timestamp.now(io, .awake);
        const dec = try fuzzy.decompress(gpa, archive);
        defer gpa.free(dec);
        const t1 = Io.Timestamp.now(io, .awake);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = dec });
        try out.print("[Proto 1 v6] {s} -> {s}: {d} -> {d} B | {d:.1} MB/s\n", .{
            args[2], args[3], archive.len, dec.len, mbPerSec(dec.len, t0.durationTo(t1).nanoseconds),
        });
    } else if (args.len == 4 and std.mem.eql(u8, args[1], "compress-p2")) {
        const data = try Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(data);
        const t0 = Io.Timestamp.now(io, .awake);
        const enc = try mbwt.compress(gpa, data);
        defer gpa.free(enc.archive);
        const t1 = Io.Timestamp.now(io, .awake);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = enc.archive });
        try out.print("[Proto 2 v6] {s} -> {s}: {d} -> {d} B ({d:.2}%) | filter={s} | {d:.1} MB/s\n", .{
            args[2], args[3], data.len, enc.archive.len, pct(enc.archive.len, data.len),
            enc.filterName(), mbPerSec(data.len, t0.durationTo(t1).nanoseconds),
        });
    } else if (args.len == 4 and std.mem.eql(u8, args[1], "decompress-p2")) {
        const archive = try Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(archive);
        const t0 = Io.Timestamp.now(io, .awake);
        const dec = try mbwt.decompress(gpa, archive, .multi_cursor_mt);
        defer gpa.free(dec);
        const t1 = Io.Timestamp.now(io, .awake);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = dec });
        try out.print("[Proto 2 v6] {s} -> {s}: {d} -> {d} B | {d:.1} MB/s (MT)\n", .{
            args[2], args[3], archive.len, dec.len, mbPerSec(dec.len, t0.durationTo(t1).nanoseconds),
        });
    } else if (args.len == 3 and std.mem.eql(u8, args[1], "dump-datasets")) {
        try Io.Dir.cwd().createDirPath(io, args[2]);
        var dir = try Io.Dir.cwd().openDir(io, args[2], .{});
        defer dir.close(io);
        const a = try makeJsonTelemetry(gpa, 4 * 1024 * 1024);
        defer gpa.free(a);
        try dir.writeFile(io, .{ .sub_path = "dataset_a_json.bin", .data = a });
        const b = try makeBinaryStructs(gpa, 4 * 1024 * 1024);
        defer gpa.free(b);
        try dir.writeFile(io, .{ .sub_path = "dataset_b_structs.bin", .data = b });
        const c = try makeTechnicalCorpus(gpa, 4 * 1024 * 1024);
        defer gpa.free(c);
        try dir.writeFile(io, .{ .sub_path = "dataset_c_prose.bin", .data = c });
        try out.print("Dumped 3 synthetic 4 MB datasets into {s}\n", .{args[2]});
    } else if (args.len <= 1 or std.mem.eql(u8, args[1], "bench")) {
        try out.print("=====================================================================================\n", .{});
        try out.print("  Next-Gen Lossless Compression Prototypes v6 (Zig 0.17.1)\n", .{});
        try out.print("  Proto 1 v6: 32M Dynamic-BT4 Pareto DP + Fuzzy Patch + Single-vpshufb Prefetch Decoder\n", .{});
        try out.print("  Proto 2 v6: Seg-Filter + LZP + 12M Balanced 128-Cur BWT + 4-Stripe 3-Ctx M1FF2\n", .{});
        try out.print("=====================================================================================\n\n", .{});

        {
            const data = try makeJsonTelemetry(gpa, 4 * 1024 * 1024);
            defer gpa.free(data);
            try benchDataset(gpa, io, out, "Dataset A: 4 MB Structured JSON Telemetry Logs", data);
        }
        {
            const data = try makeBinaryStructs(gpa, 4 * 1024 * 1024);
            defer gpa.free(data);
            try benchDataset(gpa, io, out, "Dataset B: 4 MB Binary C-Structs (telemetry records)", data);
        }
        {
            const data = try makeTechnicalCorpus(gpa, 4 * 1024 * 1024);
            defer gpa.free(data);
            try benchDataset(gpa, io, out, "Dataset C: 4 MB Technical Prose + Code Corpus", data);
        }
    } else {
        try out.print(
            \\Usage:
            \\  {s} bench
            \\  {s} file <path>
            \\  {s} compress-p1 <in> <out.fgp>  | decompress-p1 <in.fgp> <out>
            \\  {s} compress-p2 <in> <out.mbw>  | decompress-p2 <in.mbw> <out>
            \\
        , .{ args[0], args[0], args[0], args[0] });
    }

    try out.flush();
}

fn mbPerSec(bytes: usize, ns: i96) f64 {
    if (ns <= 0) return 0.0;
    const secs = @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
    return (@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0)) / secs;
}

fn pct(comp: usize, raw: usize) f64 {
    if (raw == 0) return 0.0;
    return (@as(f64, @floatFromInt(comp)) / @as(f64, @floatFromInt(raw))) * 100.0;
}

fn benchDataset(gpa: Allocator, io: Io, out: *Io.Writer, title: []const u8, data: []const u8) !void {
    try out.print("--- {s} ({d} bytes) ---\n", .{ title, data.len });

    // --- Prototype 1 v6 ---
    const f_t0 = Io.Timestamp.now(io, .awake);
    const f_enc = try fuzzy.compressWithTiming(gpa, io, data);
    defer gpa.free(f_enc.archive);
    const f_t1 = Io.Timestamp.now(io, .awake);

    var f_best_dec_ns: i96 = std.math.maxInt(i96);
    var f_best_dt = fuzzy.DecodeTiming{ .decoded = &.{} };
    var f_ok = false;
    for (0..3) |_| {
        const dt = try fuzzy.decompressWithBreakdown(gpa, io, f_enc.archive);
        const dur = dt.tans_ns + dt.lz_ns + dt.flt_ns;
        f_ok = std.mem.eql(u8, data, dt.decoded);
        gpa.free(dt.decoded);
        if (dur < f_best_dec_ns) {
            f_best_dec_ns = dur;
            f_best_dt = dt;
        }
    }

    try out.print("  [Proto 1 v6: Pareto Fuzzy  ] {d:>8} B ({d:>5.2}%) | enc {d:>5.1} MB/s | dec {d:>7.1} MB/s | flt={s} | {s}\n", .{
        f_enc.archive.len,
        pct(f_enc.archive.len, data.len),
        mbPerSec(data.len, f_t0.durationTo(f_t1).nanoseconds),
        mbPerSec(data.len, f_best_dec_ns),
        f_enc.filterName(),
        if (f_ok) "OK" else "FAIL",
    });
    try out.print("     -> fuzzy: {d} ({d} patches, {d} KB) | exact: {d} ({d} KB) | rules: {d}\n", .{
        f_enc.num_fuzzy_matches,
        f_enc.num_fuzzy_patches,
        f_enc.total_fuzzy_bytes / 1024,
        f_enc.num_exact_matches,
        f_enc.total_exact_bytes / 1024,
        f_enc.num_grammar_rules_used,
    });
    try out.print("     -> enc ms: flt {d:.1} | gram {d:.1} | dp {d:.1} | tans {d:.1}  ||  dec ms: tans {d:.2} | lz {d:.2} | flt {d:.2}\n", .{
        @as(f64, @floatFromInt(f_enc.flt_ns)) / 1e6,
        @as(f64, @floatFromInt(f_enc.gram_ns)) / 1e6,
        @as(f64, @floatFromInt(f_enc.dp_ns)) / 1e6,
        @as(f64, @floatFromInt(f_enc.tans_ns)) / 1e6,
        @as(f64, @floatFromInt(f_best_dt.tans_ns)) / 1e6,
        @as(f64, @floatFromInt(f_best_dt.lz_ns)) / 1e6,
        @as(f64, @floatFromInt(f_best_dt.flt_ns)) / 1e6,
    });

    // --- Prototype 2 v6 ---
    const b_t0 = Io.Timestamp.now(io, .awake);
    const b_enc = try mbwt.compress(gpa, data);
    defer gpa.free(b_enc.archive);
    const b_t1 = Io.Timestamp.now(io, .awake);

    var b1_best: mbwt.DecodeTiming = undefined;
    var b1_best_tot: i96 = std.math.maxInt(i96);
    var b1_ok = false;
    for (0..3) |_| {
        const res = try mbwt.decompressWithBreakdown(gpa, io, b_enc.archive, .multi_cursor_1t);
        const tot = res.stripes_ns + res.lf_scatter_ns + res.inv_bwt_ns + res.post_ns;
        b1_ok = std.mem.eql(u8, data, res.decoded);
        gpa.free(res.decoded);
        if (tot < b1_best_tot) {
            b1_best_tot = tot;
            b1_best = res;
        }
    }

    var bmt_best: mbwt.DecodeTiming = undefined;
    var bmt_best_tot: i96 = std.math.maxInt(i96);
    var bmt_ok = false;
    for (0..3) |_| {
        const res = try mbwt.decompressWithBreakdown(gpa, io, b_enc.archive, .multi_cursor_mt);
        const tot = res.stripes_ns + res.lf_scatter_ns + res.inv_bwt_ns + res.post_ns;
        bmt_ok = std.mem.eql(u8, data, res.decoded);
        gpa.free(res.decoded);
        if (tot < bmt_best_tot) {
            bmt_best_tot = tot;
            bmt_best = res;
        }
    }

    var bsc_best: mbwt.DecodeTiming = undefined;
    var bsc_best_tot: i96 = std.math.maxInt(i96);
    for (0..2) |_| {
        const res = try mbwt.decompressWithBreakdown(gpa, io, b_enc.archive, .single_cursor_1);
        const tot = res.stripes_ns + res.lf_scatter_ns + res.inv_bwt_ns + res.post_ns;
        gpa.free(res.decoded);
        if (tot < bsc_best_tot) {
            bsc_best_tot = tot;
            bsc_best = res;
        }
    }

    const sp_1t = @as(f64, @floatFromInt(bsc_best.inv_bwt_ns)) / @as(f64, @floatFromInt(@max(@as(i96, 1), b1_best.inv_bwt_ns)));
    const sp_mt = @as(f64, @floatFromInt(bsc_best.inv_bwt_ns)) / @as(f64, @floatFromInt(@max(@as(i96, 1), bmt_best.inv_bwt_ns)));

    try out.print("  [Proto 2 v6: 4-Stripe BWT  ] {d:>8} B ({d:>5.2}%) | enc {d:>5.1} MB/s | dec 1T {d:>5.1} / MT {d:>5.1} MB/s | flt={s} | {s}\n", .{
        b_enc.archive.len,
        pct(b_enc.archive.len, data.len),
        mbPerSec(data.len, b_t0.durationTo(b_t1).nanoseconds),
        mbPerSec(data.len, b1_best_tot),
        mbPerSec(data.len, bmt_best_tot),
        b_enc.filterName(),
        if (b1_ok and bmt_ok) "OK" else "FAIL",
    });
    try out.print("     -> LZP saved: {d} KB | invBWT: 1-cur {d:.1} -> 128-cur 1T {d:.1} ({d:.2}x) -> 128-cur MT {d:.1} MB/s ({d:.2}x!)\n", .{
        b_enc.lzp_reduced_bytes / 1024,
        mbPerSec(data.len, bsc_best.inv_bwt_ns),
        mbPerSec(data.len, b1_best.inv_bwt_ns),
        sp_1t,
        mbPerSec(data.len, bmt_best.inv_bwt_ns),
        sp_mt,
    });
    try out.print("     -> MT breakdown: stripes(4T tANS+M1FF2+hist) {d:.0} | LF-scat(4T) {d:.0} | invBWT(MT) {d:.0} | post {d:.0} MB/s\n\n", .{
        mbPerSec(data.len, bmt_best.stripes_ns),
        mbPerSec(data.len, bmt_best.lf_scatter_ns),
        mbPerSec(data.len, bmt_best.inv_bwt_ns),
        if (b_enc.lzp_used or !std.mem.eql(u8, b_enc.filterName(), "none")) mbPerSec(data.len, bmt_best.post_ns) else 0.0,
    });
}

fn makeJsonTelemetry(gpa: Allocator, target_bytes: usize) ![]u8 {
    var prng = std.Random.DefaultPrng.init(0x2026_1128_0001);
    const rng = prng.random();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, target_bytes + 256);

    const levels = [_][]const u8{ "INFO", "INFO", "INFO", "WARN", "ERROR", "DEBUG" };
    const svcs = [_][]const u8{ "gateway", "auth-v2", "billing", "storage-node", "search-idx" };
    const regions = [_][]const u8{ "eu-central-1", "us-east-1", "eu-west-2" };

    var ts: u64 = 1764300000;
    var req_id: u32 = 100000;
    while (out.items.len < target_bytes) {
        ts += rng.uintLessThan(u64, 5);
        req_id += 1;
        const line = try std.fmt.allocPrint(
            gpa,
            "{{\"ts\":{d},\"req\":{d},\"lvl\":\"{s}\",\"svc\":\"{s}\",\"reg\":\"{s}\",\"lat_us\":{d:0>4},\"code\":{d},\"bytes\":{d:0>5}}}\n",
            .{
                ts,
                req_id,
                levels[rng.uintLessThan(usize, levels.len)],
                svcs[rng.uintLessThan(usize, svcs.len)],
                regions[rng.uintLessThan(usize, regions.len)],
                100 + rng.uintLessThan(u32, 4800),
                if (rng.uintLessThan(u32, 20) == 0) @as(u32, 503) else @as(u32, 200),
                256 + rng.uintLessThan(u32, 32000),
            },
        );
        defer gpa.free(line);
        try out.appendSlice(gpa, line);
    }
    out.shrinkRetainingCapacity(target_bytes);
    return try out.toOwnedSlice(gpa);
}

fn makeBinaryStructs(gpa: Allocator, target_bytes: usize) ![]u8 {
    var prng = std.Random.DefaultPrng.init(0x2026_1128_0002);
    const rng = prng.random();
    const out = try gpa.alloc(u8, target_bytes);
    errdefer gpa.free(out);

    var ts: u64 = 1764300000_000;
    var seq: u32 = 0;
    var off: usize = 0;
    while (off + 32 <= target_bytes) : (off += 32) {
        ts += 100 + rng.uintLessThan(u64, 15);
        seq += 1;
        const sensor_id: u32 = 0x1000 + rng.uintLessThan(u32, 8);
        const reading: u32 = 42000 + rng.uintLessThan(u32, 256);
        const flags: u32 = 0x0001_0000 | (seq & 0x3);
        std.mem.writeInt(u64, out[off..][0..8], ts, .little);
        std.mem.writeInt(u32, out[off + 8 ..][0..4], sensor_id, .little);
        std.mem.writeInt(u32, out[off + 12 ..][0..4], seq, .little);
        std.mem.writeInt(u32, out[off + 16 ..][0..4], reading, .little);
        std.mem.writeInt(u32, out[off + 20 ..][0..4], flags, .little);
        @memcpy(out[off + 24 ..][0..8], "SENS_V02");
    }
    return out;
}

fn makeTechnicalCorpus(gpa: Allocator, target_bytes: usize) ![]u8 {
    var prng = std.Random.DefaultPrng.init(0x2026_1128_0003);
    const rng = prng.random();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, target_bytes + 512);

    const blocks = [_][]const u8{
        "In information theory, lossless data compression approaches the Shannon entropy rate by modeling statistical dependencies across long contexts. ",
        "Modern asymmetric numeral systems (tANS and rANS) achieve arithmetic-coding precision while maintaining Huffman-class decoding speeds in L1 cache. ",
        "Burrows-Wheeler Transform groups symbols sharing similar right-hand contexts, turning global text correlations into tight local runs. ",
        "pub fn decodeBlock(allocator: Allocator, input: []const u8) ![]u8 {\n    var state: u64 = LOWER_BOUND;\n    return try allocator.dupe(u8, input);\n}\n",
        "When multiple independent cursors traverse the inverse LF-mapping simultaneously, out-of-order CPUs overlap dozens of DRAM requests in flight. ",
        "Unlike classical LZ77, fuzzy patch-copy codecs bridge small mutations such as timestamps, counters, and pointers without breaking long matches. ",
        "const Entry = struct { id: u32, offset: u32, length: u16, flags: u8 };\n",
        "Benchmark results on multi-megabyte archives demonstrate how memory-level parallelism transforms cache-bound transforms into high-throughput decoders. ",
    };

    var id: u32 = 1;
    while (out.items.len < target_bytes) : (id += 1) {
        const b1 = blocks[rng.uintLessThan(usize, blocks.len)];
        const b2 = blocks[rng.uintLessThan(usize, blocks.len)];
        const snippet = try std.fmt.allocPrint(gpa, "// section #{d} (rev {d})\n{s}{s}\n", .{
            id,
            rng.uintLessThan(u32, 50),
            b1,
            b2,
        });
        defer gpa.free(snippet);
        try out.appendSlice(gpa, snippet);
    }
    out.shrinkRetainingCapacity(target_bytes);
    return try out.toOwnedSlice(gpa);
}
