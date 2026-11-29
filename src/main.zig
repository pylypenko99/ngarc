//! `ngarc` — Cross-Platform Next-Gen Archiver CLI (Zig 0.17.1).
//!
//! Powered by `nextgen-codecs` v6:
//!   - `fgp6` (Prototype 1 v6): 32 MB Dynamic-BT4 Pareto DP + Fuzzy Patch + Single-vpshufb AVX2 Decoder
//!   - `mbw6` (Prototype 2 v6): 12 MB Balanced 128-Cursor Multi-Threaded BWT
//!   - `auto` / `best` / `store` with BLAKE3-256 integrity, Argon2id + XChaCha20-Poly1305 AEAD encryption,
//!     solid archiving, POSIX/mtime/symlink preservation, and strict Zip-Slip protection.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const ngarc = @import("ngarc");
const archive = ngarc.archive;
const codec = ngarc.codec;
const crypto = ngarc.crypto;
const meta = ngarc.meta;
const path_safety = ngarc.path_safety;

pub const VERSION = "1.0.0";

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    var stderr_buf: [4096]u8 = undefined;
    var stderr_fw: Io.File.Writer = .init(.stderr(), io, &stderr_buf);
    const err_out = &stderr_fw.interface;

    const exit_code = runCli(gpa, io, init.environ_map, args, out, err_out) catch |err| blk: {
        try printFriendlyError(err_out, err);
        break :blk @as(u8, 1);
    };

    try out.flush();
    try err_out.flush();
    if (exit_code != 0) std.process.exit(exit_code);
}

fn printFriendlyError(w: *Io.Writer, err: anyerror) !void {
    const msg: []const u8 = switch (err) {
        error.ArchiveAlreadyExists => "archive already exists (use -f / --overwrite to replace)",
        error.DestinationExists => "destination file already exists (use -f / --overwrite to replace)",
        error.DestinationIsDirectory => "cannot overwrite an existing directory with a file",
        error.PasswordRequired => "archive is encrypted; supply password via -p, --password-env, or --password-stdin",
        error.AuthenticationFailed => "authentication failed (wrong password or tampered/corrupted archive)",
        error.InvalidArchiveMagic => "not a valid .nga archive (invalid magic header)",
        error.UnsupportedArchiveVersion => "unsupported .nga archive version",
        error.InvalidArchiveHeader, error.InvalidEncryptionHeader => "truncated or invalid archive header",
        error.CorruptedManifest, error.ManifestChecksumMismatch => "corrupted archive manifest or BLAKE3 mismatch",
        error.CorruptedBlock, error.CorruptedBlockSize, error.BlockChecksumMismatch => "corrupted data block or BLAKE3 mismatch",
        error.FileChecksumMismatch => "extracted file failed BLAKE3-256 verification (partial file removed)",
        error.PathTraversalNotAllowed, error.AbsolutePathNotAllowed, error.InvalidDrivePrefix, error.ReservedWindowsName => "blocked unsafe archive path (Zip-Slip protection)",
        error.UnsafeSymlinkTarget => "blocked symlink pointing outside extraction root (pass --unsafe-symlinks to allow)",
        error.SymlinkParentBlocked => "blocked extraction through a symlinked parent directory",
        error.NoInputPaths => "no input paths provided",
        error.FileNotFound => "file or directory not found",
        else => @errorName(err),
    };
    try w.print("ngarc: error: {s}\n", .{msg});
}

fn printUsage(out: *Io.Writer) !void {
    try out.print(
        \\ngarc {s} — Cross-Platform Next-Gen Archiver (FGP6 + MBW6 + BLAKE3 + XChaCha20-Poly1305)
        \\
        \\Usage:
        \\  ngarc pack    <archive.nga> <paths...> [options]     (aliases: a, c, create)
        \\  ngarc extract <archive.nga> [filters...] [options]   (aliases: x, unpack)
        \\  ngarc list    <archive.nga> [filters...] [options]   (aliases: l, ls)
        \\  ngarc test    <archive.nga> [options]                (alias: t)
        \\  ngarc info    <archive.nga> [options]                (alias: i)
        \\  ngarc bench   <file>                                 Compare fgp6 vs mbw6 vs best
        \\  ngarc version | --help
        \\
        \\Pack options:
        \\  -c, --codec <mode>     Codec policy: auto (default), best, fgp6, mbw6, store
        \\  -b, --block-size <MB>  Block size in MiB (1..32; default 16 for fgp6/auto, 12 for mbw6/best)
        \\  --solid / --no-solid   Enable/disable solid blocks (default: --solid)
        \\  -x, --exclude <glob>   Exclude matching paths or directory names (repeatable)
        \\  --follow-symlinks      Store symlink targets as regular files/dirs instead of links
        \\  --kdf-fast             Use faster Argon2id OWASP baseline (19 MiB, t=2) instead of 64 MiB, t=3
        \\  -f, --overwrite        Overwrite existing archive file
        \\
        \\Extract options:
        \\  -o, --output <dir>     Destination directory (default: current directory)
        \\  -f, --overwrite        Overwrite existing destination files/symlinks
        \\  --no-preserve-meta     Do not restore file/dir permissions and modification times
        \\  --unsafe-symlinks      Allow extracting symlinks targeting outside extraction root
        \\
        \\Encryption & general options:
        \\  -p, --password <pw>    Encrypt/decrypt archive with password (Argon2id + XChaCha20-Poly1305)
        \\  --password-env <VAR>   Read password from environment variable VAR
        \\  --password-stdin       Read password from first line of stdin
        \\  -q, --quiet            Minimal output
        \\  -v, --verbose          Verbose output
        \\
    , .{VERSION});
}

fn readPasswordStdin(gpa: Allocator, io: Io) ![]u8 {
    var stdin = Io.File.stdin();
    var buf: [4096]u8 = undefined;
    var acc: std.ArrayList(u8) = .empty;
    errdefer acc.deinit(gpa);
    while (acc.items.len < 4096) {
        const n = stdin.readStreaming(io, &.{&buf}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) continue;
        const slice = buf[0..n];
        if (std.mem.indexOfAny(u8, slice, "\r\n")) |nl| {
            try acc.appendSlice(gpa, slice[0..nl]);
            break;
        }
        try acc.appendSlice(gpa, slice);
    }
    return try acc.toOwnedSlice(gpa);
}

fn resolvePassword(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    pw_arg: ?[]const u8,
    pw_env: ?[]const u8,
    pw_stdin: bool,
) !struct { value: ?[]const u8, owned: ?[]u8 } {
    if (pw_arg) |p| return .{ .value = p, .owned = null };
    if (pw_env) |var_name| {
        const val = env.get(var_name) orelse return error.PasswordRequired;
        return .{ .value = val, .owned = null };
    }
    if (pw_stdin) {
        const owned = try readPasswordStdin(gpa, io);
        return .{ .value = owned, .owned = owned };
    }
    return .{ .value = null, .owned = null };
}

fn fmtBytes(bytes: u64, buf: *[32]u8) []const u8 {
    if (bytes >= 1024 * 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0)}) catch "?";
    }
    if (bytes >= 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} MiB", .{@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0)}) catch "?";
    }
    if (bytes >= 1024) {
        return std.fmt.bufPrint(buf, "{d:.1} KiB", .{@as(f64, @floatFromInt(bytes)) / 1024.0}) catch "?";
    }
    return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
}

fn mbPerSec(bytes: u64, ns: i96) f64 {
    if (ns <= 0 or bytes == 0) return 0.0;
    const secs = @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
    return (@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0)) / secs;
}

fn pct(comp: u64, raw: u64) f64 {
    if (raw == 0) return 0.0;
    return (@as(f64, @floatFromInt(comp)) / @as(f64, @floatFromInt(raw))) * 100.0;
}

fn runCli(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !u8 {
    if (args.len < 2 or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "help")) {
        try printUsage(out);
        return 0;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        try out.print("ngarc {s} (FGP6 + MBW6, Zig 0.17.1)\n", .{VERSION});
        return 0;
    }

    if (std.mem.eql(u8, cmd, "pack") or std.mem.eql(u8, cmd, "a") or std.mem.eql(u8, cmd, "c") or std.mem.eql(u8, cmd, "create")) {
        return cmdPack(gpa, io, env, args[2..], out, err_out);
    }
    if (std.mem.eql(u8, cmd, "extract") or std.mem.eql(u8, cmd, "x") or std.mem.eql(u8, cmd, "unpack")) {
        return cmdExtract(gpa, io, env, args[2..], out, err_out);
    }
    if (std.mem.eql(u8, cmd, "list") or std.mem.eql(u8, cmd, "l") or std.mem.eql(u8, cmd, "ls")) {
        return cmdList(gpa, io, env, args[2..], out, err_out);
    }
    if (std.mem.eql(u8, cmd, "test") or std.mem.eql(u8, cmd, "t")) {
        return cmdTest(gpa, io, env, args[2..], out, err_out);
    }
    if (std.mem.eql(u8, cmd, "info") or std.mem.eql(u8, cmd, "i")) {
        return cmdInfo(gpa, io, env, args[2..], out, err_out);
    }
    if (std.mem.eql(u8, cmd, "bench")) {
        return cmdBench(gpa, io, args[2..], out, err_out);
    }

    try err_out.print("ngarc: unknown command '{s}' (run 'ngarc --help')\n", .{cmd});
    return 2;
}

fn cmdPack(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !u8 {
    var pos: std.ArrayList([]const u8) = .empty;
    defer pos.deinit(gpa);
    var excludes: std.ArrayList([]const u8) = .empty;
    defer excludes.deinit(gpa);

    var opts = archive.PackOptions{};
    var pw_arg: ?[]const u8 = null;
    var pw_env: ?[]const u8 = null;
    var pw_stdin = false;
    var quiet = false;
    var verbose = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-c") or std.mem.eql(u8, a, "--codec")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing value for {s}\n", .{a});
                return 2;
            }
            opts.codec_choice = codec.CodecChoice.parse(args[i]) orelse {
                try err_out.print("ngarc: unknown codec '{s}' (expected auto|best|fgp6|mbw6|store)\n", .{args[i]});
                return 2;
            };
        } else if (std.mem.eql(u8, a, "-b") or std.mem.eql(u8, a, "--block-size")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing value for {s}\n", .{a});
                return 2;
            }
            const mb = std.fmt.parseInt(usize, args[i], 10) catch {
                try err_out.print("ngarc: invalid block size '{s}'\n", .{args[i]});
                return 2;
            };
            if (mb < 1 or mb > 32) {
                try err_out.print("ngarc: block size must be 1..32 MiB\n", .{});
                return 2;
            }
            opts.block_size = mb * 1024 * 1024;
        } else if (std.mem.eql(u8, a, "--solid")) {
            opts.solid = true;
        } else if (std.mem.eql(u8, a, "--no-solid")) {
            opts.solid = false;
        } else if (std.mem.eql(u8, a, "-x") or std.mem.eql(u8, a, "--exclude")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing pattern for {s}\n", .{a});
                return 2;
            }
            try excludes.append(gpa, args[i]);
        } else if (std.mem.eql(u8, a, "--follow-symlinks")) {
            opts.follow_symlinks = true;
        } else if (std.mem.eql(u8, a, "--kdf-fast")) {
            opts.kdf_params = crypto.KdfParams.fast;
        } else if (std.mem.eql(u8, a, "-f") or std.mem.eql(u8, a, "--overwrite")) {
            opts.overwrite = true;
        } else if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--password")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing value for {s}\n", .{a});
                return 2;
            }
            pw_arg = args[i];
        } else if (std.mem.eql(u8, a, "--password-env")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing variable name for --password-env\n", .{});
                return 2;
            }
            pw_env = args[i];
        } else if (std.mem.eql(u8, a, "--password-stdin")) {
            pw_stdin = true;
        } else if (std.mem.eql(u8, a, "-q") or std.mem.eql(u8, a, "--quiet")) {
            quiet = true;
        } else if (std.mem.eql(u8, a, "-v") or std.mem.eql(u8, a, "--verbose")) {
            verbose = true;
        } else if (std.mem.eql(u8, a, "--")) {
            i += 1;
            while (i < args.len) : (i += 1) try pos.append(gpa, args[i]);
            break;
        } else if (a.len > 1 and a[0] == '-') {
            try err_out.print("ngarc: unknown option '{s}'\n", .{a});
            return 2;
        } else {
            try pos.append(gpa, a);
        }
    }

    if (pos.items.len < 2) {
        try err_out.print("ngarc: usage: ngarc pack <archive.nga> <paths...> [options]\n", .{});
        return 2;
    }

    const pw_res = try resolvePassword(gpa, io, env, pw_arg, pw_env, pw_stdin);
    defer if (pw_res.owned) |p| {
        std.crypto.secureZero(u8, p);
        gpa.free(p);
    };

    opts.password = pw_res.value;
    opts.excludes = excludes.items;

    const archive_path = pos.items[0];
    const inputs = pos.items[1..];

    const t0 = Io.Timestamp.now(io, .awake);
    const sum = try archive.packToFile(gpa, io, Io.Dir.cwd(), archive_path, inputs, opts);
    const t1 = Io.Timestamp.now(io, .awake);
    const elapsed_ns = t0.durationTo(t1).nanoseconds;

    if (!quiet) {
        var b_raw: [32]u8 = undefined;
        var b_arc: [32]u8 = undefined;
        try out.print(
            "Packed {s}: {d} files, {d} dirs, {d} links | {s} -> {s} ({d:.2}%) | blocks={d} (fgp6:{d} mbw6:{d} store:{d}) | {s}{s} | {d:.1} MB/s\n",
            .{
                archive_path,
                sum.files,
                sum.dirs,
                sum.symlinks,
                fmtBytes(sum.raw_bytes, &b_raw),
                fmtBytes(sum.archive_bytes, &b_arc),
                pct(sum.archive_bytes, sum.raw_bytes),
                sum.blocks,
                sum.fgp6_blocks,
                sum.mbw6_blocks,
                sum.store_blocks,
                if (sum.solid) "solid" else "non-solid",
                if (sum.encrypted) "+AEAD" else "",
                mbPerSec(sum.raw_bytes, elapsed_ns),
            },
        );
        if (verbose) {
            try out.print("  codec policy: {s} | elapsed: {d:.3}s\n", .{
                opts.codec_choice.name(),
                @as(f64, @floatFromInt(elapsed_ns)) / 1e9,
            });
        }
    }
    return 0;
}

fn cmdExtract(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !u8 {
    var pos: std.ArrayList([]const u8) = .empty;
    defer pos.deinit(gpa);

    var opts = archive.ExtractOptions{};
    var out_dir_path: []const u8 = ".";
    var pw_arg: ?[]const u8 = null;
    var pw_env: ?[]const u8 = null;
    var pw_stdin = false;
    var quiet = false;
    var verbose = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--output")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing directory for {s}\n", .{a});
                return 2;
            }
            out_dir_path = args[i];
        } else if (std.mem.eql(u8, a, "-f") or std.mem.eql(u8, a, "--overwrite")) {
            opts.overwrite = true;
        } else if (std.mem.eql(u8, a, "--no-preserve-meta")) {
            opts.preserve_meta = false;
        } else if (std.mem.eql(u8, a, "--unsafe-symlinks")) {
            opts.allow_unsafe_symlinks = true;
        } else if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--password")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing value for {s}\n", .{a});
                return 2;
            }
            pw_arg = args[i];
        } else if (std.mem.eql(u8, a, "--password-env")) {
            i += 1;
            if (i >= args.len) {
                try err_out.print("ngarc: missing variable name for --password-env\n", .{});
                return 2;
            }
            pw_env = args[i];
        } else if (std.mem.eql(u8, a, "--password-stdin")) {
            pw_stdin = true;
        } else if (std.mem.eql(u8, a, "-q") or std.mem.eql(u8, a, "--quiet")) {
            quiet = true;
        } else if (std.mem.eql(u8, a, "-v") or std.mem.eql(u8, a, "--verbose")) {
            verbose = true;
        } else if (std.mem.eql(u8, a, "--")) {
            i += 1;
            while (i < args.len) : (i += 1) try pos.append(gpa, args[i]);
            break;
        } else if (a.len > 1 and a[0] == '-') {
            try err_out.print("ngarc: unknown option '{s}'\n", .{a});
            return 2;
        } else {
            try pos.append(gpa, a);
        }
    }

    if (pos.items.len < 1) {
        try err_out.print("ngarc: usage: ngarc extract <archive.nga> [filters...] [-o <dir>] [options]\n", .{});
        return 2;
    }

    const pw_res = try resolvePassword(gpa, io, env, pw_arg, pw_env, pw_stdin);
    defer if (pw_res.owned) |p| {
        std.crypto.secureZero(u8, p);
        gpa.free(p);
    };

    opts.password = pw_res.value;
    opts.filters = pos.items[1..];

    const archive_path = pos.items[0];
    const t0 = Io.Timestamp.now(io, .awake);

    var reader = try archive.ArchiveReader.open(gpa, io, Io.Dir.cwd(), archive_path, opts.password);
    defer reader.deinit();

    var dest_dir = try Io.Dir.cwd().createDirPathOpen(io, out_dir_path, .{});
    defer dest_dir.close(io);

    const sum = try reader.extractToDir(dest_dir, opts);
    const t1 = Io.Timestamp.now(io, .awake);
    const elapsed_ns = t0.durationTo(t1).nanoseconds;

    if (!quiet) {
        var b_wr: [32]u8 = undefined;
        try out.print(
            "Extracted {s} -> {s}: {d} files, {d} dirs, {d} links ({s}, {d} blocks) | {d:.1} MB/s | BLAKE3 OK\n",
            .{
                archive_path,
                out_dir_path,
                sum.files,
                sum.dirs,
                sum.symlinks,
                fmtBytes(sum.bytes_written, &b_wr),
                sum.blocks_decoded,
                mbPerSec(sum.bytes_written, elapsed_ns),
            },
        );
        if (verbose) {
            try out.print("  elapsed: {d:.3}s\n", .{@as(f64, @floatFromInt(elapsed_ns)) / 1e9});
        }
    }
    return 0;
}

fn cmdList(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !u8 {
    var pos: std.ArrayList([]const u8) = .empty;
    defer pos.deinit(gpa);
    var pw_arg: ?[]const u8 = null;
    var pw_env: ?[]const u8 = null;
    var pw_stdin = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--password")) {
            i += 1;
            if (i >= args.len) return 2;
            pw_arg = args[i];
        } else if (std.mem.eql(u8, a, "--password-env")) {
            i += 1;
            if (i >= args.len) return 2;
            pw_env = args[i];
        } else if (std.mem.eql(u8, a, "--password-stdin")) {
            pw_stdin = true;
        } else if (a.len > 1 and a[0] == '-') {
            try err_out.print("ngarc: unknown option '{s}'\n", .{a});
            return 2;
        } else {
            try pos.append(gpa, a);
        }
    }

    if (pos.items.len < 1) {
        try err_out.print("ngarc: usage: ngarc list <archive.nga> [filters...] [-p <pw>]\n", .{});
        return 2;
    }

    const pw_res = try resolvePassword(gpa, io, env, pw_arg, pw_env, pw_stdin);
    defer if (pw_res.owned) |p| {
        std.crypto.secureZero(u8, p);
        gpa.free(p);
    };

    var reader = try archive.ArchiveReader.open(gpa, io, Io.Dir.cwd(), pos.items[0], pw_res.value);
    defer reader.deinit();

    const filters = pos.items[1..];
    try out.print("{s:<10}  {s:>11}  {s:<5}  {s:<19}  {s}\n", .{ "MODE", "SIZE", "CODEC", "MODIFIED (UTC)", "PATH" });
    try out.print("-------------------------------------------------------------------------------\n", .{});

    var shown: usize = 0;
    var total_raw: u64 = 0;
    var mbuf: [10]u8 = undefined;
    var tbuf: [19]u8 = undefined;

    for (reader.entries) |e| {
        if (!path_safety.matchesAnyFilter(e.path, filters)) continue;
        const c_name: []const u8 = if (e.extents.len > 0) reader.blocks[e.extents[0].block_idx].codec.name() else "-";
        if (e.kind == .symlink) {
            try out.print("{s}  {d:>11}  {s:<5}  {s}  {s} -> {s}\n", .{
                meta.formatMode(e.kind, e.mode, &mbuf),
                e.size,
                c_name,
                meta.formatUtcTime(e.mtime_ns, &tbuf),
                e.path,
                e.link_target,
            });
        } else {
            try out.print("{s}  {d:>11}  {s:<5}  {s}  {s}\n", .{
                meta.formatMode(e.kind, e.mode, &mbuf),
                e.size,
                c_name,
                meta.formatUtcTime(e.mtime_ns, &tbuf),
                e.path,
            });
        }
        shown += 1;
        total_raw += e.size;
    }

    var b_raw: [32]u8 = undefined;
    var b_arc: [32]u8 = undefined;
    try out.print("-------------------------------------------------------------------------------\n", .{});
    try out.print("Entries: {d}/{d} | Raw: {s} | Archive: {s} ({d:.2}%)\n", .{
        shown,
        reader.entries.len,
        fmtBytes(total_raw, &b_raw),
        fmtBytes(reader.file_size, &b_arc),
        pct(reader.file_size, total_raw),
    });
    return 0;
}

fn cmdTest(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !u8 {
    var arch_path: ?[]const u8 = null;
    var pw_arg: ?[]const u8 = null;
    var pw_env: ?[]const u8 = null;
    var pw_stdin = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--password")) {
            i += 1;
            if (i >= args.len) return 2;
            pw_arg = args[i];
        } else if (std.mem.eql(u8, a, "--password-env")) {
            i += 1;
            if (i >= args.len) return 2;
            pw_env = args[i];
        } else if (std.mem.eql(u8, a, "--password-stdin")) {
            pw_stdin = true;
        } else if (a.len > 1 and a[0] == '-') {
            try err_out.print("ngarc: unknown option '{s}'\n", .{a});
            return 2;
        } else {
            arch_path = a;
        }
    }

    const ap = arch_path orelse {
        try err_out.print("ngarc: usage: ngarc test <archive.nga> [-p <pw>]\n", .{});
        return 2;
    };

    const pw_res = try resolvePassword(gpa, io, env, pw_arg, pw_env, pw_stdin);
    defer if (pw_res.owned) |p| {
        std.crypto.secureZero(u8, p);
        gpa.free(p);
    };

    const t0 = Io.Timestamp.now(io, .awake);
    var reader = try archive.ArchiveReader.open(gpa, io, Io.Dir.cwd(), ap, pw_res.value);
    defer reader.deinit();

    const sum = try reader.verifyAll();
    const t1 = Io.Timestamp.now(io, .awake);
    const elapsed_ns = t0.durationTo(t1).nanoseconds;

    var b_raw: [32]u8 = undefined;
    try out.print(
        "OK {s}: verified {d} blocks, {d} files ({s}), {d} dirs, {d} links | {d:.1} MB/s | ALL BLAKE3{s} VALID\n",
        .{
            ap,
            sum.blocks_verified,
            sum.files_verified,
            fmtBytes(sum.raw_bytes, &b_raw),
            sum.dirs_verified,
            sum.symlinks_verified,
            mbPerSec(sum.raw_bytes, elapsed_ns),
            if (reader.fixed.isEncrypted()) "+AEAD" else "",
        },
    );
    return 0;
}

fn cmdInfo(
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !u8 {
    var arch_path: ?[]const u8 = null;
    var pw_arg: ?[]const u8 = null;
    var pw_env: ?[]const u8 = null;
    var pw_stdin = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--password")) {
            i += 1;
            if (i >= args.len) return 2;
            pw_arg = args[i];
        } else if (std.mem.eql(u8, a, "--password-env")) {
            i += 1;
            if (i >= args.len) return 2;
            pw_env = args[i];
        } else if (std.mem.eql(u8, a, "--password-stdin")) {
            pw_stdin = true;
        } else if (a.len > 1 and a[0] == '-') {
            try err_out.print("ngarc: unknown option '{s}'\n", .{a});
            return 2;
        } else {
            arch_path = a;
        }
    }

    const ap = arch_path orelse {
        try err_out.print("ngarc: usage: ngarc info <archive.nga> [-p <pw>]\n", .{});
        return 2;
    };

    const pub_hdr = try archive.peekHeader(io, Io.Dir.cwd(), ap);
    var b_arc: [32]u8 = undefined;
    try out.print("Archive:    {s}\n", .{ap});
    try out.print("Format:     NGA v{d}\n", .{pub_hdr.fixed.version});
    try out.print("Size:       {s} ({d} B)\n", .{ fmtBytes(pub_hdr.file_size, &b_arc), pub_hdr.file_size });
    try out.print("Mode:       {s}\n", .{if (pub_hdr.fixed.isSolid()) "solid" else "non-solid"});
    try out.print("Encrypted:  {s}\n", .{if (pub_hdr.fixed.isEncrypted()) "yes (XChaCha20-Poly1305 + Argon2id)" else "no"});
    if (pub_hdr.enc) |eh| {
        try out.print("Argon2id:   t={d}, m={d} KiB ({d} MiB), p={d}\n", .{ eh.kdf_t, eh.kdf_m_kib, eh.kdf_m_kib / 1024, eh.kdf_p });
    }
    try out.print("Blocks:     {d}\n", .{pub_hdr.fixed.block_count});
    try out.print("Entries:    {d}\n", .{pub_hdr.fixed.entry_count});

    const pw_res = try resolvePassword(gpa, io, env, pw_arg, pw_env, pw_stdin);
    defer if (pw_res.owned) |p| {
        std.crypto.secureZero(u8, p);
        gpa.free(p);
    };

    if (!pub_hdr.fixed.isEncrypted() or pw_res.value != null) {
        var reader = try archive.ArchiveReader.open(gpa, io, Io.Dir.cwd(), ap, pw_res.value);
        defer reader.deinit();

        var total_raw: u64 = 0;
        var total_comp: u64 = 0;
        var n_fgp6: usize = 0;
        var n_mbw6: usize = 0;
        var n_store: usize = 0;
        for (reader.blocks) |b| {
            total_raw += b.raw_size;
            total_comp += b.comp_size;
            switch (b.codec) {
                .fgp6 => n_fgp6 += 1,
                .mbw6 => n_mbw6 += 1,
                .store => n_store += 1,
            }
        }
        var b_raw: [32]u8 = undefined;
        var b_cmp: [32]u8 = undefined;
        try out.print("Raw size:   {s} ({d} B)\n", .{ fmtBytes(total_raw, &b_raw), total_raw });
        try out.print("Data comp:  {s} ({d:.2}% of raw)\n", .{ fmtBytes(total_comp, &b_cmp), pct(total_comp, total_raw) });
        try out.print("Codecs:     fgp6={d}, mbw6={d}, store={d}\n", .{ n_fgp6, n_mbw6, n_store });
    } else {
        try out.print("Details:    (encrypted manifest — pass -p/--password-env/--password-stdin to inspect blocks)\n", .{});
    }
    return 0;
}

fn cmdBench(gpa: Allocator, io: Io, args: []const []const u8, out: *Io.Writer, err_out: *Io.Writer) !u8 {
    if (args.len < 1) {
        try err_out.print("ngarc: usage: ngarc bench <file>\n", .{});
        return 2;
    }
    const data = try Io.Dir.cwd().readFileAlloc(io, args[0], gpa, .limited(64 * 1024 * 1024));
    defer gpa.free(data);

    var b_raw: [32]u8 = undefined;
    try out.print("Benchmarking {s} ({s}, {d} B):\n", .{ args[0], fmtBytes(data.len, &b_raw), data.len });

    inline for (.{ codec.CodecChoice.fgp6, codec.CodecChoice.mbw6, codec.CodecChoice.best }) |ch| {
        const te0 = Io.Timestamp.now(io, .awake);
        const blk = try codec.compressBlock(gpa, data, ch, false);
        defer blk.deinit(gpa);
        const te1 = Io.Timestamp.now(io, .awake);

        const td0 = Io.Timestamp.now(io, .awake);
        const dec = try codec.decompressBlock(gpa, blk.codec, blk.data, data.len);
        defer gpa.free(dec);
        const td1 = Io.Timestamp.now(io, .awake);

        const ok = std.mem.eql(u8, data, dec);
        try out.print("  [{s:<4} -> {s:<5}] {d:>9} B ({d:>5.2}%) | enc {d:>6.1} MB/s | dec {d:>7.1} MB/s | {s}\n", .{
            ch.name(),
            blk.codec.name(),
            blk.data.len,
            pct(blk.data.len, data.len),
            mbPerSec(data.len, te0.durationTo(te1).nanoseconds),
            mbPerSec(data.len, td0.durationTo(td1).nanoseconds),
            if (ok) "OK" else "FAIL",
        });
    }
    return 0;
}
