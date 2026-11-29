//! Cross-platform recursive filesystem collector with symlink handling,
//! self-archive exclusion, exclude globs, and smart solid-block sorting.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const path_safety = @import("path_safety.zig");
const meta = @import("meta.zig");
const codec = @import("codec.zig");

pub const CollectedEntry = struct {
    /// OS path used to read file contents (relative to `base_dir`, or absolute if input was absolute).
    source_path: []u8,
    /// Normalized POSIX relative path stored inside `.nga` manifest (`a/b/c`).
    archive_path: []u8,
    kind: meta.EntryKind,
    mode: u32,
    mtime_ns: i64,
    size: u64,
    link_target: []u8, // empty unless `kind == .symlink`
    incompressible: bool,

    pub fn deinit(self: CollectedEntry, gpa: Allocator) void {
        gpa.free(self.source_path);
        gpa.free(self.archive_path);
        if (self.link_target.len > 0) gpa.free(self.link_target);
    }
};

pub const WalkOptions = struct {
    follow_symlinks: bool = false,
    excludes: []const []const u8 = &.{},
    /// Optional inode of the output archive file so `ngarc pack out.nga .` skips itself!
    exclude_inode: ?Io.File.INode = null,
    /// Optional normalized archive path to skip (fallback on filesystems without stable inodes).
    exclude_archive_path: ?[]const u8 = null,
    /// Sort files by `(incompressible, extension, path)` for optimal solid compression.
    solid_sort: bool = true,
};

fn isSameExcluded(st: Io.File.Stat, arch_path: []const u8, opts: WalkOptions) bool {
    if (opts.exclude_inode) |ex_ino| {
        if (builtin.os.tag != .windows and st.inode == ex_ino and ex_ino != 0) return true;
    }
    if (opts.exclude_archive_path) |ex_p| {
        if (std.mem.eql(u8, arch_path, ex_p)) return true;
    }
    return false;
}

fn joinPaths(gpa: Allocator, a: []const u8, b: []const u8, sep: u8) Allocator.Error![]u8 {
    if (a.len == 0 or std.mem.eql(u8, a, ".")) return try gpa.dupe(u8, b);
    const trimmed_a = std.mem.trimEnd(u8, a, "/\\");
    const out = try gpa.alloc(u8, trimmed_a.len + 1 + b.len);
    @memcpy(out[0..trimmed_a.len], trimmed_a);
    out[trimmed_a.len] = sep;
    @memcpy(out[trimmed_a.len + 1 ..], b);
    return out;
}

fn readLinkAlloc(gpa: Allocator, dir: Io.Dir, io: Io, sub_path: []const u8) ![]u8 {
    var buf: [4096]u8 = undefined;
    const n = try dir.readLink(io, sub_path, &buf);
    return try gpa.dupe(u8, buf[0..n]);
}

/// Collect all files, directories, and symlinks from `inputs` relative to `base_dir`.
pub fn collectInputs(
    gpa: Allocator,
    io: Io,
    base_dir: Io.Dir,
    inputs: []const []const u8,
    opts: WalkOptions,
) !std.ArrayList(CollectedEntry) {
    var list: std.ArrayList(CollectedEntry) = .empty;
    errdefer {
        for (list.items) |e| e.deinit(gpa);
        list.deinit(gpa);
    }

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);

    const os_sep: u8 = if (builtin.os.tag == .windows) '\\' else '/';

    for (inputs) |raw_in| {
        const trimmed = std.mem.trimEnd(u8, raw_in, "/\\");
        const src_root = if (trimmed.len == 0) "." else trimmed;
        const st = try base_dir.statFile(io, src_root, .{ .follow_symlinks = opts.follow_symlinks });

        // Determine archive prefix for this input:
        // - `.` or `./` packs directory contents directly at archive root!
        // - Absolute path `/foo/bar/baz` uses basename `baz` as archive root prefix (safe, no absolute paths!).
        // - Relative path `sub/dir` normalizes cleanly to `sub/dir` (or basename if starts with `..`).
        const is_dot = std.mem.eql(u8, src_root, ".");
        var arch_prefix: []u8 = undefined;
        if (is_dot) {
            arch_prefix = try gpa.dupe(u8, "");
        } else if (std.fs.path.isAbsolute(src_root) or std.mem.startsWith(u8, src_root, "..")) {
            const base_name = std.fs.path.basename(src_root);
            arch_prefix = try path_safety.normalizeArchivePath(gpa, base_name);
        } else {
            arch_prefix = try path_safety.normalizeArchivePath(gpa, src_root);
        }
        defer gpa.free(arch_prefix);

        if (!is_dot and path_safety.isExcluded(arch_prefix, opts.excludes)) continue;
        if (!is_dot and isSameExcluded(st, arch_prefix, opts)) continue;

        switch (st.kind) {
            .file => {
                if (arch_prefix.len == 0) continue;
                if (seen.contains(arch_prefix)) continue;
                const ap = try gpa.dupe(u8, arch_prefix);
                errdefer gpa.free(ap);
                const sp = try gpa.dupe(u8, src_root);
                errdefer gpa.free(sp);
                try seen.put(gpa, ap, {});
                try list.append(gpa, .{
                    .source_path = sp,
                    .archive_path = ap,
                    .kind = .file,
                    .mode = meta.permissionsToMode(.file, st.permissions),
                    .mtime_ns = meta.timestampToI64(st.mtime),
                    .size = st.size,
                    .link_target = &.{},
                    .incompressible = codec.isIncompressibleExt(path_safety.extensionOf(ap)),
                });
            },
            .sym_link => {
                if (arch_prefix.len == 0) continue;
                if (seen.contains(arch_prefix)) continue;
                const target = try readLinkAlloc(gpa, base_dir, io, src_root);
                errdefer gpa.free(target);
                const ap = try gpa.dupe(u8, arch_prefix);
                errdefer gpa.free(ap);
                const sp = try gpa.dupe(u8, src_root);
                errdefer gpa.free(sp);
                try seen.put(gpa, ap, {});
                try list.append(gpa, .{
                    .source_path = sp,
                    .archive_path = ap,
                    .kind = .symlink,
                    .mode = 0o777,
                    .mtime_ns = meta.timestampToI64(st.mtime),
                    .size = 0,
                    .link_target = target,
                    .incompressible = false,
                });
            },
            .directory => {
                if (!is_dot and !seen.contains(arch_prefix)) {
                    const ap = try gpa.dupe(u8, arch_prefix);
                    errdefer gpa.free(ap);
                    const sp = try gpa.dupe(u8, src_root);
                    errdefer gpa.free(sp);
                    try seen.put(gpa, ap, {});
                    try list.append(gpa, .{
                        .source_path = sp,
                        .archive_path = ap,
                        .kind = .dir,
                        .mode = meta.permissionsToMode(.dir, st.permissions),
                        .mtime_ns = meta.timestampToI64(st.mtime),
                        .size = 0,
                        .link_target = &.{},
                        .incompressible = false,
                    });
                }

                // Explicit DFS stack (no deep OS recursion limits!)
                const StackFrame = struct {
                    dir: Io.Dir,
                    iter: Io.Dir.Iterator,
                    src_prefix: []u8,
                    arch_prefix: []u8,
                    inode: Io.File.INode,
                };
                var stack: std.ArrayList(StackFrame) = .empty;
                defer {
                    for (stack.items) |*fr| {
                        fr.dir.close(io);
                        gpa.free(fr.src_prefix);
                        gpa.free(fr.arch_prefix);
                    }
                    stack.deinit(gpa);
                }

                {
                    const root_src = try gpa.dupe(u8, src_root);
                    errdefer gpa.free(root_src);
                    const root_arch = try gpa.dupe(u8, arch_prefix);
                    errdefer gpa.free(root_arch);
                    var root_dir = try base_dir.openDir(io, src_root, .{
                        .iterate = true,
                        .follow_symlinks = opts.follow_symlinks,
                    });
                    errdefer root_dir.close(io);
                    try stack.append(gpa, .{
                        .dir = root_dir,
                        .iter = root_dir.iterate(),
                        .src_prefix = root_src,
                        .arch_prefix = root_arch,
                        .inode = st.inode,
                    });
                }

                while (stack.items.len > 0) {
                    const top = &stack.items[stack.items.len - 1];
                    const maybe_ent = try top.iter.next(io);
                    if (maybe_ent == null) {
                        var done = stack.pop().?;
                        done.dir.close(io);
                        gpa.free(done.src_prefix);
                        gpa.free(done.arch_prefix);
                        continue;
                    }
                    const ent = maybe_ent.?;
                    const child_arch_raw = try joinPaths(gpa, top.arch_prefix, ent.name, '/');
                    defer gpa.free(child_arch_raw);
                    const child_arch = try path_safety.normalizeArchivePath(gpa, child_arch_raw);
                    defer gpa.free(child_arch);

                    if (path_safety.isExcluded(child_arch, opts.excludes)) continue;

                    const est = top.dir.statFile(io, ent.name, .{ .follow_symlinks = opts.follow_symlinks }) catch continue;
                    if (isSameExcluded(est, child_arch, opts)) continue;

                    const child_src = try joinPaths(gpa, top.src_prefix, ent.name, os_sep);
                    errdefer gpa.free(child_src);

                    switch (est.kind) {
                        .file => {
                            if (seen.contains(child_arch)) {
                                gpa.free(child_src);
                                continue;
                            }
                            const ap = try gpa.dupe(u8, child_arch);
                            errdefer gpa.free(ap);
                            try seen.put(gpa, ap, {});
                            try list.append(gpa, .{
                                .source_path = child_src,
                                .archive_path = ap,
                                .kind = .file,
                                .mode = meta.permissionsToMode(.file, est.permissions),
                                .mtime_ns = meta.timestampToI64(est.mtime),
                                .size = est.size,
                                .link_target = &.{},
                                .incompressible = codec.isIncompressibleExt(path_safety.extensionOf(ap)),
                            });
                        },
                        .sym_link => {
                            if (seen.contains(child_arch)) {
                                gpa.free(child_src);
                                continue;
                            }
                            const target = try readLinkAlloc(gpa, top.dir, io, ent.name);
                            errdefer gpa.free(target);
                            const ap = try gpa.dupe(u8, child_arch);
                            errdefer gpa.free(ap);
                            try seen.put(gpa, ap, {});
                            try list.append(gpa, .{
                                .source_path = child_src,
                                .archive_path = ap,
                                .kind = .symlink,
                                .mode = 0o777,
                                .mtime_ns = meta.timestampToI64(est.mtime),
                                .size = 0,
                                .link_target = target,
                                .incompressible = false,
                            });
                        },
                        .directory => {
                            if (!seen.contains(child_arch)) {
                                const ap = try gpa.dupe(u8, child_arch);
                                errdefer gpa.free(ap);
                                const sp_dir = try gpa.dupe(u8, child_src);
                                errdefer gpa.free(sp_dir);
                                try seen.put(gpa, ap, {});
                                try list.append(gpa, .{
                                    .source_path = sp_dir,
                                    .archive_path = ap,
                                    .kind = .dir,
                                    .mode = meta.permissionsToMode(.dir, est.permissions),
                                    .mtime_ns = meta.timestampToI64(est.mtime),
                                    .size = 0,
                                    .link_target = &.{},
                                    .incompressible = false,
                                });
                            }
                            // Prevent infinite recursion on cyclic directory symlinks (e.g. with --follow-symlinks)
                            var is_cycle = stack.items.len >= 128;
                            if (!is_cycle and builtin.os.tag != .windows and est.inode != 0) {
                                for (stack.items) |fr| {
                                    if (fr.inode == est.inode) {
                                        is_cycle = true;
                                        break;
                                    }
                                }
                            }
                            if (is_cycle) {
                                gpa.free(child_src);
                                continue;
                            }
                            {
                                var sub_dir = top.dir.openDir(io, ent.name, .{
                                    .iterate = true,
                                    .follow_symlinks = opts.follow_symlinks,
                                }) catch {
                                    gpa.free(child_src);
                                    continue;
                                };
                                errdefer sub_dir.close(io);
                                const ap_frame = try gpa.dupe(u8, child_arch);
                                errdefer gpa.free(ap_frame);
                                try stack.append(gpa, .{
                                    .dir = sub_dir,
                                    .iter = sub_dir.iterate(),
                                    .src_prefix = child_src,
                                    .arch_prefix = ap_frame,
                                    .inode = est.inode,
                                });
                            }
                        },
                        else => {
                            gpa.free(child_src);
                        },
                    }
                }
            },
            else => {},
        }
    }

    // Deterministic sorting:
    // - Directories first (sorted lexicographically), then symlinks, then files!
    // - When `solid_sort` is true, files are grouped by `(incompressible, ext_ci, path)`
    //   so similar filetypes share dictionary context in solid blocks!
    if (opts.solid_sort) {
        std.mem.sort(CollectedEntry, list.items, {}, struct {
            fn lt(_: void, a: CollectedEntry, b: CollectedEntry) bool {
                const ka: u8 = switch (a.kind) {
                    .dir => 0,
                    .symlink => 1,
                    .file => 2,
                };
                const kb: u8 = switch (b.kind) {
                    .dir => 0,
                    .symlink => 1,
                    .file => 2,
                };
                if (ka != kb) return ka < kb;
                if (a.kind == .file) {
                    if (a.incompressible != b.incompressible) return !a.incompressible;
                    const ea = path_safety.extensionOf(a.archive_path);
                    const eb = path_safety.extensionOf(b.archive_path);
                    const ecmp = asciiOrderIgnoreCase(ea, eb);
                    if (ecmp != .eq) return ecmp == .lt;
                }
                return std.mem.order(u8, a.archive_path, b.archive_path) == .lt;
            }
        }.lt);
    } else {
        std.mem.sort(CollectedEntry, list.items, {}, struct {
            fn lt(_: void, a: CollectedEntry, b: CollectedEntry) bool {
                return std.mem.order(u8, a.archive_path, b.archive_path) == .lt;
            }
        }.lt);
    }

    return list;
}

fn asciiOrderIgnoreCase(a: []const u8, b: []const u8) std.math.Order {
    const n = @min(a.len, b.len);
    for (0..n) |i| {
        const ca = std.ascii.toLower(a[i]);
        const cb = std.ascii.toLower(b[i]);
        if (ca != cb) return std.math.order(ca, cb);
    }
    return std.math.order(a.len, b.len);
}
