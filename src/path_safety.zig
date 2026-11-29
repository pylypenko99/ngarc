//! Cross-platform archive path normalization, Zip-Slip prevention,
//! symlink-escape validation, and wildcard path filtering.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const MAX_ARCHIVE_PATH_LEN: usize = 4096;

pub const PathError = error{
    EmptyPath,
    PathTooLong,
    InvalidPathCharacter,
    AbsolutePathNotAllowed,
    PathTraversalNotAllowed,
    InvalidDrivePrefix,
    ReservedWindowsName,
    UnsafeSymlinkTarget,
};

fn hasWindowsDrivePrefix(p: []const u8) bool {
    return p.len >= 2 and std.ascii.isAlphabetic(p[0]) and p[1] == ':';
}

fn isReservedWindowsComponent(seg: []const u8) bool {
    // Strip trailing dots/spaces and extension for Windows reserved device check
    const base_end = std.mem.indexOfScalar(u8, seg, '.') orelse seg.len;
    const base = std.mem.trimEnd(u8, seg[0..base_end], " ");
    if (base.len == 3) {
        if (std.ascii.eqlIgnoreCase(base, "CON") or
            std.ascii.eqlIgnoreCase(base, "PRN") or
            std.ascii.eqlIgnoreCase(base, "AUX") or
            std.ascii.eqlIgnoreCase(base, "NUL"))
        {
            return true;
        }
    } else if (base.len == 4) {
        if ((std.ascii.eqlIgnoreCase(base[0..3], "COM") or std.ascii.eqlIgnoreCase(base[0..3], "LPT")) and
            base[3] >= '1' and base[3] <= '9')
        {
            return true;
        }
    }
    return false;
}

/// Normalize an arbitrary OS path (forward or backslash separators) into a clean
/// POSIX-style relative archive path (`a/b/c`), rejecting traversal (`..`) and drives.
pub fn normalizeArchivePath(gpa: Allocator, raw: []const u8) (PathError || Allocator.Error)![]u8 {
    if (raw.len == 0) return error.EmptyPath;

    // Reject NUL or control characters immediately
    for (raw) |c| {
        if (c == 0 or c < 0x20) return error.InvalidPathCharacter;
    }

    var s = raw;
    if (hasWindowsDrivePrefix(s)) return error.InvalidDrivePrefix;
    // Strip leading slashes/backslashes
    while (s.len > 0 and (s[0] == '/' or s[0] == '\\')) {
        s = s[1..];
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var i: usize = 0;
    while (i < s.len) {
        while (i < s.len and (s[i] == '/' or s[i] == '\\')) : (i += 1) {}
        if (i >= s.len) break;
        const start = i;
        while (i < s.len and s[i] != '/' and s[i] != '\\') : (i += 1) {}
        const seg = s[start..i];
        if (std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) return error.PathTraversalNotAllowed;
        if (hasWindowsDrivePrefix(seg)) return error.InvalidDrivePrefix;

        if (out.items.len > 0) try out.append(gpa, '/');
        try out.appendSlice(gpa, seg);
    }

    if (out.items.len == 0) return error.EmptyPath;
    if (out.items.len > MAX_ARCHIVE_PATH_LEN) return error.PathTooLong;
    return try out.toOwnedSlice(gpa);
}

/// Strictly validate an archive path stored inside an untrusted `.nga` archive.
/// Prevents Zip-Slip (`..`), absolute paths, backslashes, NUL bytes, drive prefixes,
/// and (when `check_windows` is true) Windows-forbidden filename characters / device names.
pub fn validateArchivePath(path: []const u8, check_windows: bool) PathError!void {
    if (path.len == 0) return error.EmptyPath;
    if (path.len > MAX_ARCHIVE_PATH_LEN) return error.PathTooLong;
    if (path[0] == '/' or path[0] == '\\') return error.AbsolutePathNotAllowed;
    if (path[path.len - 1] == '/') return error.InvalidPathCharacter;
    if (hasWindowsDrivePrefix(path)) return error.InvalidDrivePrefix;

    for (path) |c| {
        if (c == 0 or c < 0x20 or c == '\\') return error.InvalidPathCharacter;
        if (check_windows) {
            if (c == '<' or c == '>' or c == ':' or c == '"' or c == '|' or c == '?' or c == '*') {
                return error.InvalidPathCharacter;
            }
        }
    }

    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) return error.InvalidPathCharacter;
        if (std.mem.eql(u8, seg, ".")) return error.InvalidPathCharacter;
        if (std.mem.eql(u8, seg, "..")) return error.PathTraversalNotAllowed;
        if (hasWindowsDrivePrefix(seg)) return error.InvalidDrivePrefix;
        if (check_windows) {
            if (isReservedWindowsComponent(seg)) return error.ReservedWindowsName;
            if (seg[seg.len - 1] == ' ' or seg[seg.len - 1] == '.') return error.InvalidPathCharacter;
        }
    }
}

/// Validate a symlink target stored in an archive.
/// Unless `allow_unsafe` is true, rejects absolute targets and any relative target
/// whose resolved path escapes above the archive extraction root directory.
pub fn validateSymlinkTarget(entry_path: []const u8, target: []const u8, allow_unsafe: bool) PathError!void {
    if (target.len == 0) return error.EmptyPath;
    if (target.len > MAX_ARCHIVE_PATH_LEN) return error.PathTooLong;
    for (target) |c| {
        if (c == 0) return error.InvalidPathCharacter;
    }
    if (allow_unsafe) return;

    if (target[0] == '/' or target[0] == '\\' or hasWindowsDrivePrefix(target)) {
        return error.UnsafeSymlinkTarget;
    }

    // Starting depth is number of directory components of `dirname(entry_path)`.
    var depth: isize = 0;
    if (std.mem.lastIndexOfScalar(u8, entry_path, '/')) |slash| {
        var dir_it = std.mem.splitScalar(u8, entry_path[0..slash], '/');
        while (dir_it.next()) |seg| {
            if (seg.len > 0) depth += 1;
        }
    }

    var i: usize = 0;
    while (i < target.len) {
        while (i < target.len and (target[i] == '/' or target[i] == '\\')) : (i += 1) {}
        if (i >= target.len) break;
        const start = i;
        while (i < target.len and target[i] != '/' and target[i] != '\\') : (i += 1) {}
        const seg = target[start..i];
        if (std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            depth -= 1;
            if (depth < 0) return error.UnsafeSymlinkTarget;
        } else {
            depth += 1;
        }
    }
}

/// Convert a validated POSIX archive path (`a/b/c`) into an OS-native relative path.
pub fn toOsRelativePath(gpa: Allocator, archive_path: []const u8) Allocator.Error![]u8 {
    const out = try gpa.dupe(u8, archive_path);
    if (builtin.os.tag == .windows) {
        for (out) |*c| {
            if (c.* == '/') c.* = '\\';
        }
    }
    return out;
}

/// Simple glob wildcard matching (`*` matches 0+ chars, `?` matches 1 char).
pub fn globMatch(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;

    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            star_ti = ti;
            pi += 1;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') : (pi += 1) {}
    return pi == pattern.len;
}

/// Match an archive entry path against user-supplied filter patterns (exact, directory prefix, or glob).
pub fn matchesAnyFilter(archive_path: []const u8, filters: []const []const u8) bool {
    if (filters.len == 0) return true;
    for (filters) |raw_flt| {
        const flt = std.mem.trim(u8, raw_flt, "/\\");
        if (flt.len == 0) continue;
        if (std.mem.indexOfAny(u8, flt, "*?") != null) {
            if (globMatch(flt, archive_path)) return true;
            // Also match basename when pattern has no slash (e.g. `*.zig`, `*.tmp`)
            if (std.mem.indexOfScalar(u8, flt, '/') == null) {
                const base = if (std.mem.lastIndexOfScalar(u8, archive_path, '/')) |s| archive_path[s + 1 ..] else archive_path;
                if (globMatch(flt, base)) return true;
            }
        } else {
            if (std.mem.eql(u8, archive_path, flt)) return true;
            if (archive_path.len > flt.len and std.mem.startsWith(u8, archive_path, flt) and archive_path[flt.len] == '/') {
                return true;
            }
        }
    }
    return false;
}

/// Match exclude patterns against archive paths (checks full path, basename, and any directory segment).
pub fn isExcluded(archive_path: []const u8, excludes: []const []const u8) bool {
    if (excludes.len == 0) return false;
    for (excludes) |raw_ex| {
        const ex = std.mem.trim(u8, raw_ex, "/\\");
        if (ex.len == 0) continue;
        if (matchesAnyFilter(archive_path, &.{ex})) return true;
        // Also match any intermediate directory component (e.g. `-x .git` excludes `foo/.git/config`)
        if (std.mem.indexOfScalar(u8, ex, '/') == null) {
            var it = std.mem.splitScalar(u8, archive_path, '/');
            while (it.next()) |seg| {
                if (globMatch(ex, seg)) return true;
            }
        }
    }
    return false;
}

/// Extract lowercase file extension (without dot) for smart solid-block sorting & codec hints.
pub fn extensionOf(path: []const u8) []const u8 {
    const base = if (std.mem.lastIndexOfScalar(u8, path, '/')) |s| path[s + 1 ..] else path;
    if (std.mem.lastIndexOfScalar(u8, base, '.')) |dot| {
        if (dot > 0 and dot + 1 < base.len) return base[dot + 1 ..];
    }
    return "";
}

test "path_safety blocks Zip-Slip, drive prefixes, NUL bytes, and escaping symlinks" {
    const gpa = std.testing.allocator;

    const ok1 = try normalizeArchivePath(gpa, "./src\\sub//file.zig");
    defer gpa.free(ok1);
    try std.testing.expectEqualStrings("src/sub/file.zig", ok1);
    try validateArchivePath(ok1, true);

    try std.testing.expectError(error.PathTraversalNotAllowed, normalizeArchivePath(gpa, "../etc/passwd"));
    try std.testing.expectError(error.PathTraversalNotAllowed, normalizeArchivePath(gpa, "a/../../b"));
    try std.testing.expectError(error.InvalidDrivePrefix, normalizeArchivePath(gpa, "C:\\Windows\\system32"));
    try std.testing.expectError(error.InvalidPathCharacter, normalizeArchivePath(gpa, "bad\x00name"));

    try std.testing.expectError(error.AbsolutePathNotAllowed, validateArchivePath("/etc/passwd", false));
    try std.testing.expectError(error.PathTraversalNotAllowed, validateArchivePath("foo/../bar", false));
    try std.testing.expectError(error.InvalidPathCharacter, validateArchivePath("foo\\bar", false));
    try std.testing.expectError(error.ReservedWindowsName, validateArchivePath("dir/CON.txt", true));
    try std.testing.expectError(error.InvalidPathCharacter, validateArchivePath("dir/file:stream", true));

    // Symlink escape tests
    try validateSymlinkTarget("a/b/link", "../c.txt", false); // stays inside `a/c.txt`
    try validateSymlinkTarget("a/b/link", "sibling.txt", false);
    try std.testing.expectError(error.UnsafeSymlinkTarget, validateSymlinkTarget("a/link", "../../outside", false));
    try std.testing.expectError(error.UnsafeSymlinkTarget, validateSymlinkTarget("link", "/etc/shadow", false));
    try validateSymlinkTarget("link", "/etc/shadow", true); // allowed only with explicit opt-in

    // Glob & exclude matching
    try std.testing.expect(matchesAnyFilter("src/main.zig", &.{"*.zig"}));
    try std.testing.expect(matchesAnyFilter("src/sub/a.txt", &.{"src"}));
    try std.testing.expect(!matchesAnyFilter("src2/a.txt", &.{"src"}));
    try std.testing.expect(isExcluded("proj/.git/HEAD", &.{".git"}));
}
