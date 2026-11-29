//! Cross-platform file metadata (POSIX modes, Windows read-only mapping,
//! UTC nanosecond mtime, symlink support, and human-readable formatting).

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

pub const EntryKind = enum(u8) {
    file = 0,
    dir = 1,
    symlink = 2,

    pub fn fromByte(b: u8) ?EntryKind {
        return switch (b) {
            0 => .file,
            1 => .dir,
            2 => .symlink,
            else => null,
        };
    }

    pub fn char(self: EntryKind) u8 {
        return switch (self) {
            .file => '-',
            .dir => 'd',
            .symlink => 'l',
        };
    }
};

/// Convert OS-specific `Io.File.Permissions` to portable POSIX `0o777` mode bits.
pub fn permissionsToMode(kind: EntryKind, perms: Io.File.Permissions) u32 {
    if (builtin.os.tag == .windows) {
        if (perms.toAttributes().READONLY) {
            return if (kind == .dir) 0o555 else 0o444;
        }
        return if (kind == .dir) 0o755 else 0o644;
    } else if (std.posix.mode_t != u0) {
        const m: u32 = @intCast(perms.toMode() & 0o777);
        if (m == 0) return if (kind == .dir) 0o755 else 0o644;
        return m;
    } else {
        return if (kind == .dir) 0o755 else 0o644;
    }
}

/// Convert `Io.Timestamp` (`i96` nanoseconds) to portable `i64` UTC nanoseconds.
pub fn timestampToI64(ts: Io.Timestamp) i64 {
    return @intCast(std.math.clamp(ts.nanoseconds, std.math.minInt(i64), std.math.maxInt(i64)));
}

/// Apply mtime & permissions (masked to `0o777` on POSIX, read-only attribute on Windows) to an open file.
pub fn applyFileMetadata(file: Io.File, io: Io, mode: u32, mtime_ns: i64) void {
    if (mtime_ns != 0) {
        file.setTimestamps(io, .{
            .modify_timestamp = .{ .new = .{ .nanoseconds = mtime_ns } },
        }) catch {};
    }
    if (builtin.os.tag == .windows) {
        if ((mode & 0o222) == 0) {
            var attr: std.os.windows.FILE.ATTRIBUTE = if (file.stat(io)) |st|
                st.permissions.toAttributes()
            else |_|
                .{};
            attr.READONLY = true;
            const ro_perms: Io.File.Permissions = @enumFromInt(@as(std.os.windows.DWORD, @bitCast(attr)));
            file.setPermissions(io, ro_perms) catch {};
        }
    } else if (std.posix.mode_t != u0) {
        const safe_mode: std.posix.mode_t = @intCast(mode & 0o777);
        if (safe_mode != 0) {
            file.setPermissions(io, .fromMode(safe_mode)) catch {};
        }
    }
}

/// Apply mtime & permissions to an extracted directory (called bottom-up after files are written!).
pub fn applyDirMetadata(dest: Io.Dir, io: Io, os_rel_path: []const u8, mode: u32, mtime_ns: i64) void {
    if (mtime_ns != 0) {
        dest.setTimestamps(io, os_rel_path, .{
            .modify_timestamp = .{ .new = .{ .nanoseconds = mtime_ns } },
            .follow_symlinks = false,
        }) catch {};
    }
    if (builtin.os.tag != .windows and std.posix.mode_t != u0) {
        const safe_mode: std.posix.mode_t = @intCast(mode & 0o777);
        if (safe_mode != 0) {
            var dir = dest.openDir(io, os_rel_path, .{ .iterate = true, .follow_symlinks = false }) catch return;
            defer dir.close(io);
            dir.setPermissions(io, .fromMode(safe_mode)) catch {};
        }
    }
}

/// Format Unix-style mode string (`drwxr-xr-x`, `-rw-r--r--`, `lrwxrwxrwx`).
pub fn formatMode(kind: EntryKind, mode: u32, buf: *[10]u8) []const u8 {
    buf[0] = kind.char();
    buf[1] = if ((mode & 0o400) != 0) 'r' else '-';
    buf[2] = if ((mode & 0o200) != 0) 'w' else '-';
    buf[3] = if ((mode & 0o100) != 0) 'x' else '-';
    buf[4] = if ((mode & 0o040) != 0) 'r' else '-';
    buf[5] = if ((mode & 0o020) != 0) 'w' else '-';
    buf[6] = if ((mode & 0o010) != 0) 'x' else '-';
    buf[7] = if ((mode & 0o004) != 0) 'r' else '-';
    buf[8] = if ((mode & 0o002) != 0) 'w' else '-';
    buf[9] = if ((mode & 0o001) != 0) 'x' else '-';
    return buf[0..10];
}

/// Format UTC timestamp (`i64` nanoseconds since 1970-01-01) as `YYYY-MM-DD HH:MM:SS`.
pub fn formatUtcTime(mtime_ns: i64, buf: *[19]u8) []const u8 {
    if (mtime_ns <= 0) {
        @memcpy(buf, "1970-01-01 00:00:00");
        return buf[0..19];
    }
    const secs: u64 = @intCast(@divFloor(mtime_ns, std.time.ns_per_s));
    const epoch_secs = std.time.epoch.EpochSeconds{ .secs = secs };
    const day_secs = epoch_secs.getDaySeconds();
    const epoch_day = epoch_secs.getEpochDay();
    const year_day = epoch_day.calculateYearDay();
    const month_day = year_day.calculateMonthDay();

    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2}:{d:0>2}", .{
        year_day.year,
        month_day.month.numeric(),
        month_day.day_index + 1,
        day_secs.getHoursIntoDay(),
        day_secs.getMinutesIntoHour(),
        day_secs.getSecondsIntoMinute(),
    }) catch "1970-01-01 00:00:00";
}

test "meta formatting produces exact POSIX mode and UTC timestamp strings" {
    var mbuf: [10]u8 = undefined;
    try std.testing.expectEqualStrings("-rwxr-xr-x", formatMode(.file, 0o755, &mbuf));
    try std.testing.expectEqualStrings("drwxr-x---", formatMode(.dir, 0o750, &mbuf));
    try std.testing.expectEqualStrings("lrwxrwxrwx", formatMode(.symlink, 0o777, &mbuf));

    var tbuf: [19]u8 = undefined;
    // 2026-01-01 00:00:00 UTC = 1767225600 seconds
    try std.testing.expectEqualStrings("2026-01-01 00:00:00", formatUtcTime(1767225600 * std.time.ns_per_s, &tbuf));
}
