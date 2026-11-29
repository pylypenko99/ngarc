//! 7-Zip format plugin for `.nga` archives.
//!
//! Install as `<7-Zip>\Formats\nga.dll`. 7-Zip (`7z.exe`, `7zFM.exe`, `7zG.exe`) loads every
//! DLL from that folder and gains the `nga` archive type: browse, test, extract and create,
//! including all ngarc codecs (`fgp6`, `mbw6`, `store`, `auto`, `best`), solid and non-solid
//! blocks, Argon2id + XChaCha20-Poly1305 encryption and BLAKE3-256 verification.
//!
//! Diagnostics: set `NGA7Z_LOG=<file path>` to append a trace of every plugin call.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const com = @import("com.zig");
const props = @import("props.zig");
const handler = @import("handler.zig");
const archive = @import("ngarc").archive;

const HRESULT = com.HRESULT;

pub const panic = std.debug.FullPanic(pluginPanic);

fn pluginPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    log("PANIC: {s}", .{msg});
    std.debug.defaultPanic(msg, first_trace_addr);
}

/// CLSID of the `.nga` archive handler ("ngar" / "c." / "NG" / "A1").
pub const CLSID_NGA = com.GUID{
    .Data1 = 0x7261676E,
    .Data2 = 0x632E,
    .Data3 = 0x4E47,
    .Data4 = .{ 0x41, 0x31, 0, 1, 0, 0, 0, 0 },
};

extern "kernel32" fn AcquireSRWLockExclusive(lock: *anyopaque) callconv(.winapi) void;
extern "kernel32" fn ReleaseSRWLockExclusive(lock: *anyopaque) callconv(.winapi) void;
extern "kernel32" fn GetEnvironmentVariableW(name: [*:0]const u16, buf: ?[*]u16, size: u32) callconv(.winapi) u32;
extern "kernel32" fn CreateFileW(name: [*:0]const u16, access: u32, share: u32, security: ?*anyopaque, creation: u32, flags: u32, template: ?*anyopaque) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn WriteFile(file: *anyopaque, data: [*]const u8, size: u32, written: ?*u32, overlapped: ?*anyopaque) callconv(.winapi) i32;
extern "kernel32" fn CloseHandle(handle: *anyopaque) callconv(.winapi) i32;

/// SRW lock: zero-initialized and destructor-free, so it is safe inside a DLL.
pub const Lock = struct {
    raw: ?*anyopaque = null,

    pub fn acquire(self: *Lock) void {
        AcquireSRWLockExclusive(@ptrCast(&self.raw));
    }

    pub fn release(self: *Lock) void {
        ReleaseSRWLockExclusive(@ptrCast(&self.raw));
    }
};

/// Never torn down: 7-Zip may call into the plugin from any thread until process exit.
var g_state: struct {
    lock: Lock = .{},
    io_ready: bool = false,
    threaded: std.Io.Threaded = undefined,
    io: Io = undefined,
    log_checked: bool = false,
    log_path: ?[]u8 = null, // UTF-8 path, null = logging disabled
} = .{};

/// Thread-safe general purpose allocator for all plugin allocations.
pub fn gpa() Allocator {
    return std.heap.smp_allocator;
}

/// Process-wide `std.Io` instance, created lazily on first use.
pub fn io() Io {
    g_state.lock.acquire();
    defer g_state.lock.release();
    if (!g_state.io_ready) {
        g_state.threaded = std.Io.Threaded.init(gpa(), .{});
        g_state.io = g_state.threaded.io();
        g_state.io_ready = true;
    }
    return g_state.io;
}

/// Zeroize and free a secret.
pub fn wipeFree(a: Allocator, bytes: []u8) void {
    std.crypto.secureZero(u8, bytes);
    a.free(bytes);
}

/// Append a line to the file named by `NGA7Z_LOG`; no-op when the variable is unset.
/// Uses raw Win32 I/O only, so it stays usable from the panic handler and under loader locks.
pub fn log(comptime fmt: []const u8, args: anytype) void {
    g_state.lock.acquire();
    if (!g_state.log_checked) {
        g_state.log_checked = true;
        g_state.log_path = envVar("NGA7Z_LOG");
    }
    const path = g_state.log_path;
    g_state.lock.release();
    const p = path orelse return;

    var buf: [2048]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, "[nga] " ++ fmt ++ "\r\n", args) catch buf[0..0];
    const a = gpa();
    const wpath = std.unicode.utf8ToUtf16LeAllocZ(a, p) catch return;
    defer a.free(wpath);
    const h = CreateFileW(wpath.ptr, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, null, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, null) orelse return;
    if (@intFromPtr(h) == std.math.maxInt(usize)) return; // INVALID_HANDLE_VALUE
    defer _ = CloseHandle(h);
    var written: u32 = 0;
    _ = WriteFile(h, line.ptr, @intCast(line.len), &written, null);
}

const FILE_APPEND_DATA: u32 = 0x0004;
const FILE_SHARE_READ: u32 = 0x0001;
const FILE_SHARE_WRITE: u32 = 0x0002;
const OPEN_ALWAYS: u32 = 4;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

fn envVar(name: []const u8) ?[]u8 {
    const a = gpa();
    const name_z = std.unicode.utf8ToUtf16LeAllocZ(a, name) catch return null;
    defer a.free(name_z);
    const need = GetEnvironmentVariableW(name_z.ptr, null, 0);
    if (need == 0) return null;
    const buf = a.alloc(u16, need) catch return null;
    defer a.free(buf);
    const n = GetEnvironmentVariableW(name_z.ptr, buf.ptr, need);
    if (n == 0 or n >= need) return null;
    return std.unicode.utf16LeToUtf8Alloc(a, buf[0..n]) catch null;
}

// ---- Module exports (7-Zip "Formats" plugin contract) ---------------------

fn asciiBstr(s: []const u8) com.BSTR {
    const a = gpa();
    const w = a.alloc(u16, s.len) catch return null;
    defer a.free(w);
    for (s, 0..) |c, i| w[i] = c;
    return com.bstrFromUtf16(w);
}

fn setAscii(value: *com.PROPVARIANT, s: []const u8) HRESULT {
    value.setBstr(asciiBstr(s) orelse return com.E_OUTOFMEMORY);
    return com.S_OK;
}

fn setBytes(value: *com.PROPVARIANT, bytes: []const u8) HRESULT {
    const p = com.bstrFromBytes(bytes) orelse return com.E_OUTOFMEMORY;
    const bstr: com.BSTR = @ptrCast(@alignCast(p));
    value.setBstr(bstr);
    return com.S_OK;
}

export fn GetNumberOfFormats(num_formats: *u32) callconv(.winapi) HRESULT {
    num_formats.* = 1;
    log("GetNumberOfFormats", .{});
    return com.S_OK;
}

export fn GetHandlerProperty2(index: u32, prop_id: u32, value: *com.PROPVARIANT) callconv(.winapi) HRESULT {
    log("GetHandlerProperty2 index={d} prop={d} value=*{x}", .{ index, prop_id, @intFromPtr(value) });
    const hr = handlerProperty2(index, prop_id, value);
    log("  -> hr={x} vt={d} v={x}", .{ @as(u32, @bitCast(hr)), value.vt, std.fmt.bytesToHex(value.value.pad, .lower) });
    return hr;
}

fn handlerProperty2(index: u32, prop_id: u32, value: *com.PROPVARIANT) HRESULT {
    if (index != 0) return com.E_INVALIDARG;
    value.setEmpty();
    switch (prop_id) {
        props.HP_NAME => return setAscii(value, "nga"),
        props.HP_CLASS_ID => return setBytes(value, std.mem.asBytes(&CLSID_NGA)),
        props.HP_EXTENSION => return setAscii(value, "nga"),
        props.HP_ADD_EXTENSION => return setAscii(value, ""),
        props.HP_UPDATE => value.setBool(true),
        props.HP_SIGNATURE => return setBytes(value, &archive.MAGIC),
        props.HP_SIGNATURE_OFFSET => value.setU32(0),
        props.HP_FLAGS => value.setU32(props.ARC_SYMLINKS | props.ARC_MTIME | props.ARC_MTIME_DEFAULT),
        props.HP_TIME_FLAGS => value.setU32(props.ARC_TIME_FLAGS),
        else => {},
    }
    return com.S_OK;
}

const IsArcFn = *const fn ([*]const u8, usize) callconv(.winapi) u32;

fn isArc(data: [*]const u8, size: usize) callconv(.winapi) u32 {
    if (size < archive.MAGIC.len) {
        const prefix = archive.MAGIC[0..size];
        return if (std.mem.eql(u8, data[0..size], prefix)) props.IS_ARC_NEED_MORE else props.IS_ARC_NO;
    }
    if (!std.mem.eql(u8, data[0..archive.MAGIC.len], &archive.MAGIC)) return props.IS_ARC_NO;
    if (size < archive.FIXED_HEADER_LEN) return props.IS_ARC_NEED_MORE;
    _ = archive.FixedHeader.parse(data[0..archive.FIXED_HEADER_LEN]) catch return props.IS_ARC_NO;
    return props.IS_ARC_YES;
}

export fn GetIsArc(format_index: u32, is_arc: *IsArcFn) callconv(.winapi) HRESULT {
    if (format_index != 0) return com.E_INVALIDARG;
    log("GetIsArc index={d}", .{format_index});
    is_arc.* = isArc;
    return com.S_OK;
}

export fn GetModuleProp(prop_id: u32, value: *com.PROPVARIANT) callconv(.winapi) HRESULT {
    value.setEmpty();
    log("GetModuleProp prop={d}", .{prop_id});
    switch (prop_id) {
        props.MODULE_INTERFACE_TYPE => value.setU32(props.MODULE_IUNKNOWN_NO_VIRTUAL_DESTRUCTOR),
        props.MODULE_VERSION => value.setU32(1 << 16),
        else => {},
    }
    return com.S_OK;
}

export fn CreateObject(clsid: *const com.GUID, iid: *const com.GUID, out: *?*anyopaque) callconv(.winapi) HRESULT {
    out.* = null;
    log("CreateObject", .{});
    if (!com.guidEql(clsid, &CLSID_NGA)) return com.CLASS_E_CLASSNOTAVAILABLE;
    const h = handler.Handler.create(gpa()) catch return com.E_OUTOFMEMORY;
    var iface: ?*anyopaque = null;
    const hr = h.queryInterface(iid, &iface);
    _ = h.release(); // the returned interface pointer owns the only reference
    if (com.failed(hr)) return hr;
    out.* = iface;
    return com.S_OK;
}
