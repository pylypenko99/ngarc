//! COM-style ABI for the 7-Zip plugin interface (Windows x64, MSVC vtable layout).
//!
//! 7-Zip does not use the OLE/COM runtime: its interfaces are plain C++ vtables whose first
//! three slots are `IUnknown` (`QueryInterface`, `AddRef`, `Release`). Only the `oleaut32`
//! BSTR helpers are needed, because 7-Zip frees returned strings with `SysFreeString`.

const std = @import("std");

pub const HRESULT = i32;

pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;

fn fail(code: u32) HRESULT {
    return @bitCast(code);
}

pub const E_NOTIMPL = fail(0x8000_4001);
pub const E_NOINTERFACE = fail(0x8000_4002);
pub const E_ABORT = fail(0x8000_4004);
pub const E_FAIL = fail(0x8000_4005);
pub const E_UNEXPECTED = fail(0x8000_FFFF);
pub const E_OUTOFMEMORY = fail(0x8007_000E);
pub const E_INVALIDARG = fail(0x8007_0057);
/// `HRESULT_FROM_WIN32(ERROR_PASSWORD_WRONG)`
pub const E_PASSWORD_WRONG = fail(0x8007_052E);
pub const CLASS_E_CLASSNOTAVAILABLE = fail(0x8004_0111);

pub fn ok(hr: HRESULT) bool {
    return hr >= 0;
}

pub fn failed(hr: HRESULT) bool {
    return hr < 0;
}

/// `HRESULT_FROM_WIN32`
pub fn fromWin32(err: u32) HRESULT {
    return fail(0x8007_0000 | (err & 0xFFFF));
}

pub const GUID = std.os.windows.GUID;

pub fn guidEql(a: *const GUID, b: *const GUID) bool {
    return std.mem.eql(u8, std.mem.asBytes(a), std.mem.asBytes(b));
}

// 7-Zip interface IDs: {23170F69-40C1-278A-0000-0000<group>00<sub>0000}
fn iid7(group: u8, sub: u8) GUID {
    return .{ .Data1 = 0x23170F69, .Data2 = 0x40C1, .Data3 = 0x278A, .Data4 = .{ 0, 0, 0, group, 0, sub, 0, 0 } };
}

pub const IID_IUnknown = GUID{ .Data1 = 0x00000000, .Data2 = 0x0000, .Data3 = 0x0000, .Data4 = .{ 0xC0, 0, 0, 0, 0, 0, 0, 0x46 } };
pub const IID_ISequentialInStream = iid7(3, 0x01);
pub const IID_ISequentialOutStream = iid7(3, 0x02);
pub const IID_IInStream = iid7(3, 0x03);
pub const IID_IOutStream = iid7(3, 0x04);
pub const IID_IStreamSetRestriction = iid7(3, 0x10);
pub const IID_ICryptoGetTextPassword = iid7(5, 0x10);
pub const IID_ICryptoGetTextPassword2 = iid7(5, 0x11);
pub const IID_IArchiveOpenCallback = iid7(6, 0x10);
pub const IID_IArchiveExtractCallback = iid7(6, 0x20);
pub const IID_IInArchiveGetStream = iid7(6, 0x40);
pub const IID_IInArchive = iid7(6, 0x60);
pub const IID_ISetProperties = iid7(6, 0x03);
pub const IID_IArchiveUpdateCallback = iid7(6, 0x80);
pub const IID_IOutArchive = iid7(6, 0xA0);

pub const STREAM_SEEK_SET: u32 = 0;
pub const STREAM_SEEK_CUR: u32 = 1;
pub const STREAM_SEEK_END: u32 = 2;

// ---- PROPVARIANT ---------------------------------------------------------

pub const VT_EMPTY: u16 = 0;
pub const VT_BOOL: u16 = 11;
pub const VT_I4: u16 = 3;
pub const VT_I8: u16 = 20;
pub const VT_UI4: u16 = 19;
pub const VT_UI8: u16 = 21;
/// 7-Zip uses its own `VARENUM` (Common/MyWindows.h) where `VT_BSTR` is 8, not the OLE value 30.
pub const VT_BSTR: u16 = 8;
pub const VT_FILETIME: u16 = 64;

/// BSTR: pointer to the first UTF-16 code unit; OLE keeps the byte length in a prefix.
pub const BSTR = ?[*:0]u16;

extern "oleaut32" fn SysAllocStringLen(psz: ?[*]const u16, len: u32) callconv(.winapi) BSTR;
extern "oleaut32" fn SysAllocStringByteLen(psz: ?[*]const u8, len: u32) callconv(.winapi) ?[*:0]u8;
extern "oleaut32" fn SysFreeString(bstr: BSTR) callconv(.winapi) void;
extern "oleaut32" fn SysStringLen(bstr: BSTR) callconv(.winapi) u32;

/// Allocate a BSTR from UTF-16 code units (no terminator required in `s`).
pub fn bstrFromUtf16(s: []const u16) BSTR {
    return SysAllocStringLen(s.ptr, @intCast(s.len));
}

/// Allocate a BSTR holding raw bytes (used for GUIDs and signatures).
pub fn bstrFromBytes(bytes: []const u8) ?[*:0]u8 {
    return SysAllocStringByteLen(bytes.ptr, @intCast(bytes.len));
}

pub fn freeBstr(bstr: BSTR) void {
    SysFreeString(bstr);
}

/// UTF-16 code units of a BSTR, or null for a null BSTR.
pub fn bstrSlice(bstr: BSTR) ?[]const u16 {
    const p = bstr orelse return null;
    return p[0..SysStringLen(bstr)];
}

pub const FILETIME = extern struct {
    lo: u32,
    hi: u32,
};

/// Windows `PROPVARIANT`: 24 bytes on x64 (type + 3 reserved words + 16-byte union).
pub const PROPVARIANT = extern struct {
    vt: u16 = VT_EMPTY,
    wReserved1: u16 = 0,
    wReserved2: u16 = 0,
    wReserved3: u16 = 0,
    value: extern union {
        llVal: i64,
        lVal: i32,
        uhVal: u64,
        ulVal: u32,
        boolVal: i16,
        bstrVal: BSTR,
        filetime: FILETIME,
        pad: [16]u8,
    } = .{ .pad = @splat(0) },

    comptime {
        if (@sizeOf(PROPVARIANT) != 24) @compileError("PROPVARIANT must be 24 bytes on x64");
    }

    pub fn setEmpty(pv: *PROPVARIANT) void {
        pv.* = .{};
    }
    pub fn setBool(pv: *PROPVARIANT, v: bool) void {
        pv.* = .{ .vt = VT_BOOL, .value = .{ .boolVal = if (v) -1 else 0 } };
    }
    pub fn setU32(pv: *PROPVARIANT, v: u32) void {
        pv.* = .{ .vt = VT_UI4, .value = .{ .ulVal = v } };
    }
    pub fn setU64(pv: *PROPVARIANT, v: u64) void {
        pv.* = .{ .vt = VT_UI8, .value = .{ .uhVal = v } };
    }
    pub fn setBstr(pv: *PROPVARIANT, bstr: BSTR) void {
        pv.* = .{ .vt = VT_BSTR, .value = .{ .bstrVal = bstr } };
    }
    pub fn setFileTime(pv: *PROPVARIANT, ft: FILETIME, ns_frac: u16) void {
        pv.* = .{ .vt = VT_FILETIME, .wReserved1 = 3, .wReserved2 = ns_frac, .value = .{ .filetime = ft } };
    }

    pub fn asU64(pv: *const PROPVARIANT) ?u64 {
        return switch (pv.vt) {
            VT_UI4 => pv.value.ulVal,
            VT_UI8 => pv.value.uhVal,
            VT_I4 => if (pv.value.lVal >= 0) @intCast(pv.value.lVal) else null,
            VT_I8 => if (pv.value.llVal >= 0) @intCast(pv.value.llVal) else null,
            else => null,
        };
    }
    pub fn asBool(pv: *const PROPVARIANT) ?bool {
        return switch (pv.vt) {
            VT_BOOL => pv.value.boolVal != 0,
            VT_UI4 => pv.value.ulVal != 0,
            else => null,
        };
    }
    pub fn asBstr(pv: *const PROPVARIANT) ?[]const u16 {
        if (pv.vt != VT_BSTR) return null;
        return bstrSlice(pv.value.bstrVal);
    }
    pub fn asFileTime(pv: *const PROPVARIANT) ?struct { ft: FILETIME, ns_frac: u16 } {
        if (pv.vt != VT_FILETIME) return null;
        return .{ .ft = pv.value.filetime, .ns_frac = pv.wReserved2 };
    }
};

// ---- Interfaces ----------------------------------------------------------

/// Builds an interface pointer type `extern struct { vtable: *const VTable }` with the
/// `IUnknown` slots followed by `Methods`. Every method receives `this` as `*anyopaque`.
pub fn Interface(comptime Methods: type) type {
    return extern struct {
        vtable: *const VTable,

        const Self = @This();

        pub const VTable = extern struct {
            QueryInterface: *const fn (*anyopaque, *const GUID, *?*anyopaque) callconv(.winapi) HRESULT,
            AddRef: *const fn (*anyopaque) callconv(.winapi) u32,
            Release: *const fn (*anyopaque) callconv(.winapi) u32,
            methods: Methods,
        };

        pub fn addRef(self: *Self) u32 {
            return self.vtable.AddRef(self);
        }
        pub fn release(self: *Self) u32 {
            return self.vtable.Release(self);
        }
        pub fn queryInterface(self: *Self, iid: *const GUID, out: *?*anyopaque) HRESULT {
            return self.vtable.QueryInterface(self, iid, out);
        }
    };
}

/// `QueryInterface` on a 7-Zip object for interface `T`; the returned pointer owns one reference.
pub fn queryInterface(comptime T: type, obj: anytype, iid: *const GUID) ?*T {
    var p: ?*anyopaque = null;
    if (!ok(obj.queryInterface(iid, &p))) return null;
    const raw = p orelse return null;
    return @ptrCast(@alignCast(raw));
}

const Utf16z = ?[*:0]const u16;

pub const ISequentialInStream = Interface(extern struct {
    Read: *const fn (*anyopaque, data: [*]u8, size: u32, processed: *u32) callconv(.winapi) HRESULT,
});

pub const ISequentialOutStream = Interface(extern struct {
    Write: *const fn (*anyopaque, data: [*]const u8, size: u32, processed: *u32) callconv(.winapi) HRESULT,
});

pub const IInStream = Interface(extern struct {
    Read: *const fn (*anyopaque, data: [*]u8, size: u32, processed: *u32) callconv(.winapi) HRESULT,
    Seek: *const fn (*anyopaque, offset: i64, origin: u32, new_position: ?*u64) callconv(.winapi) HRESULT,
});

pub const IOutStream = Interface(extern struct {
    Write: *const fn (*anyopaque, data: [*]const u8, size: u32, processed: *u32) callconv(.winapi) HRESULT,
    Seek: *const fn (*anyopaque, offset: i64, origin: u32, new_position: ?*u64) callconv(.winapi) HRESULT,
    SetSize: *const fn (*anyopaque, new_size: u64) callconv(.winapi) HRESULT,
});

pub const IStreamSetRestriction = Interface(extern struct {
    SetRestriction: *const fn (*anyopaque, begin: u64, end: u64) callconv(.winapi) HRESULT,
});

pub const ICryptoGetTextPassword = Interface(extern struct {
    CryptoGetTextPassword: *const fn (*anyopaque, password: *BSTR) callconv(.winapi) HRESULT,
});

pub const ICryptoGetTextPassword2 = Interface(extern struct {
    CryptoGetTextPassword2: *const fn (*anyopaque, password_is_defined: *i32, password: *BSTR) callconv(.winapi) HRESULT,
});

pub const IArchiveOpenCallback = Interface(extern struct {
    SetTotal: *const fn (*anyopaque, files: ?*const u64, bytes: ?*const u64) callconv(.winapi) HRESULT,
    SetCompleted: *const fn (*anyopaque, files: ?*const u64, bytes: ?*const u64) callconv(.winapi) HRESULT,
});

pub const IArchiveExtractCallback = Interface(extern struct {
    SetTotal: *const fn (*anyopaque, total: u64) callconv(.winapi) HRESULT,
    SetCompleted: *const fn (*anyopaque, complete: *const u64) callconv(.winapi) HRESULT,
    GetStream: *const fn (*anyopaque, index: u32, out_stream: *?*ISequentialOutStream, ask_mode: i32) callconv(.winapi) HRESULT,
    PrepareOperation: *const fn (*anyopaque, ask_mode: i32) callconv(.winapi) HRESULT,
    SetOperationResult: *const fn (*anyopaque, op_result: i32) callconv(.winapi) HRESULT,
});

pub const IArchiveUpdateCallback = Interface(extern struct {
    SetTotal: *const fn (*anyopaque, total: u64) callconv(.winapi) HRESULT,
    SetCompleted: *const fn (*anyopaque, complete: *const u64) callconv(.winapi) HRESULT,
    GetUpdateItemInfo: *const fn (*anyopaque, index: u32, new_data: *i32, new_props: *i32, index_in_archive: *u32) callconv(.winapi) HRESULT,
    GetProperty: *const fn (*anyopaque, index: u32, prop_id: u32, value: *PROPVARIANT) callconv(.winapi) HRESULT,
    GetStream: *const fn (*anyopaque, index: u32, in_stream: *?*ISequentialInStream) callconv(.winapi) HRESULT,
    SetOperationResult: *const fn (*anyopaque, op_result: i32) callconv(.winapi) HRESULT,
});

pub const IInArchive = Interface(extern struct {
    Open: *const fn (*anyopaque, stream: *IInStream, max_check_start: ?*const u64, open_callback: ?*IArchiveOpenCallback) callconv(.winapi) HRESULT,
    Close: *const fn (*anyopaque) callconv(.winapi) HRESULT,
    GetNumberOfItems: *const fn (*anyopaque, num_items: *u32) callconv(.winapi) HRESULT,
    GetProperty: *const fn (*anyopaque, index: u32, prop_id: u32, value: *PROPVARIANT) callconv(.winapi) HRESULT,
    Extract: *const fn (*anyopaque, indices: ?[*]const u32, num_items: u32, test_mode: i32, callback: *IArchiveExtractCallback) callconv(.winapi) HRESULT,
    GetArchiveProperty: *const fn (*anyopaque, prop_id: u32, value: *PROPVARIANT) callconv(.winapi) HRESULT,
    GetNumberOfProperties: *const fn (*anyopaque, num_props: *u32) callconv(.winapi) HRESULT,
    GetPropertyInfo: *const fn (*anyopaque, index: u32, name: *BSTR, prop_id: *u32, var_type: *u16) callconv(.winapi) HRESULT,
    GetNumberOfArchiveProperties: *const fn (*anyopaque, num_props: *u32) callconv(.winapi) HRESULT,
    GetArchivePropertyInfo: *const fn (*anyopaque, index: u32, name: *BSTR, prop_id: *u32, var_type: *u16) callconv(.winapi) HRESULT,
});

pub const IInArchiveGetStream = Interface(extern struct {
    GetStream: *const fn (*anyopaque, index: u32, stream: *?*ISequentialInStream) callconv(.winapi) HRESULT,
});

pub const IOutArchive = Interface(extern struct {
    UpdateItems: *const fn (*anyopaque, out_stream: *ISequentialOutStream, num_items: u32, callback: *IArchiveUpdateCallback) callconv(.winapi) HRESULT,

    GetFileTimeType: *const fn (*anyopaque, time_type: *u32) callconv(.winapi) HRESULT,
});

pub const ISetProperties = Interface(extern struct {
    SetProperties: *const fn (*anyopaque, names: [*]const Utf16z, values: [*]const PROPVARIANT, num_props: u32) callconv(.winapi) HRESULT,
});

// ---- Stream helpers ------------------------------------------------------

/// Read exactly `buf.len` bytes; `S_FALSE` when the stream ends early.
pub fn readAll(stream: *IInStream, buf: []u8) HRESULT {
    var done: usize = 0;
    while (done < buf.len) {
        var n: u32 = 0;
        const hr = stream.vtable.methods.Read(stream, buf.ptr + done, @intCast(buf.len - done), &n);
        if (!ok(hr)) return hr;
        if (n == 0) return S_FALSE;
        done += n;
    }
    return S_OK;
}

/// Write all of `bytes`, looping over partial writes.
pub fn writeAll(stream: *ISequentialOutStream, bytes: []const u8) HRESULT {
    var done: usize = 0;
    while (done < bytes.len) {
        const chunk: usize = @min(bytes.len - done, 1 << 30);
        var n: u32 = 0;
        const hr = stream.vtable.methods.Write(stream, bytes.ptr + done, @intCast(chunk), &n);
        if (!ok(hr)) return hr;
        if (n == 0) return E_FAIL;
        done += n;
    }
    return S_OK;
}

/// Free a BSTR held by `pv` and reset it to `VT_EMPTY`.
pub fn clear(pv: *PROPVARIANT) void {
    if (pv.vt == VT_BSTR) SysFreeString(pv.value.bstrVal);
    pv.setEmpty();
}
