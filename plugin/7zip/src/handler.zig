//! `IInArchive` / `IOutArchive` handler exposing `.nga` archives to 7-Zip.
//!
//! Reading goes through `archive.ArchiveReader` on top of 7-Zip's `IInStream`; creating
//! goes through `archive.packArchive` with item data pulled from `IArchiveUpdateCallback`
//! streams and archive bytes pushed into 7-Zip's `ISequentialOutStream`.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const com = @import("com.zig");
const props = @import("props.zig");
const root = @import("root");
const ngarc = @import("ngarc");
const archive = ngarc.archive;
const codec = ngarc.codec;
const crypto = ngarc.crypto;
const meta = ngarc.meta;
const path_safety = ngarc.path_safety;

const HRESULT = com.HRESULT;
const S_OK = com.S_OK;
const S_FALSE = com.S_FALSE;

/// Archive-creation parameters, populated from `ISetProperties` (`7z -m` switches).
const Options = struct {
    codec: codec.CodecChoice = .auto,
    codec_explicit: bool = false,
    solid: bool = true,
    block_size: ?usize = null,
    kdf: crypto.KdfParams = crypto.KdfParams.standard,
};

// ---- UTF-8 <-> UTF-16 -------------------------------------------------------

fn utf8ToUtf16(a: Allocator, s: []const u8) ![]u16 {
    return std.unicode.utf8ToUtf16LeAlloc(a, s);
}

fn utf16ToUtf8(a: Allocator, w: []const u16) ![]u8 {
    return std.unicode.utf16LeToUtf8Alloc(a, w);
}

/// Return `hr` for allocation failures and `E_FAIL` for malformed (non-UTF-8/UTF-16) text.
fn textError(err: anyerror, oom: HRESULT) HRESULT {
    return if (err == error.OutOfMemory) oom else com.E_FAIL;
}

/// Set a UTF-8 path property (converted to system separators on Windows).
fn setPathProp(gpa: Allocator, value: *com.PROPVARIANT, path: []const u8) HRESULT {
    const w = utf8ToUtf16(gpa, path) catch |err| return textError(err, com.E_OUTOFMEMORY);
    defer gpa.free(w);
    if (builtin.os.tag == .windows) {
        for (w) |*c| {
            if (c.* == '/') c.* = '\\';
        }
    }
    value.setBstr(com.bstrFromUtf16(w) orelse return com.E_OUTOFMEMORY);
    return S_OK;
}

// ---- Handler object ----------------------------------------------------------

/// Random-access reads over 7-Zip's `IInStream`.
const StreamSource = struct {
    stream: *com.IInStream,

    fn readAt(ctx: *anyopaque, offset: u64, buf: []u8) anyerror!usize {
        const self: *StreamSource = @ptrCast(@alignCast(ctx));
        const seek = self.stream.vtable.methods.Seek;
        const read = self.stream.vtable.methods.Read;
        var pos: u64 = 0;
        if (com.failed(seek(self.stream, @bitCast(offset), com.STREAM_SEEK_SET, &pos))) return error.ReadFailed;
        var done: usize = 0;
        while (done < buf.len) {
            var n: u32 = 0;
            const hr = read(self.stream, buf.ptr + done, @intCast(buf.len - done), &n);
            if (com.failed(hr)) return error.ReadFailed;
            if (n == 0) break;
            done += n;
        }
        return done;
    }
};

pub const Handler = struct {
    gpa: Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    lock: root.Lock = .{},
    stream: ?*com.IInStream = null,
    src: StreamSource = undefined,
    reader: ?archive.ArchiveReader = null,
    opts: Options = .{},

    // Interface sub-objects: one vtable pointer each, like C++ multiple inheritance.
    in_arc: com.IInArchive = .{ .vtable = &in_arc_vt },
    get_stream: com.IInArchiveGetStream = .{ .vtable = &get_stream_vt },
    out_arc: com.IOutArchive = .{ .vtable = &out_arc_vt },
    set_props: com.ISetProperties = .{ .vtable = &set_props_vt },

    pub fn create(gpa: Allocator) !*Handler {
        const h = try gpa.create(Handler);
        h.* = .{ .gpa = gpa };
        return h;
    }

    pub fn addRef(self: *Handler) u32 {
        return self.refs.fetchAdd(1, .monotonic) + 1;
    }

    pub fn release(self: *Handler) u32 {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return 1;
        self.closeArchive();
        self.gpa.destroy(self);
        return 0;
    }

    pub fn queryInterface(self: *Handler, iid: *const com.GUID, out: *?*anyopaque) HRESULT {
        out.* = null;
        const eq = com.guidEql;
        if (eq(iid, &com.IID_IUnknown) or eq(iid, &com.IID_IInArchive)) {
            out.* = &self.in_arc;
        } else if (eq(iid, &com.IID_IInArchiveGetStream)) {
            out.* = &self.get_stream;
        } else if (eq(iid, &com.IID_IOutArchive)) {
            out.* = &self.out_arc;
        } else if (eq(iid, &com.IID_ISetProperties)) {
            out.* = &self.set_props;
        } else {
            return com.E_NOINTERFACE;
        }
        _ = self.addRef();
        return S_OK;
    }

    fn closeArchive(self: *Handler) void {
        if (self.reader) |*r| r.deinit();
        self.reader = null;
        if (self.stream) |s| _ = s.release();
        self.stream = null;
    }

    fn source(self: *Handler, len: u64) archive.ArchiveSource {
        return .{ .custom = .{ .ctx = &self.src, .len = len, .readAt = StreamSource.readAt } };
    }

    // ---- IInArchive ---------------------------------------------------------

    fn open(self: *Handler, stream: *com.IInStream, open_callback: ?*com.IArchiveOpenCallback) HRESULT {
        // The signature lives at offset 0 only, so the stream start is the archive start.
        self.closeArchive();
        var end: u64 = 0;
        const hr = stream.vtable.methods.Seek(stream, 0, com.STREAM_SEEK_END, &end);
        if (com.failed(hr)) return hr;

        self.src = .{ .stream = stream };
        self.stream = stream;
        _ = stream.addRef();

        const gpa = self.gpa;
        const src = self.source(end);
        var password: ?[]u8 = null;
        defer if (password) |p| root.wipeFree(gpa, p);

        const reader = archive.openReader(gpa, root.io(), src, null) catch |err| blk: {
            if (err != error.PasswordRequired) {
                self.closeArchive();
                return openError(err);
            }
            // Encrypted archives keep the manifest under the key: ask the client for a password.
            const cb = open_callback orelse {
                self.closeArchive();
                return S_FALSE;
            };
            password = switch (requestPassword(gpa, cb)) {
                .ok => |p| p,
                .none => {
                    self.closeArchive();
                    return S_FALSE;
                },
                .cancel => |hr2| {
                    self.closeArchive();
                    return hr2;
                },
            };
            break :blk archive.openReader(gpa, root.io(), src, password) catch |err2| {
                self.closeArchive();
                return openError(err2);
            };
        };
        self.reader = reader;
        return S_OK;
    }

    fn close(self: *Handler) HRESULT {
        self.closeArchive();
        return S_OK;
    }

    fn getNumberOfItems(self: *Handler, num_items: *u32) HRESULT {
        num_items.* = if (self.reader) |*r| @intCast(r.entries.len) else 0;
        return S_OK;
    }

    fn getItemProperty(self: *Handler, index: u32, prop_id: u32, value: *com.PROPVARIANT) HRESULT {
        const r = if (self.reader) |*rr| rr else return com.E_FAIL;
        if (index >= r.entries.len) return com.E_INVALIDARG;
        const e = &r.entries[index];
        const gpa = self.gpa;
        value.setEmpty();
        switch (prop_id) {
            props.KPID_PATH => return setPathProp(gpa, value, e.path),
            props.KPID_IS_DIR => value.setBool(e.kind == .dir),
            props.KPID_SIZE => value.setU64(e.size),
            props.KPID_PACK_SIZE => value.setU64(packSizeOf(r, e)),
            props.KPID_MTIME => {
                if (e.mtime_ns != 0) {
                    const t = props.nsToFiletime(e.mtime_ns);
                    value.setFileTime(t.ft, t.ns_frac);
                }
            },
            props.KPID_POSIX_ATTRIB => value.setU32(posixModeOf(e)),
            props.KPID_SYMLINK => {
                if (e.kind == .symlink) return setPathProp(gpa, value, e.link_target);
            },
            props.KPID_BLOCK => {
                if (e.extents.len > 0) value.setU32(e.extents[0].block_idx);
            },
            props.KPID_BLAKE3 => {
                const hex = std.fmt.bytesToHex(e.blake3, .lower);
                value.setBstr(asciiBstr(&hex) orelse return com.E_OUTOFMEMORY);
            },
            else => {}, // VT_EMPTY: property not stored by this format
        }
        return S_OK;
    }

    fn extract(self: *Handler, indices: ?[*]const u32, num_items: u32, test_mode: i32, callback: *com.IArchiveExtractCallback) HRESULT {
        const r = if (self.reader) |*rr| rr else return com.E_FAIL;
        const gpa = self.gpa;
        const all = num_items == props.ALL_ITEMS;
        const count: usize = if (all) r.entries.len else num_items;
        if (!all and indices == null) return com.E_INVALIDARG;
        const list: []const u32 = if (all) &.{} else indices.?[0..count];

        var total: u64 = 0;
        for (0..count) |k| {
            const idx = itemIndex(all, list, k);
            if (idx >= r.entries.len) return com.E_INVALIDARG;
            total += r.entries[idx].size;
        }
        var hr = callback.vtable.methods.SetTotal(callback, total);
        if (com.failed(hr)) return hr;

        // A full test also verifies blocks that no entry references.
        var visited: ?[]bool = null;
        defer if (visited) |v| gpa.free(v);
        if (all) {
            visited = gpa.alloc(bool, r.blocks.len) catch return com.E_OUTOFMEMORY;
            @memset(visited.?, false);
        }

        const ask: i32 = if (test_mode != 0) props.ASK_TEST else props.ASK_EXTRACT;
        const cb = callback.vtable.methods;
        var done: u64 = 0;
        for (0..count) |k| {
            const idx = itemIndex(all, list, k);
            const e = &r.entries[idx];

            hr = cb.SetCompleted(callback, &done);
            if (com.failed(hr)) return hr;

            var out_stream: ?*com.ISequentialOutStream = null;
            hr = cb.GetStream(callback, idx, &out_stream, ask);
            if (hr != S_OK) return hr; // S_FALSE: the client reported a data error

            // Directories, and symlinks (their target travels in kpidSymLink).
            if (e.kind != .file) {
                hr = cb.PrepareOperation(callback, ask);
                if (com.failed(hr)) return hr;
                hr = cb.SetOperationResult(callback, props.OP_OK);
                if (com.failed(hr)) return hr;
                continue;
            }
            if (test_mode == 0 and out_stream == null) continue; // skipped by the client

            hr = cb.PrepareOperation(callback, ask);
            if (com.failed(hr)) {
                if (out_stream) |os| _ = os.release();
                return hr;
            }

            var sink = OutSink{ .stream = out_stream };
            self.lock.acquire();
            const res = archive.ArchiveReader.extractEntryTo(r, idx, archive.ByteSink{ .ctx = &sink, .write = OutSink.write });
            if (visited) |v| markVisited(e, v);
            self.lock.release();

            var op: i32 = props.OP_OK;
            if (res) |_| {} else |err| switch (err) {
                error.WriteFailed => {
                    if (out_stream) |os| _ = os.release();
                    return sink.hr;
                },
                error.OutOfMemory => {
                    if (out_stream) |os| _ = os.release();
                    return com.E_OUTOFMEMORY;
                },
                error.FileChecksumMismatch, error.BlockChecksumMismatch => op = props.OP_CRC_ERROR,
                error.AuthenticationFailed => op = props.OP_WRONG_PASSWORD,
                else => op = props.OP_DATA_ERROR,
            }
            if (out_stream) |os| _ = os.release();
            done += e.size;
            hr = cb.SetOperationResult(callback, op);
            if (com.failed(hr)) return hr;
        }

        if (visited) |v| {
            for (v, 0..) |seen, bi| {
                if (seen) continue;
                self.lock.acquire();
                const res = r.getBlock(@intCast(bi));
                self.lock.release();
                _ = res catch |err| {
                    return if (err == error.OutOfMemory) com.E_OUTOFMEMORY else com.E_FAIL;
                };
            }
        }
        return S_OK;
    }

    fn getArchiveProperty(self: *Handler, prop_id: u32, value: *com.PROPVARIANT) HRESULT {
        value.setEmpty();
        const r = if (self.reader) |*rr| rr else return S_OK;
        const gpa = self.gpa;
        switch (prop_id) {
            props.KPID_PHY_SIZE => value.setU64(r.file_size),
            props.KPID_HEADERS_SIZE => value.setU64(headersSize(r)),
            props.KPID_NUM_BLOCKS => value.setU32(@intCast(r.blocks.len)),
            props.KPID_METHOD => return setAscii(gpa, value, methodString(gpa, r) catch return com.E_OUTOFMEMORY),
            props.KPID_SOLID => value.setBool(r.fixed.isSolid()),
            props.KPID_ENCRYPTED => value.setBool(r.fixed.isEncrypted()),
            props.KPID_COMMENT => {
                if (r.fixed.isEncrypted()) {
                    const kdf = r.enc.?;
                    const s = std.fmt.allocPrint(gpa, "Argon2id t={d} m={d} KiB p={d}, XChaCha20-Poly1305, BLAKE3-256", .{ kdf.kdf_t, kdf.kdf_m_kib, kdf.kdf_p }) catch return com.E_OUTOFMEMORY;
                    defer gpa.free(s);
                    return setAscii(gpa, value, s);
                }
                return setAscii(gpa, value, "BLAKE3-256");
            },
            else => {},
        }
        return S_OK;
    }

    fn getStream(self: *Handler, index: u32, stream: *?*com.ISequentialInStream) HRESULT {
        const r = if (self.reader) |*rr| rr else return com.E_FAIL;
        if (index >= r.entries.len) return com.E_INVALIDARG;
        stream.* = null;
        if (r.entries[index].kind != .file) return S_FALSE;

        // The cursor is boxed so that `EntryStream` keeps the 8-byte alignment of its
        // interface sub-object (BLAKE3 state inside the cursor is more strongly aligned).
        const cursor = self.gpa.create(archive.EntryCursor) catch return com.E_OUTOFMEMORY;
        errdefer self.gpa.destroy(cursor);
        cursor.* = archive.EntryCursor.init(&self.reader.?, index);
        const es = self.gpa.create(EntryStream) catch return com.E_OUTOFMEMORY;
        es.* = .{ .handler = self, .cursor = cursor };
        _ = self.addRef(); // the stream keeps the handler (and its block cache) alive
        stream.* = &es.base;
        return S_OK;
    }

    // ---- IOutArchive / ISetProperties ----------------------------------------

    fn updateItems(self: *Handler, out_stream: *com.ISequentialOutStream, num_items: u32, callback: *com.IArchiveUpdateCallback) HRESULT {
        root.log("UpdateItems num={d}", .{num_items});
        var u = Update{ .h = self, .cb = callback, .out = out_stream };
        const hr = u.run(num_items);
        root.log("UpdateItems -> {x}", .{@as(u32, @bitCast(hr))});
        return hr;
    }

    fn getFileTimeType(self: *Handler, time_type: *u32) HRESULT {
        _ = self;
        time_type.* = props.FILETIME_TYPE_WINDOWS;
        return S_OK;
    }

    fn setProperties(self: *Handler, names: [*]const ?[*:0]const u16, values: [*]const com.PROPVARIANT, num_props: u32) HRESULT {
        var o = Options{};
        for (0..num_props) |i| {
            const name = names[i] orelse return com.E_INVALIDARG;
            const w = std.mem.span(name);
            const pv = &values[i];
            if (nameIs(w, "c") or nameIs(w, "codec") or nameIs(w, "m")) {
                const s = pv.asBstr() orelse return com.E_INVALIDARG;
                const utf8 = utf16ToUtf8(self.gpa, s) catch |err| return textError(err, com.E_OUTOFMEMORY);
                defer self.gpa.free(utf8);
                o.codec = codec.CodecChoice.parse(utf8) orelse return com.E_INVALIDARG;
                o.codec_explicit = true;
            } else if (nameIs(w, "b") or nameIs(w, "blocksize") or nameIs(w, "block")) {
                const bytes = (pv.asU64() orelse (sizeFromBstr(pv.asBstr()) orelse return com.E_INVALIDARG));
                o.block_size = @intCast(bytes);
            } else if (nameIs(w, "solid")) {
                o.solid = pv.asBool() orelse (boolFromBstr(pv.asBstr()) orelse return com.E_INVALIDARG);
            } else if (nameIs(w, "s")) {
                // 7-Zip's standard solid switch: `-ms=off` (=0), `-ms=on`, `-ms=16m`.
                if (pv.asBstr()) |s| {
                    if (nameIs(s, "on")) {
                        o.solid = true;
                    } else if (nameIs(s, "off")) {
                        o.solid = false;
                    } else if (sizeFromBstr(s)) |bytes| {
                        if (bytes == 0) o.solid = false else o.block_size = std.math.cast(usize, bytes) orelse return com.E_INVALIDARG;
                    } else return com.E_INVALIDARG;
                } else if (pv.asBool()) |b| {
                    o.solid = b;
                } else if (pv.asU64()) |bytes| {
                    if (bytes == 0) o.solid = false else o.block_size = std.math.cast(usize, bytes) orelse return com.E_INVALIDARG;
                } else return com.E_INVALIDARG;
            } else if (nameIs(w, "x") or nameIs(w, "level")) {
                // Level 0 means "store"; any other level keeps the codec (policy) untouched.
                if (!o.codec_explicit) {
                    const level = pv.asU64() orelse return com.E_INVALIDARG;
                    o.codec = if (level == 0) .store else .auto;
                }
            } else if (nameIs(w, "kdf")) {
                const s = pv.asBstr() orelse return com.E_INVALIDARG;
                if (nameIs(s, "standard")) {
                    o.kdf = crypto.KdfParams.standard;
                } else if (nameIs(s, "fast")) {
                    o.kdf = crypto.KdfParams.fast;
                } else return com.E_INVALIDARG;
            } else if (nameIs(w, "kdft")) {
                const t = pv.asU64() orelse return com.E_INVALIDARG;
                if (t < 1 or t > 64) return com.E_INVALIDARG;
                o.kdf.t = @intCast(t);
            } else if (nameIs(w, "kdfm")) {
                // Memory cost, as a byte size (`k`/`m`/`g` suffix allowed), stored in KiB.
                const bytes = pv.asU64() orelse (sizeFromBstr(pv.asBstr()) orelse return com.E_INVALIDARG);
                const kib = bytes / 1024;
                if (kib < 64 or kib > 2 * 1024 * 1024) return com.E_INVALIDARG;
                o.kdf.m_kib = @intCast(kib);
            } else if (nameIs(w, "kdfp")) {
                const p = pv.asU64() orelse return com.E_INVALIDARG;
                if (p < 1 or p > 64 or o.kdf.m_kib / 8 < p) return com.E_INVALIDARG;
                o.kdf.p = @intCast(p);
            }
            // Anything else (`mt`, `hc`, `he`, ...) does not apply to this format.
        }
        self.opts = o;
        return S_OK;
    }
};

// ---- vtables ----------------------------------------------------------------

fn asciiBstr(s: []const u8) com.BSTR {
    const a = root.gpa();
    const w = a.alloc(u16, s.len) catch return null;
    defer a.free(w);
    for (s, 0..) |c, i| w[i] = c;
    return com.bstrFromUtf16(w);
}

fn setAscii(gpa: Allocator, value: *com.PROPVARIANT, s: []const u8) HRESULT {
    const w = utf8ToUtf16(gpa, s) catch |err| return textError(err, com.E_OUTOFMEMORY);
    defer gpa.free(w);
    value.setBstr(com.bstrFromUtf16(w) orelse return com.E_OUTOFMEMORY);
    return S_OK;
}

/// Case-insensitive ASCII comparison of a UTF-16 string with a compile-time literal.
fn nameIs(w: []const u16, comptime ascii: []const u8) bool {
    if (w.len != ascii.len) return false;
    for (w, ascii) |c, a| {
        if (c >= 0x80) return false;
        if (std.ascii.toLower(@intCast(c)) != a) return false;
    }
    return true;
}

/// Parse a decimal byte size with an optional `k`/`m`/`g` suffix.
fn sizeFromBstr(w: ?[]const u16) ?u64 {
    const s = w orelse return null;
    var n: u64 = 0;
    var i: usize = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {
        n = std.math.add(u64, std.math.mul(u64, n, 10) catch return null, s[i] - '0') catch return null;
    }
    if (i == 0) return null;
    var mult: u64 = 1;
    if (i < s.len) {
        const c = std.ascii.toLower(@intCast(s[i]));
        i += 1;
        mult = switch (c) {
            'b' => 1,
            'k' => 1024,
            'm' => 1024 * 1024,
            'g' => 1024 * 1024 * 1024,
            else => return null,
        };
        if (i < s.len and std.ascii.toLower(@intCast(s[i])) == 'b') i += 1;
        if (i != s.len) return null;
    }
    return std.math.mul(u64, n, mult) catch null;
}

fn boolFromBstr(w: ?[]const u16) ?bool {
    const s = w orelse return null;
    if (nameIs(s, "on") or nameIs(s, "true") or nameIs(s, "yes") or nameIs(s, "1")) return true;
    if (nameIs(s, "off") or nameIs(s, "false") or nameIs(s, "no") or nameIs(s, "0")) return false;
    return null;
}

const in_arc_vt = com.IInArchive.VTable{
    .QueryInterface = inArcQueryInterface,
    .AddRef = inArcAddRef,
    .Release = inArcRelease,
    .methods = .{
        .Open = inArcOpen,
        .Close = inArcClose,
        .GetNumberOfItems = inArcGetNumberOfItems,
        .GetProperty = inArcGetProperty,
        .Extract = inArcExtract,
        .GetArchiveProperty = inArcGetArchiveProperty,
        .GetNumberOfProperties = inArcGetNumberOfProperties,
        .GetPropertyInfo = inArcGetPropertyInfo,
        .GetNumberOfArchiveProperties = inArcGetNumberOfArchiveProperties,
        .GetArchivePropertyInfo = inArcGetArchivePropertyInfo,
    },
};

const get_stream_vt = com.IInArchiveGetStream.VTable{
    .QueryInterface = getStreamQueryInterface,
    .AddRef = getStreamAddRef,
    .Release = getStreamRelease,
    .methods = .{ .GetStream = getStreamGetStream },
};

const out_arc_vt = com.IOutArchive.VTable{
    .QueryInterface = outArcQueryInterface,
    .AddRef = outArcAddRef,
    .Release = outArcRelease,
    .methods = .{
        .UpdateItems = outArcUpdateItems,
        .GetFileTimeType = outArcGetFileTimeType,
    },
};

const set_props_vt = com.ISetProperties.VTable{
    .QueryInterface = setPropsQueryInterface,
    .AddRef = setPropsAddRef,
    .Release = setPropsRelease,
    .methods = .{ .SetProperties = setPropsSetProperties },
};

/// Recover the `Handler` from one of its interface sub-objects.
fn handlerOf(comptime field: []const u8, comptime I: type, this: *anyopaque) *Handler {
    const iface: *I = @ptrCast(@alignCast(this));
    return @fieldParentPtr(field, iface);
}

fn inArcQueryInterface(this: *anyopaque, iid: *const com.GUID, out: *?*anyopaque) callconv(.winapi) HRESULT {
    return handlerOf("in_arc", com.IInArchive, this).queryInterface(iid, out);
}
fn inArcAddRef(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("in_arc", com.IInArchive, this).addRef();
}
fn inArcRelease(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("in_arc", com.IInArchive, this).release();
}
fn inArcOpen(this: *anyopaque, stream: *com.IInStream, max_check_start: ?*const u64, open_callback: ?*com.IArchiveOpenCallback) callconv(.winapi) HRESULT {
    _ = max_check_start; // the signature is only valid at the stream start
    return handlerOf("in_arc", com.IInArchive, this).open(stream, open_callback);
}
fn inArcClose(this: *anyopaque) callconv(.winapi) HRESULT {
    return handlerOf("in_arc", com.IInArchive, this).close();
}
fn inArcGetNumberOfItems(this: *anyopaque, num_items: *u32) callconv(.winapi) HRESULT {
    return handlerOf("in_arc", com.IInArchive, this).getNumberOfItems(num_items);
}
fn inArcGetProperty(this: *anyopaque, index: u32, prop_id: u32, value: *com.PROPVARIANT) callconv(.winapi) HRESULT {
    return handlerOf("in_arc", com.IInArchive, this).getItemProperty(index, prop_id, value);
}
fn inArcExtract(this: *anyopaque, indices: ?[*]const u32, num_items: u32, test_mode: i32, callback: *com.IArchiveExtractCallback) callconv(.winapi) HRESULT {
    return handlerOf("in_arc", com.IInArchive, this).extract(indices, num_items, test_mode, callback);
}
fn inArcGetArchiveProperty(this: *anyopaque, prop_id: u32, value: *com.PROPVARIANT) callconv(.winapi) HRESULT {
    return handlerOf("in_arc", com.IInArchive, this).getArchiveProperty(prop_id, value);
}
fn inArcGetNumberOfProperties(this: *anyopaque, num_props: *u32) callconv(.winapi) HRESULT {
    _ = this;
    num_props.* = item_prop_table.len;
    return S_OK;
}
fn inArcGetPropertyInfo(this: *anyopaque, index: u32, name: *com.BSTR, prop_id: *u32, var_type: *u16) callconv(.winapi) HRESULT {
    _ = this;
    if (index >= item_prop_table.len) return com.E_INVALIDARG;
    const p = item_prop_table[index];
    prop_id.* = p.id;
    var_type.* = p.vt;
    name.* = if (p.name) |n| asciiBstr(n) else null;
    if (p.name != null and name.* == null) return com.E_OUTOFMEMORY;
    return S_OK;
}
fn inArcGetNumberOfArchiveProperties(this: *anyopaque, num_props: *u32) callconv(.winapi) HRESULT {
    _ = this;
    num_props.* = archive_prop_table.len;
    return S_OK;
}
fn inArcGetArchivePropertyInfo(this: *anyopaque, index: u32, name: *com.BSTR, prop_id: *u32, var_type: *u16) callconv(.winapi) HRESULT {
    _ = this;
    if (index >= archive_prop_table.len) return com.E_INVALIDARG;
    const p = archive_prop_table[index];
    prop_id.* = p.id;
    var_type.* = p.vt;
    name.* = null;
    return S_OK;
}

fn getStreamQueryInterface(this: *anyopaque, iid: *const com.GUID, out: *?*anyopaque) callconv(.winapi) HRESULT {
    return handlerOf("get_stream", com.IInArchiveGetStream, this).queryInterface(iid, out);
}
fn getStreamAddRef(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("get_stream", com.IInArchiveGetStream, this).addRef();
}
fn getStreamRelease(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("get_stream", com.IInArchiveGetStream, this).release();
}
fn getStreamGetStream(this: *anyopaque, index: u32, stream: *?*com.ISequentialInStream) callconv(.winapi) HRESULT {
    return handlerOf("get_stream", com.IInArchiveGetStream, this).getStream(index, stream);
}

fn outArcQueryInterface(this: *anyopaque, iid: *const com.GUID, out: *?*anyopaque) callconv(.winapi) HRESULT {
    return handlerOf("out_arc", com.IOutArchive, this).queryInterface(iid, out);
}
fn outArcAddRef(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("out_arc", com.IOutArchive, this).addRef();
}
fn outArcRelease(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("out_arc", com.IOutArchive, this).release();
}
fn outArcUpdateItems(this: *anyopaque, out_stream: *com.ISequentialOutStream, num_items: u32, callback: *com.IArchiveUpdateCallback) callconv(.winapi) HRESULT {
    return handlerOf("out_arc", com.IOutArchive, this).updateItems(out_stream, num_items, callback);
}
fn outArcGetFileTimeType(this: *anyopaque, time_type: *u32) callconv(.winapi) HRESULT {
    return handlerOf("out_arc", com.IOutArchive, this).getFileTimeType(time_type);
}

fn setPropsQueryInterface(this: *anyopaque, iid: *const com.GUID, out: *?*anyopaque) callconv(.winapi) HRESULT {
    return handlerOf("set_props", com.ISetProperties, this).queryInterface(iid, out);
}
fn setPropsAddRef(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("set_props", com.ISetProperties, this).addRef();
}
fn setPropsRelease(this: *anyopaque) callconv(.winapi) u32 {
    return handlerOf("set_props", com.ISetProperties, this).release();
}
fn setPropsSetProperties(this: *anyopaque, names: [*]const ?[*:0]const u16, values: [*]const com.PROPVARIANT, num_props: u32) callconv(.winapi) HRESULT {
    return handlerOf("set_props", com.ISetProperties, this).setProperties(names, values, num_props);
}

// ---- Property tables and value helpers ----------------------------------------

const PropInfo = struct {
    id: u32,
    /// null: 7-Zip's built-in name for a standard property.
    name: ?[]const u8,
    vt: u16,
};

const item_prop_table = [_]PropInfo{
    .{ .id = props.KPID_PATH, .name = null, .vt = com.VT_BSTR },
    .{ .id = props.KPID_IS_DIR, .name = null, .vt = com.VT_BOOL },
    .{ .id = props.KPID_SIZE, .name = null, .vt = com.VT_UI8 },
    .{ .id = props.KPID_PACK_SIZE, .name = null, .vt = com.VT_UI8 },
    .{ .id = props.KPID_MTIME, .name = null, .vt = com.VT_FILETIME },
    .{ .id = props.KPID_POSIX_ATTRIB, .name = null, .vt = com.VT_UI4 },
    .{ .id = props.KPID_SYMLINK, .name = null, .vt = com.VT_BSTR },
    .{ .id = props.KPID_BLOCK, .name = null, .vt = com.VT_UI4 },
    .{ .id = props.KPID_BLAKE3, .name = "BLAKE3", .vt = com.VT_BSTR },
};

const archive_prop_table = [_]PropInfo{
    .{ .id = props.KPID_PHY_SIZE, .name = null, .vt = com.VT_UI8 },
    .{ .id = props.KPID_HEADERS_SIZE, .name = null, .vt = com.VT_UI8 },
    .{ .id = props.KPID_NUM_BLOCKS, .name = null, .vt = com.VT_UI4 },
    .{ .id = props.KPID_METHOD, .name = null, .vt = com.VT_BSTR },
    .{ .id = props.KPID_SOLID, .name = null, .vt = com.VT_BOOL },
    .{ .id = props.KPID_ENCRYPTED, .name = null, .vt = com.VT_BOOL },
    .{ .id = props.KPID_COMMENT, .name = null, .vt = com.VT_BSTR },
};

fn itemIndex(all: bool, list: []const u32, k: usize) u32 {
    return if (all) @intCast(k) else list[k];
}

fn markVisited(e: *const archive.ManifestEntry, visited: []bool) void {
    for (e.extents) |ex| visited[ex.block_idx] = true;
}

/// On-disk share of the solid blocks referenced by `e`.
fn packSizeOf(r: *const archive.ArchiveReader, e: *const archive.ManifestEntry) u64 {
    const tag: u64 = if (r.fixed.isEncrypted()) crypto.TAG_LEN else 0;
    var total: u64 = 0;
    for (e.extents) |ex| {
        const b = r.blocks[ex.block_idx];
        const stored: u64 = archive.BLOCK_HEADER_LEN + b.comp_size + tag;
        if (b.raw_size > 0) total += stored * ex.len / b.raw_size;
    }
    return total;
}

fn headersSize(r: *const archive.ArchiveReader) u64 {
    const enc_len: u64 = if (r.fixed.isEncrypted()) crypto.ENC_HEADER_LEN else 0;
    return archive.FIXED_HEADER_LEN + enc_len + archive.BLOCK_HEADER_LEN * @as(u64, r.blocks.len) + r.fixed.manifest_stored_size;
}

/// POSIX `st_mode` with the file-type bits (`S_IFREG` / `S_IFDIR` / `S_IFLNK`).
fn posixModeOf(e: *const archive.ManifestEntry) u32 {
    const type_bits: u32 = switch (e.kind) {
        .file => 0o100000,
        .dir => 0o040000,
        .symlink => 0o120000,
    };
    return type_bits | (e.mode & 0o777);
}

/// Codecs used by the data blocks, e.g. `FGP6+STORE`.
fn methodString(gpa: Allocator, r: *const archive.ArchiveReader) ![]u8 {
    var used: [3]bool = .{ false, false, false };
    for (r.blocks) |b| {
        used[@backingInt(b.codec)] = true;
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for ([_]codec.CodecId{ .fgp6, .mbw6, .store }) |c| {
        if (!used[@backingInt(c)]) continue;
        if (out.items.len > 0) try out.append(gpa, '+');
        for (c.name()) |ch| try out.append(gpa, std.ascii.toUpper(ch));
    }
    if (out.items.len == 0) try out.appendSlice(gpa, "STORE");
    return out.toOwnedSlice(gpa);
}

const PasswordResult = union(enum) { ok: []u8, none: void, cancel: HRESULT };

/// Ask an open callback for the archive password (UTF-8 bytes, as the ngarc CLI uses).
fn requestPassword(gpa: Allocator, cb: *com.IArchiveOpenCallback) PasswordResult {
    const p = com.queryInterface(com.ICryptoGetTextPassword, cb, &com.IID_ICryptoGetTextPassword) orelse return .none;
    defer _ = p.release();
    var bstr: com.BSTR = null;
    const hr = p.vtable.methods.CryptoGetTextPassword(p, &bstr);
    if (com.failed(hr)) return .{ .cancel = hr };
    defer com.freeBstr(bstr);
    const w = com.bstrSlice(bstr) orelse return .none;
    const pw = utf16ToUtf8(gpa, w) catch |err| return .{ .cancel = textError(err, com.E_OUTOFMEMORY) };
    return .{ .ok = pw };
}

/// Failures that mean "this stream is not a usable archive" are reported as `S_FALSE`.
fn openError(err: anyerror) HRESULT {
    return switch (err) {
        error.OutOfMemory => com.E_OUTOFMEMORY,
        error.AuthenticationFailed => com.E_PASSWORD_WRONG,
        else => S_FALSE,
    };
}

// ---- Entry stream (IInArchiveGetStream) ----------------------------------------

/// Sequential reader over one file entry; keeps a reference on its handler.
const EntryStream = struct {
    base: com.ISequentialInStream = .{ .vtable = &vtable },
    refs: std.atomic.Value(u32) = .init(1),
    handler: *Handler,
    cursor: *archive.EntryCursor,

    const vtable = com.ISequentialInStream.VTable{
        .QueryInterface = queryInterface,
        .AddRef = addRef,
        .Release = release,
        .methods = .{ .Read = read },
    };

    fn from(this: *anyopaque) *EntryStream {
        const iface: *com.ISequentialInStream = @ptrCast(@alignCast(this));
        return @fieldParentPtr("base", iface);
    }

    fn queryInterface(this: *anyopaque, iid: *const com.GUID, out: *?*anyopaque) callconv(.winapi) HRESULT {
        out.* = null;
        if (!com.guidEql(iid, &com.IID_IUnknown) and !com.guidEql(iid, &com.IID_ISequentialInStream)) return com.E_NOINTERFACE;
        out.* = this;
        _ = from(this).refs.fetchAdd(1, .monotonic);
        return S_OK;
    }
    fn addRef(this: *anyopaque) callconv(.winapi) u32 {
        return from(this).refs.fetchAdd(1, .monotonic) + 1;
    }
    fn release(this: *anyopaque) callconv(.winapi) u32 {
        const self = from(this);
        if (self.refs.fetchSub(1, .acq_rel) != 1) return 1;
        const gpa = self.handler.gpa;
        gpa.destroy(self.cursor);
        _ = self.handler.release();
        gpa.destroy(self);
        return 0;
    }
    fn read(this: *anyopaque, data: [*]u8, size: u32, processed: *u32) callconv(.winapi) HRESULT {
        const self = from(this);
        processed.* = 0;
        if (size == 0) return S_OK;
        self.handler.lock.acquire();
        const res = self.cursor.read(data[0..size]);
        self.handler.lock.release();
        const n = res catch |err| return if (err == error.OutOfMemory) com.E_OUTOFMEMORY else com.E_FAIL;
        processed.* = @intCast(n);
        return S_OK;
    }
};

// ---- Sinks -----------------------------------------------------------------------

/// Entry content -> 7-Zip extraction stream.
const OutSink = struct {
    stream: ?*com.ISequentialOutStream,
    hr: HRESULT = S_OK,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *OutSink = @ptrCast(@alignCast(ctx));
        const s = self.stream orelse return; // test mode: discard, only verify
        const hr = com.writeAll(s, bytes);
        if (com.failed(hr)) {
            self.hr = hr;
            return error.WriteFailed;
        }
    }
};

/// Archive bytes -> 7-Zip output stream.
///
/// The `.nga` fixed header is finalized only after all blocks are written, so it must land at
/// archive offset 0 afterwards: creation therefore requires a seekable (`IOutStream`) output,
/// like 7-Zip's own `.7z` handler.
const ArchiveOut = struct {
    gpa: Allocator,
    out: *com.ISequentialOutStream,
    seek: ?*com.IOutStream = null, // owned
    restrict: ?*com.IStreamSetRestriction = null, // owned
    base: u64 = 0,
    hr: HRESULT = S_OK,

    fn init(gpa: Allocator, out: *com.ISequentialOutStream) !ArchiveOut {
        var s = ArchiveOut{ .gpa = gpa, .out = out };
        errdefer s.deinit();

        s.seek = com.queryInterface(com.IOutStream, out, &com.IID_IOutStream);
        if (s.seek) |sk| {
            const hr = sk.vtable.methods.Seek(sk, 0, com.STREAM_SEEK_CUR, &s.base);
            if (com.failed(hr)) {
                _ = sk.release();
                s.seek = null;
                s.hr = hr;
                return s;
            }
            s.restrict = com.queryInterface(com.IStreamSetRestriction, out, &com.IID_IStreamSetRestriction);
            if (s.restrict) |rs| {
                // Tell the stream that [base, base+32) will be rewritten at the end.
                const set_hr = rs.vtable.methods.SetRestriction(rs, s.base, s.base + archive.FIXED_HEADER_LEN);
                if (com.failed(set_hr)) s.hr = set_hr;
            }
        } else {
            s.hr = com.E_NOTIMPL;
        }
        return s;
    }

    fn deinit(self: *ArchiveOut) void {
        if (self.seek) |s| _ = s.release();
        self.seek = null;
        if (self.restrict) |r| _ = r.release();
        self.restrict = null;
    }

    fn sink(self: *ArchiveOut) archive.ArchiveSink {
        return .{ .ctx = self, .write = write, .writeFixedHeader = writeFixedHeader };
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *ArchiveOut = @ptrCast(@alignCast(ctx));
        if (self.hr != S_OK) return error.WriteFailed;
        const hr = com.writeAll(self.out, bytes);
        if (com.failed(hr)) {
            self.hr = hr;
            return error.WriteFailed;
        }
    }

    fn writeFixedHeader(ctx: *anyopaque, hdr: []const u8) anyerror!void {
        const self: *ArchiveOut = @ptrCast(@alignCast(ctx));
        const header = hdr[0..archive.FIXED_HEADER_LEN];
        const sk = self.seek.?;
        var hr = sk.vtable.methods.Seek(sk, @bitCast(self.base), com.STREAM_SEEK_SET, null);
        if (com.failed(hr)) {
            self.hr = hr;
            return error.WriteFailed;
        }
        hr = com.writeAll(self.out, header);
        if (com.failed(hr)) {
            self.hr = hr;
            return error.WriteFailed;
        }
        if (self.restrict) |rs| {
            _ = rs.vtable.methods.SetRestriction(rs, 0, 0);
        }
    }
};

// ---- Archive update ---------------------------------------------------------------

const UpdateItem = struct {
    client_index: u32,
    new_data: bool,
    arc_index: u32, // entry in the open archive when `new_data` is false
    kind: meta.EntryKind,
    path: []u8 = &.{}, // POSIX, owned
    link_target: []u8 = &.{}, // owned
    mode: u32,
    mtime_ns: i64,
    size_hint: u64,
    incompressible: bool,

    fn deinit(self: *UpdateItem, gpa: Allocator) void {
        if (self.path.len > 0) gpa.free(self.path);
        if (self.link_target.len > 0) gpa.free(self.link_target);
    }
};

/// One update run: collects items from the callback, then packs them in one pass.
const Update = struct {
    h: *Handler,
    cb: *com.IArchiveUpdateCallback,
    out: *com.ISequentialOutStream,
    items: std.ArrayList(UpdateItem) = .empty,
    total: u64 = 0,
    total_known: bool = true,
    hr: HRESULT = S_OK, // last failure reported by a 7-Zip callback or stream

    fn run(u: *Update, num_items: u32) HRESULT {
        const gpa = u.h.gpa;
        defer {
            for (u.items.items) |*it| it.deinit(gpa);
            u.items.deinit(gpa);
        }

        if (com.failed(u.hr)) return u.hr;
        for (0..num_items) |i| {
            const it = u.gatherOne(@intCast(i)) catch |err| return u.errorResult(err, S_OK);
            if (it) |item| {
                u.items.append(gpa, item) catch |err| {
                    var owned = item;
                    owned.deinit(gpa);
                    return u.errorResult(err, S_OK);
                };
            }
        }

        var password: ?[]u8 = null;
        defer if (password) |p| root.wipeFree(gpa, p);
        const maybe_password = u.requestPassword() catch |err| return u.errorResult(err, S_OK);
        if (maybe_password) |p| password = p;

        // Processing order: directories and links in client order, then files grouped for
        // solid compression. Listing order stays the client order (see `packArchive`).
        const n = u.items.items.len;
        const order = gpa.alloc(u32, n) catch return com.E_OUTOFMEMORY;
        defer gpa.free(order);
        var k: usize = 0;
        for (u.items.items, 0..) |it, idx| {
            if (it.kind != .file) {
                order[k] = @intCast(idx);
                k += 1;
            }
        }
        const files_start = k;
        for (u.items.items, 0..) |it, idx| {
            if (it.kind == .file) {
                order[k] = @intCast(idx);
                k += 1;
            }
        }
        std.mem.sort(u32, order[files_start..], u.items.items, fileLess);

        const sources = gpa.alloc(ItemSource, n) catch return com.E_OUTOFMEMORY;
        defer gpa.free(sources);
        const inputs = gpa.alloc(archive.PackInput, n) catch return com.E_OUTOFMEMORY;
        defer gpa.free(inputs);
        for (u.items.items, 0..) |*it, idx| {
            sources[idx] = if (it.new_data)
                .{ .new = .{ .u = u, .client_index = it.client_index } }
            else
                .{ .old = .{ .h = u.h, .cursor = archive.EntryCursor.init(&u.h.reader.?, it.arc_index) } };
            inputs[idx] = .{
                .path = it.path,
                .kind = it.kind,
                .mode = it.mode,
                .mtime_ns = it.mtime_ns,
                .link_target = it.link_target,
                .incompressible = it.incompressible,
                .reader = if (it.kind == .file) .{ .ctx = &sources[idx], .read = ItemSource.read, .close = ItemSource.close } else null,
            };
        }

        if (u.total_known) {
            const hr = u.cb.vtable.methods.SetTotal(u.cb, u.total);
            if (com.failed(hr)) return hr;
        }

        const pack_opts = archive.PackOptions{
            .codec_choice = u.h.opts.codec,
            .solid = u.h.opts.solid,
            .block_size = u.h.opts.block_size,
            .kdf_params = u.h.opts.kdf,
            .password = password,
        };

        root.log("gathered {d} items, total={d}", .{ u.items.items.len, u.total });
        var sink = ArchiveOut.init(gpa, u.out) catch |err| return u.errorResult(err, com.E_FAIL);
        defer sink.deinit();
        if (com.failed(sink.hr)) return sink.hr;

        _ = archive.packArchive(gpa, root.io(), inputs, order, pack_opts, sink.sink(), .{
            .ctx = u,
            .update = progress,
        }) catch |err| return u.errorResult(err, sink.hr);
        root.log("pack done", .{});
        return S_OK;
    }

    /// `null` for items the format cannot store (alternate streams, anti-files).
    fn gatherOne(u: *Update, index: u32) !?UpdateItem {
        const gpa = u.h.gpa;
        const cb = u.cb.vtable.methods;

        var new_data: i32 = 0;
        var new_props: i32 = 0;
        var arc_index: u32 = 0;
        const hr0 = cb.GetUpdateItemInfo(u.cb, index, &new_data, &new_props, &arc_index);
        if (com.failed(hr0)) {
            u.hr = hr0;
            return error.Callback;
        }
        const nd = new_data != 0;
        const np = new_props != 0;
        if (!nd) {
            const r = if (u.h.reader) |*rr| rr else return error.BadState;
            if (arc_index >= r.entries.len) return error.BadState;
        }

        var it = UpdateItem{
            .client_index = index,
            .new_data = nd,
            .arc_index = arc_index,
            .kind = .file,
            .mode = 0o644,
            .mtime_ns = 0,
            .size_hint = 0,
            .incompressible = false,
        };
        errdefer it.deinit(gpa);

        if (!np) {
            // Unchanged item: reuse the properties stored in the archive.
            const e = &u.h.reader.?.entries[arc_index];
            it.kind = e.kind;
            it.mode = e.mode;
            it.mtime_ns = e.mtime_ns;
            it.size_hint = e.size;
            it.path = try gpa.dupe(u8, e.path);
            if (e.link_target.len > 0) it.link_target = try gpa.dupe(u8, e.link_target);
        } else {
            if (try u.getBool(index, props.KPID_IS_ANTI)) return error.SkipItem;
            if (try u.getBool(index, props.KPID_IS_ALT_STREAM)) return error.SkipItem;

            const is_dir = try u.getBool(index, props.KPID_IS_DIR);
            const link = try u.getString(index, props.KPID_SYMLINK);
            if (link.len > 0) {
                it.kind = .symlink;
                it.link_target = link;
                it.mode = 0o777;
            } else {
                gpa.free(link);
                it.kind = if (is_dir) .dir else .file;
            }
            if (try u.getNumber(index, props.KPID_POSIX_ATTRIB)) |pm| {
                it.mode = @intCast(pm & 0o777);
            } else if (try u.getNumber(index, props.KPID_ATTRIB)) |attr| {
                const readonly = (attr & 1) != 0; // FILE_ATTRIBUTE_READONLY
                it.mode = if (it.kind == .dir) (if (readonly) 0o555 else 0o755) else (if (readonly) 0o444 else 0o644);
            }
            if (try u.getTime(index, props.KPID_MTIME)) |ns| it.mtime_ns = ns;

            const raw_path = try u.getString(index, props.KPID_PATH);
            defer gpa.free(raw_path);
            it.path = try normalizeItemPath(gpa, raw_path);

            if (it.kind == .file) {
                if (try u.getNumber(index, props.KPID_SIZE)) |size| {
                    it.size_hint = size;
                } else {
                    u.total_known = false;
                }
            }
        }
        it.incompressible = codec.isIncompressibleExt(path_safety.extensionOf(it.path));
        u.total += it.size_hint;
        return it;
    }

    /// Fetch one property; the caller releases it with `com.clear`.
    fn prop(u: *Update, index: u32, prop_id: u32) !com.PROPVARIANT {
        var pv = com.PROPVARIANT{};
        const hr = u.cb.vtable.methods.GetProperty(u.cb, index, prop_id, &pv);
        if (com.failed(hr)) {
            u.hr = hr;
            return error.Callback;
        }
        return pv;
    }

    fn getBool(u: *Update, index: u32, prop_id: u32) !bool {
        var pv = try u.prop(index, prop_id);
        defer com.clear(&pv);
        return pv.asBool() orelse false;
    }

    fn getNumber(u: *Update, index: u32, prop_id: u32) !?u64 {
        var pv = try u.prop(index, prop_id);
        defer com.clear(&pv);
        return pv.asU64() orelse sizeFromBstr(pv.asBstr());
    }

    fn getTime(u: *Update, index: u32, prop_id: u32) !?i64 {
        var pv = try u.prop(index, prop_id);
        defer com.clear(&pv);
        if (pv.vt != com.VT_FILETIME) return null;
        // wReserved2 carries `ns % 100` only with 8/9-digit precision.
        const frac: u16 = if (pv.wReserved1 == 3 or pv.wReserved1 == 16 + 9) pv.wReserved2 else 0;
        return props.filetimeToNs(pv.value.filetime, frac);
    }

    /// UTF-8 of a string property, empty when the property is absent.
    fn getString(u: *Update, index: u32, prop_id: u32) ![]u8 {
        var pv = try u.prop(index, prop_id);
        defer com.clear(&pv);
        const w = pv.asBstr() orelse return try u.h.gpa.dupe(u8, "");
        return utf16ToUtf8(u.h.gpa, w) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidItem;
    }

    /// Ask the client for an archive password; `null` when none is defined.
    fn requestPassword(u: *Update) !?[]u8 {
        var bstr: com.BSTR = null;
        if (com.queryInterface(com.ICryptoGetTextPassword2, u.cb, &com.IID_ICryptoGetTextPassword2)) |p| {
            defer _ = p.release();
            var defined: i32 = 0;
            const hr = p.vtable.methods.CryptoGetTextPassword2(p, &defined, &bstr);
            if (com.failed(hr)) {
                u.hr = hr;
                return error.Callback;
            }
            defer com.freeBstr(bstr);
            if (defined == 0) return null;
            return decodePassword(u.h.gpa, bstr);
        }
        if (com.queryInterface(com.ICryptoGetTextPassword, u.cb, &com.IID_ICryptoGetTextPassword)) |p| {
            defer _ = p.release();
            const hr = p.vtable.methods.CryptoGetTextPassword(p, &bstr);
            if (com.failed(hr)) {
                u.hr = hr;
                return error.Callback;
            }
            defer com.freeBstr(bstr);
            return decodePassword(u.h.gpa, bstr);
        }
        return null;
    }

    fn progress(ctx: *anyopaque, packed_bytes: u64) anyerror!void {
        const u: *Update = @ptrCast(@alignCast(ctx));
        const hr = u.cb.vtable.methods.SetCompleted(u.cb, &packed_bytes);
        if (com.failed(hr)) {
            u.hr = hr;
            return error.Callback;
        }
    }

    /// Map an engine error to `HRESULT`; `write_hr` is the failure of the 7-Zip output stream.
    fn errorResult(u: *Update, err: anyerror, write_hr: HRESULT) HRESULT {
        return switch (err) {
            error.OutOfMemory => com.E_OUTOFMEMORY,
            error.Callback => u.hr,
            error.WriteFailed => write_hr,
            error.InvalidItem => com.E_INVALIDARG,
            else => com.E_FAIL,
        };
    }
};

fn decodePassword(gpa: Allocator, bstr: com.BSTR) !?[]u8 {
    const w = com.bstrSlice(bstr) orelse return null;
    return try utf16ToUtf8(gpa, w);
}

/// Solid ordering: compressible content first, then by extension (case-insensitive), then path.
fn fileLess(items: []const UpdateItem, a: u32, b: u32) bool {
    const x = &items[a];
    const y = &items[b];
    if (x.incompressible != y.incompressible) return !x.incompressible;
    const c = asciiOrderIgnoreCase(path_safety.extensionOf(x.path), path_safety.extensionOf(y.path));
    if (c != .eq) return c == .lt;
    return std.mem.order(u8, x.path, y.path) == .lt;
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

/// `dir\file` (as 7-Zip passes it) -> validated POSIX archive path `dir/file`.
fn normalizeItemPath(gpa: Allocator, raw: []const u8) ![]u8 {
    const s = try gpa.dupe(u8, raw);
    var owned = true;
    defer if (owned) gpa.free(s);
    for (s) |*c| {
        if (c.* == '\\') c.* = '/';
    }
    const trimmed = std.mem.trimEnd(u8, s, "/");
    const res = path_safety.normalizeArchivePath(gpa, trimmed) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidItem;
    owned = false;
    return res;
}

/// Input content for one item: new data from the update callback, or existing archive data.
const ItemSource = union(enum) {
    new: NewSource,
    old: OldSource,

    fn read(ctx: *anyopaque, buf: []u8) anyerror!usize {
        const self: *ItemSource = @ptrCast(@alignCast(ctx));
        return switch (self.*) {
            .new => |*s| s.read(buf),
            .old => |*s| s.read(buf),
        };
    }

    fn close(ctx: *anyopaque) void {
        const self: *ItemSource = @ptrCast(@alignCast(ctx));
        switch (self.*) {
            .new => |*s| s.close(),
            .old => {},
        }
    }
};

/// New item content pulled from `IArchiveUpdateCallback::GetStream`.
const NewSource = struct {
    u: *Update,
    client_index: u32,
    stream: ?*com.ISequentialInStream = null,
    opened: bool = false,
    ok: bool = true,

    fn read(self: *NewSource, buf: []u8) anyerror!usize {
        if (!self.opened) {
            self.opened = true;
            const cb = self.u.cb.vtable.methods;
            var stm: ?*com.ISequentialInStream = null;
            const hr = cb.GetStream(self.u.cb, self.client_index, &stm);
            if (hr == S_FALSE) {
                // The client cannot provide the file: the item is dropped from the archive.
                return error.SourceSkipped;
            }
            if (com.failed(hr)) {
                self.ok = false;
                self.u.hr = hr;
                return error.Callback;
            }
            self.stream = stm;
        }
        const stm = self.stream orelse return 0; // no stream: empty file
        if (buf.len == 0) return 0;
        var n: u32 = 0;
        const hr = stm.vtable.methods.Read(stm, buf.ptr, @intCast(buf.len), &n);
        if (com.failed(hr)) {
            self.ok = false;
            self.u.hr = hr;
            return error.Callback;
        }
        return n;
    }

    fn close(self: *NewSource) void {
        if (self.stream) |stm| _ = stm.release();
        self.stream = null;
        if (self.opened and self.ok) _ = self.u.cb.vtable.methods.SetOperationResult(self.u.cb, 0);
    }
};

/// Existing item content, re-packed from the open archive (hash-verified by the cursor).
const OldSource = struct {
    h: *Handler,
    cursor: archive.EntryCursor,

    fn read(self: *OldSource, buf: []u8) anyerror!usize {
        self.h.lock.acquire();
        defer self.h.lock.release();
        return self.cursor.read(buf);
    }
};
