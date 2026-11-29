//! `.nga` v1 Solid / Non-Solid Cross-Platform Archive Engine.
//!
//! Features:
//! - Dual next-gen compression codecs: Prototype 1 v6 (`FGP6`), Prototype 2 v6 (`MBW6`), `store`, `auto`, `best`.
//! - Bounded-RAM streaming pack & extract for files of ANY size (0 B to multi-GB via multi-block extents).
//! - Per-block AND per-file `BLAKE3-256` cryptographic integrity verification.
//! - Optional full archive + manifest authenticated encryption (`Argon2id` + `XChaCha20-Poly1305`)
//!   binding header, block indices, and lengths into AEAD AAD.
//! - Strict Zip-Slip prevention, symlink root-escape blocking, and symlink-parent traversal protection.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const path_safety = @import("path_safety.zig");
const meta = @import("meta.zig");
const crypto = @import("crypto.zig");
const codec = @import("codec.zig");
const walk = @import("walk.zig");

pub const MAGIC: [4]u8 = .{ 'N', 'G', 'A', '1' };
pub const FORMAT_VERSION: u16 = 1;
pub const FIXED_HEADER_LEN: usize = 32;
pub const BLOCK_HEADER_LEN: usize = 16;
pub const MANIFEST_HEADER_LEN: usize = 12;

pub const FLAG_ENCRYPTED: u16 = 0x0001;
pub const FLAG_SOLID: u16 = 0x0002;
pub const FLAG_HAS_SYMLINKS: u16 = 0x0004;

pub const MAX_BLOCK_CAP: usize = 32 * 1024 * 1024; // 32 MB max single block
pub const MAX_MANIFEST_RAW: usize = 128 * 1024 * 1024;

pub const FixedHeader = struct {
    version: u16 = FORMAT_VERSION,
    flags: u16 = 0,
    block_count: u32 = 0,
    entry_count: u32 = 0,
    manifest_offset: u64 = 0,
    manifest_stored_size: u64 = 0,

    pub fn isEncrypted(self: FixedHeader) bool {
        return (self.flags & FLAG_ENCRYPTED) != 0;
    }

    pub fn isSolid(self: FixedHeader) bool {
        return (self.flags & FLAG_SOLID) != 0;
    }

    pub fn hasSymlinks(self: FixedHeader) bool {
        return (self.flags & FLAG_HAS_SYMLINKS) != 0;
    }

    pub fn serialize(self: FixedHeader) [FIXED_HEADER_LEN]u8 {
        var out: [FIXED_HEADER_LEN]u8 = undefined;
        @memcpy(out[0..4], &MAGIC);
        std.mem.writeInt(u16, out[4..6], self.version, .little);
        std.mem.writeInt(u16, out[6..8], self.flags, .little);
        std.mem.writeInt(u32, out[8..12], self.block_count, .little);
        std.mem.writeInt(u32, out[12..16], self.entry_count, .little);
        std.mem.writeInt(u64, out[16..24], self.manifest_offset, .little);
        std.mem.writeInt(u64, out[24..32], self.manifest_stored_size, .little);
        return out;
    }

    pub fn parse(bytes: []const u8) !FixedHeader {
        if (bytes.len < FIXED_HEADER_LEN) return error.InvalidArchiveHeader;
        if (!std.mem.eql(u8, bytes[0..4], &MAGIC)) return error.InvalidArchiveMagic;
        const version = std.mem.readInt(u16, bytes[4..6], .little);
        if (version != FORMAT_VERSION) return error.UnsupportedArchiveVersion;
        return .{
            .version = version,
            .flags = std.mem.readInt(u16, bytes[6..8], .little),
            .block_count = std.mem.readInt(u32, bytes[8..12], .little),
            .entry_count = std.mem.readInt(u32, bytes[12..16], .little),
            .manifest_offset = std.mem.readInt(u64, bytes[16..24], .little),
            .manifest_stored_size = std.mem.readInt(u64, bytes[24..32], .little),
        };
    }
};

pub const BlockInfo = struct {
    file_offset: u64,
    codec: codec.CodecId,
    raw_size: u32,
    comp_size: u32,
    raw_blake3: [crypto.HASH_LEN]u8,
};

pub const Extent = struct {
    block_idx: u32,
    block_offset: u32,
    len: u32,
};

pub const ManifestEntry = struct {
    kind: meta.EntryKind,
    mode: u32,
    mtime_ns: i64,
    size: u64,
    blake3: [crypto.HASH_LEN]u8,
    path: []u8,
    link_target: []u8,
    extents: []Extent,

    pub fn deinit(self: ManifestEntry, gpa: Allocator) void {
        gpa.free(self.path);
        if (self.link_target.len > 0) gpa.free(self.link_target);
        if (self.extents.len > 0) gpa.free(self.extents);
    }
};

pub const PackOptions = struct {
    codec_choice: codec.CodecChoice = .auto,
    solid: bool = true,
    block_size: ?usize = null, // defaults to `codec_choice.defaultBlockSize()`
    password: ?[]const u8 = null,
    kdf_params: crypto.KdfParams = crypto.KdfParams.standard,
    follow_symlinks: bool = false,
    excludes: []const []const u8 = &.{},
    overwrite: bool = false,
};

pub const PackSummary = struct {
    files: usize = 0,
    dirs: usize = 0,
    symlinks: usize = 0,
    blocks: usize = 0,
    fgp6_blocks: usize = 0,
    mbw6_blocks: usize = 0,
    store_blocks: usize = 0,
    raw_bytes: u64 = 0,
    archive_bytes: u64 = 0,
    encrypted: bool = false,
    solid: bool = true,
};

pub const PublicHeader = struct {
    fixed: FixedHeader,
    enc: ?crypto.EncHeader,
    file_size: u64,
};

pub const ExtractOptions = struct {
    password: ?[]const u8 = null,
    overwrite: bool = false,
    preserve_meta: bool = true,
    allow_unsafe_symlinks: bool = false,
    filters: []const []const u8 = &.{},
};

pub const ExtractSummary = struct {
    files: usize = 0,
    dirs: usize = 0,
    symlinks: usize = 0,
    bytes_written: u64 = 0,
    blocks_decoded: usize = 0,
};

pub const VerifySummary = struct {
    files_verified: usize = 0,
    dirs_verified: usize = 0,
    symlinks_verified: usize = 0,
    blocks_verified: usize = 0,
    raw_bytes: u64 = 0,
};

fn buildBlockAad(block_idx: u32, blk_hdr: *const [BLOCK_HEADER_LEN]u8) [8 + 4 + BLOCK_HEADER_LEN]u8 {
    var aad: [8 + 4 + BLOCK_HEADER_LEN]u8 = undefined;
    @memcpy(aad[0..8], "NGA1-BLK");
    std.mem.writeInt(u32, aad[8..12], block_idx, .little);
    @memcpy(aad[12..][0..BLOCK_HEADER_LEN], blk_hdr);
    return aad;
}

fn buildManifestAad(
    fixed_bytes: *const [FIXED_HEADER_LEN]u8,
    enc_bytes: *const [crypto.ENC_HEADER_LEN]u8,
    man_hdr: *const [MANIFEST_HEADER_LEN]u8,
) [8 + FIXED_HEADER_LEN + crypto.ENC_HEADER_LEN + MANIFEST_HEADER_LEN]u8 {
    var aad: [8 + FIXED_HEADER_LEN + crypto.ENC_HEADER_LEN + MANIFEST_HEADER_LEN]u8 = undefined;
    @memcpy(aad[0..8], "NGA1-MAN");
    @memcpy(aad[8..][0..FIXED_HEADER_LEN], fixed_bytes);
    @memcpy(aad[8 + FIXED_HEADER_LEN ..][0..crypto.ENC_HEADER_LEN], enc_bytes);
    @memcpy(aad[8 + FIXED_HEADER_LEN + crypto.ENC_HEADER_LEN ..][0..MANIFEST_HEADER_LEN], man_hdr);
    return aad;
}

fn appendU8(list: *std.ArrayList(u8), gpa: Allocator, v: u8) !void {
    try list.append(gpa, v);
}
fn appendU16(list: *std.ArrayList(u8), gpa: Allocator, v: u16) !void {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .little);
    try list.appendSlice(gpa, &b);
}
fn appendU32(list: *std.ArrayList(u8), gpa: Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(gpa, &b);
}
fn appendU64(list: *std.ArrayList(u8), gpa: Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try list.appendSlice(gpa, &b);
}
fn appendI64(list: *std.ArrayList(u8), gpa: Allocator, v: i64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(i64, &b, v, .little);
    try list.appendSlice(gpa, &b);
}

fn serializeManifest(gpa: Allocator, blocks: []const BlockInfo, entries: []const ManifestEntry) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try appendU32(&out, gpa, @intCast(blocks.len));
    for (blocks) |b| {
        try appendU64(&out, gpa, b.file_offset);
        try appendU8(&out, gpa, @intFromEnum(b.codec));
        try appendU32(&out, gpa, b.raw_size);
        try appendU32(&out, gpa, b.comp_size);
        try out.appendSlice(gpa, &b.raw_blake3);
    }

    try appendU32(&out, gpa, @intCast(entries.len));
    for (entries) |e| {
        try appendU8(&out, gpa, @intFromEnum(e.kind));
        try appendU32(&out, gpa, e.mode);
        try appendI64(&out, gpa, e.mtime_ns);
        try appendU64(&out, gpa, e.size);
        try out.appendSlice(gpa, &e.blake3);
        try appendU16(&out, gpa, @intCast(e.path.len));
        try out.appendSlice(gpa, e.path);
        try appendU16(&out, gpa, @intCast(e.link_target.len));
        try out.appendSlice(gpa, e.link_target);
        try appendU32(&out, gpa, @intCast(e.extents.len));
        for (e.extents) |ex| {
            try appendU32(&out, gpa, ex.block_idx);
            try appendU32(&out, gpa, ex.block_offset);
            try appendU32(&out, gpa, ex.len);
        }
    }

    return try out.toOwnedSlice(gpa);
}

const Cursor = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn readSlice(self: *Cursor, n: usize) ![]const u8 {
        if (n > self.bytes.len - self.pos) return error.CorruptedManifest;
        const s = self.bytes[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }
    fn readU8(self: *Cursor) !u8 {
        return (try self.readSlice(1))[0];
    }
    fn readU16(self: *Cursor) !u16 {
        return std.mem.readInt(u16, (try self.readSlice(2))[0..2], .little);
    }
    fn readU32(self: *Cursor) !u32 {
        return std.mem.readInt(u32, (try self.readSlice(4))[0..4], .little);
    }
    fn readU64(self: *Cursor) !u64 {
        return std.mem.readInt(u64, (try self.readSlice(8))[0..8], .little);
    }
    fn readI64(self: *Cursor) !i64 {
        return std.mem.readInt(i64, (try self.readSlice(8))[0..8], .little);
    }
};

// ---- Pluggable I/O: the engine works on caller-supplied byte streams ----

/// Sequential output sink for archive bytes (filesystem, 7-Zip stream, memory, ...).
pub const ArchiveSink = struct {
    ctx: *anyopaque,
    /// Append `bytes` at the current end of the archive.
    write: *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!void,
    /// Deliver the final 32-byte `FixedHeader`; it must end up at archive offset 0
    /// after every `write` has been performed.
    writeFixedHeader: *const fn (ctx: *anyopaque, hdr: []const u8) anyerror!void,
};

/// `ArchiveSink` over an open archive file (positional writes; header patched at offset 0).
pub const FileSink = struct {
    file: Io.File,
    io: Io,
    offset: u64 = 0,

    pub fn sink(self: *FileSink) ArchiveSink {
        return .{ .ctx = self, .write = write, .writeFixedHeader = writeFixedHeader };
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *FileSink = @ptrCast(@alignCast(ctx));
        try self.file.writePositionalAll(self.io, bytes, self.offset);
        self.offset += bytes.len;
    }

    fn writeFixedHeader(ctx: *anyopaque, hdr: []const u8) anyerror!void {
        const self: *FileSink = @ptrCast(@alignCast(ctx));
        try self.file.writePositionalAll(self.io, hdr[0..FIXED_HEADER_LEN], 0);
    }
};

/// Random-access input for reading an archive.
pub const ArchiveSource = union(enum) {
    /// File handle owned by the reader: `ArchiveReader.deinit` closes it.
    file: Io.File,
    custom: Custom,

    pub const Custom = struct {
        ctx: *anyopaque,
        len: u64,
        /// Read up to `buf.len` bytes at absolute `offset`; returns bytes actually read.
        readAt: *const fn (ctx: *anyopaque, offset: u64, buf: []u8) anyerror!usize,
        /// Invoked exactly once by `ArchiveReader.deinit`.
        close: ?*const fn (ctx: *anyopaque) void = null,
    };

    fn length(self: ArchiveSource, io: Io) !u64 {
        return switch (self) {
            .file => |f| try f.length(io),
            .custom => |c| c.len,
        };
    }

    fn readAt(self: ArchiveSource, io: Io, offset: u64, buf: []u8) anyerror!usize {
        return switch (self) {
            .file => |f| try f.readPositionalAll(io, buf, offset),
            .custom => |c| try c.readAt(c.ctx, offset, buf),
        };
    }

    fn deinit(self: ArchiveSource, io: Io) void {
        switch (self) {
            .file => |f| f.close(io),
            .custom => |c| if (c.close) |close_fn| close_fn(c.ctx),
        }
    }
};

/// Sequential reader over one input file's content.
pub const SourceReader = struct {
    ctx: *anyopaque,
    /// Read up to `buf.len` bytes; `0` means end of file.
    /// Returning `error.SourceSkipped` on the first read omits the entry from the archive.
    read: *const fn (ctx: *anyopaque, buf: []u8) anyerror!usize,
    /// Invoked exactly once when the engine is done with this source (also on error).
    close: ?*const fn (ctx: *anyopaque) void = null,
};

/// `SourceReader` for a regular file under `dir`, opened lazily on the first read.
pub const FileSource = struct {
    io: Io,
    dir: Io.Dir,
    path: []const u8,
    file: ?Io.File = null,

    pub fn reader(self: *FileSource) SourceReader {
        return .{ .ctx = self, .read = read, .close = close };
    }

    fn read(ctx: *anyopaque, buf: []u8) anyerror!usize {
        const self: *FileSource = @ptrCast(@alignCast(ctx));
        if (self.file == null) self.file = try self.dir.openFile(self.io, self.path, .{});
        while (true) {
            const n = self.file.?.readStreaming(self.io, &.{buf}) catch |err| switch (err) {
                error.EndOfStream => return 0,
                else => return err,
            };
            if (n != 0) return n;
        }
    }

    fn close(ctx: *anyopaque) void {
        const self: *FileSource = @ptrCast(@alignCast(ctx));
        if (self.file) |f| {
            f.close(self.io);
            self.file = null;
        }
    }
};

/// One entry handed to `packArchive()`.
pub const PackInput = struct {
    /// Normalized POSIX relative path stored in the manifest.
    path: []const u8,
    kind: meta.EntryKind,
    mode: u32,
    mtime_ns: i64,
    link_target: []const u8 = &.{},
    /// Hint that the content is already compressed (isolates it into `store` blocks in solid mode).
    incompressible: bool = false,
    /// Required for `.file` entries.
    reader: ?SourceReader = null,
};

/// Progress notification for `packArchive()`.
pub const PackProgress = struct {
    ctx: *anyopaque,
    /// Called after each fully packed input with the total raw bytes packed so far.
    update: *const fn (ctx: *anyopaque, packed_bytes: u64) anyerror!void,
};

/// Push-style byte sink for entry content.
pub const ByteSink = struct {
    ctx: *anyopaque,
    write: *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!void,
};

const FileByteSink = struct {
    file: Io.File,
    io: Io,

    fn sink(self: *FileByteSink) ByteSink {
        return .{ .ctx = self, .write = write };
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *FileByteSink = @ptrCast(@alignCast(ctx));
        try self.file.writeStreamingAll(self.io, bytes);
    }
};

/// Pack `inputs` (files/directories/symlinks relative to `base_dir`) into `archive_path`.
pub fn packToFile(
    gpa: Allocator,
    io: Io,
    base_dir: Io.Dir,
    archive_path: []const u8,
    inputs: []const []const u8,
    opts: PackOptions,
) !PackSummary {
    if (inputs.len == 0) return error.NoInputPaths;

    // Check overwrite policy and capture archive inode/path for self-exclusion!
    var exclude_inode: ?Io.File.INode = null;
    if (base_dir.statFile(io, archive_path, .{ .follow_symlinks = false })) |st| {
        if (!opts.overwrite) return error.ArchiveAlreadyExists;
        exclude_inode = st.inode;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    var ex_arch_buf: ?[]u8 = null;
    defer if (ex_arch_buf) |b| gpa.free(b);
    if (!std.fs.path.isAbsolute(archive_path) and !std.mem.startsWith(u8, archive_path, "..")) {
        ex_arch_buf = path_safety.normalizeArchivePath(gpa, archive_path) catch null;
    }

    var collected = try walk.collectInputs(gpa, io, base_dir, inputs, .{
        .follow_symlinks = opts.follow_symlinks,
        .excludes = opts.excludes,
        .exclude_inode = exclude_inode,
        .exclude_archive_path = ex_arch_buf,
        .solid_sort = opts.solid,
    });
    defer {
        for (collected.items) |e| e.deinit(gpa);
        collected.deinit(gpa);
    }

    // Map the collected tree to engine inputs backed by lazily opened file readers.
    const pack_inputs = try gpa.alloc(PackInput, collected.items.len);
    defer gpa.free(pack_inputs);
    const sources = try gpa.alloc(FileSource, collected.items.len);
    defer gpa.free(sources);
    for (collected.items, 0..) |ce, i| {
        sources[i] = .{ .io = io, .dir = base_dir, .path = ce.source_path };
        pack_inputs[i] = .{
            .path = ce.archive_path,
            .kind = ce.kind,
            .mode = ce.mode,
            .mtime_ns = ce.mtime_ns,
            .link_target = ce.link_target,
            .incompressible = ce.incompressible,
            .reader = if (ce.kind == .file) sources[i].reader() else null,
        };
    }

    var out_file = try base_dir.createFile(io, archive_path, .{ .truncate = true });
    var file_closed = false;
    errdefer {
        if (!file_closed) out_file.close(io);
        base_dir.deleteFile(io, archive_path) catch {};
    }

    var file_sink = FileSink{ .file = out_file, .io = io };
    const summary = try packArchive(gpa, io, pack_inputs, null, opts, file_sink.sink(), null);

    out_file.close(io);
    file_closed = true;
    return summary;
}

/// Pack `inputs` into a `.nga` archive delivered through `sink`.
///
/// `order` selects the processing order (a permutation of indices into `inputs`, `null` =
/// natural order). The manifest always lists entries in `inputs` order, so a solid-optimized
/// processing order never changes the listing order.
pub fn packArchive(
    gpa: Allocator,
    io: Io,
    inputs: []const PackInput,
    order: ?[]const u32,
    opts: PackOptions,
    sink: ArchiveSink,
    progress: ?PackProgress,
) !PackSummary {
    if (order) |o| {
        if (o.len != inputs.len) return error.InvalidPackOrder;
    }

    const blk_cap: usize = blk: {
        const req = opts.block_size orelse opts.codec_choice.defaultBlockSize();
        break :blk std.math.clamp(req, 64 * 1024, MAX_BLOCK_CAP);
    };

    const is_enc = opts.password != null;
    var enc_hdr: ?crypto.EncHeader = null;
    var master_key: [crypto.KEY_LEN]u8 = @splat(0);
    defer crypto.wipeKey(&master_key);

    if (opts.password) |pw| {
        enc_hdr = crypto.EncHeader.initRandom(io, opts.kdf_params);
        master_key = try crypto.deriveKey(gpa, io, pw, &enc_hdr.?);
    }

    var blocks: std.ArrayList(BlockInfo) = .empty;
    defer blocks.deinit(gpa);

    // One manifest slot per input; entry order follows `inputs`, not the processing order.
    const manifest = try gpa.alloc(?ManifestEntry, inputs.len);
    defer {
        for (manifest) |slot| {
            if (slot) |e| e.deinit(gpa);
        }
        gpa.free(manifest);
    }
    @memset(manifest, null);
    var manifest_count: usize = 0;

    var summary = PackSummary{
        .encrypted = is_enc,
        .solid = opts.solid,
    };
    var has_symlinks = false;

    // Reusable solid block accumulation buffer
    var blk_buf: std.ArrayList(u8) = .empty;
    defer blk_buf.deinit(gpa);
    var blk_incomp_hint = false;

    var write_off: u64 = 0;

    const flushBlock = struct {
        fn run(
            a: Allocator,
            out: ArchiveSink,
            w_off: *u64,
            buf: *std.ArrayList(u8),
            incomp_hint: *bool,
            choice: codec.CodecChoice,
            encrypted: bool,
            key: [crypto.KEY_LEN]u8,
            eh: ?crypto.EncHeader,
            blks: *std.ArrayList(BlockInfo),
            sum: *PackSummary,
        ) !void {
            if (buf.items.len == 0) return;
            const raw = buf.items;
            const raw_hash = crypto.blake3Hash(raw);
            const block_idx: u32 = @intCast(blks.items.len);

            const comp = try codec.compressBlock(a, raw, choice, incomp_hint.*);
            defer comp.deinit(a);

            const comp_size: u32 = @intCast(comp.data.len);
            const payload_size: u32 = if (encrypted) comp_size + @as(u32, crypto.TAG_LEN) else comp_size;

            var bhdr: [BLOCK_HEADER_LEN]u8 = @splat(0);
            bhdr[0] = @intFromEnum(comp.codec);
            std.mem.writeInt(u32, bhdr[4..8], @intCast(raw.len), .little);
            std.mem.writeInt(u32, bhdr[8..12], comp_size, .little);
            std.mem.writeInt(u32, bhdr[12..16], payload_size, .little);

            const block_file_off = w_off.*;
            try out.write(out.ctx, &bhdr);
            w_off.* += BLOCK_HEADER_LEN;

            if (encrypted) {
                const nonce = crypto.deriveNonce(eh.?.base_nonce, crypto.DOMAIN_BLOCK, block_idx);
                const aad = buildBlockAad(block_idx, &bhdr);
                const ct = try crypto.encryptAlloc(a, key, nonce, comp.data, &aad);
                defer a.free(ct);
                try out.write(out.ctx, ct);
                w_off.* += ct.len;
            } else {
                try out.write(out.ctx, comp.data);
                w_off.* += comp.data.len;
            }

            try blks.append(a, .{
                .file_offset = block_file_off,
                .codec = comp.codec,
                .raw_size = @intCast(raw.len),
                .comp_size = comp_size,
                .raw_blake3 = raw_hash,
            });
            sum.blocks += 1;
            switch (comp.codec) {
                .fgp6 => sum.fgp6_blocks += 1,
                .mbw6 => sum.mbw6_blocks += 1,
                .store => sum.store_blocks += 1,
            }

            buf.clearRetainingCapacity();
            incomp_hint.* = false;
        }
    }.run;

    var read_chunk_buf: [65536]u8 = undefined;

    // Reserve 32-byte fixed header (patched once blocks + manifest are finalized)
    var placeholder_hdr: [FIXED_HEADER_LEN]u8 = @splat(0);
    try sink.write(sink.ctx, &placeholder_hdr);
    write_off += FIXED_HEADER_LEN;

    var enc_hdr_bytes: [crypto.ENC_HEADER_LEN]u8 = @splat(0);
    if (enc_hdr) |eh| {
        enc_hdr_bytes = eh.serialize();
        try sink.write(sink.ctx, &enc_hdr_bytes);
        write_off += crypto.ENC_HEADER_LEN;
    }

    for (0..inputs.len) |step| {
        const in_idx: usize = if (order) |o| o[step] else step;
        if (in_idx >= inputs.len) return error.InvalidPackOrder;
        const item = &inputs[in_idx];

        switch (item.kind) {
            .dir => {
                const path_dup = try gpa.dupe(u8, item.path);
                manifest[in_idx] = .{
                    .kind = .dir,
                    .mode = item.mode,
                    .mtime_ns = item.mtime_ns,
                    .size = 0,
                    .blake3 = @splat(0),
                    .path = path_dup,
                    .link_target = &.{},
                    .extents = &.{},
                };
                manifest_count += 1;
                summary.dirs += 1;
            },
            .symlink => {
                has_symlinks = true;
                const path_dup = try gpa.dupe(u8, item.path);
                errdefer gpa.free(path_dup);
                const target_dup = try gpa.dupe(u8, item.link_target);
                manifest[in_idx] = .{
                    .kind = .symlink,
                    .mode = item.mode,
                    .mtime_ns = item.mtime_ns,
                    .size = 0,
                    .blake3 = @splat(0),
                    .path = path_dup,
                    .link_target = target_dup,
                    .extents = &.{},
                };
                manifest_count += 1;
                summary.symlinks += 1;
            },
            .file => {
                const src = item.reader orelse return error.NoSourceReader;
                defer if (src.close) |close_fn| close_fn(src.ctx);

                // Separate compressible vs incompressible extensions into clean blocks in solid mode!
                if (blk_buf.items.len > 0 and (!opts.solid or blk_incomp_hint != item.incompressible)) {
                    try flushBlock(gpa, sink, &write_off, &blk_buf, &blk_incomp_hint, opts.codec_choice, is_enc, master_key, enc_hdr, &blocks, &summary);
                }
                if (blk_buf.items.len == 0) blk_incomp_hint = item.incompressible;

                var file_hasher = crypto.Blake3.init(.{});
                var file_extents: std.ArrayList(Extent) = .empty;
                defer file_extents.deinit(gpa);

                var total_read: u64 = 0;
                var skipped = false;
                while (true) {
                    const n = src.read(src.ctx, &read_chunk_buf) catch |err| switch (err) {
                        error.SourceSkipped => blk: {
                            skipped = true;
                            break :blk 0;
                        },
                        else => return err,
                    };
                    // A source may only be dropped before any of its bytes entered a block.
                    if (skipped and total_read != 0) return error.SourceSkipped;
                    if (n == 0) break;
                    const slice = read_chunk_buf[0..n];
                    file_hasher.update(slice);
                    total_read += n;

                    var s_off: usize = 0;
                    while (s_off < slice.len) {
                        if (blk_buf.items.len == blk_cap) {
                            try flushBlock(gpa, sink, &write_off, &blk_buf, &blk_incomp_hint, opts.codec_choice, is_enc, master_key, enc_hdr, &blocks, &summary);
                            blk_incomp_hint = item.incompressible;
                        }
                        const avail = blk_cap - blk_buf.items.len;
                        const take = @min(avail, slice.len - s_off);
                        const cur_blk_idx: u32 = @intCast(blocks.items.len);
                        const cur_blk_off: u32 = @intCast(blk_buf.items.len);

                        try blk_buf.appendSlice(gpa, slice[s_off .. s_off + take]);

                        // Coalesce contiguous extent inside the same block!
                        if (file_extents.items.len > 0) {
                            const last = &file_extents.items[file_extents.items.len - 1];
                            if (last.block_idx == cur_blk_idx and last.block_offset + last.len == cur_blk_off) {
                                last.len += @intCast(take);
                            } else {
                                try file_extents.append(gpa, .{ .block_idx = cur_blk_idx, .block_offset = cur_blk_off, .len = @intCast(take) });
                            }
                        } else {
                            try file_extents.append(gpa, .{ .block_idx = cur_blk_idx, .block_offset = cur_blk_off, .len = @intCast(take) });
                        }
                        s_off += take;
                    }
                }
                if (skipped) continue;

                var fhash: [crypto.HASH_LEN]u8 = undefined;
                file_hasher.final(&fhash);

                {
                    const path_dup = try gpa.dupe(u8, item.path);
                    errdefer gpa.free(path_dup);
                    const exts_owned = try file_extents.toOwnedSlice(gpa);
                    errdefer gpa.free(exts_owned);
                    manifest[in_idx] = .{
                        .kind = .file,
                        .mode = item.mode,
                        .mtime_ns = item.mtime_ns,
                        .size = total_read,
                        .blake3 = fhash,
                        .path = path_dup,
                        .link_target = &.{},
                        .extents = exts_owned,
                    };
                }
                manifest_count += 1;
                summary.files += 1;
                summary.raw_bytes += total_read;

                if (!opts.solid and blk_buf.items.len > 0) {
                    try flushBlock(gpa, sink, &write_off, &blk_buf, &blk_incomp_hint, opts.codec_choice, is_enc, master_key, enc_hdr, &blocks, &summary);
                }
            },
        }

        if (progress) |p| try p.update(p.ctx, summary.raw_bytes);
    }

    // Flush final solid block
    if (blk_buf.items.len > 0) {
        try flushBlock(gpa, sink, &write_off, &blk_buf, &blk_incomp_hint, opts.codec_choice, is_enc, master_key, enc_hdr, &blocks, &summary);
    }

    // Compact the manifest slots into `inputs` order (ownership moves to `manifest_entries`).
    const manifest_entries = try gpa.alloc(ManifestEntry, manifest_count);
    defer {
        for (manifest_entries) |e| e.deinit(gpa);
        gpa.free(manifest_entries);
    }
    {
        var k: usize = 0;
        for (manifest) |*slot| {
            if (slot.*) |e| {
                manifest_entries[k] = e;
                k += 1;
                slot.* = null;
            }
        }
    }

    // Serialize & compress manifest (fgp6 or store fallback)
    const raw_manifest = try serializeManifest(gpa, blocks.items, manifest_entries);
    defer gpa.free(raw_manifest);

    const comp_manifest = try codec.compressBlock(gpa, raw_manifest, .fgp6, false);
    defer comp_manifest.deinit(gpa);

    var man_hdr: [MANIFEST_HEADER_LEN]u8 = @splat(0);
    man_hdr[0] = @intFromEnum(comp_manifest.codec);
    std.mem.writeInt(u32, man_hdr[4..8], @intCast(raw_manifest.len), .little);
    std.mem.writeInt(u32, man_hdr[8..12], @intCast(comp_manifest.data.len), .little);

    const manifest_offset = write_off;
    const manifest_stored_size: u64 = MANIFEST_HEADER_LEN + comp_manifest.data.len + (if (is_enc) crypto.TAG_LEN else crypto.HASH_LEN);

    var flags: u16 = 0;
    if (is_enc) flags |= FLAG_ENCRYPTED;
    if (opts.solid) flags |= FLAG_SOLID;
    if (has_symlinks) flags |= FLAG_HAS_SYMLINKS;

    const final_fixed = FixedHeader{
        .version = FORMAT_VERSION,
        .flags = flags,
        .block_count = @intCast(blocks.items.len),
        .entry_count = @intCast(manifest_entries.len),
        .manifest_offset = manifest_offset,
        .manifest_stored_size = manifest_stored_size,
    };
    const final_fixed_bytes = final_fixed.serialize();

    // Write manifest section
    try sink.write(sink.ctx, &man_hdr);
    write_off += MANIFEST_HEADER_LEN;

    if (is_enc) {
        const nonce = crypto.deriveNonce(enc_hdr.?.base_nonce, crypto.DOMAIN_MANIFEST, 0);
        const aad = buildManifestAad(&final_fixed_bytes, &enc_hdr_bytes, &man_hdr);
        const ct = try crypto.encryptAlloc(gpa, master_key, nonce, comp_manifest.data, &aad);
        defer gpa.free(ct);
        try sink.write(sink.ctx, ct);
        write_off += ct.len;
    } else {
        try sink.write(sink.ctx, comp_manifest.data);
        write_off += comp_manifest.data.len;
        const man_hash = crypto.blake3Hash(raw_manifest);
        try sink.write(sink.ctx, &man_hash);
        write_off += crypto.HASH_LEN;
    }

    // Patch final 32-byte fixed header at offset 0
    try sink.writeFixedHeader(sink.ctx, &final_fixed_bytes);

    summary.archive_bytes = write_off;
    return summary;
}

/// Read public archive metadata without requiring a password (`ngarc info`).
pub fn peekHeader(io: Io, base_dir: Io.Dir, archive_path: []const u8) !PublicHeader {
    var file = try base_dir.openFile(io, archive_path, .{});
    defer file.close(io);

    const file_size = try file.length(io);
    if (file_size < FIXED_HEADER_LEN) return error.InvalidArchiveHeader;

    var fbuf: [FIXED_HEADER_LEN]u8 = undefined;
    if (try file.readPositionalAll(io, &fbuf, 0) != FIXED_HEADER_LEN) return error.InvalidArchiveHeader;
    const fixed = try FixedHeader.parse(&fbuf);

    var enc: ?crypto.EncHeader = null;
    if (fixed.isEncrypted()) {
        if (file_size < FIXED_HEADER_LEN + crypto.ENC_HEADER_LEN) return error.InvalidEncryptionHeader;
        var ebuf: [crypto.ENC_HEADER_LEN]u8 = undefined;
        if (try file.readPositionalAll(io, &ebuf, FIXED_HEADER_LEN) != crypto.ENC_HEADER_LEN) return error.InvalidEncryptionHeader;
        enc = try crypto.EncHeader.parse(&ebuf);
    }

    return .{
        .fixed = fixed,
        .enc = enc,
        .file_size = file_size,
    };
}

/// Open an archive from any random-access source and parse + authenticate its manifest.
///
/// The reader takes ownership of `src`: it is released by `ArchiveReader.deinit`, and also
/// when opening fails.
pub fn openReader(gpa: Allocator, io: Io, src: ArchiveSource, password: ?[]const u8) !ArchiveReader {
    var r = ArchiveReader{
        .gpa = gpa,
        .io = io,
        .src = src,
        .file_size = 0,
        .fixed = .{},
        .enc = null,
        .key = @splat(0),
        .blocks = &.{},
        .entries = &.{},
    };
    errdefer crypto.wipeKey(&r.key);
    errdefer src.deinit(io);

    const file_size = try src.length(io);
    r.file_size = file_size;
    if (file_size < FIXED_HEADER_LEN) return error.InvalidArchiveHeader;

    var fbuf: [FIXED_HEADER_LEN]u8 = undefined;
    try r.readExactAt(0, &fbuf, error.InvalidArchiveHeader);
    const fixed = try FixedHeader.parse(&fbuf);

    var enc: ?crypto.EncHeader = null;
    var enc_bytes: [crypto.ENC_HEADER_LEN]u8 = @splat(0);

    if (fixed.isEncrypted()) {
        if (file_size < FIXED_HEADER_LEN + crypto.ENC_HEADER_LEN) return error.InvalidEncryptionHeader;
        try r.readExactAt(FIXED_HEADER_LEN, &enc_bytes, error.InvalidEncryptionHeader);
        enc = try crypto.EncHeader.parse(&enc_bytes);
        const pw = password orelse return error.PasswordRequired;
        r.key = try crypto.deriveKey(gpa, io, pw, &enc.?);
    }
    r.fixed = fixed;
    r.enc = enc;

    // Validate manifest bounds
    if (fixed.manifest_stored_size < MANIFEST_HEADER_LEN or
        fixed.manifest_offset > file_size or
        fixed.manifest_stored_size > file_size - fixed.manifest_offset or
        fixed.manifest_stored_size > MAX_MANIFEST_RAW + MANIFEST_HEADER_LEN + crypto.HASH_LEN)
    {
        return error.CorruptedManifest;
    }

    const man_buf = try gpa.alloc(u8, @intCast(fixed.manifest_stored_size));
    defer gpa.free(man_buf);
    try r.readExactAt(fixed.manifest_offset, man_buf, error.CorruptedManifest);

    const man_hdr: *const [MANIFEST_HEADER_LEN]u8 = man_buf[0..MANIFEST_HEADER_LEN];
    const man_codec = codec.CodecId.fromByte(man_hdr[0]) orelse return error.CorruptedManifest;
    const man_raw_size = std.mem.readInt(u32, man_hdr[4..8], .little);
    const man_comp_size = std.mem.readInt(u32, man_hdr[8..12], .little);
    if (man_raw_size > MAX_MANIFEST_RAW) return error.CorruptedManifest;

    const body = man_buf[MANIFEST_HEADER_LEN..];
    var comp_manifest_bytes: []u8 = undefined;
    var owned_comp = false;
    defer if (owned_comp) gpa.free(comp_manifest_bytes);

    var expected_man_hash: ?[crypto.HASH_LEN]u8 = null;

    if (fixed.isEncrypted()) {
        if (body.len != @as(usize, man_comp_size) + crypto.TAG_LEN) return error.CorruptedManifest;
        const nonce = crypto.deriveNonce(enc.?.base_nonce, crypto.DOMAIN_MANIFEST, 0);
        const aad = buildManifestAad(&fbuf, &enc_bytes, man_hdr);
        comp_manifest_bytes = try crypto.decryptAlloc(gpa, r.key, nonce, body, &aad);
        owned_comp = true;
    } else {
        if (body.len != @as(usize, man_comp_size) + crypto.HASH_LEN) return error.CorruptedManifest;
        comp_manifest_bytes = @constCast(body[0..man_comp_size]);
        expected_man_hash = body[man_comp_size..][0..crypto.HASH_LEN].*;
    }

    const raw_manifest = try codec.decompressBlock(gpa, man_codec, comp_manifest_bytes, man_raw_size);
    defer gpa.free(raw_manifest);

    if (expected_man_hash) |ehash| {
        const actual = crypto.blake3Hash(raw_manifest);
        if (!crypto.blake3Equal(actual, ehash)) return error.ManifestChecksumMismatch;
    }

    // Parse block_table + entries strictly
    var cur = Cursor{ .bytes = raw_manifest };
    const block_count = try cur.readU32();
    if (block_count != fixed.block_count) return error.CorruptedManifest;

    const min_blk_off: u64 = FIXED_HEADER_LEN + @as(u64, if (fixed.isEncrypted()) crypto.ENC_HEADER_LEN else 0);
    const blocks = try gpa.alloc(BlockInfo, block_count);
    errdefer gpa.free(blocks);
    for (blocks) |*b| {
        const foff = try cur.readU64();
        const cid = codec.CodecId.fromByte(try cur.readU8()) orelse return error.CorruptedManifest;
        const rsz = try cur.readU32();
        const csz = try cur.readU32();
        const hslice = try cur.readSlice(crypto.HASH_LEN);
        const stored_sz: u64 = BLOCK_HEADER_LEN + @as(u64, csz) + @as(u64, if (fixed.isEncrypted()) crypto.TAG_LEN else 0);
        if (rsz > MAX_BLOCK_CAP or foff < min_blk_off or foff > fixed.manifest_offset or stored_sz > fixed.manifest_offset - foff) {
            return error.CorruptedManifest;
        }
        b.* = .{
            .file_offset = foff,
            .codec = cid,
            .raw_size = rsz,
            .comp_size = csz,
            .raw_blake3 = hslice[0..crypto.HASH_LEN].*,
        };
    }

    const entry_count = try cur.readU32();
    if (entry_count != fixed.entry_count) return error.CorruptedManifest;

    const entries = try gpa.alloc(ManifestEntry, entry_count);
    var entries_init: usize = 0;
    errdefer {
        for (entries[0..entries_init]) |e| e.deinit(gpa);
        gpa.free(entries);
    }

    for (0..entry_count) |idx| {
        const kind = meta.EntryKind.fromByte(try cur.readU8()) orelse return error.CorruptedManifest;
        const mode = try cur.readU32();
        const mtime_ns = try cur.readI64();
        const size = try cur.readU64();
        const fhash_s = try cur.readSlice(crypto.HASH_LEN);
        const path_len = try cur.readU16();
        const path_s = try cur.readSlice(path_len);
        try path_safety.validateArchivePath(path_s, false);

        const link_len = try cur.readU16();
        const link_s = try cur.readSlice(link_len);
        if (kind != .symlink and link_len != 0) return error.CorruptedManifest;

        const ext_cnt = try cur.readU32();
        if (kind != .file and ext_cnt != 0) return error.CorruptedManifest;

        const path_owned = try gpa.dupe(u8, path_s);
        errdefer gpa.free(path_owned);
        const link_owned: []u8 = if (link_len > 0) try gpa.dupe(u8, link_s) else &.{};
        errdefer if (link_owned.len > 0) gpa.free(link_owned);

        const exts: []Extent = if (ext_cnt > 0) try gpa.alloc(Extent, ext_cnt) else &.{};
        errdefer if (exts.len > 0) gpa.free(exts);

        var ext_sum: u64 = 0;
        for (exts) |*ex| {
            const bi = try cur.readU32();
            const bo = try cur.readU32();
            const ln = try cur.readU32();
            if (bi >= block_count) return error.CorruptedManifest;
            if (@as(u64, bo) + @as(u64, ln) > blocks[bi].raw_size) return error.CorruptedManifest;
            ex.* = .{ .block_idx = bi, .block_offset = bo, .len = ln };
            ext_sum += ln;
        }
        if (kind == .file and ext_sum != size) return error.CorruptedManifest;

        entries[idx] = .{
            .kind = kind,
            .mode = mode,
            .mtime_ns = mtime_ns,
            .size = size,
            .blake3 = fhash_s[0..crypto.HASH_LEN].*,
            .path = path_owned,
            .link_target = link_owned,
            .extents = exts,
        };
        entries_init += 1;
    }
    if (cur.pos != raw_manifest.len) return error.CorruptedManifest;

    r.blocks = blocks;
    r.entries = entries;
    return r;
}

/// Opened `.nga` archive with parsed, authenticated manifest and single-block cache.
pub const ArchiveReader = struct {
    gpa: Allocator,
    io: Io,
    src: ArchiveSource,
    file_size: u64,
    fixed: FixedHeader,
    enc: ?crypto.EncHeader,
    key: [crypto.KEY_LEN]u8,
    blocks: []BlockInfo,
    entries: []ManifestEntry,

    // 1-block cache so extracting hundreds of files from a solid block decodes it ONCE!
    cached_block_idx: ?u32 = null,
    cached_block_data: ?[]u8 = null,
    blocks_decoded: usize = 0,

    /// Open the archive file `archive_path` (relative to `base_dir`).
    pub fn open(
        gpa: Allocator,
        io: Io,
        base_dir: Io.Dir,
        archive_path: []const u8,
        password: ?[]const u8,
    ) !ArchiveReader {
        const file = try base_dir.openFile(io, archive_path, .{});
        return openReader(gpa, io, .{ .file = file }, password);
    }

    pub fn deinit(self: *ArchiveReader) void {
        if (self.cached_block_data) |b| self.gpa.free(b);
        for (self.entries) |e| e.deinit(self.gpa);
        self.gpa.free(self.entries);
        self.gpa.free(self.blocks);
        crypto.wipeKey(&self.key);
        self.src.deinit(self.io);
    }

    /// Read exactly `buf.len` bytes at `offset`, returning `short` when the source ends early.
    fn readExactAt(self: *ArchiveReader, offset: u64, buf: []u8, short: anyerror) !void {
        if (try self.src.readAt(self.io, offset, buf) != buf.len) return short;
    }

    /// Decode (or return cached) uncompressed bytes of block `block_idx`,
    /// verifying AEAD authentication tag (if encrypted) AND BLAKE3-256 hash!
    pub fn getBlock(self: *ArchiveReader, block_idx: u32) ![]const u8 {
        if (self.cached_block_idx) |ci| {
            if (ci == block_idx) return self.cached_block_data.?;
        }
        if (block_idx >= self.blocks.len) return error.CorruptedManifest;
        const bi = self.blocks[block_idx];

        const is_enc = self.fixed.isEncrypted();
        const expected_payload_sz: u32 = if (is_enc)
            std.math.add(u32, bi.comp_size, @as(u32, crypto.TAG_LEN)) catch return error.CorruptedBlock
        else
            bi.comp_size;

        var bhdr: [BLOCK_HEADER_LEN]u8 = undefined;
        try self.readExactAt(bi.file_offset, &bhdr, error.CorruptedBlock);
        const disk_codec = codec.CodecId.fromByte(bhdr[0]) orelse return error.CorruptedBlock;
        const disk_raw = std.mem.readInt(u32, bhdr[4..8], .little);
        const disk_comp = std.mem.readInt(u32, bhdr[8..12], .little);
        const disk_pay = std.mem.readInt(u32, bhdr[12..16], .little);
        if (disk_codec != bi.codec or disk_raw != bi.raw_size or disk_comp != bi.comp_size or disk_pay != expected_payload_sz) {
            return error.CorruptedBlock;
        }

        const payload = try self.gpa.alloc(u8, expected_payload_sz);
        defer self.gpa.free(payload);
        try self.readExactAt(bi.file_offset + BLOCK_HEADER_LEN, payload, error.CorruptedBlock);

        var comp_bytes: []u8 = payload;
        var owned_comp = false;
        defer if (owned_comp) self.gpa.free(comp_bytes);

        if (is_enc) {
            const nonce = crypto.deriveNonce(self.enc.?.base_nonce, crypto.DOMAIN_BLOCK, block_idx);
            const aad = buildBlockAad(block_idx, &bhdr);
            comp_bytes = try crypto.decryptAlloc(self.gpa, self.key, nonce, payload, &aad);
            owned_comp = true;
        }

        const decoded = try codec.decompressBlock(self.gpa, bi.codec, comp_bytes, bi.raw_size);
        errdefer self.gpa.free(decoded);

        const actual_hash = crypto.blake3Hash(decoded);
        if (!crypto.blake3Equal(actual_hash, bi.raw_blake3)) {
            return error.BlockChecksumMismatch;
        }

        if (self.cached_block_data) |old| self.gpa.free(old);
        self.cached_block_data = decoded;
        self.cached_block_idx = block_idx;
        self.blocks_decoded += 1;
        return decoded;
    }

    /// Stream the content of file entry `entry_index` through `sink` (null = verify only),
    /// optionally reporting every decoded block. Returns the number of content bytes.
    fn streamFileEntry(
        self: *ArchiveReader,
        entry_index: usize,
        out: ?ByteSink,
        visit_ctx: ?*anyopaque,
        visit: ?*const fn (ctx: ?*anyopaque, block_idx: u32) void,
    ) !u64 {
        const e = &self.entries[entry_index];
        if (e.kind != .file) return error.NotAFileEntry;
        var hasher = crypto.Blake3.init(.{});
        var written: u64 = 0;
        for (e.extents) |ex| {
            const blk = try self.getBlock(ex.block_idx);
            if (visit) |v| v(visit_ctx, ex.block_idx);
            const slice = blk[ex.block_offset .. ex.block_offset + ex.len];
            hasher.update(slice);
            if (out) |s| try s.write(s.ctx, slice);
            written += slice.len;
        }
        var actual: [crypto.HASH_LEN]u8 = undefined;
        hasher.final(&actual);
        if (!crypto.blake3Equal(actual, e.blake3)) return error.FileChecksumMismatch;
        return written;
    }

    /// Stream file entry `entry_index` through `out`, verifying its BLAKE3-256.
    /// Returns the number of content bytes. A null `out` only verifies.
    pub fn extractEntryTo(self: *ArchiveReader, entry_index: usize, out: ?ByteSink) !u64 {
        return self.streamFileEntry(entry_index, out, null, null);
    }

    /// Verify every block AND every file entry's BLAKE3 checksum without touching disk!
    pub fn verifyAll(self: *ArchiveReader) !VerifySummary {
        var sum = VerifySummary{};
        const visited = try self.gpa.alloc(bool, self.blocks.len);
        defer self.gpa.free(visited);
        @memset(visited, false);

        const VisitState = struct {
            flags: []bool,
            count: usize = 0,

            fn hit(ctx: ?*anyopaque, block_idx: u32) void {
                const st: *@This() = @ptrCast(@alignCast(ctx.?));
                if (!st.flags[block_idx]) {
                    st.flags[block_idx] = true;
                    st.count += 1;
                }
            }
        };
        var visit_state = VisitState{ .flags = visited };

        // 1. Verify every entry's path + per-file BLAKE3 (decoding referenced solid blocks in order, ONCE!)
        for (self.entries, 0..) |e, idx| {
            try path_safety.validateArchivePath(e.path, builtin.os.tag == .windows);
            switch (e.kind) {
                .dir => sum.dirs_verified += 1,
                .symlink => sum.symlinks_verified += 1,
                .file => {
                    const n = try self.streamFileEntry(idx, null, &visit_state, VisitState.hit);
                    sum.files_verified += 1;
                    sum.raw_bytes += n;
                },
            }
        }
        sum.blocks_verified = visit_state.count;

        // 2. Also verify any unreferenced blocks if present
        for (visited, 0..) |v, bi| {
            if (!v) {
                _ = try self.getBlock(@intCast(bi));
                sum.blocks_verified += 1;
            }
        }
        return sum;
    }

    /// Extract archive entries matching `opts.filters` safely into `dest_dir`.
    pub fn extractToDir(self: *ArchiveReader, dest_dir: Io.Dir, opts: ExtractOptions) !ExtractSummary {
        var sum = ExtractSummary{};
        var dirs_to_restore: std.ArrayList(usize) = .empty;
        defer dirs_to_restore.deinit(self.gpa);

        const check_win = builtin.os.tag == .windows;

        // First validate ALL selected entries BEFORE mutating destination!
        for (self.entries) |e| {
            if (!path_safety.matchesAnyFilter(e.path, opts.filters)) continue;
            try path_safety.validateArchivePath(e.path, check_win);
            if (e.kind == .symlink) {
                try path_safety.validateSymlinkTarget(e.path, e.link_target, opts.allow_unsafe_symlinks);
            }
        }

        // Extract directories first, then files, then symlinks (prevents symlink-parent race/escape!)
        for (self.entries, 0..) |e, idx| {
            if (!path_safety.matchesAnyFilter(e.path, opts.filters)) continue;
            if (e.kind != .dir) continue;
            try ensureSafeParents(self.gpa, self.io, dest_dir, e.path);
            const os_path = try path_safety.toOsRelativePath(self.gpa, e.path);
            defer self.gpa.free(os_path);
            if (dest_dir.statFile(self.io, os_path, .{ .follow_symlinks = false })) |st| {
                if (st.kind == .sym_link) return error.SymlinkParentBlocked;
                if (st.kind != .directory) return error.ParentNotDirectory;
            } else |err| switch (err) {
                error.FileNotFound => try dest_dir.createDirPath(self.io, os_path),
                else => return err,
            }
            try dirs_to_restore.append(self.gpa, idx);
            sum.dirs += 1;
        }

        for (self.entries, 0..) |e, idx| {
            if (!path_safety.matchesAnyFilter(e.path, opts.filters)) continue;
            if (e.kind != .file) continue;

            try ensureSafeParents(self.gpa, self.io, dest_dir, e.path);
            const os_path = try path_safety.toOsRelativePath(self.gpa, e.path);
            defer self.gpa.free(os_path);

            // Check existing target without following symlinks!
            if (dest_dir.statFile(self.io, os_path, .{ .follow_symlinks = false })) |existing| {
                if (!opts.overwrite) return error.DestinationExists;
                if (existing.kind == .directory) return error.DestinationIsDirectory;
                // Unlink existing symlink or read-only file cleanly before recreating
                if (existing.kind == .sym_link or (meta.permissionsToMode(.file, existing.permissions) & 0o200) == 0) {
                    dest_dir.deleteFile(self.io, os_path) catch {};
                }
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            }

            var out_file = try dest_dir.createFile(self.io, os_path, .{ .truncate = true });
            var closed = false;
            errdefer {
                if (!closed) out_file.close(self.io);
                dest_dir.deleteFile(self.io, os_path) catch {};
            }

            var out_sink = FileByteSink{ .file = out_file, .io = self.io };
            const written = try self.extractEntryTo(idx, out_sink.sink());

            if (opts.preserve_meta) {
                meta.applyFileMetadata(out_file, self.io, e.mode, e.mtime_ns);
            }
            out_file.close(self.io);
            closed = true;

            sum.files += 1;
            sum.bytes_written += written;
        }

        for (self.entries) |e| {
            if (!path_safety.matchesAnyFilter(e.path, opts.filters)) continue;
            if (e.kind != .symlink) continue;

            try ensureSafeParents(self.gpa, self.io, dest_dir, e.path);
            const os_path = try path_safety.toOsRelativePath(self.gpa, e.path);
            defer self.gpa.free(os_path);

            if (dest_dir.statFile(self.io, os_path, .{ .follow_symlinks = false })) |_| {
                if (!opts.overwrite) return error.DestinationExists;
                dest_dir.deleteFile(self.io, os_path) catch {};
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            }

            const os_target = if (builtin.os.tag == .windows)
                try path_safety.toOsRelativePath(self.gpa, e.link_target)
            else
                try self.gpa.dupe(u8, e.link_target);
            defer self.gpa.free(os_target);

            try dest_dir.symLink(self.io, os_target, os_path, .{});
            sum.symlinks += 1;
        }

        // Restore directory mtime & permissions bottom-up (deepest first!)
        if (opts.preserve_meta and dirs_to_restore.items.len > 0) {
            std.mem.sort(usize, dirs_to_restore.items, self.entries, struct {
                fn deeperFirst(all: []const ManifestEntry, a: usize, b: usize) bool {
                    return all[a].path.len > all[b].path.len;
                }
            }.deeperFirst);
            for (dirs_to_restore.items) |idx| {
                const e = self.entries[idx];
                const os_path = try path_safety.toOsRelativePath(self.gpa, e.path);
                defer self.gpa.free(os_path);
                meta.applyDirMetadata(dest_dir, self.io, os_path, e.mode, e.mtime_ns);
            }
        }

        sum.blocks_decoded = self.blocks_decoded;
        return sum;
    }
};

/// Sequential pull-reader over one file entry's content.
/// The entry's BLAKE3-256 is verified when the end of the content is reached.
pub const EntryCursor = struct {
    reader: *ArchiveReader,
    entry_index: usize,
    extent_i: usize = 0,
    offset: usize = 0,
    hasher: crypto.Blake3,
    done: bool = false,

    pub fn init(reader: *ArchiveReader, entry_index: usize) EntryCursor {
        return .{ .reader = reader, .entry_index = entry_index, .hasher = crypto.Blake3.init(.{}) };
    }

    /// Read up to `buf.len` content bytes; `0` means end of content (hash verified by then).
    pub fn read(self: *EntryCursor, buf: []u8) !usize {
        if (self.done or buf.len == 0) return 0;
        const e = &self.reader.entries[self.entry_index];
        if (e.kind != .file) return error.NotAFileEntry;
        while (self.extent_i < e.extents.len) {
            const ex = e.extents[self.extent_i];
            const blk = try self.reader.getBlock(ex.block_idx);
            const remain = ex.len - self.offset;
            if (remain == 0) {
                self.extent_i += 1;
                self.offset = 0;
                continue;
            }
            const take = @min(remain, buf.len);
            const start = ex.block_offset + self.offset;
            const slice = blk[start .. start + take];
            @memcpy(buf[0..take], slice);
            self.hasher.update(slice);
            self.offset += take;
            if (self.offset == ex.len) {
                self.extent_i += 1;
                self.offset = 0;
            }
            return take;
        }
        self.done = true;
        var actual: [crypto.HASH_LEN]u8 = undefined;
        self.hasher.final(&actual);
        if (!crypto.blake3Equal(actual, e.blake3)) return error.FileChecksumMismatch;
        return 0;
    }
};

/// Verify no intermediate directory component under `dest_dir` is a symlink,
/// and create missing parent directories safely.
fn ensureSafeParents(gpa: Allocator, io: Io, dest_dir: Io.Dir, archive_path: []const u8) !void {
    const last_slash = std.mem.lastIndexOfScalar(u8, archive_path, '/') orelse return;
    const parent_part = archive_path[0..last_slash];

    var prefix: std.ArrayList(u8) = .empty;
    defer prefix.deinit(gpa);

    const sep: u8 = if (builtin.os.tag == .windows) '\\' else '/';
    var it = std.mem.splitScalar(u8, parent_part, '/');
    while (it.next()) |seg| {
        if (prefix.items.len > 0) try prefix.append(gpa, sep);
        try prefix.appendSlice(gpa, seg);
        if (dest_dir.statFile(io, prefix.items, .{ .follow_symlinks = false })) |st| {
            if (st.kind == .sym_link) return error.SymlinkParentBlocked;
            if (st.kind != .directory) return error.ParentNotDirectory;
        } else |err| switch (err) {
            error.FileNotFound => {
                try dest_dir.createDirPath(io, prefix.items);
            },
            else => return err,
        }
    }
}
