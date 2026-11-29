//! Comprehensive end-to-end integration tests for `ngarc`.
//! Runs under `std.testing.allocator` to guarantee zero memory leaks across
//! every normal, encrypted, corrupted, and security-rejection code path.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const testing = std.testing;

const path_safety = @import("path_safety.zig");
const meta = @import("meta.zig");
const crypto = @import("crypto.zig");
const codec = @import("codec.zig");
const walk = @import("walk.zig");
const archive = @import("archive.zig");

fn writeTestFile(dir: Io.Dir, io: Io, rel_path: []const u8, data: []const u8) !void {
    if (std.mem.lastIndexOfScalar(u8, rel_path, '/')) |idx| {
        try dir.createDirPath(io, rel_path[0..idx]);
    }
    var f = try dir.createFile(io, rel_path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, data);
}

fn readTestFileAlloc(gpa: std.mem.Allocator, dir: Io.Dir, io: Io, rel_path: []const u8) ![]u8 {
    var f = try dir.openFile(io, rel_path, .{});
    defer f.close(io);
    const sz: usize = @intCast(try f.length(io));
    const buf = try gpa.alloc(u8, sz);
    errdefer gpa.free(buf);
    const n = try f.readPositionalAll(io, buf, 0);
    try testing.expectEqual(sz, n);
    return buf;
}

fn makeDeterministicText(gpa: std.mem.Allocator, len: usize) ![]u8 {
    const out = try gpa.alloc(u8, len);
    const phrase = "The quick brown fox jumps over the lazy dog; next-gen FGP6 & MBW6 compression!\n";
    for (out, 0..) |*b, i| {
        b.* = phrase[i % phrase.len] ^ @as(u8, @intCast((i / 4096) & 3));
    }
    return out;
}

fn makePseudoRandom(gpa: std.mem.Allocator, len: usize, seed: u64) ![]u8 {
    const out = try gpa.alloc(u8, len);
    var prng = std.Random.DefaultPrng.init(seed);
    prng.fill(out);
    return out;
}

test "integration: pack, verify, extract across all 5 codecs (solid & non-solid) with metadata and symlinks" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const alpha_data = try makeDeterministicText(gpa, 18 * 1024);
    defer gpa.free(alpha_data);
    const beta_data = try makeDeterministicText(gpa, 12 * 1024);
    defer gpa.free(beta_data);
    const jpg_data = try makePseudoRandom(gpa, 8 * 1024, 0xCAFEBABE);
    defer gpa.free(jpg_data);
    const script_data = "#!/bin/sh\necho hello ngarc\n";
    const ro_data = "immutable content preserved across extraction\n";

    // Build source tree under `tree/`
    try writeTestFile(tmp.dir, io, "tree/alpha.txt", alpha_data);
    try writeTestFile(tmp.dir, io, "tree/nested/beta.zig", beta_data);
    try writeTestFile(tmp.dir, io, "tree/empty.dat", "");
    try tmp.dir.createDirPath(io, "tree/empty_dir");
    try writeTestFile(tmp.dir, io, "tree/media/photo.jpg", jpg_data);
    try writeTestFile(tmp.dir, io, "tree/exec.sh", script_data);
    try writeTestFile(tmp.dir, io, "tree/ro.txt", ro_data);

    // Apply specific mtime and POSIX permissions on exec.sh and ro.txt
    const fixed_mtime_s: i64 = 1750000000; // 2025-06-15 15:06:40 UTC
    const fixed_mtime_ns: i64 = fixed_mtime_s * std.time.ns_per_s;
    {
        var f = try tmp.dir.openFile(io, "tree/exec.sh", .{ .mode = .read_write });
        defer f.close(io);
        meta.applyFileMetadata(f, io, 0o755, fixed_mtime_ns);
    }
    {
        var f = try tmp.dir.openFile(io, "tree/ro.txt", .{ .mode = .read_write });
        defer f.close(io);
        meta.applyFileMetadata(f, io, 0o444, fixed_mtime_ns);
    }
    if (builtin.os.tag != .windows) {
        try tmp.dir.symLink(io, "alpha.txt", "tree/link_alpha", .{});
    }

    const choices = [_]codec.CodecChoice{ .auto, .best, .fgp6, .mbw6, .store };
    const solid_modes = [_]bool{ true, false };

    for (choices) |ch| {
        for (solid_modes) |is_solid| {
            var arch_name_buf: [64]u8 = undefined;
            const arch_name = try std.fmt.bufPrint(&arch_name_buf, "test_{s}_{s}.nga", .{
                ch.name(),
                if (is_solid) "solid" else "nonsolid",
            });

            const pack_sum = try archive.packToFile(gpa, io, tmp.dir, arch_name, &.{"tree"}, .{
                .codec_choice = ch,
                .solid = is_solid,
                .overwrite = true,
            });
            try testing.expectEqual(@as(usize, 6), pack_sum.files);
            try testing.expect(pack_sum.dirs >= 4); // tree, nested, empty_dir, media
            if (builtin.os.tag != .windows) {
                try testing.expectEqual(@as(usize, 1), pack_sum.symlinks);
            }
            try testing.expectEqual(
                alpha_data.len + beta_data.len + jpg_data.len + script_data.len + ro_data.len,
                pack_sum.raw_bytes,
            );
            if (ch == .store) {
                try testing.expectEqual(@as(usize, 0), pack_sum.fgp6_blocks);
                try testing.expectEqual(@as(usize, 0), pack_sum.mbw6_blocks);
            } else if (ch == .fgp6 or ch == .mbw6 or ch == .best or ch == .auto) {
                // Compressible text should genuinely shrink!
                try testing.expect(pack_sum.archive_bytes < pack_sum.raw_bytes);
            }

            // Peek header without opening manifest
            const pub_hdr = try archive.peekHeader(io, tmp.dir, arch_name);
            try testing.expect(!pub_hdr.fixed.isEncrypted());
            try testing.expectEqual(is_solid, pub_hdr.fixed.isSolid());

            // Verify integrity in-memory
            var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, arch_name, null);
            defer reader.deinit();
            const vsum = try reader.verifyAll();
            try testing.expectEqual(pack_sum.files, vsum.files_verified);
            try testing.expectEqual(pack_sum.blocks, vsum.blocks_verified);
            try testing.expectEqual(pack_sum.raw_bytes, vsum.raw_bytes);

            // Extract into fresh output dir
            var out_name_buf: [64]u8 = undefined;
            const out_name = try std.fmt.bufPrint(&out_name_buf, "out_{s}_{s}", .{
                ch.name(),
                if (is_solid) "solid" else "nonsolid",
            });
            var out_dir = try tmp.dir.createDirPathOpen(io, out_name, .{});
            defer out_dir.close(io);

            const esum = try reader.extractToDir(out_dir, .{
                .overwrite = false,
                .preserve_meta = true,
            });
            try testing.expectEqual(pack_sum.files, esum.files);
            try testing.expectEqual(pack_sum.raw_bytes, esum.bytes_written);

            // Byte-for-byte checks
            const got_alpha = try readTestFileAlloc(gpa, out_dir, io, "tree/alpha.txt");
            defer gpa.free(got_alpha);
            try testing.expectEqualSlices(u8, alpha_data, got_alpha);

            const got_beta = try readTestFileAlloc(gpa, out_dir, io, "tree/nested/beta.zig");
            defer gpa.free(got_beta);
            try testing.expectEqualSlices(u8, beta_data, got_beta);

            const got_empty = try readTestFileAlloc(gpa, out_dir, io, "tree/empty.dat");
            defer gpa.free(got_empty);
            try testing.expectEqual(@as(usize, 0), got_empty.len);

            const got_jpg = try readTestFileAlloc(gpa, out_dir, io, "tree/media/photo.jpg");
            defer gpa.free(got_jpg);
            try testing.expectEqualSlices(u8, jpg_data, got_jpg);

            // Empty directory preserved
            const ed_st = try out_dir.statFile(io, "tree/empty_dir", .{ .follow_symlinks = false });
            try testing.expectEqual(Io.File.Kind.directory, ed_st.kind);

            // Metadata & symlink preserved
            const ex_st = try out_dir.statFile(io, "tree/exec.sh", .{ .follow_symlinks = false });
            try testing.expectEqual(fixed_mtime_s, @divFloor(meta.timestampToI64(ex_st.mtime), std.time.ns_per_s));
            if (builtin.os.tag != .windows) {
                try testing.expectEqual(@as(u32, 0o755), meta.permissionsToMode(.file, ex_st.permissions));
                const ro_st = try out_dir.statFile(io, "tree/ro.txt", .{ .follow_symlinks = false });
                try testing.expectEqual(@as(u32, 0o444), meta.permissionsToMode(.file, ro_st.permissions));

                var lbuf: [128]u8 = undefined;
                const lsz = try out_dir.readLink(io, "tree/link_alpha", &lbuf);
                try testing.expectEqualStrings("alpha.txt", lbuf[0..lsz]);
            }

            // Overwrite protection: second extract with overwrite=false must fail
            try testing.expectError(error.DestinationExists, reader.extractToDir(out_dir, .{
                .overwrite = false,
            }));

            // Second extract with overwrite=true must succeed (even over read-only ro.txt and symlink!)
            const esum2 = try reader.extractToDir(out_dir, .{
                .overwrite = true,
                .preserve_meta = true,
            });
            try testing.expectEqual(pack_sum.files, esum2.files);
        }
    }
}

test "integration: multi-block large file spanning 4 extents decodes every block exactly once" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const big = try makeDeterministicText(gpa, 210 * 1024); // 210 KiB with 64 KiB block_size => 4 blocks
    defer gpa.free(big);
    try writeTestFile(tmp.dir, io, "big.bin", big);

    const psum = try archive.packToFile(gpa, io, tmp.dir, "big.nga", &.{"big.bin"}, .{
        .codec_choice = .fgp6,
        .solid = true,
        .block_size = 64 * 1024,
    });
    try testing.expectEqual(@as(usize, 4), psum.blocks);

    var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, "big.nga", null);
    defer reader.deinit();

    try testing.expectEqual(@as(usize, 1), reader.entries.len);
    try testing.expectEqual(@as(usize, 4), reader.entries[0].extents.len);

    const vsum = try reader.verifyAll();
    try testing.expectEqual(@as(usize, 4), vsum.blocks_verified);
    try testing.expectEqual(@as(usize, 4), reader.blocks_decoded); // decoded ONCE per block!

    var out_dir = try tmp.dir.createDirPathOpen(io, "out", .{});
    defer out_dir.close(io);
    _ = try reader.extractToDir(out_dir, .{});

    const got = try readTestFileAlloc(gpa, out_dir, io, "big.bin");
    defer gpa.free(got);
    try testing.expectEqualSlices(u8, big, got);
}

test "integration: encrypted archive (Argon2id + XChaCha20-Poly1305) hides filenames and detects every bit-flip" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var secret_list: std.ArrayList(u8) = .empty;
    defer secret_list.deinit(gpa);
    for (0..64) |_| try secret_list.appendSlice(gpa, "TOP SECRET BLUEPRINT - ZERO LEAKAGE TEST PAYLOAD\n");
    const secret_body = secret_list.items;
    try writeTestFile(tmp.dir, io, "vault/secret_plan.txt", secret_body);
    try writeTestFile(tmp.dir, io, "vault/second_note.md", "second secret entry inside solid encrypted block\n");

    const pw = "correct-horse-battery-staple";
    const psum = try archive.packToFile(gpa, io, tmp.dir, "vault.nga", &.{"vault"}, .{
        .codec_choice = .fgp6,
        .solid = true,
        .password = pw,
        .kdf_params = crypto.KdfParams.testing,
    });
    try testing.expect(psum.encrypted);

    // 1. Public header readable without password
    const pub_hdr = try archive.peekHeader(io, tmp.dir, "vault.nga");
    try testing.expect(pub_hdr.fixed.isEncrypted());
    try testing.expect(pub_hdr.enc != null);

    // 2. Zero filename/content leakage in raw archive bytes!
    const raw_archive = try readTestFileAlloc(gpa, tmp.dir, io, "vault.nga");
    defer gpa.free(raw_archive);
    try testing.expect(std.mem.indexOf(u8, raw_archive, "secret_plan.txt") == null);
    try testing.expect(std.mem.indexOf(u8, raw_archive, "BLUEPRINT") == null);

    // 3. Missing password & wrong password rejected
    try testing.expectError(error.PasswordRequired, archive.ArchiveReader.open(gpa, io, tmp.dir, "vault.nga", null));
    try testing.expectError(error.AuthenticationFailed, archive.ArchiveReader.open(gpa, io, tmp.dir, "vault.nga", "wrong-password"));

    // 4. Correct password verifies & extracts byte-for-byte
    {
        var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, "vault.nga", pw);
        defer reader.deinit();
        const vsum = try reader.verifyAll();
        try testing.expectEqual(@as(usize, 2), vsum.files_verified);

        var out_dir = try tmp.dir.createDirPathOpen(io, "out_ok", .{});
        defer out_dir.close(io);
        _ = try reader.extractToDir(out_dir, .{});

        const got = try readTestFileAlloc(gpa, out_dir, io, "vault/secret_plan.txt");
        defer gpa.free(got);
        try testing.expectEqualStrings(secret_body, got);
    }

    // 5. Tamper test A: flip 1 bit in FixedHeader `flags` (bit 2 = has_symlinks) -> AAD mismatch!
    {
        const tampered = try gpa.dupe(u8, raw_archive);
        defer gpa.free(tampered);
        tampered[6] ^= 0x04;
        try writeTestFile(tmp.dir, io, "tamper_hdr.nga", tampered);
        try testing.expectError(error.AuthenticationFailed, archive.ArchiveReader.open(gpa, io, tmp.dir, "tamper_hdr.nga", pw));
    }

    // 6. Tamper test B: flip 1 bit in EncHeader base_nonce -> AEAD mismatch!
    {
        const tampered = try gpa.dupe(u8, raw_archive);
        defer gpa.free(tampered);
        tampered[archive.FIXED_HEADER_LEN + 44] ^= 0x01;
        try writeTestFile(tmp.dir, io, "tamper_enc.nga", tampered);
        try testing.expectError(error.AuthenticationFailed, archive.ArchiveReader.open(gpa, io, tmp.dir, "tamper_enc.nga", pw));
    }

    // 7. Tamper test C: flip 1 bit in encrypted manifest ciphertext -> AEAD mismatch!
    {
        const tampered = try gpa.dupe(u8, raw_archive);
        defer gpa.free(tampered);
        tampered[tampered.len - 1] ^= 0x80;
        try writeTestFile(tmp.dir, io, "tamper_man.nga", tampered);
        try testing.expectError(error.AuthenticationFailed, archive.ArchiveReader.open(gpa, io, tmp.dir, "tamper_man.nga", pw));
    }

    // 8. Tamper test D: flip 1 bit in encrypted data block payload -> open succeeds, verifyAll fails with AuthenticationFailed!
    {
        const tampered = try gpa.dupe(u8, raw_archive);
        defer gpa.free(tampered);
        const blk_payload_off = archive.FIXED_HEADER_LEN + crypto.ENC_HEADER_LEN + archive.BLOCK_HEADER_LEN;
        tampered[blk_payload_off] ^= 0x01;
        try writeTestFile(tmp.dir, io, "tamper_blk.nga", tampered);

        var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, "tamper_blk.nga", pw);
        defer reader.deinit();
        try testing.expectError(error.AuthenticationFailed, reader.verifyAll());
    }
}

test "integration: plaintext corruption and truncation fail cleanly without leaks" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const payload = try makeDeterministicText(gpa, 16 * 1024);
    defer gpa.free(payload);
    try writeTestFile(tmp.dir, io, "doc.txt", payload);

    _ = try archive.packToFile(gpa, io, tmp.dir, "plain.nga", &.{"doc.txt"}, .{
        .codec_choice = .store, // store makes bit-flip hit BlockChecksumMismatch deterministically!
    });

    const raw = try readTestFileAlloc(gpa, tmp.dir, io, "plain.nga");
    defer gpa.free(raw);

    // Bit-flip in data block payload -> BlockChecksumMismatch
    {
        const bad = try gpa.dupe(u8, raw);
        defer gpa.free(bad);
        bad[archive.FIXED_HEADER_LEN + archive.BLOCK_HEADER_LEN + 10] ^= 0xFF;
        try writeTestFile(tmp.dir, io, "bad_blk.nga", bad);

        var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, "bad_blk.nga", null);
        defer reader.deinit();
        try testing.expectError(error.BlockChecksumMismatch, reader.verifyAll());
    }

    // Bit-flip in manifest hash -> ManifestChecksumMismatch
    {
        const bad = try gpa.dupe(u8, raw);
        defer gpa.free(bad);
        bad[bad.len - 1] ^= 0x01;
        try writeTestFile(tmp.dir, io, "bad_man.nga", bad);
        try testing.expectError(error.ManifestChecksumMismatch, archive.ArchiveReader.open(gpa, io, tmp.dir, "bad_man.nga", null));
    }

    // Truncations at 0, 12, 32, and half-size
    const trunc_lens = [_]usize{ 0, 12, archive.FIXED_HEADER_LEN, raw.len / 2 };
    for (trunc_lens, 0..) |tlen, i| {
        var name_buf: [32]u8 = undefined;
        const tname = try std.fmt.bufPrint(&name_buf, "trunc_{d}.nga", .{i});
        try writeTestFile(tmp.dir, io, tname, raw[0..@min(tlen, raw.len)]);
        const res = archive.ArchiveReader.open(gpa, io, tmp.dir, tname, null);
        try testing.expect(std.meta.isError(res));
    }
}

test "integration: security blocks escaping symlinks and symlink-parent traversal" {
    if (builtin.os.tag == .windows) return; // POSIX symlink security test

    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1. Escaping symlink inside archive
    try tmp.dir.createDirPath(io, "evil_src");
    try tmp.dir.symLink(io, "../../etc/passwd", "evil_src/escape_link", .{});
    _ = try archive.packToFile(gpa, io, tmp.dir, "evil.nga", &.{"evil_src"}, .{});

    {
        var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, "evil.nga", null);
        defer reader.deinit();

        var d1 = try tmp.dir.createDirPathOpen(io, "dest_safe", .{});
        defer d1.close(io);
        try testing.expectError(error.UnsafeSymlinkTarget, reader.extractToDir(d1, .{
            .allow_unsafe_symlinks = false,
        }));

        // Explicit opt-in allows it
        var d2 = try tmp.dir.createDirPathOpen(io, "dest_unsafe", .{});
        defer d2.close(io);
        const esum = try reader.extractToDir(d2, .{
            .allow_unsafe_symlinks = true,
        });
        try testing.expectEqual(@as(usize, 1), esum.symlinks);
    }

    // 2. Pre-planted symlink directory inside destination must be blocked!
    try writeTestFile(tmp.dir, io, "normal/sub/file.txt", "innocent payload");
    _ = try archive.packToFile(gpa, io, tmp.dir, "normal.nga", &.{"normal"}, .{});

    try tmp.dir.createDirPath(io, "outside");
    var trap_dir = try tmp.dir.createDirPathOpen(io, "dest_trap", .{});
    defer trap_dir.close(io);
    try trap_dir.createDirPath(io, "normal");
    try trap_dir.symLink(io, "../../outside", "normal/sub", .{});

    {
        var reader = try archive.ArchiveReader.open(gpa, io, tmp.dir, "normal.nga", null);
        defer reader.deinit();
        try testing.expectError(error.SymlinkParentBlocked, reader.extractToDir(trap_dir, .{
            .overwrite = true,
        }));
    }

    // Confirm nothing was written into `outside/`
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "outside/file.txt", .{ .follow_symlinks = false }));
}

test "integration: self-archive exclusion, excludes, selective filters, and cyclic symlink safety" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var work = try tmp.dir.createDirPathOpen(io, "work", .{});
    defer work.close(io);

    try writeTestFile(work, io, "keep.zig", "pub fn main() void {}\n");
    try writeTestFile(work, io, "ignore.tmp", "temporary junk\n");
    try writeTestFile(work, io, "sub/code.zig", "pub const x = 42;\n");
    try writeTestFile(work, io, "sub/readme.md", "# Docs\n");

    if (builtin.os.tag != .windows) {
        try work.symLink(io, "keep.zig", "sym_keep.zig", .{});
        try work.symLink(io, "..", "sub/cycle_up", .{});
    }

    // Pack `.` directly into `bundle.nga` inside `work` with excludes AND follow_symlinks=true!
    const psum = try archive.packToFile(gpa, io, work, "bundle.nga", &.{"."}, .{
        .codec_choice = .fgp6,
        .excludes = &.{ "*.tmp", "sub/readme.md" },
        .follow_symlinks = true,
    });
    // Must exclude: bundle.nga itself, ignore.tmp, sub/readme.md, and NOT infinitely recurse on sub/cycle_up!
    if (builtin.os.tag != .windows) {
        try testing.expectEqual(@as(usize, 3), psum.files); // keep.zig, sub/code.zig, sym_keep.zig (followed)
        try testing.expectEqual(@as(usize, 0), psum.symlinks);
    } else {
        try testing.expectEqual(@as(usize, 2), psum.files);
    }

    var reader = try archive.ArchiveReader.open(gpa, io, work, "bundle.nga", null);
    defer reader.deinit();

    // Confirm `bundle.nga`, `ignore.tmp`, and `sub/readme.md` are absent
    for (reader.entries) |e| {
        try testing.expect(!std.mem.eql(u8, e.path, "bundle.nga"));
        try testing.expect(!std.mem.eql(u8, e.path, "ignore.tmp"));
        try testing.expect(!std.mem.eql(u8, e.path, "sub/readme.md"));
    }

    // Selective extraction filter: only `sub/*`
    var sel_dir = try tmp.dir.createDirPathOpen(io, "selected", .{});
    defer sel_dir.close(io);
    const esum = try reader.extractToDir(sel_dir, .{
        .filters = &.{"sub"},
    });
    try testing.expectEqual(@as(usize, 1), esum.files);
    const got = try readTestFileAlloc(gpa, sel_dir, io, "sub/code.zig");
    defer gpa.free(got);
    try testing.expectEqualStrings("pub const x = 42;\n", got);
    try testing.expectError(error.FileNotFound, sel_dir.statFile(io, "keep.zig", .{ .follow_symlinks = false }));
}

test "integration: crafted archive with Zip-Slip path in valid manifest is rejected on open" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build raw manifest containing 0 blocks and 1 malicious directory entry "../pwned"
    var man: std.ArrayList(u8) = .empty;
    defer man.deinit(gpa);
    var u32b: [4]u8 = undefined;
    var u64b: [8]u8 = undefined;
    var u16b: [2]u8 = undefined;

    std.mem.writeInt(u32, &u32b, 0, .little); // block_count = 0
    try man.appendSlice(gpa, &u32b);
    std.mem.writeInt(u32, &u32b, 1, .little); // entry_count = 1
    try man.appendSlice(gpa, &u32b);

    try man.append(gpa, @intFromEnum(meta.EntryKind.dir));
    std.mem.writeInt(u32, &u32b, 0o755, .little);
    try man.appendSlice(gpa, &u32b);
    std.mem.writeInt(u64, &u64b, 0, .little); // mtime_ns
    try man.appendSlice(gpa, &u64b);
    std.mem.writeInt(u64, &u64b, 0, .little); // size
    try man.appendSlice(gpa, &u64b);
    const zero_hash: [crypto.HASH_LEN]u8 = @splat(0);
    try man.appendSlice(gpa, &zero_hash);

    const evil_path = "../pwned";
    std.mem.writeInt(u16, &u16b, evil_path.len, .little);
    try man.appendSlice(gpa, &u16b);
    try man.appendSlice(gpa, evil_path);
    std.mem.writeInt(u16, &u16b, 0, .little); // link_len = 0
    try man.appendSlice(gpa, &u16b);
    std.mem.writeInt(u32, &u32b, 0, .little); // ext_cnt = 0
    try man.appendSlice(gpa, &u32b);

    const raw_man = man.items;
    const man_hash = crypto.blake3Hash(raw_man);

    var man_hdr: [archive.MANIFEST_HEADER_LEN]u8 = @splat(0);
    man_hdr[0] = @intFromEnum(codec.CodecId.store);
    std.mem.writeInt(u32, man_hdr[4..8], @intCast(raw_man.len), .little);
    std.mem.writeInt(u32, man_hdr[8..12], @intCast(raw_man.len), .little);

    const fixed = archive.FixedHeader{
        .version = archive.FORMAT_VERSION,
        .flags = 0,
        .block_count = 0,
        .entry_count = 1,
        .manifest_offset = archive.FIXED_HEADER_LEN,
        .manifest_stored_size = archive.MANIFEST_HEADER_LEN + raw_man.len + crypto.HASH_LEN,
    };
    const fbytes = fixed.serialize();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, &fbytes);
    try out.appendSlice(gpa, &man_hdr);
    try out.appendSlice(gpa, raw_man);
    try out.appendSlice(gpa, &man_hash);

    try writeTestFile(tmp.dir, io, "zipslip.nga", out.items);
    try testing.expectError(error.PathTraversalNotAllowed, archive.ArchiveReader.open(gpa, io, tmp.dir, "zipslip.nga", null));
}
