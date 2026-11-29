//! `ngarc` — Cross-Platform Next-Gen Archiver Library.
//! Combines `FGP6` (Prototype 1 v6: Dynamic-32M BT4 Pareto DP + Fuzzy Patch + Prefetch AVX2)
//! and `MBW6` (Prototype 2 v6: 12 MB Balanced 128-Cursor Multi-Threaded BWT) in a
//! solid, BLAKE3-verified, optionally Argon2id + XChaCha20-Poly1305 encrypted `.nga` container.

pub const path_safety = @import("path_safety.zig");
pub const meta = @import("meta.zig");
pub const crypto = @import("crypto.zig");
pub const codec = @import("codec.zig");
pub const walk = @import("walk.zig");
pub const archive = @import("archive.zig");

const std = @import("std");

test {
    std.testing.refAllDecls(@This());
    _ = @import("tests.zig");
}
