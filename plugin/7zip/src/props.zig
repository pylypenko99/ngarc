//! 7-Zip property IDs, callback enums and time conversions used by the handler.
//!
//! Values mirror `CPP/7zip/PropID.h` and `CPP/7zip/Archive/IArchive.h` of 7-Zip 26.00.

const std = @import("std");
const com = @import("com.zig");

// ---- NArchive::NHandlerPropID (format registration) ------------------------
pub const HP_NAME = 0; // VT_BSTR
pub const HP_CLASS_ID = 1; // GUID bytes in VT_BSTR
pub const HP_EXTENSION = 2; // VT_BSTR
pub const HP_ADD_EXTENSION = 3; // VT_BSTR
pub const HP_UPDATE = 4; // VT_BOOL
pub const HP_SIGNATURE = 6; // bytes in VT_BSTR
pub const HP_SIGNATURE_OFFSET = 8; // VT_UI4
pub const HP_FLAGS = 11; // VT_UI4
pub const HP_TIME_FLAGS = 12; // VT_UI4

// ---- NModulePropID ---------------------------------------------------------
pub const MODULE_INTERFACE_TYPE = 0; // VT_UI4
pub const MODULE_VERSION = 1; // VT_UI4
pub const MODULE_IUNKNOWN_NO_VIRTUAL_DESTRUCTOR: u32 = 0; // 7-Zip on Windows

// ---- NArcInfoFlags ---------------------------------------------------------
pub const ARC_SYMLINKS: u32 = 1 << 10;
pub const ARC_MTIME: u32 = 1 << 18;
pub const ARC_MTIME_DEFAULT: u32 = 1 << 19;

// `TIME_PREC_TO_ARC_FLAGS_MASK(kWindows) | TIME_PREC_TO_ARC_FLAGS_MASK(k1ns)`
pub const ARC_TIME_FLAGS: u32 = (1 << 0) | (1 << 3);

// ---- NFileTimeType ---------------------------------------------------------
pub const FILETIME_TYPE_WINDOWS: u32 = 0;

// ---- kpid (item and archive properties) ------------------------------------
pub const KPID_IS_ANTI = 21;
pub const KPID_METHOD = 22;
pub const KPID_BLOCK = 27;
pub const KPID_COMMENT = 28;
pub const KPID_NUM_BLOCKS = 38;
pub const KPID_PHY_SIZE = 44;
pub const KPID_HEADERS_SIZE = 45;
pub const KPID_POSIX_ATTRIB = 53;
pub const KPID_SYMLINK = 54;
pub const KPID_IS_ALT_STREAM = 63;
pub const KPID_PATH = 3;
pub const KPID_IS_DIR = 6;
pub const KPID_SIZE = 7;
pub const KPID_PACK_SIZE = 8;
pub const KPID_ATTRIB = 9;
pub const KPID_MTIME = 12;
pub const KPID_SOLID = 13;
pub const KPID_ENCRYPTED = 15;
pub const KPID_IS_AUX = 64;
pub const KPID_USER_DEFINED: u32 = 0x10000;

/// Custom item property: per-file `BLAKE3-256` digest as lowercase hex.
pub const KPID_BLAKE3: u32 = KPID_USER_DEFINED;

// ---- NExtract --------------------------------------------------------------
pub const ASK_EXTRACT: i32 = 0;
pub const ASK_TEST: i32 = 1;

pub const OP_OK: i32 = 0;
pub const OP_DATA_ERROR: i32 = 2;
pub const OP_CRC_ERROR: i32 = 3;
pub const OP_WRONG_PASSWORD: i32 = 9;

/// `numItems == (UInt32)(Int32)-1` selects every item.
pub const ALL_ITEMS: u32 = 0xFFFF_FFFF;

// ---- IsArc results ---------------------------------------------------------
pub const IS_ARC_NO: u32 = 0;
pub const IS_ARC_YES: u32 = 1;
pub const IS_ARC_NEED_MORE: u32 = 2;

// ---- Time ------------------------------------------------------------------
/// Windows FILETIME ticks (100 ns since 1601-01-01) between 1601 and 1970.
const EPOCH_DIFF: i64 = 116444736000000000;

pub const NsTime = struct {
    ft: com.FILETIME,
    /// `wReserved2`: sub-100ns part (0..99), valid with 9-digit precision.
    ns_frac: u16,
};

/// Nanoseconds since the Unix epoch -> FILETIME plus the sub-tick remainder.
pub fn nsToFiletime(ns: i64) NsTime {
    const ticks: u64 = @bitCast(@divFloor(ns, 100) + EPOCH_DIFF);
    return .{
        .ft = .{ .lo = @truncate(ticks), .hi = @truncate(ticks >> 32) },
        .ns_frac = @intCast(@mod(ns, 100)),
    };
}

/// FILETIME plus sub-tick remainder -> nanoseconds since the Unix epoch.
pub fn filetimeToNs(ft: com.FILETIME, ns_frac: u16) i64 {
    const ticks: u64 = (@as(u64, ft.hi) << 32) | ft.lo;
    return (@as(i64, @bitCast(ticks)) - EPOCH_DIFF) * 100 + ns_frac;
}
