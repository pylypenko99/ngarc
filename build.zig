const std = @import("std");

const ReleaseTarget = struct {
    query: std.Target.Query,
    out_name: []const u8,
};

const release_targets = [_]ReleaseTarget{
    .{
        .query = .{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .musl },
        .out_name = "ngarc-linux-x86_64",
    },
    .{
        .query = .{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .musl },
        .out_name = "ngarc-linux-aarch64",
    },
    .{
        .query = .{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu },
        .out_name = "ngarc-windows-x86_64.exe",
    },
    .{
        .query = .{ .cpu_arch = .aarch64, .os_tag = .windows, .abi = .gnu },
        .out_name = "ngarc-windows-aarch64.exe",
    },
    .{
        .query = .{ .cpu_arch = .x86_64, .os_tag = .macos },
        .out_name = "ngarc-macos-x86_64",
    },
    .{
        .query = .{ .cpu_arch = .aarch64, .os_tag = .macos },
        .out_name = "ngarc-macos-aarch64",
    },
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const codecs_dep = b.dependency("nextgen_codecs", .{
        .target = target,
        .optimize = optimize,
    });
    const codecs_mod = codecs_dep.module("nextgen_codecs");

    const lib_mod = b.addModule("ngarc", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "nextgen_codecs", .module = codecs_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "ngarc",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ngarc", .module = lib_mod },
                .{ .name = "nextgen_codecs", .module = codecs_mod },
            },
        }),
    });
    b.installArtifact(exe);

    // 7-Zip format plugin (install the DLL as `<7-Zip>\Formats\nga.dll`): `zig build 7z`
    const plugin_mod = b.createModule(.{
        .root_source_file = b.path("plugin/7zip/src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "ngarc", .module = lib_mod },
        },
    });
    plugin_mod.linkSystemLibrary("oleaut32", .{});
    const plugin = b.addLibrary(.{
        .name = "nga",
        .root_module = plugin_mod,
        .linkage = .dynamic,
    });
    const install_plugin = b.addInstallArtifact(plugin, .{
        .dest_dir = .{ .override = .{ .custom = "7zip" } },
    });
    b.step("7z", "Build the 7-Zip format plugin (nga.dll)").dependOn(&install_plugin.step);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run ngarc CLI").dependOn(&run_cmd.step);

    // Unit & integration tests
    const lib_tests = b.addTest(.{
        .root_module = lib_mod,
    });
    const run_lib_tests = b.addRunArtifact(lib_tests);

    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const test_step = b.step("test", "Run all unit and integration tests");
    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_exe_tests.step);

    // Cross-platform release matrix: Linux / Windows / macOS x (x86_64 + aarch64)
    const release_step = b.step("release-all", "Cross-compile stripped ReleaseFast binaries for Linux, Windows, and macOS (x86_64 + aarch64)");
    for (release_targets) |rt| {
        const resolved = b.resolveTargetQuery(rt.query);
        const rel_codecs = b.dependency("nextgen_codecs", .{
            .target = resolved,
            .optimize = .ReleaseFast,
        }).module("nextgen_codecs");

        const rel_lib = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = resolved,
            .optimize = .ReleaseFast,
            .strip = true,
            .imports = &.{
                .{ .name = "nextgen_codecs", .module = rel_codecs },
            },
        });

        const rel_exe = b.addExecutable(.{
            .name = "ngarc",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .target = resolved,
                .optimize = .ReleaseFast,
                .strip = true,
                .imports = &.{
                    .{ .name = "ngarc", .module = rel_lib },
                    .{ .name = "nextgen_codecs", .module = rel_codecs },
                },
            }),
        });

        const install_rel = b.addInstallFileWithDir(
            rel_exe.getEmittedBin(),
            .{ .custom = "releases" },
            rt.out_name,
        );
        release_step.dependOn(&install_rel.step);
    }
}
