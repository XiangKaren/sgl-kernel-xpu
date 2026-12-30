# Building on Windows

sgl-kernel-xpu builds natively on Windows for Xe2 (`DPCPP_SYCL_TARGET=bmg`).
The wheel targets the Intel Arc B580 and Arc Pro B70 (BMG-G21 and BMG-G31).
The result is a wheel with `common_ops.pyd` and the kernel DLLs at the package
root (single-architecture layout).

## Requirements

- Windows 10/11 x64 with an Intel Arc GPU driver.
- Visual Studio 2022 (MSVC v14.38 tools) and the Windows 10/11 SDK.
- Intel oneAPI DPC++/C++ Compiler 2026.3 or newer, **including its `ocloc`**.
  The ahead-of-time device compile must use the IGC of oneAPI 2026.3 or newer:
  oneAPI 2025.3's `ocloc` (IGC 32.0.101.8132) miscompiles the sycl-tla 2D
  block loads/stores on Xe2, so the kernels run without an error but write
  wrong or no output.
- Python 3.10+ with PyTorch XPU for Windows (`torch` with `+xpu`) installed,
  plus `scikit-build-core`, `cmake` and `ninja`.

## Build

From a command prompt:

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\<Edition>\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.38
call "<oneAPI root>\setvars.bat"
rem Make sure the oneAPI 2026.3 ocloc is the first ocloc.exe on PATH.
where ocloc

set CC=cl
set CXX=cl
set CMAKE_GENERATOR=Ninja
pip install -v . --no-build-isolation -Ccmake.define.DPCPP_SYCL_TARGET=bmg
```

`CC`/`CXX` select MSVC as the host compiler for the host-only sources
(`torch_extension_sycl.cc` and friends), as PyTorch's Windows build does. The
SYCL kernel sources are always compiled with `icpx`, which does its own host
pass; the build switches to it automatically.

The feature toggles (`USE_MOE`, `USE_FMHA`, ...) work as on Linux.
`USE_SYCL_JIT` is not supported on Windows.

## How the Windows build differs

- `src/BuildOnWindows.cmake` replaces `src/BuildOnLinux.cmake`. Stand-alone
  kernel libraries export all their symbols; the bundled instance libraries
  export their entry points with `__declspec(dllexport)` (an export-all `.def`
  would exceed the 65535-export limit of a DLL). Libraries that call into each
  other are linked explicitly, because Windows resolves symbols at link time.
- Generated instance sources are compiled from a short build path
  (`sycl_win/`), so object paths stay below `MAX_PATH` for `link.exe`.
- The SYCL device link passes its objects in a response file, because a
  bundle with a few hundred objects exceeds the `cmd.exe` command-line limit.

## Limitations

- Only ahead-of-time builds for `DPCPP_SYCL_TARGET=bmg` are supported; the
  `ocloc` device list is `bmg,bmg-g31` (BMG-G21 and BMG-G31).
- The runtime JIT path (`sgl_kernel.jit`, used by `tests/test_jit_kernels.py`)
  is Linux-only: it builds shared objects with Linux compiler and linker flags.
  The ahead-of-time kernels do not depend on it.
