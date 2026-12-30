# Build on Windows (counterpart of BuildOnLinux.cmake).
#
# Differences from Linux:
# - No runtime JIT (src/jit is POSIX-only: libdl, fork/exec of icpx).
# - Single-architecture layout: the binaries install at the package root
#   (sgl_kernel/common_ops.pyd + DLLs), so `from sgl_kernel import common_ops`
#   works directly and the libsgl_arch_probe.so / _arch.py path is not used.
# - DLL symbol export: link.exe needs every symbol resolved when a DLL is linked,
#   and a DLL only exports what is marked. Stand-alone kernel libraries use
#   CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS (cmake writes a .def of all their public
#   symbols). The bundled instance families (one DLL per family, as on Linux)
#   would exceed the 65535-export limit that way, so their generated sources are
#   rewritten to mark the entry points __declspec(dllexport) instead of
#   __attribute__((visibility("default"))) (what Linux uses with
#   -fvisibility=hidden), and the export-all .def is turned off for them.
# - Cross-library calls need explicit link dependencies (Linux resolves them at
#   load time): every dispatcher links the instance bundles.

if(USE_SYCL_JIT)
  message(FATAL_ERROR "USE_SYCL_JIT is not supported on Windows")
endif()
if(NOT DPCPP_SYCL_TARGET MATCHES "bmg")
  message(FATAL_ERROR "The Windows build supports DPCPP_SYCL_TARGET=bmg only")
endif()

set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
set(SGL_ARCH_PKG_DIR "sgl_kernel")

set(SGL_OPS_LIBRARIES)
set(SYCL_LINK_LIBRARIES_KEYWORD PRIVATE)

if(SYCL_COMPILER_VERSION GREATER_EQUAL 20250806)
  # SYCL_DEVICE_LINK_FLAGS already contains SGL_SYCL_SPIRV_EXT_FLAGS.
  set(COMMON_DEVICE_LINK_FLAGS ${SYCL_DEVICE_LINK_FLAGS})
else()
  message(FATAL_ERROR
      "SYCL compiler version must be >= 20250806, "
      "but got ${SYCL_COMPILER_VERSION}")
endif()

Python3_add_library(
  common_ops
  MODULE USE_SABI ${SKBUILD_SABI_VERSION} WITH_SOABI
  ${ATen_XPU_CPP_SRCS})
install(TARGETS common_ops LIBRARY DESTINATION ${SGL_ARCH_PKG_DIR})
list(APPEND SGL_OPS_LIBRARIES common_ops)

macro(sgl_win_install_lib _lib)
  install(TARGETS ${_lib}
          RUNTIME DESTINATION ${SGL_ARCH_PKG_DIR}
          LIBRARY DESTINATION ${SGL_ARCH_PKG_DIR})
endmacro()

# common kernels
set(SGL_COMMON_LIBS)
foreach(sycl_src ${ATen_XPU_SYCL_COMMON})
  get_filename_component(name ${sycl_src} NAME_WLE REALPATH)
  set(sycl_lib sgl-ops-sycl-${name})
  sycl_add_library(
    ${sycl_lib}
    ${SYCL_OFFLINE_COMPILER_FLAGS}
    ${COMMON_DEVICE_LINK_FLAGS}
    SHARED
    SYCL_SOURCES ${sycl_src})
  target_link_libraries(common_ops PUBLIC ${sycl_lib})
  list(APPEND SGL_OPS_LIBRARIES ${sycl_lib})
  list(APPEND SGL_COMMON_LIBS ${sycl_lib})
  sgl_win_install_lib(${sycl_lib})
endforeach()

# common -> common calls
if(TARGET sgl-ops-sycl-MHCFusedPostPre)
  foreach(_dep HCPost HCPreFuse HCPreGemmSqrSum)
    if(TARGET sgl-ops-sycl-${_dep})
      target_link_libraries(sgl-ops-sycl-MHCFusedPostPre PRIVATE sgl-ops-sycl-${_dep})
    endif()
  endforeach()
endif()
if(USE_GDN
  AND TARGET sgl-ops-sycl-gdn_attention
  AND TARGET sgl-ops-sycl-chunk_gated_delta_rule)
  target_link_libraries(sgl-ops-sycl-gdn_attention PRIVATE sgl-ops-sycl-chunk_gated_delta_rule)
endif()

set(SGL_XE20_GEN_LIBS)
set(SGL_XE20_SINGLE_LIBS)
if(DPCPP_SYCL_TARGET MATCHES "bmg")
  # Same ocloc -device list as the common kernels.
  set(XE20_OFFLINE_COMPILER_FLAGS "-device ${AOT_TARGETS_STR}${SYCL_OFFLINE_COMPILER_CG_OPTIONS}")

  set(SGL_XE20_BUNDLE_PREFIXES
    "GroupGemmXe20_inst_"
    "GroupGemmW4A16Xe20_inst_"
    "GroupGemmW8A16Xe20_inst_"
    "xe_fmha_fwd_decode_page_"
    "xe_fmha_fwd_decode_nopage_"
    "xe_fmha_fwd_split_decode_page_"
    "xe_fmha_fwd_prefill_page_"
    "xe_fmha_fwd_prefill_nopage_"
    "mla_decode_kernel_"
    "mla_prefill_kernel_"
    "mla_sparse_decode_kernel_"
    "mla_sparse_decode_2stage_kernel_"
    "mla_sparse_prefill_kernel_"
    "mla_sparse_prefill_2stage_kernel_"
    "sgemm_lora_a_fwd_kernel_"
    "sgemm_lora_b_fwd_kernel_"
  )

  # Copy of a generated bundle source with the Linux visibility marker turned
  # into dllexport. Written to sycl_win/ (same basename) only when the content
  # changes, so a re-configure does not force a rebuild.
  set(_sgl_win_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/sycl_win")
  file(MAKE_DIRECTORY ${_sgl_win_gen_dir})
  function(sgl_win_dllexport_copy _src _out_var)
    get_filename_component(_bn ${_src} NAME)
    file(READ ${_src} _txt)
    string(REPLACE "__attribute__((visibility(\"default\")))" "__declspec(dllexport)" _txt "${_txt}")
    set(_dst "${_sgl_win_gen_dir}/${_bn}")
    file(WRITE "${_dst}.tmp" "${_txt}")
    file(COPY_FILE "${_dst}.tmp" "${_dst}" ONLY_IF_DIFFERENT)
    file(REMOVE "${_dst}.tmp")
    set(${_out_var} ${_dst} PARENT_SCOPE)
  endfunction()

  # Generated sources (configure_file'd into the build tree) go to sycl_win/ as
  # well, also the ones that are not bundled: their objects otherwise land in
  # <target>.dir/generated/<family>/<target>_gen_<name>.cpp.obj, which is past
  # MAX_PATH for link.exe (LNK1181) with the long LoRA instance names.
  set(_sgl_xe20_srcs)
  foreach(sycl_src ${ATen_XPU_SYCL_XE20})
    string(FIND "${sycl_src}" "${CMAKE_CURRENT_BINARY_DIR}/" _in_bin)
    if(_in_bin EQUAL 0)
      sgl_win_dllexport_copy(${sycl_src} _win_src)
      list(APPEND _sgl_xe20_srcs ${_win_src})
    else()
      list(APPEND _sgl_xe20_srcs ${sycl_src})
    endif()
  endforeach()
  set(ATen_XPU_SYCL_XE20 ${_sgl_xe20_srcs})

  set(SGL_XE20_BUNDLE_KEYS)
  foreach(sycl_src ${ATen_XPU_SYCL_XE20})
    get_filename_component(_src_name ${sycl_src} NAME_WLE REALPATH)
    set(_matched "")
    foreach(_prefix ${SGL_XE20_BUNDLE_PREFIXES})
      string(LENGTH "${_prefix}" _prefix_len)
      string(LENGTH "${_src_name}" _name_len)
      if(_name_len GREATER _prefix_len)
        string(SUBSTRING "${_src_name}" 0 ${_prefix_len} _head)
        if(_head STREQUAL "${_prefix}")
          set(_matched "${_prefix}")
          break()
        endif()
      endif()
    endforeach()
    if(_matched)
      string(REGEX REPLACE "_+$" "" _key "${_matched}")
      if(NOT DEFINED SGL_XE20_BUNDLE_SRCS_${_key})
        set(SGL_XE20_BUNDLE_SRCS_${_key})
        list(APPEND SGL_XE20_BUNDLE_KEYS ${_key})
      endif()
      list(APPEND SGL_XE20_BUNDLE_SRCS_${_key} ${sycl_src})
      set(SGL_XE20_KEY_OF_${_src_name} ${_key})
    else()
      set(SGL_XE20_KEY_OF_${_src_name} "")
    endif()
  endforeach()

  set(SGL_XE20_EMITTED_KEYS)
  foreach(sycl_src ${ATen_XPU_SYCL_XE20})
    get_filename_component(_src_name ${sycl_src} NAME_WLE REALPATH)
    set(_key "${SGL_XE20_KEY_OF_${_src_name}}")
    if(_key)
      if(_key IN_LIST SGL_XE20_EMITTED_KEYS)
        continue()
      endif()
      list(APPEND SGL_XE20_EMITTED_KEYS ${_key})
      set(sycl_lib sgl-ops-sycl-${_key})
      set(_lib_srcs ${SGL_XE20_BUNDLE_SRCS_${_key}})
      list(LENGTH _lib_srcs _n_srcs)
      message(STATUS "Bundling ${_n_srcs} xe20 instances into ${sycl_lib}")
    else()
      set(sycl_lib sgl-ops-sycl-${_src_name})
      set(_lib_srcs ${sycl_src})
    endif()

    sycl_add_library(
      ${sycl_lib}
      ${XE20_OFFLINE_COMPILER_FLAGS}
      ${COMMON_DEVICE_LINK_FLAGS}
      SHARED
      SYCL_SOURCES ${_lib_srcs})
    target_link_libraries(common_ops PUBLIC ${sycl_lib})
    list(APPEND SGL_OPS_LIBRARIES ${sycl_lib})
    sgl_win_install_lib(${sycl_lib})
    if(_key)
      set_target_properties(${sycl_lib} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS OFF)
      list(APPEND SGL_XE20_GEN_LIBS ${sycl_lib})
    elseif(_lib_srcs MATCHES "/sycl_win/")
      list(APPEND SGL_XE20_GEN_LIBS ${sycl_lib})
    else()
      list(APPEND SGL_XE20_SINGLE_LIBS ${sycl_lib})
    endif()
  endforeach()

  # Hand-written dispatchers -> generated instance libraries (bundles and the
  # single LoRA instances). Linux resolves these at load time.
  foreach(_lib ${SGL_XE20_SINGLE_LIBS} ${SGL_COMMON_LIBS})
    if(SGL_XE20_GEN_LIBS)
      target_link_libraries(${_lib} PRIVATE ${SGL_XE20_GEN_LIBS})
    endif()
  endforeach()

  if(TARGET sgl-ops-sycl-minicpm5_decode)
    target_link_libraries(sgl-ops-sycl-minicpm5_decode PRIVATE
      sgl-ops-sycl-minicpm5_bf16
      sgl-ops-sycl-minicpm5_draft_bf16
      sgl-ops-sycl-minicpm5_b60_bf16)
    target_compile_definitions(common_ops PRIVATE USE_MINICPM5_MONO_DECODE)
  endif()
  if(USE_MOE
    AND TARGET sgl-ops-sycl-GroupGemmW8A16Xe20
    AND TARGET sgl-ops-sycl-GroupGemmW8A16Xe20_inst)
    target_link_libraries(sgl-ops-sycl-GroupGemmW8A16Xe20 PUBLIC sgl-ops-sycl-GroupGemmW8A16Xe20_inst)
  endif()
  if(TARGET sgl-ops-sycl-qwen35_decode)
    foreach(_launch gdn attn gdn_verify attn_verify mtp gdn_split attn_split gdn_verify_split attn_verify_split
            b60_gdn b60_attn b60_gdn_verify b60_attn_verify b60_mtp)
      foreach(_dt fp16 bf16)
        target_link_libraries(sgl-ops-sycl-qwen35_decode PUBLIC sgl-ops-sycl-qwen35_${_launch}_launch_${_dt})
      endforeach()
    endforeach()
  endif()
endif() # bmg

set(SYCL_LINK_LIBRARIES_KEYWORD)

foreach(lib ${SGL_OPS_LIBRARIES})
  torch_compile_options(${lib})
  target_compile_options(${lib} PRIVATE ${TORCH_XPU_OPS_FLAGS})

  target_include_directories(${lib} SYSTEM PUBLIC ${TORCH_XPU_OPS_INCLUDE_DIRS})
  target_include_directories(${lib} SYSTEM PUBLIC ${ATen_XPU_INCLUDE_DIRS})
  target_include_directories(${lib} SYSTEM PUBLIC ${SYCL_INCLUDE_DIR})
  target_include_directories(${lib} SYSTEM PRIVATE ${Python3_INCLUDE_DIRS})
  target_link_libraries(${lib} PRIVATE ${Python3_LIBRARIES})

  target_include_directories(${lib} SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(${lib} PRIVATE ${TORCH_LIBRARIES} c10 torch torch_cpu ${SYCL_LIBRARY})
  target_link_libraries(${lib} PUBLIC ${SYCL_LIBRARY})

  # icpx (GNU-mode driver) objects reference _intel_fast_memcpy/memset (libircmt)
  # and carry no CRT /DEFAULTLIB directives, unlike icx-cl objects. link.exe finds
  # these libraries through LIB (vcvars64.bat).
  set(_libircmt "${SYCL_LIBRARY_DIR}/libircmt.lib")
  if(EXISTS "${_libircmt}")
    target_link_libraries(${lib} PRIVATE "${_libircmt}")
  endif()
  target_link_libraries(${lib} PRIVATE msvcrt.lib vcruntime.lib ucrt.lib)
endforeach()
