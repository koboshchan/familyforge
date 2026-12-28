cmake_minimum_required(VERSION 3.22)
project(familyforge_v3_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FF_NATIVE_CPU_ARCH "Enable host CPU SIMD/FMA instruction set tuning" ON)
option(FF_PORTABLE_BINARY "Build portable SIMD binaries (AVX2 on x86_64, apple-m1 on arm64) for distribution" OFF)
option(FF_STATIC_DEPS "Prefer static archives (.a) for OpenSSL, MPFR, and GMP on UNIX/macOS" OFF)

# Use the same WebSocket implementation on all platforms, including systems
# whose packaged curl predates curl_ws_recv or disables WS at build time.
include(FetchContent)
function(ff_add_curl)
    set(BUILD_CURL_EXE OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_LIBCURL_DOCS OFF CACHE BOOL "" FORCE)
    set(BUILD_MISC_DOCS OFF CACHE BOOL "" FORCE)
    set(ENABLE_CURL_MANUAL OFF CACHE BOOL "" FORCE)
    set(CURL_DISABLE_INSTALL ON CACHE BOOL "" FORCE)
    set(CURL_DISABLE_WEBSOCKETS OFF CACHE BOOL "" FORCE)
    set(CURL_USE_LIBPSL OFF CACHE BOOL "" FORCE)
    set(CURL_ZLIB "OFF" CACHE STRING "" FORCE)
    set(CURL_ZSTD "OFF" CACHE STRING "" FORCE)
    set(CURL_BROTLI "OFF" CACHE STRING "" FORCE)
    set(CURL_USE_LIBSSH2 OFF CACHE BOOL "" FORCE)
    set(CURL_USE_LIBSSH OFF CACHE BOOL "" FORCE)
    set(USE_NGHTTP2 OFF CACHE BOOL "" FORCE)
    set(CURL_USE_LIBIDN2 OFF CACHE BOOL "" FORCE)
    set(USE_LIBIDN2 OFF CACHE BOOL "" FORCE)
    set(USE_APPLE_IDN OFF CACHE BOOL "" FORCE)
    set(CURL_USE_GSSAPI OFF CACHE BOOL "" FORCE)
    set(CURL_USE_GSASL OFF CACHE BOOL "" FORCE)
    set(CURL_USE_LIBUV OFF CACHE BOOL "" FORCE)
    set(ENABLE_ARES OFF CACHE BOOL "" FORCE)
    foreach(protocol DICT FILE FTP GOPHER IMAP IPFS LDAP LDAPS MQTT POP3 RTSP SMTP TELNET TFTP SMB)
        set(CURL_DISABLE_${protocol} ON CACHE BOOL "" FORCE)
    endforeach()
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    if(WIN32)
        set(CURL_USE_SCHANNEL ON CACHE BOOL "" FORCE)
    else()
        if(FF_STATIC_DEPS)
            set(OPENSSL_USE_STATIC_LIBS ON)
        endif()
        if(APPLE)
            set(USE_APPLE_SECTRUST ON CACHE BOOL "" FORCE)
            if(NOT DEFINED OPENSSL_ROOT_DIR)
                foreach(cand "/opt/homebrew/opt/openssl@3" "/opt/homebrew/opt/openssl" "/usr/local/opt/openssl@3" "/usr/local/opt/openssl")
                    if(EXISTS "${cand}/include/openssl/ssl.h")
                        set(OPENSSL_ROOT_DIR "${cand}")
                        break()
                    endif()
                endforeach()
            endif()
        endif()
        set(CURL_USE_OPENSSL ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(curl
        URL https://curl.se/download/curl-8.24.0.tar.xz
        URL_HASH SHA256=fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174
    )
    FetchContent_MakeAvailable(curl)
endfunction()
ff_add_curl()

if(MSVC)
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CXX>:/Oi>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
    if(FF_PORTABLE_BINARY AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86")
        message(STATUS "FamilyForge Native: Portable distribution build enabled (/arch:AVX2)")
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    elseif(FF_NATIVE_CPU_ARCH AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86")
        include(CheckCXXSourceRuns)
        check_cxx_source_runs("
            #include <intrin.h>
            int main() {
                int i0[4] = {}, i1[4] = {}, i7[4] = {};
                __cpuid(i0, 0);
                if (i0[0] < 7) return 1;
                __cpuid(i1, 1);
                if (!(i1[2] & (1 << 27))) return 1; // OSXSAVE
                unsigned long long xcr0 = _xgetbv(0);
                if ((xcr0 & 0xE6ULL) != 0xE6ULL) return 1; // XMM+YMM+ZMM state
                __cpuidex(i7, 7, 0);
                // AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31)
                const int need = (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31);
                return ((i7[1] & need) == need) ? 0 : 1;
            }
        " FF_HOST_HAS_AVX512)
        if(FF_HOST_HAS_AVX512)
            message(STATUS "FamilyForge Native: Enabling MSVC /arch:AVX512 for host CPU")
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX512>)
        else()
            check_cxx_source_runs("
                #include <intrin.h>
                int main() {
                    int i0[4] = {}, i1[4] = {}, i7[4] = {};
                    __cpuid(i0, 0);
                    if (i0[0] < 7) return 1;
                    __cpuid(i1, 1);
                    if (!(i1[2] & (1 << 27)) || !(i1[2] & (1 << 12))) return 1; // OSXSAVE + FMA
                    if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return 1;
                    __cpuidex(i7, 7, 0);
                    return (i7[1] & (1 << 5)) ? 0 : 1; // AVX2
                }
            " FF_HOST_HAS_AVX2)
            if(FF_HOST_HAS_AVX2)
                message(STATUS "FamilyForge Native: Enabling MSVC /arch:AVX2 for host CPU")
                add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
            endif()
        endif()
    endif()
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
    if(FF_PORTABLE_BINARY)
        include(CheckCXXCompilerFlag)
        if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            check_cxx_compiler_flag("-mcpu=apple-m1" FF_HAS_MCPU_M1)
            if(FF_HAS_MCPU_M1)
                message(STATUS "FamilyForge Native: Portable Apple Silicon build enabled (-mcpu=apple-m1)")
                add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mcpu=apple-m1>)
            endif()
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
            check_cxx_compiler_flag("-march=x86-64-v3" FF_HAS_X86_64_V3)
            if(FF_HAS_X86_64_V3)
                message(STATUS "FamilyForge Native: Portable x86_64 build enabled (-march=x86-64-v3)")
                add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=x86-64-v3>)
            endif()
        endif()
    elseif(FF_NATIVE_CPU_ARCH)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-march=native" FF_HAS_MARCH_NATIVE)
        if(FF_HAS_MARCH_NATIVE)
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
        else()
            check_cxx_compiler_flag("-mcpu=native" FF_HAS_MCPU_NATIVE)
            if(FF_HAS_MCPU_NATIVE)
                add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mcpu=native>)
            endif()
        endif()
    endif()
endif()

option(FF_ENABLE_CUDA "Build pure CUDA C++ GPU Stage 1 & Stage 2 relaxer" ON)
if(APPLE)
    option(FF_ENABLE_METAL "Build native Apple Metal GPU Stage 1 & Stage 2 relaxer (macOS)" ON)
    set(FF_ENABLE_CUDA OFF)
else()
    set(FF_ENABLE_METAL OFF)
endif()

if(FF_ENABLE_METAL)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
    find_library(FF_METAL_FRAMEWORK Metal REQUIRED)
    find_library(FF_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    add_compile_definitions(FF_HAS_METAL=1)
    message(STATUS "FamilyForge Native: Apple Metal enabled (Stage 1 FP32 + Stage 2 df64 compute shaders)")
elseif(FF_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(FF_DEFAULT_CUDA_ARCHS ON)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
    endif()
    if(MSVC AND NOT CMAKE_CUDA_FLAGS MATCHES "allow-unsupported-compiler")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler -Xcompiler=/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler=/EHsc")
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(FF_DEFAULT_CUDA_ARCHS AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
            list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
        endif()
        find_package(CUDAToolkit REQUIRED)
        add_compile_definitions(FF_HAS_CUDA=1)
        message(STATUS "FamilyForge Native: CUDA enabled (${CMAKE_CUDA_COMPILER}, archs=${CMAKE_CUDA_ARCHITECTURES})")
    else()
        message(WARNING "FamilyForge Native: CUDA compiler not found; building CPU-only worker.")
        set(FF_ENABLE_CUDA OFF)
    endif()
endif()

option(FF_ENABLE_OFFICIAL_CHECKER "Use MPFR+GMP native C++ official checker for close_certify certification" ON)

FetchContent_Declare(ff_sqlite
    URL https://www.sqlite.org/2025/sqlite-amalgamation-3500400.zip
    URL_HASH SHA256=1d3049dd0f830a025a53105fc79fd2ab9431aea99e137809d064d8ee8356b032)
FetchContent_MakeAvailable(ff_sqlite)
add_library(ff_cache_sqlite STATIC ${ff_sqlite_SOURCE_DIR}/sqlite3.c)
target_include_directories(ff_cache_sqlite PUBLIC ${ff_sqlite_SOURCE_DIR})
target_compile_definitions(ff_cache_sqlite PRIVATE SQLITE_OMIT_LOAD_EXTENSION SQLITE_THREADSAFE=1)

add_library(ff_core STATIC
    src/sha256.cpp
    src/gzip.cpp
    src/json.cpp
    src/geometry.cpp
    src/csv_cert.cpp
    src/official_checker_lib.cpp
    src/worker_socket.cpp
    src/v3_client.cpp
    src/konig_splice.cpp
    src/families_cpu.cpp
    src/close_cpu.cpp
    src/win32_ui.cpp
)
target_link_libraries(ff_core PRIVATE CURL::libcurl ff_cache_sqlite)
target_include_directories(ff_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(FF_ENABLE_OFFICIAL_CHECKER)
    set(_ff_mpfr_hints
        "/opt/homebrew/opt/mpfr"
        "/usr/local/opt/mpfr"
        "/opt/homebrew"
        "/usr/local"
        "C:/msys64/ucrt64"
    )
    set(_ff_gmp_hints
        "/opt/homebrew/opt/gmp"
        "/usr/local/opt/gmp"
        "/opt/homebrew"
        "/usr/local"
        "C:/msys64/ucrt64"
    )
    find_path(FF_MPFR_INCLUDE_DIR NAMES mpfr.h HINTS ${_ff_mpfr_hints} PATH_SUFFIXES include)
    find_path(FF_GMP_INCLUDE_DIR NAMES gmp.h HINTS ${_ff_gmp_hints} PATH_SUFFIXES include include/x86_64-linux-gnu)
    if(WIN32)
        find_library(FF_MPFR_LIBRARY NAMES libmpfr.dll.a mpfr HINTS ${_ff_mpfr_hints} PATH_SUFFIXES lib)
        find_library(FF_GMP_LIBRARY NAMES libgmp.dll.a gmp HINTS ${_ff_gmp_hints} PATH_SUFFIXES lib)
    elseif(FF_STATIC_DEPS)
        find_library(FF_MPFR_LIBRARY NAMES libmpfr.a mpfr HINTS ${_ff_mpfr_hints} PATH_SUFFIXES lib lib/x86_64-linux-gnu)
        find_library(FF_GMP_LIBRARY NAMES libgmp.a gmp HINTS ${_ff_gmp_hints} PATH_SUFFIXES lib lib/x86_64-linux-gnu)
    else()
        find_library(FF_MPFR_LIBRARY NAMES mpfr HINTS ${_ff_mpfr_hints} PATH_SUFFIXES lib lib/x86_64-linux-gnu)
        find_library(FF_GMP_LIBRARY NAMES gmp HINTS ${_ff_gmp_hints} PATH_SUFFIXES lib lib/x86_64-linux-gnu)
    endif()

    if(FF_MPFR_INCLUDE_DIR AND FF_GMP_INCLUDE_DIR AND FF_MPFR_LIBRARY AND FF_GMP_LIBRARY)
        message(STATUS "FamilyForge Native: Integrated C++ official checker enabled (MPFR=${FF_MPFR_LIBRARY}, GMP=${FF_GMP_LIBRARY})")
        target_compile_definitions(ff_core PUBLIC FF_HAS_OFFICIAL_CHECKER=1)
        if(WIN32 AND FF_MPFR_INCLUDE_DIR MATCHES "msys64")
            # Copy ONLY mpfr.h and gmp.h into an isolated build subdir so MSYS2 MinGW CRT headers
            # (stdlib.h / _mingw.h / corecrt_wstdio.h) never shadow MSVC's UCRT headers!
            set(_ff_mpfr_isolated_inc "${CMAKE_CURRENT_BINARY_DIR}/mpfr_inc")
            file(MAKE_DIRECTORY "${_ff_mpfr_isolated_inc}")
            configure_file("${FF_MPFR_INCLUDE_DIR}/mpfr.h" "${_ff_mpfr_isolated_inc}/mpfr.h" COPYONLY)
            configure_file("${FF_GMP_INCLUDE_DIR}/gmp.h" "${_ff_mpfr_isolated_inc}/gmp.h" COPYONLY)
            target_include_directories(ff_core PRIVATE "${_ff_mpfr_isolated_inc}")
        else()
            target_include_directories(ff_core PRIVATE "${FF_MPFR_INCLUDE_DIR}" "${FF_GMP_INCLUDE_DIR}")
        endif()
        target_link_libraries(ff_core PUBLIC "${FF_MPFR_LIBRARY}" "${FF_GMP_LIBRARY}")
        if(MSVC)
            set_source_files_properties(src/official_checker_lib.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
        else()
            set_source_files_properties(src/official_checker_lib.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
        endif()

        # On Windows, copy runtime MPFR/GMP DLLs next to built binaries so workers/tests run standalone.
        if(WIN32)
            get_filename_component(_ff_mpfr_libdir "${FF_MPFR_LIBRARY}" DIRECTORY)
            set(_ff_mpfr_bindir "${_ff_mpfr_libdir}/../bin")
            set(FF_OFFICIAL_CHECKER_RUNTIME_DLLS "")
            foreach(_dll "libmpfr-6.dll" "libgmp-10.dll" "libgcc_s_seh-1.dll" "libwinpthread-1.dll")
                if(EXISTS "${_ff_mpfr_bindir}/${_dll}")
                    list(APPEND FF_OFFICIAL_CHECKER_RUNTIME_DLLS "${_ff_mpfr_bindir}/${_dll}")
                    file(COPY "${_ff_mpfr_bindir}/${_dll}" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
                endif()
            endforeach()
        endif()
    else()
        message(WARNING "FamilyForge Native: MPFR/GMP not found; falling back to 106-bit double-double certifier.")
    endif()
endif()

if(WIN32)
    target_link_libraries(ff_core PUBLIC ws2_32 user32 gdi32 comctl32 crypt32 shell32 ole32)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(ff_core PUBLIC Threads::Threads)
endif()

add_library(ff_cuda_backend STATIC)
target_include_directories(ff_cuda_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(FF_ENABLE_METAL)
    set(FF_METAL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set(FF_METAL_SHADER_HEADER "${FF_METAL_GEN_DIR}/relax_metal_shaders.hpp")
    file(MAKE_DIRECTORY "${FF_METAL_GEN_DIR}")
    add_custom_command(
        OUTPUT "${FF_METAL_SHADER_HEADER}"
        COMMAND "${CMAKE_COMMAND}"
            "-DSTAGE1_METAL=${CMAKE_CURRENT_SOURCE_DIR}/metal/relax_metal_stage1.metal"
            "-DSTAGE2_METAL=${CMAKE_CURRENT_SOURCE_DIR}/metal/relax_metal_stage2.metal"
            "-DOUT_HEADER=${FF_METAL_SHADER_HEADER}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/metal/embed_shaders.cmake"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/relax_metal_stage1.metal"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/relax_metal_stage2.metal"
            "${CMAKE_CURRENT_SOURCE_DIR}/metal/embed_shaders.cmake"
        COMMENT "Embedding Metal compute shaders into relax_metal_shaders.hpp"
        VERBATIM
    )
    target_sources(ff_cuda_backend PRIVATE metal/relax_metal.mm "${FF_METAL_SHADER_HEADER}")
    target_include_directories(ff_cuda_backend PRIVATE "${FF_METAL_GEN_DIR}")
    set_source_files_properties(metal/relax_metal.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc;-Wall;-Wextra;-O3"
    )
    target_link_libraries(ff_cuda_backend PUBLIC "${FF_METAL_FRAMEWORK}" "${FF_FOUNDATION_FRAMEWORK}")
elseif(FF_ENABLE_CUDA)
    target_sources(ff_cuda_backend PRIVATE cuda/relax_cuda.cu)
    target_link_libraries(ff_cuda_backend PUBLIC CUDA::cudart_static)
else()
    target_sources(ff_cuda_backend PRIVATE src/cuda_stub.cpp)
endif()

set(FF_WORKER_BUILD 0 CACHE STRING "Worker build number for a local build of a tagged release")
if(DEFINED ENV{GITHUB_RUN_NUMBER})
    set(FF_WORKER_BUILD "$ENV{GITHUB_RUN_NUMBER}")
endif()
if(NOT FF_WORKER_BUILD MATCHES "^[0-9]+$")
    message(FATAL_ERROR "FF_WORKER_BUILD must be a decimal build number")
endif()
target_compile_definitions(ff_core PRIVATE FF_WORKER_BUILD=${FF_WORKER_BUILD})
add_executable(familyforge_v3_native src/worker_main.cpp)
if(WIN32)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/update_gui.ps1)
    file(READ src/update_gui.ps1 FF_UPDATE_SCRIPT)
    if(FF_UPDATE_SCRIPT MATCHES "\"")
        message(FATAL_ERROR "Use single quotes in the embedded updater")
    endif()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ff_update_script.hpp" "LR\"FFPS(${FF_UPDATE_SCRIPT})FFPS\"")
    include_directories("${CMAKE_CURRENT_BINARY_DIR}")
    if(DEFINED ENV{GITHUB_RUN_NUMBER})
        add_compile_definitions(FF_RELEASE_BUILD=$ENV{GITHUB_RUN_NUMBER})
    endif()
endif()
target_link_libraries(familyforge_v3_native PRIVATE ff_core ff_cuda_backend)

if(WIN32)
    # Keep familyforge_v3_gui 100% free of CUDA/NVML driver handles so a WDDM channel reset
    # (nvlddmkm Event ID 153) can only affect the isolated familyforge_v3_native --cuda-helper child.
    add_executable(familyforge_v3_gui WIN32 src/worker_main.cpp src/cuda_stub.cpp)
    target_compile_definitions(familyforge_v3_gui PRIVATE FF_WIN32_GUI_SUBSYSTEM=1)
    target_link_libraries(familyforge_v3_gui PRIVATE ff_core)
elseif(APPLE AND FF_ENABLE_METAL)
    find_library(FF_APPKIT_FRAMEWORK AppKit REQUIRED)
    find_library(FF_SECURITY_FRAMEWORK Security REQUIRED)
    set(FF_MAC_RELEASE_BUILD 0 CACHE STRING "FamilyForge macOS release build number (0 for local builds)")
    if(DEFINED ENV{GITHUB_RUN_NUMBER})
        set(FF_MAC_RELEASE_BUILD "$ENV{GITHUB_RUN_NUMBER}")
    endif()
    if(NOT FF_MAC_RELEASE_BUILD MATCHES "^[0-9]+$")
        message(FATAL_ERROR "FF_MAC_RELEASE_BUILD must be a decimal build number")
    endif()
    add_executable(familyforge_v3_gui MACOSX_BUNDLE
        src/worker_main.cpp macos/worker_ui.mm macos/update_gui.mm)
    set_target_properties(familyforge_v3_gui PROPERTIES
        OUTPUT_NAME "FamilyForge Worker"
        MACOSX_BUNDLE_GUI_IDENTIFIER "org.familyforge.worker"
        MACOSX_BUNDLE_BUNDLE_NAME "FamilyForge Worker"
        MACOSX_BUNDLE_BUNDLE_VERSION "${FF_MAC_RELEASE_BUILD}"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "3.0")
    target_compile_definitions(familyforge_v3_gui PRIVATE
        FF_MACOS_GUI=1 FF_RELEASE_BUILD=${FF_MAC_RELEASE_BUILD})
    target_compile_options(familyforge_v3_gui PRIVATE
        $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-Wall;-Wextra>)
    target_link_libraries(familyforge_v3_gui PRIVATE ff_core ff_cuda_backend
        "${FF_APPKIT_FRAMEWORK}" "${FF_SECURITY_FRAMEWORK}")
endif()

enable_testing()
add_executable(ff_native_core_tests tests/test_native_core.cpp)
target_link_libraries(ff_native_core_tests PRIVATE ff_core ff_cuda_backend)
add_test(NAME ff_native_core_tests COMMAND ff_native_core_tests)

add_executable(ff_normal_tests tests/test_normal.cpp)
add_test(NAME ff_normal_tests COMMAND ff_normal_tests)

add_executable(ff_close_bench EXCLUDE_FROM_ALL tests/bench_close.cpp)
target_link_libraries(ff_close_bench PRIVATE ff_core ff_cuda_backend)

add_executable(ff_search_bench EXCLUDE_FROM_ALL tests/bench_search.cpp)
target_link_libraries(ff_search_bench PRIVATE ff_core)

add_executable(ff_stage1_bench EXCLUDE_FROM_ALL tests/bench_stage1.cpp)
target_link_libraries(ff_stage1_bench PRIVATE ff_core ff_cuda_backend)

add_executable(ff_gpu_upload_tests tests/test_gpu_upload.cpp)
target_link_libraries(ff_gpu_upload_tests PRIVATE ff_core ff_cuda_backend)
add_test(NAME ff_gpu_upload_tests COMMAND ff_gpu_upload_tests)

add_executable(ff_metal_vs_cpu_tests tests/test_metal_vs_cpu.cpp)
target_link_libraries(ff_metal_vs_cpu_tests PRIVATE ff_core ff_cuda_backend)
add_test(NAME ff_metal_vs_cpu_tests COMMAND ff_metal_vs_cpu_tests)
