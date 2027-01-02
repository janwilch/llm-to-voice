cmake_minimum_required(VERSION 3.20)
project(llmvoice_cpp C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Windows finds a DLL only next to the .exe that loads it, so the llmvoice
# library and the CLI share one output directory on every platform.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# compile_commands.json, for clangd and other tooling outside CLion.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Git REQUIRED)
find_package(Threads REQUIRED)

# --- Standard dependencies ----------------------------------------------------
include(FetchContent)

# --- One ggml for the whole process -------------------------------------------
#
# llama.cpp and qwentts.cpp each ship their own ggml. Keeping both fails on
# every platform, just at a different stage each way: as CMake subprojects they
# collide on the "ggml" target; linked statically into one binary they collide
# on every ggml_* symbol; as shared libraries, Windows reuses whichever
# ggml.dll loaded first (the loader matches DLLs by name) and Linux lets one
# copy's exported symbols interpose the other's. Even kept fully private
# inside two separate DLLs, it would still mean two GPU contexts, when sharing
# one runtime between the LLM and the TTS is the point.
# So there is exactly one ggml, and both link it.
#
# Which one: llama.cpp's, plus the two patches qwentts.cpp's ggml fork carries
# on top of upstream (patches/ggml/0001, 0002). llama.cpp is where ggml
# development happens, so its copy is the newest; the fork is upstream + those
# two commits and nothing else, verified against upstream's history rather than
# by diff. patches/ggml/0003 and 0004 are our own clang build fixes.

# Static, position-independent: everything folds into one library for Unity,
# so there is no separate ggml.dll for another native plugin to clash with, and
# PIC because those static archives will end up inside a shared library.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ABI-CRITICAL. qwentts.cpp's tensor names exceed ggml's default of 64 and it
# builds with 128. GGML_MAX_NAME sizes the name buffer inside struct
# ggml_tensor, so every translation unit that includes ggml.h must agree on it
# — a mismatch changes the struct layout, links cleanly, and corrupts memory.
# Directory scope, set before any add_subdirectory, so ggml, libllama,
# qwen-core and our own code all inherit the same value.
add_compile_definitions(GGML_MAX_NAME=128)

# What llama.cpp sets up before adding its own ggml. We add ggml first, so
# llama.cpp never gets to — without these we would silently lose its CPU
# matmul kernels (LLAMAFILE) and CUDA graph capture, which qwentts.cpp's decode
# loop also relies on, and MSVC would reject ggml's large objects (/bigobj)
# and mangle the non-ASCII literals in both projects (/utf-8).
if(NOT DEFINED GGML_LLAMAFILE)
    set(GGML_LLAMAFILE_DEFAULT ON)
endif()
if(NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>")
endif()

# Make sure that only one self-contained binary builds
# Include libstc++ and switch off OMP (ggml can fall back to its own thread pool)
set(GGML_OPENMP OFF)
if(MINGW)
    add_link_options(-static-libstdc++ -static-libgcc)
endif()

# --- Vendored dependencies ----------------------------------------------------
#
# Pinned to exact commits, not moving branches. Bump a GIT_TAG only
# deliberately, and re-check that the patches still apply and that the notes
# on each dependency below still hold.
#
# SOURCE_SUBDIR names a directory that does not exist, which makes
# FetchContent_MakeAvailable download and pin the source without calling
# add_subdirectory on it. The order of the add_subdirectory calls below is the
# whole fix, so it is done by hand.
FetchContent_Declare(
  llama_cpp
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG        982937a3337f7e97ef08fd5603f4157575ece7e1
  PATCH_COMMAND  ${CMAKE_COMMAND}
                   -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
                   -DPATCH_DIR=${CMAKE_CURRENT_SOURCE_DIR}/patches/ggml
                   -DPATCH_ROOT=ggml
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/apply-patches.cmake
        COMMAND  ${CMAKE_COMMAND}
                   -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
                   -DPATCH_DIR=${CMAKE_CURRENT_SOURCE_DIR}/patches/llama
                   -DPATCH_ROOT=.
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/apply-patches.cmake
  SOURCE_SUBDIR  _populate_only
)

FetchContent_Declare(
  qwentts_cpp
  GIT_REPOSITORY https://github.com/ServeurpersoCom/qwentts.cpp.git
  GIT_TAG        779c7cb13a71ab7e39d543a332a56612670ff565
  # Its ggml submodule is the fork we replaced; do not fetch it at all.
  GIT_SUBMODULES ""
  SOURCE_SUBDIR  _populate_only
)

FetchContent_MakeAvailable(llama_cpp qwentts_cpp)

# ggml first, so that it exists as a target before llama.cpp looks for one.
# llama.cpp only adds its own "if (NOT TARGET ggml ...)" and is written to
# accept one from a parent project. EXCLUDE_FROM_ALL: build only what our
# targets actually link.
#
# llama-common renders the chat templates. It is an internal library of
# llama.cpp without a stable API: recheck ChatTemplate.cpp when bumping
# GIT_TAG. It also contains a downloader, and OpenSSL would become a runtime
# dependency if it is installed on the build machine.
set(LLAMA_BUILD_COMMON ON)
set(LLAMA_OPENSSL OFF)
add_subdirectory(${llama_cpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
add_subdirectory(${llama_cpp_SOURCE_DIR} ${llama_cpp_BINARY_DIR} EXCLUDE_FROM_ALL)

# qwentts.cpp's own CMakeLists.txt is not used. It adds its ggml
# unconditionally, resolves paths through ${CMAKE_SOURCE_DIR} (which is this
# directory once it is a subproject), redirects every target's output
# directory globally, and always builds five tools plus an HTTP server. Its
# library is three source files, so it is defined here instead. When bumping
# its GIT_TAG, diff its qwen-core target and top-level compile definitions
# against this block.
set(QWENTTS_DIR ${qwentts_cpp_SOURCE_DIR})

# version.h, generated with qwentts.cpp's own script so qt_version() reports
# exactly what an upstream build of this commit would.
execute_process(
    COMMAND ${CMAKE_COMMAND}
            -DSRC_DIR=${QWENTTS_DIR}
            -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/qwentts/version.h
            -P ${QWENTTS_DIR}/tools/version.cmake
)

add_library(qwen-core STATIC
    ${QWENTTS_DIR}/src/qwen.cpp
    ${QWENTTS_DIR}/src/pipeline-tts.cpp
    ${QWENTTS_DIR}/src/pipeline-codec.cpp
)
# Vendored code builds at the standard it was written and tested against.
set_target_properties(qwen-core PROPERTIES CXX_STANDARD 17)
# PUBLIC: consumers of a static archive must not see dllimport on Windows.
target_compile_definitions(qwen-core PUBLIC QWEN_STATIC)
target_include_directories(qwen-core
    PUBLIC  ${QWENTTS_DIR}/src
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/qwentts
)
target_link_libraries(qwen-core PUBLIC ggml Threads::Threads)

# --- Our targets --------------------------------------------------------------

# Audio output for the CLI only; in typical library usage, the client app owns the audio device.
# llama.cpp already vendors miniaudio.h (only compiled via the mtmd multimodal option)
# We take that miniaudio.h and compile it here
add_library(llmvoice-audio STATIC src/audio/miniaudio.c)
target_compile_definitions(llmvoice-audio PUBLIC
    MA_NO_DECODING MA_NO_GENERATION
    MA_NO_ENGINE MA_NO_NODE_GRAPH MA_NO_RESOURCE_MANAGER
)
# dlopen backends (PipeWire/PulseAudio/ALSA, ...) at runtime
target_link_libraries(llmvoice-audio PUBLIC vendor::miniaudio Threads::Threads ${CMAKE_DL_LIBS}
    $<$<NOT:$<PLATFORM_ID:Windows>>:m>
)

# Everything in the llmvoice library, as object files: pipeline_test links them
# directly, since the shared library does not export the internal API it needs.
add_library(llmvoice-objects OBJECT
    src/llmvoice.cpp
    src/logging/Log.cpp
    src/llm/ChatTemplate.cpp
    src/llm/LlamaCppBackend.cpp
    src/tts/Qwen3TtsBackend.cpp
)
target_include_directories(llmvoice-objects PUBLIC src)
target_link_libraries(llmvoice-objects PUBLIC llama llama-common qwen-core Threads::Threads)
# PUBLIC: whoever links the objects must not see dllimport on Windows.
target_compile_definitions(llmvoice-objects PUBLIC LLMVOICE_BUILDING)

# Native plugin: the C ABI in llmvoice.h plus both backends. llama,
# qwen-core and ggml are static + PIC, all in this one shared
# library (.so / .dll / .dylib).
add_library(llmvoice SHARED)
target_include_directories(llmvoice PUBLIC src)
# PRIVATE: llama and ggml are implementation details; consumers see llmvoice.h only.
target_link_libraries(llmvoice PRIVATE llmvoice-objects)
# Export only what llmvoice.h marks LLMVOICE_API, so no ggml_* / llama_* symbol
# leaks out to interpose on another plugin's copy (see the ggml note above).
# The presets cover our own sources; the static archives were compiled with
# default visibility, so on ELF their symbols are stripped from the export
# table at link time instead. Windows exports nothing unmarked anyway.
set_target_properties(llmvoice PROPERTIES
    # whether a "lib" prefix is appended is platform dependent. Make this uniform
    PREFIX ""
    IMPORT_PREFIX ""
)
set_target_properties(llmvoice-objects PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_link_options(llmvoice PRIVATE
    $<$<PLATFORM_ID:Linux,FreeBSD,Android>:LINKER:--exclude-libs,ALL>
)

add_executable(llmvoice_cpp src/main.cpp)

target_link_libraries(llmvoice_cpp PRIVATE llmvoice llmvoice-audio)

# Look for llmvoice.so next to the executable, not at its absolute build path,
# so that the bin folder can be moved and distributed.
set_target_properties(llmvoice_cpp PROPERTIES BUILD_RPATH_USE_ORIGIN ON)

# --- Test dependencies --------------------------------------------------------
#
# Declared here, not up top, so Catch2 inherits the static/PIC settings
# above. Nothing outside tests/ links it: llmvoice_cpp never sees Catch2.
FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.16.0
)

FetchContent_MakeAvailable(Catch2)

# catch_discover_tests() ships in Catch2's extras/, which is not on the module
# path by default. The variable is the lowercased declared name.
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)

enable_testing()

# The label "threads" marks the tests that the tsan preset runs.

# Links libllama and qwen-core into one binary and checks they share one ggml
# with one GGML_MAX_NAME. If this builds and passes, the collision is solved.
add_executable(deps_smoke tests/deps_smoke.cpp)
target_link_libraries(deps_smoke PRIVATE llama qwen-core Catch2::Catch2WithMain)
catch_discover_tests(deps_smoke)

# The segmenter is header-only and touches no model, so this links nothing but
# a thread library and runs in milliseconds.
add_executable(segmenter_test tests/segmenter_test.cpp)
target_link_libraries(segmenter_test PRIVATE Threads::Threads Catch2::Catch2WithMain)
catch_discover_tests(segmenter_test PROPERTIES LABELS threads)

# Header-only and model-free as well.
add_executable(chat_history_test tests/chat_history_test.cpp)
target_link_libraries(chat_history_test PRIVATE Catch2::Catch2WithMain)
catch_discover_tests(chat_history_test)

# Renders the chat templates that llama.cpp ships for its own tests. No models.
add_executable(chat_template_test tests/chat_template_test.cpp)
target_link_libraries(chat_template_test PRIVATE llmvoice-objects Catch2::Catch2WithMain)
target_compile_definitions(chat_template_test PRIVATE CHAT_TEMPLATES_DIR="${llama_cpp_SOURCE_DIR}/models/templates")
catch_discover_tests(chat_template_test)

# The whole pipeline behind the C API, with fake backends: links the engines but
# loads no model. The timeout turns a deadlock into a failure.
add_executable(pipeline_test tests/pipeline_test.cpp)
target_link_libraries(pipeline_test PRIVATE llmvoice-objects Catch2::Catch2WithMain)
catch_discover_tests(pipeline_test PROPERTIES TIMEOUT 60 LABELS threads)

message(STATUS "llama.cpp   vendored at ${llama_cpp_SOURCE_DIR}")
message(STATUS "qwentts.cpp vendored at ${qwentts_cpp_SOURCE_DIR}")
