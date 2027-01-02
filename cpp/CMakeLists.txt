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

# --- Vendored dependencies ----------------------------------------------------

# Static, position-independent: everything folds into one library for Unity,
# so there is no separate ggml for another native plugin to clash with. Windows
# reuses whichever ggml.dll loaded first, and Linux lets one copy's exported
# symbols interpose the other's. PIC because those static archives will end up
# inside a shared library.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Make sure that only one self-contained binary builds
# Include libstc++ and switch off OMP (ggml can fall back to its own thread pool)
set(GGML_OPENMP OFF)
if(MINGW)
    add_link_options(-static-libstdc++ -static-libgcc)
endif()

# Pinned to an exact commit, not a moving branch. Bump GIT_TAG only
# deliberately, and re-check that the patches still apply and that the notes
# below still hold.
#
# SOURCE_SUBDIR names a directory that does not exist, which makes
# FetchContent_MakeAvailable download and pin the source without calling
# add_subdirectory on it: that is done below, with the right settings.
FetchContent_Declare(
  llama_cpp
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG        87ef6595c49b65301640336671e7324e366ea6ef
  PATCH_COMMAND  ${CMAKE_COMMAND}
                   -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
                   -DPATCH_DIR=${CMAKE_CURRENT_SOURCE_DIR}/patches/ggml
                   -DPATCH_ROOT=ggml
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/apply-patches.cmake
  SOURCE_SUBDIR  _populate_only
)

FetchContent_MakeAvailable(llama_cpp)

# llama-common renders the chat templates. It is an internal library of
# llama.cpp without a stable API: recheck ChatTemplate.cpp when bumping
# GIT_TAG. It also contains a downloader, and OpenSSL would become a runtime
# dependency if it is installed on the build machine.
set(LLAMA_BUILD_COMMON ON)
set(LLAMA_OPENSSL OFF)
# libmtmd runs the TTS. Its API is experimental: recheck VoxCpm2TtsBackend.cpp
# when bumping GIT_TAG. MTMD_VIDEO would only add the decoding of videos with ffmpeg.
set(LLAMA_BUILD_MTMD ON)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
# Vendored code builds at the standard it was written and tested against: clang
# rejects parts of llama.cpp as C++23. EXCLUDE_FROM_ALL: build only what our
# targets actually link.
set(CMAKE_CXX_STANDARD 17)
add_subdirectory(${llama_cpp_SOURCE_DIR} ${llama_cpp_BINARY_DIR} EXCLUDE_FROM_ALL)
set(CMAKE_CXX_STANDARD 23)

# --- Our targets --------------------------------------------------------------

# Audio output for the CLI only; in typical library usage, the client app owns the audio device.
# We take the miniaudio.h vendored in llama.cpp and compile it here, with audio devices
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
    src/tts/VoxCpm2TtsBackend.cpp
)
target_include_directories(llmvoice-objects PUBLIC src)
target_link_libraries(llmvoice-objects PUBLIC llama llama-common mtmd Threads::Threads)
# PUBLIC: whoever links the objects must not see dllimport on Windows.
target_compile_definitions(llmvoice-objects PUBLIC LLMVOICE_BUILDING)

# Native plugin: the C ABI in llmvoice.h plus both backends. llama,
# mtmd and ggml are static + PIC, all in this one shared
# library (.so / .dll / .dylib).
add_library(llmvoice SHARED)
target_include_directories(llmvoice PUBLIC src)
# PRIVATE: llama and ggml are implementation details; consumers see llmvoice.h only.
target_link_libraries(llmvoice PRIVATE llmvoice-objects)
# Export only what llmvoice.h marks LLMVOICE_API, so no ggml_* / llama_* symbol
# leaks out to interpose on another plugin's copy (see BUILD_SHARED_LIBS above).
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

# The segmenter is header-only and touches no model, so this links nothing but
# a thread library and runs in milliseconds.
add_executable(segmenter_test tests/segmenter_test.cpp)
target_link_libraries(segmenter_test PRIVATE Threads::Threads Catch2::Catch2WithMain)
catch_discover_tests(segmenter_test PROPERTIES LABELS threads)

# Header-only and model-free as well.
add_executable(chat_history_test tests/chat_history_test.cpp)
target_link_libraries(chat_history_test PRIVATE Catch2::Catch2WithMain)
catch_discover_tests(chat_history_test)

add_executable(parentheses_test tests/parentheses_test.cpp)
target_link_libraries(parentheses_test PRIVATE Catch2::Catch2WithMain)
catch_discover_tests(parentheses_test)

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
