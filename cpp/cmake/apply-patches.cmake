# Apply every *.patch in PATCH_DIR, in file-name order, to the git checkout in
# the current working directory (FetchContent runs PATCH_COMMAND from the
# dependency's source dir).
#
#   cmake -DGIT_EXECUTABLE=<git> -DPATCH_DIR=<dir> -DPATCH_ROOT=<subdir> -P apply-patches.cmake
#
# PATCH_ROOT is the subdirectory the patch paths are relative to. The ggml
# patches were cut from the standalone ggml repo, so inside llama.cpp they
# apply under ggml/.
#
# Idempotent on purpose: FetchContent can rerun the patch step on a tree it
# already patched, and failing there would break every reconfigure. A patch
# that reverse-applies cleanly is already in, so it is skipped.
#
# Editing a patch in place is the one case this cannot handle — the old version
# is already applied, so the new one neither applies nor reverses. Delete
# _deps/llama_cpp-* in the build directory and reconfigure after changing one.

# Some git versions (e.g. 2.43) reject "--directory=.": they prepend it verbatim
# and then refuse the resulting "./src/..." as an invalid path.
set(directory_arg "")
if(NOT PATCH_ROOT STREQUAL ".")
    set(directory_arg "--directory=${PATCH_ROOT}")
endif()

file(GLOB patches "${PATCH_DIR}/*.patch")
list(SORT patches)

foreach(patch IN LISTS patches)
    get_filename_component(name "${patch}" NAME)

    execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply --reverse --check ${directory_arg} "${patch}"
        RESULT_VARIABLE not_applied
        OUTPUT_QUIET ERROR_QUIET
    )
    if(NOT not_applied)
        message(STATUS "patch already applied: ${name}")
        continue()
    endif()

    execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply ${directory_arg} "${patch}"
        RESULT_VARIABLE failed
    )
    if(failed)
        message(FATAL_ERROR
            "patch does not apply: ${name}\n"
            "The pinned GIT_TAG moved underneath it. Rebase the patch onto the new "
            "tag, or drop it if upstream has since merged the change.")
    endif()
    message(STATUS "patch applied: ${name}")
endforeach()
