# SPDX-License-Identifier: BSD-3-Clause
# vcpkg can put an older FAISS in the same prefix as Boost and Eigen.
# Put the fetched headers first only for sources that include FAISS.
function(cumap_pin_faiss_headers)
    if(MSVC AND FETCH_FAISS AND TARGET faiss)
        get_target_property(_src faiss SOURCE_DIR)
        get_filename_component(_root "${_src}" DIRECTORY)
        if(NOT EXISTS "${_root}/faiss/Index.h")
            message(FATAL_ERROR "Cannot locate fetched FAISS headers under ${_root}")
        endif()
        # MSVC de-duplicates the external include paths added by imported
        # targets. Stage the pinned headers in COLMAP's first build-only
        # include directory to avoid silently using vcpkg's older ABI.
        file(COPY "${_root}/faiss" DESTINATION "${CMAKE_BINARY_DIR}/include"
             FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.inl"
             PATTERN "*.cuh" PATTERN "*.inc")
        foreach(_source feature/index.cc controllers/pairing.cc retrieval/visual_index.cc)
            get_filename_component(_dir "${_source}" DIRECTORY)
            set_property(SOURCE "${CMAKE_SOURCE_DIR}/src/colmap/${_source}"
                DIRECTORY "${CMAKE_SOURCE_DIR}/src/colmap/${_dir}"
                APPEND PROPERTY COMPILE_DEFINITIONS "CUMAP_FETCHED_FAISS=1")
        endforeach()
    endif()
endfunction()
cmake_language(DEFER CALL cumap_pin_faiss_headers)
