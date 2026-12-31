# SPDX-License-Identifier: BSD-3-Clause

set(FOLDER_NAME "exe")

if(CUNLS_ENABLED)
    # sfm.cc is shared by the command-line executable and the test library.
    set_property(SOURCE sfm.cc APPEND PROPERTY COMPILE_DEFINITIONS CUNLS_ENABLED)
endif()

if(IS_MSVC)
    add_compile_options("/bigobj")
endif()

set(OPTIONAL_LIBS)
if(CUDA_ENABLED)
    list(APPEND OPTIONAL_LIBS colmap_util_cuda)
    if(MVS_ENABLED)
        list(APPEND OPTIONAL_LIBS colmap_mvs_cuda)
    endif()
endif()
if(HIP_ENABLED)
    list(APPEND OPTIONAL_LIBS colmap_util_cuda)
    if(MVS_ENABLED)
        list(APPEND OPTIONAL_LIBS colmap_mvs_cuda)
    endif()
endif()
if(GUI_ENABLED)
    list(APPEND OPTIONAL_LIBS
        colmap_ui
    )
endif()

set(COLMAP_EXE_SRCS
    feature.h feature.cc
    image.h image.cc
    sfm.h sfm.cc
    model.h model.cc
)
set(COLMAP_EXE_PUBLIC_LIBS
    colmap_controllers
    colmap_estimators
    colmap_geometry
    colmap_optim
    colmap_scene
    colmap_sfm
    colmap_util
)
if(MVS_ENABLED)
    list(APPEND COLMAP_EXE_SRCS mvs.h mvs.cc)
    list(APPEND COLMAP_EXE_PUBLIC_LIBS colmap_mvs)
endif()

COLMAP_ADD_LIBRARY(
    NAME colmap_exe
    SRCS
        ${COLMAP_EXE_SRCS}
    PUBLIC_LINK_LIBS
        ${COLMAP_EXE_PUBLIC_LIBS}
    PRIVATE_LINK_LIBS
        ${COLMAP_BOOST_HEADER_LIBS}
        colmap_sfm
)

COLMAP_ADD_TEST(
    NAME image_test
    SRCS image_test.cc
    LINK_LIBS colmap_exe
)

COLMAP_ADD_TEST(
    NAME sfm_test
    SRCS sfm_test.cc
    LINK_LIBS colmap_exe
)

set(COLMAP_MAIN_SRCS
    colmap.cc
    database.cc
    feature.cc
    gui.cc
    image.cc
    model.cc
    sfm.cc
    vocab_tree.cc
)
if(MVS_ENABLED)
    list(APPEND COLMAP_MAIN_SRCS mvs.cc)
    list(APPEND OPTIONAL_LIBS colmap_mvs)
endif()

COLMAP_ADD_EXECUTABLE(
    NAME colmap_main
    SRCS
        ${COLMAP_MAIN_SRCS}
    LINK_LIBS
        colmap_controllers
        colmap_retrieval
        colmap_scene
        colmap_sfm
        colmap_util
        ${OPTIONAL_LIBS}
        ${COLMAP_BOOST_HEADER_LIBS}
)
if(HIP_ENABLED)
    target_link_libraries(colmap_main hip::host hip::hiprand roc::rocrand)
endif()
set_target_properties(colmap_main PROPERTIES OUTPUT_NAME colmap)
if(GUI_ENABLED AND WIN32)
    # A double-clickable GUI alongside the unchanged command dispatcher.
    add_executable(cumap_studio WIN32 studio_main.cc gui.cc studio.rc)
    target_include_directories(cumap_studio PRIVATE "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>")
    set_target_properties(cumap_studio PROPERTIES OUTPUT_NAME "cuMAP-Studio")
    target_link_libraries(cumap_studio PRIVATE
        colmap_ui colmap_controllers colmap_retrieval colmap_scene colmap_sfm
        colmap_util ${OPTIONAL_LIBS} ${COLMAP_BOOST_HEADER_LIBS})
    if(MSVC)
        target_compile_options(cumap_studio PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/bigobj;/utf-8>")
        target_link_options(cumap_studio PRIVATE /ENTRY:mainCRTStartup)
    endif()
    if(CUMAP_DELAY_CUDA12)
        target_link_libraries(cumap_studio PRIVATE delayimp)
        target_link_options(cumap_studio PRIVATE
            "/DELAYLOAD:cublas64_12.dll" "/DELAYLOAD:cusparse64_12.dll"
            "/DELAYLOAD:cusolver64_11.dll")
    endif()
    install(TARGETS cumap_studio RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(CUMAP_DELAY_CUDA12)
    # Extraction, matching and CPU solves do not need the cuNLS math DLLs.
    target_link_libraries(colmap_main delayimp)
    target_link_options(colmap_main PRIVATE
        "/DELAYLOAD:cublas64_12.dll"
        "/DELAYLOAD:cusparse64_12.dll"
        "/DELAYLOAD:cusolver64_11.dll")
endif()
add_custom_command(TARGET colmap_main POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:colmap_main>"
            "$<TARGET_FILE_DIR:colmap_main>/cumap${CMAKE_EXECUTABLE_SUFFIX}" VERBATIM)
add_custom_target(cumap DEPENDS colmap_main)
install(PROGRAMS "$<TARGET_FILE:colmap_main>" DESTINATION ${CMAKE_INSTALL_BINDIR}
        RENAME "cumap${CMAKE_EXECUTABLE_SUFFIX}")
