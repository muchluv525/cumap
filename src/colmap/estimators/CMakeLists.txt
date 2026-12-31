# SPDX-License-Identifier: BSD-3-Clause

set(FOLDER_NAME "estimators")

add_subdirectory(cost_functions)
add_subdirectory(solvers)

set(ESTIMATORS_SRCS
    alignment.h alignment.cc
    bundle_adjustment.h bundle_adjustment.cc
    bundle_adjustment_caspar.h bundle_adjustment_caspar.cc
    bundle_adjustment_ceres.h bundle_adjustment_ceres.cc
    ceres_loss_function.h ceres_loss_function.cc
    coordinate_frame.h coordinate_frame.cc
    covariance.h covariance.cc
    fundamental_matrix_degensac.h fundamental_matrix_degensac.cc
    generalized_pose.h generalized_pose.cc
    global_positioning.h global_positioning.cc
    gravity_refinement.h gravity_refinement.cc
    pose.h pose.cc
    rotation_averaging.h rotation_averaging.cc
    rotation_averaging_ceres.h rotation_averaging_ceres.cc
    rotation_averaging_l1_irls.h rotation_averaging_l1_irls.cc
    triangulation.h triangulation.cc
    two_view_geometry.h two_view_geometry.cc
    two_view_rotation_covariance.h two_view_rotation_covariance.cc
    view_graph_calibration.h view_graph_calibration.cc
)

COLMAP_ADD_LIBRARY(
    NAME colmap_estimators
    SRCS ${ESTIMATORS_SRCS}
    PUBLIC_LINK_LIBS
        colmap_util
        colmap_math
        colmap_feature_types
        colmap_geometry
        colmap_sensor
        colmap_image
        colmap_scene
        colmap_optim
        colmap_estimators_cost_functions
        colmap_estimators_solvers
        Eigen3::Eigen
        Ceres::ceres
        PoseLib::PoseLib
)

target_sources(colmap_estimators PRIVATE ../../cumap/scene/adapter.cc)
if(CUDA_ENABLED)
    # Use the native CUDA math settings for the new factors and double-precision
    # scoring kernels. The upstream SIFT and MVS targets keep their own flags.
    string(REPLACE "--use_fast_math" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
    # The static cuNLS SDK instantiates the same DeviceVector templates with
    # legacy default-stream semantics. Keep MSVC COMDATs interchangeable.
    if(CUNLS_ENABLED)
        string(REPLACE "--default-stream per-thread" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
    endif()
    if(MSVC)
        target_compile_options(colmap_estimators PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
endif()
if(CUNLS_ENABLED)
    target_sources(colmap_estimators PRIVATE
        ../../cumap/runtime/solver_libraries.cc
        ../../cumap/pose/erp_pnp.cu
        ../../cumap/solver/solve_session.cu)
    target_compile_definitions(colmap_estimators PRIVATE CUNLS_ENABLED)
    if(CUMAP_DELAY_CUDA12)
        set_source_files_properties(../../cumap/runtime/solver_libraries.cc
            PROPERTIES COMPILE_DEFINITIONS CUMAP_DELAY_CUDA12)
    endif()
    target_link_libraries(colmap_estimators PRIVATE cunls::cunls CUDA::cudart)
    target_compile_options(colmap_estimators PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    COLMAP_ADD_TEST(NAME cumap_adapter_test
        SRCS ../../cumap/scene/adapter_test.cc LINK_LIBS colmap_estimators)
    if(TESTS_ENABLED)
        add_executable(cumap_solver_test ../../cumap/solver/tests/solve_session_test.cu)
        target_link_libraries(cumap_solver_test PRIVATE colmap_estimators)
        add_test(NAME cumap/cumap_solver_test COMMAND cumap_solver_test)
    endif()
endif()
if(CASPAR_ENABLED)
    target_link_libraries(colmap_estimators PUBLIC caspar_lib_core)
endif()

if(CUDA_ENABLED)
    target_sources(colmap_estimators PRIVATE ../../cumap/geometry/residuals.cu)
    set_source_files_properties(../../cumap/geometry/residuals.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
    target_link_libraries(colmap_estimators PUBLIC colmap_util_cuda)
    if(TESTS_ENABLED)
        add_executable(cumap_geometry_test ../../cumap/geometry/residuals_test.cc)
        target_link_libraries(cumap_geometry_test PRIVATE colmap_estimators)
        add_test(NAME cumap/cumap_geometry_test COMMAND cumap_geometry_test)
        add_executable(cumap_geometry_integration_test ../../cumap/geometry/geometry_integration_test.cc)
        target_link_libraries(cumap_geometry_integration_test PRIVATE colmap_estimators)
        add_test(NAME cumap/cumap_geometry_integration_test COMMAND cumap_geometry_integration_test)
    endif()
endif()

COLMAP_ADD_TEST(
    NAME alignment_test
    SRCS alignment_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME bundle_adjustment_test
    SRCS bundle_adjustment_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME bundle_adjustment_ceres_test
    SRCS bundle_adjustment_ceres_test.cc
    LINK_LIBS colmap_estimators
)
if(CASPAR_ENABLED)
    COLMAP_ADD_TEST(
        NAME bundle_adjustment_caspar_test
        SRCS bundle_adjustment_caspar_test.cc
        LINK_LIBS colmap_estimators
    )
endif()
COLMAP_ADD_TEST(
    NAME ceres_loss_function_test
    SRCS ceres_loss_function_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME coordinate_frame_test
    SRCS coordinate_frame_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME covariance_test
    SRCS covariance_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME fundamental_matrix_degensac_test
    SRCS fundamental_matrix_degensac_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME generalized_pose_test
    SRCS generalized_pose_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME pose_test
    SRCS pose_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME two_view_geometry_test
    SRCS two_view_geometry_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME two_view_rotation_covariance_test
    SRCS two_view_rotation_covariance_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME view_graph_calibration_test
    SRCS view_graph_calibration_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME rotation_averaging_test
    SRCS rotation_averaging_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME rotation_averaging_ceres_test
    SRCS rotation_averaging_ceres_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME gravity_refinement_test
    SRCS gravity_refinement_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME global_positioning_test
    SRCS global_positioning_test.cc
    LINK_LIBS colmap_estimators
)
