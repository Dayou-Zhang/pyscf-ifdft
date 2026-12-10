if(TARGET IFXC::ifxc)
  set(IFDFT_IFXC_TARGET IFXC::ifxc)
elseif(TARGET ifxc)
  set(IFDFT_IFXC_TARGET ifxc)
else()
  message(FATAL_ERROR "libifxc target not found")
endif()

add_library(ifdft_ifxc SHARED
  ifdft_ifxc.c
  ifdft_r35.c
  ifdft_vv10.c
  ifdft_blas.c
)

target_link_libraries(ifdft_ifxc PRIVATE ${IFDFT_IFXC_TARGET})
if(IFXC_MODEL_BLAS)
  target_link_libraries(ifdft_ifxc PRIVATE IFXC::BLAS)
  target_compile_definitions(ifdft_ifxc PRIVATE IFDFT_WITH_BLAS)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(ifdft_ifxc PRIVATE "LINKER:--exclude-libs,ALL")
  endif()
endif()
target_include_directories(ifdft_ifxc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(ifdft_ifxc PRIVATE c_std_99)
if(WIN32)
  target_compile_definitions(ifdft_ifxc PRIVATE IFDFT_IFXC_BUILD_DLL)
endif()
if(UNIX)
  target_link_libraries(ifdft_ifxc PRIVATE m)
endif()

find_package(OpenMP QUIET COMPONENTS C)
if(OpenMP_C_FOUND)
  target_link_libraries(ifdft_ifxc PRIVATE OpenMP::OpenMP_C)
endif()

set_target_properties(ifdft_ifxc PROPERTIES
  OUTPUT_NAME ifdft_ifxc
  C_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  # Local installs retain their external BLAS location. CI wheel repair
  # replaces it with the bundled library's relative loader path.
  INSTALL_RPATH_USE_LINK_PATH YES
  # The empty generator expression prevents multi-config generators from
  # adding a configuration subdirectory to the in-place output location.
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/pyscf/lib$<0:>"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/pyscf/lib$<0:>"
)

if(APPLE)
  set_target_properties(ifdft_ifxc PROPERTIES
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path"
  )
elseif(UNIX)
  set_target_properties(ifdft_ifxc PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
  )
endif()

add_custom_command(TARGET ifdft_ifxc POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:${IFDFT_IFXC_TARGET}>"
          "$<TARGET_FILE_DIR:ifdft_ifxc>/$<TARGET_SONAME_FILE_NAME:${IFDFT_IFXC_TARGET}>"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${PROJECT_BINARY_DIR}/ifdft-build.json"
          "$<TARGET_FILE_DIR:ifdft_ifxc>/ifdft-build.json"
  VERBATIM
)

install(TARGETS ifdft_ifxc
  ARCHIVE DESTINATION pyscf/lib
  LIBRARY DESTINATION pyscf/lib
  RUNTIME DESTINATION pyscf/lib
)

install(FILES
  "$<TARGET_FILE_DIR:ifdft_ifxc>/$<TARGET_SONAME_FILE_NAME:${IFDFT_IFXC_TARGET}>"
  "${PROJECT_BINARY_DIR}/ifdft-build.json"
  DESTINATION pyscf/lib
)
