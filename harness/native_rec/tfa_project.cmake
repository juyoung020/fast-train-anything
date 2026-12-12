# tfa_project.cmake - CMAKE_PROJECT_INCLUDE of the record build (set by tfa_record.cmake).
# Adds named-root adapters to known simulation libraries once the top-level directory is configured:
#   libJSBSim -> tfa_roots_jsbsim.cpp (FGFDMExec state read from its property tree)
# The user's own sources are not touched.
get_property(_tfa_deferred GLOBAL PROPERTY TFA_ROOTS_DEFERRED)
if(NOT _tfa_deferred)
  set_property(GLOBAL PROPERTY TFA_ROOTS_DEFERRED 1)
  function(tfa_add_named_roots)
    if(TARGET libJSBSim)
      target_sources(libJSBSim PRIVATE "${TFA_REC_DIR}/tfa_roots_jsbsim.cpp")
      set_source_files_properties("${TFA_REC_DIR}/tfa_roots_jsbsim.cpp" TARGET_DIRECTORY libJSBSim PROPERTIES COMPILE_OPTIONS "-fno-instrument-functions")
      message(STATUS "tfa: named roots for libJSBSim (property tree)")
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL tfa_add_named_roots)
endif()
