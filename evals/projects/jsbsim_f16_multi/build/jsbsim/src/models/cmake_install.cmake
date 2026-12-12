# Install script for directory: C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "C:/Program Files (x86)/jsbsim_f16_multi")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "FALSE")
endif()

# Set path to fallback-tool for dependency-resolution.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "C:/Users/user one/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin/objdump.exe")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build/jsbsim/src/models/atmosphere/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build/jsbsim/src/models/propulsion/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build/jsbsim/src/models/flight_control/cmake_install.cmake")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "devel" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/JSBSim/models" TYPE FILE FILES
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGAerodynamics.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGAircraft.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGAtmosphere.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGAuxiliary.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGFCS.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGSurface.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGGroundReactions.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGInertial.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGLGear.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGMassBalance.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGModel.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGOutput.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGPropagate.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGPropulsion.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGInput.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGExternalReactions.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGExternalForce.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGBuoyantForces.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGGasCell.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGAccelerations.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/FGFCSChannel.h"
    )
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build/jsbsim/src/models/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
