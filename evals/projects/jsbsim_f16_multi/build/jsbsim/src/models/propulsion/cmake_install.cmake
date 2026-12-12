# Install script for directory: C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion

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

if(CMAKE_INSTALL_COMPONENT STREQUAL "devel" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/JSBSim/models/propulsion" TYPE FILE FILES
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGElectric.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGEngine.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGForce.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGNozzle.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGPiston.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGPropeller.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGRocket.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGTank.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGThruster.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGTurbine.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGTurboProp.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGTransmission.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGRotor.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/models/propulsion/FGBrushLessDCMotor.h"
    )
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build/jsbsim/src/models/propulsion/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
