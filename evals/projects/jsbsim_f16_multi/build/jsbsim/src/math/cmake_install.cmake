# Install script for directory: C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math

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
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/JSBSim/math" TYPE FILE FILES
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGColumnVector3.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGFunction.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGLocation.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGMatrix33.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGParameter.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGPropertyValue.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGQuaternion.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGRealValue.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGTable.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGCondition.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGRungeKutta.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGModelFunctions.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/LagrangeMultiplier.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGTemplateFunc.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGFunctionValue.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGParameterValue.h"
    "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0/src/math/FGStateSpace.h"
    )
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build/jsbsim/src/math/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
