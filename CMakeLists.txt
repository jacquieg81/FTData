cmake_minimum_required(VERSION 3.10)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# project(FTDataSDK C CXX)
project(FTData)

# -------------------------------
# Include directories
# -------------------------------
include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/ATIDAQ)

find_package(Eigen3 REQUIRED)
include_directories(${EIGEN3_INCLUDE_DIR})

# -------------------------------
# Find Comedi library
# -------------------------------
find_library(COMEDI_LIB NAMES comedi)

if(NOT COMEDI_LIB)
    message(FATAL_ERROR "Comedi library not found! Please install libcomedi-dev.")
endif()


# -------------------------------
# Source files
# -------------------------------
set(SOURCES
    FTData.cpp
    ATIDAQ/ftconfig.c
    ATIDAQ/ftrt.c
    ATIDAQ/node.c
    ATIDAQ/events.c
    ATIDAQ/stack.c
    ATIDAQ/dom.c
    ATIDAQ/expatls.c
    ATIDAQ/xmlparse.c
    ATIDAQ/xmlrole.c
    ATIDAQ/xmltok.c
)

# -------------------------------
# Add executable
# -------------------------------
add_executable(FTData ${SOURCES})

# -------------------------------
# Link libraries
# -------------------------------
target_link_libraries(FTData PRIVATE ${COMEDI_LIB})
