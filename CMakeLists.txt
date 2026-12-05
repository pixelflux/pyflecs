cmake_minimum_required(VERSION 3.15)

project(_flecs VERSION 0.1.0 LANGUAGES C CXX)
include(CTest)

set(CPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
set(PYTHON_DIR ${CMAKE_CURRENT_SOURCE_DIR}/python)

# Only build static flecs library (no need for shared lib)
set(FLECS_SHARED OFF CACHE BOOL "Build shared flecs lib" FORCE)
set(FLECS_STATIC ON CACHE BOOL "Build static flecs lib" FORCE)
set(FLECS_PIC ON CACHE BOOL "Compile static flecs lib with PIC" FORCE)

# ECS
add_subdirectory(${CPP_DIR}/third_party/flecs EXCLUDE_FROM_ALL)

# Add pybind11 using modern FindPython
set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 REQUIRED)

pybind11_add_module(${PROJECT_NAME}
    ${CPP_DIR}/src/bindings.cpp
    ${CPP_DIR}/src/world.cpp
    ${CPP_DIR}/src/entity.cpp
    ${CPP_DIR}/src/iter.cpp
    ${CPP_DIR}/src/query.cpp
)

target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)
target_link_libraries(${PROJECT_NAME}
    PRIVATE flecs::flecs_static
)
target_include_directories(${PROJECT_NAME}
    PRIVATE ${CPP_DIR}/src
)

if(SKBUILD)
    install(TARGETS ${PROJECT_NAME} DESTINATION flecs)
else()
    install(TARGETS ${PROJECT_NAME} DESTINATION ${PYTHON_DIR}/src/flecs)
endif()
