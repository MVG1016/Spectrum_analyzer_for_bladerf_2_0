cmake_minimum_required(VERSION 3.21)
project(bladerf CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(WIN32)
    set(BLADERF_DIR "C:/Program Files/bladeRF" CACHE PATH "bladeRF install dir")
    file(GLOB QT_DIRS "C:/Qt/6.*/msvc*_64")
    list(APPEND CMAKE_PREFIX_PATH ${QT_DIRS})
elseif(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(Threads REQUIRED)

add_executable(bladerf WIN32
    src/main.cpp
    src/MainWindow.cpp
    src/BladeRfDevice.cpp
    src/Scanner.cpp
    src/Spectrum.cpp
    src/Recorder.cpp
    src/FmRadio.cpp
    src/Transmitter.cpp)
target_link_libraries(bladerf PRIVATE Qt6::Widgets Threads::Threads)

if(WIN32)
    target_compile_definitions(bladerf PRIVATE UNICODE _UNICODE NOMINMAX)
    target_compile_options(bladerf PRIVATE /utf-8 /W3)
    target_include_directories(bladerf PRIVATE "${BLADERF_DIR}/include")
    target_link_libraries(bladerf PRIVATE "${BLADERF_DIR}/x64/bladeRF.lib" winmm)
    file(GLOB BLADERF_DLLS "${BLADERF_DIR}/x64/*.dll")
    add_custom_command(TARGET bladerf POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BLADERF_DLLS} $<TARGET_FILE_DIR:bladerf>
        COMMAND Qt6::windeployqt $<TARGET_FILE:bladerf>)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(BLADERF REQUIRED IMPORTED_TARGET libbladeRF)
    target_link_libraries(bladerf PRIVATE PkgConfig::BLADERF)
endif()

qt_add_resources(bladerf icons PREFIX "/" FILES icon.png)

if(WIN32)
    target_sources(bladerf PRIVATE app.rc)
endif()
