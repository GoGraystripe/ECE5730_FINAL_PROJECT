# Generated Cmake Pico project file

cmake_minimum_required(VERSION 3.13)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Initialise pico_sdk from installed location
# (note this can come from environment, CMake cache etc)

# == DO NOT EDIT THE FOLLOWING LINES for the Raspberry Pi Pico VS Code Extension to work ==
if(WIN32)
    set(USERHOME $ENV{USERPROFILE})
else()
    set(USERHOME $ENV{HOME})
endif()
set(sdkVersion 2.3.1)
set(toolchainVersion 15_2_Rel1)
set(picotoolVersion 2.3.1)
set(picoVscode ${USERHOME}/.pico-sdk/cmake/pico-vscode.cmake)
if (EXISTS ${picoVscode})
    include(${picoVscode})
endif()
# ====================================================================================
set(PICO_BOARD pico2 CACHE STRING "Board type")

# Pull in Raspberry Pi Pico SDK (must be before project)
include(pico_sdk_import.cmake)

project(pong_test C CXX ASM)

# Initialise the Raspberry Pi Pico SDK
pico_sdk_init()

# Add executable. Default name is the project name, version 0.1

add_executable(pong_test pong_test.c VGA/vga16_graphics_v3.c)
foreach(program hsync vsync rgb)
    pico_generate_pio_header(pong_test ${CMAKE_CURRENT_LIST_DIR}/VGA/${program}.pio)
endforeach()
target_compile_options(pong_test PRIVATE -O2)

pico_set_program_name(pong_test "pong_test")
pico_set_program_version(pong_test "0.1")

# Modify the below lines to enable/disable output over UART/USB
pico_enable_stdio_uart(pong_test 0)
pico_enable_stdio_usb(pong_test 1)

# Add the standard library to the build
target_link_libraries(pong_test
        pico_stdlib pico_multicore pico_sync pico_rand pico_bootsel_via_double_reset
        hardware_pio hardware_dma hardware_clocks hardware_adc)

# Add the standard include files to the build
target_include_directories(pong_test PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}
)

pico_add_extra_outputs(pong_test)

