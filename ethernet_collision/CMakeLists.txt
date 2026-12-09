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

project(ethernet_collision C CXX ASM)

# Initialise the Raspberry Pi Pico SDK
pico_sdk_init()

# === WIZnet library (git submodule one folder up) ===================
# We don't add WIZnet-PICO-C's top-level CMakeLists (it's its own project
# and builds every example). Instead we set what it would have set, then
# add just its libraries/ and port/ folders.
set(WIZNET_ROOT ${CMAKE_CURRENT_LIST_DIR}/../WIZnet-PICO-C)
set(WIZNET_DIR  ${WIZNET_ROOT}/libraries/ioLibrary_Driver)
set(PORT_DIR    ${WIZNET_ROOT}/port)

# Board/chip -- same choice as WIZnet-PICO-C/CMakeLists.txt
set(BOARD_NAME  WIZnet_Ethernet_HAT)
set(WIZNET_CHIP W5100S)
# Must come before the add_subdirectory calls so the WIZnet sources see them too
add_compile_definitions(_WIZCHIP_=W5100S DEVICE_BOARD_NAME=WIZnet_Ethernet_HAT)

# Folders outside this project need a build-output folder name (2nd arg)
add_subdirectory(${WIZNET_ROOT}/libraries wiznet_libraries)
add_subdirectory(${PORT_DIR}             wiznet_port)

# Which of the two boards this build is for: A or B
# (build the second board with -DLINK_BOARD=B)
set(LINK_BOARD A CACHE STRING "Which board to build: A or B")

# Add executable. Default name is the project name, version 0.1

add_executable(ethernet_collision ethernet_collision.c VGA/vga16_graphics_v3.c)
foreach(program hsync vsync rgb)
    pico_generate_pio_header(ethernet_collision ${CMAKE_CURRENT_LIST_DIR}/VGA/${program}.pio)
endforeach()
target_compile_options(ethernet_collision PRIVATE -O2)
target_compile_definitions(ethernet_collision PRIVATE BOARD_${LINK_BOARD})

pico_set_program_name(ethernet_collision "ethernet_collision")
pico_set_program_version(ethernet_collision "0.1")

# Modify the below lines to enable/disable output over UART/USB
# uart0 stays off: uart1 is the Pico-to-Pico link. printf goes over USB.
pico_enable_stdio_uart(ethernet_collision 0)
pico_enable_stdio_usb(ethernet_collision 1)

# Add the standard library to the build
target_link_libraries(ethernet_collision
        pico_stdlib pico_sync pico_rand pico_multicore pico_bootsel_via_double_reset
        hardware_pio hardware_dma hardware_clocks hardware_uart hardware_spi
        ETHERNET_FILES IOLIBRARY_FILES PORT_COMMON_FILES)

# Add the standard include files to the build
target_include_directories(ethernet_collision PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}
)

pico_add_extra_outputs(ethernet_collision)

