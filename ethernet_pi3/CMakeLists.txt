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

project(ethernet_pi3 C CXX ASM)

# Initialise the Raspberry Pi Pico SDK
pico_sdk_init()

# WIZnet driver for the Ethernet HAT (W5100S), used straight from the WIZnet-PICO-C folder
set(WIZNET_ROOT ${CMAKE_CURRENT_LIST_DIR}/../WIZnet-PICO-C)
set(WIZNET_ETH ${WIZNET_ROOT}/libraries/ioLibrary_Driver/Ethernet)

add_executable(ethernet_pi3
        ethernet_pi3.c
        ${WIZNET_ETH}/socket.c
        ${WIZNET_ETH}/wizchip_conf.c
        ${WIZNET_ETH}/W5100S/w5100s.c
        ${WIZNET_ROOT}/port/ioLibrary_Driver/src/wizchip_spi.c
        )

# Chip and board selection (normally set by WIZnet's own top-level CMakeLists)
target_compile_definitions(ethernet_pi3 PRIVATE
        _WIZCHIP_=W5100S
        DEVICE_BOARD_NAME=WIZnet_Ethernet_HAT
        )

pico_set_program_name(ethernet_pi3 "ethernet_pi3")
pico_set_program_version(ethernet_pi3 "0.1")

# Serial monitor over USB
pico_enable_stdio_uart(ethernet_pi3 0)
pico_enable_stdio_usb(ethernet_pi3 1)

target_link_libraries(ethernet_pi3
        pico_stdlib
        hardware_spi
        hardware_dma
        hardware_pio
        hardware_clocks
        )

target_include_directories(ethernet_pi3 PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}
        ${WIZNET_ETH}
        ${WIZNET_ETH}/W5100S
        ${WIZNET_ROOT}/port/ioLibrary_Driver/inc
        ${WIZNET_ROOT}/port
        )

pico_add_extra_outputs(ethernet_pi3)
