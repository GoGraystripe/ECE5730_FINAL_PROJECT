# Four-Pico MoE Pong: one project, one target per board.
#
#   pong_human  ID 2  left VGA + pot              (Spencer's game, sends state)
#   pong_ai     ID 3  right VGA + MoE, expert E0  (golden self-test + link test at boot)
#   expert_e1   ID 4  expert E1, no VGA
#   expert_e2   ID 5  expert E2, no VGA
#
# The model (moe.c, moe_input.c, moe_weights.h, moe_golden.h) is compiled
# straight from ../ml/c, so a retrain + export lands in the next build.

cmake_minimum_required(VERSION 3.13)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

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

include(pico_sdk_import.cmake)

project(moe_pong C CXX ASM)

pico_sdk_init()

# === WIZnet library (git submodule two folders up), as in pi4/pong_ethernet ===
set(WIZNET_ROOT ${CMAKE_CURRENT_LIST_DIR}/../WIZnet-PICO-C)
set(WIZNET_DIR  ${WIZNET_ROOT}/libraries/ioLibrary_Driver)
set(PORT_DIR    ${WIZNET_ROOT}/port)
set(BOARD_NAME  WIZnet_Ethernet_HAT)
set(WIZNET_CHIP W5100S)
add_compile_definitions(_WIZCHIP_=W5100S DEVICE_BOARD_NAME=WIZnet_Ethernet_HAT)
add_subdirectory(${WIZNET_ROOT}/libraries wiznet_libraries)
add_subdirectory(${PORT_DIR}             wiznet_port)

set(ML_C ${CMAKE_CURRENT_LIST_DIR}/../ml/c)

function(moe_board target)
    target_compile_options(${target} PRIVATE -O2)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${ML_C})
    # printf over USB never blocks the game for more than 2 ms
    target_compile_definitions(${target} PRIVATE PICO_STDIO_USB_STDOUT_TIMEOUT_US=2000)
    pico_enable_stdio_uart(${target} 0)
    pico_enable_stdio_usb(${target} 1)
    target_link_libraries(${target}
            pico_stdlib pico_sync pico_rand pico_multicore pico_bootsel_via_double_reset
            hardware_clocks hardware_spi hardware_dma hardware_pio
            ETHERNET_FILES PORT_COMMON_FILES)
    pico_add_extra_outputs(${target})
endfunction()

# VGA boards: Ethernet HAT hand-wired to spi1 / GP10-15 (README pinout),
# the pins in WIZnet-PICO-C's wizchip_spi.h.
function(game_board target)
    foreach(program hsync vsync rgb)
        pico_generate_pio_header(${target} ${CMAKE_CURRENT_LIST_DIR}/VGA/${program}.pio)
    endforeach()
    target_link_libraries(${target} hardware_adc IOLIBRARY_FILES)
    moe_board(${target})
endfunction()

# Expert boards: Ethernet HAT on its default pins, spi0 / GP16-21. Same WIZnet
# port sources, compiled against port_stacked/wizchip_spi.h (found first).
function(expert_board target)
    target_include_directories(${target} BEFORE PRIVATE ${CMAKE_CURRENT_LIST_DIR}/port_stacked)
    target_sources(${target} PRIVATE
            ${PORT_DIR}/ioLibrary_Driver/src/wizchip_spi.c
            ${PORT_DIR}/ioLibrary_Driver/src/wizchip_gpio_irq.c)
    target_include_directories(${target} PRIVATE
            ${WIZNET_DIR}/Ethernet ${PORT_DIR}/ioLibrary_Driver/inc ${PORT_DIR})
    moe_board(${target})
endfunction()

# --- Human Pico (.2) ---
add_executable(pong_human pong.c netlink.c VGA/vga16_graphics_v3.c)
target_compile_definitions(pong_human PRIVATE BOARD_A ROLE_HUMAN)
game_board(pong_human)

# --- AI Pico (.3) ---
add_executable(pong_ai pong.c netlink.c ai.c selftest.c VGA/vga16_graphics_v3.c
               ${ML_C}/moe.c ${ML_C}/moe_input.c)
target_compile_definitions(pong_ai PRIVATE BOARD_B ROLE_AI)
game_board(pong_ai)

# --- Expert boards (.4, .5) ---
foreach(k 1 2)
    math(EXPR id "${k} + 3")
    add_executable(expert_e${k} expert_main.c netlink.c ${ML_C}/moe.c)
    target_compile_definitions(expert_e${k} PRIVATE MY_ID=${id} MY_EXPERT=${k})
    expert_board(expert_e${k})
endforeach()
