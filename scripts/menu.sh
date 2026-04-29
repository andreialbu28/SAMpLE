#!/usr/bin/env bash
# =============================================================================
# SystemC-AMS-ML Project Build & Run Script
# =============================================================================

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
RESET="\033[0m"
BOLD="\033[1m"

RED="\033[31m"
GREEN="\033[32m"
YELLOW="\033[33m"
BLUE="\033[34m"
CYAN="\033[36m"



set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OPT_DIR="$ROOT_DIR/../opt"

SYSTEMC_DIR="$OPT_DIR/systemc-2.3.4"
SYSTEMC_AMS_DIR="$OPT_DIR/systemc-ams-2.3.4"

DATASETS_DIR="$ROOT_DIR/datasets"
BUILD_DIR="$ROOT_DIR/build"
TARGET="$BUILD_DIR/main"

# ---------------------------------------------------------------------------
# Toolchain
# ---------------------------------------------------------------------------
CXX="${CXX:-g++}"
CC="${CC:-gcc}"

INCLUDE_FLAGS="-I$SYSTEMC_DIR/include -I$SYSTEMC_AMS_DIR/include -I$ROOT_DIR"
CXXFLAGS="${CXXFLAGS:-$INCLUDE_FLAGS -std=c++17 -g -O0}"
CFLAGS="${CFLAGS:-$INCLUDE_FLAGS -g -O0}"
LDFLAGS="-L$SYSTEMC_DIR/lib-linux64 -L$SYSTEMC_AMS_DIR/lib-linux64 \
         -Wl,-rpath,$SYSTEMC_DIR/lib-linux64:$SYSTEMC_AMS_DIR/lib-linux64 \
         -lsystemc-ams -lsystemc -lm -lstdc++fs"

OBJS=()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
info()    { echo -e "${BLUE}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*" >&2; exit 1; }

compile_cpp() {
    local src="$1" obj="$2"
    info "Compiling (C++) $src"
    $CXX $CXXFLAGS -c "$src" -o "$obj" || error "Failed to compile $src"
    OBJS+=("$obj")
}

compile_c() {
    local src="$1" obj="$2"
    info "Compiling (C)   $src"
    $CC $CFLAGS -c "$src" -o "$obj" || error "Failed to compile $src"
    OBJS+=("$obj")
}

link() {
    [[ ${#OBJS[@]} -eq 0 ]] && error "No object files to link."
    info "Linking -> $TARGET"
    $CXX "${OBJS[@]}" -o "$TARGET" $LDFLAGS || error "Linking failed."
    success "Build complete: $TARGET"
}

build() {
    mkdir -p "$BUILD_DIR"
    compile_cpp "$ROOT_DIR/src/main.cpp" "$BUILD_DIR/main.o"
    link
}

# ---------------------------------------------------------------------------
# Dataset picker
#   Scans $DATASETS_DIR for *.csv files and lets the user choose one.
#   Sets the global CSV_FILE variable.
# ---------------------------------------------------------------------------
CSV_FILE=""

select_dataset() {
    # Collect CSV files
    local -a csvs=()
    while IFS= read -r -d '' f; do
        csvs+=("$f")
    done < <(find "$DATASETS_DIR" -maxdepth 2 -name "*.csv" -print0 2>/dev/null | sort -z)

    if [[ ${#csvs[@]} -eq 0 ]]; then
        echo "No CSV files found in $DATASETS_DIR."
        read -rp "Enter full path to CSV: " CSV_FILE
        [[ -f "$CSV_FILE" ]] || error "File not found: $CSV_FILE"
        return
    fi

    echo
    echo -e "${CYAN}  Available datasets:${RESET}"
    for i in "${!csvs[@]}"; do
        printf "    ${YELLOW}%2d.${RESET} %s\n" "$((i+1))" "${csvs[$i]#$ROOT_DIR/}"
    done
    echo -e "     ${YELLOW}0.${RESET} Enter path manually"
    echo

    local choice
    while true; do
        read -rp "  Select dataset [0-${#csvs[@]}]: " choice
        if [[ "$choice" == "0" ]]; then
            read -rp "  Path: " CSV_FILE
            [[ -f "$CSV_FILE" ]] || { echo "  File not found."; continue; }
            break
        elif [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#csvs[@]} )); then
            CSV_FILE="${csvs[$((choice-1))]}"
            break
        else
            echo "  Invalid selection."
        fi
    done

    success "Dataset: $CSV_FILE"
}

run() {
    [[ -x "$TARGET" ]] || error "Binary not found. Build the project first (option 1)."

    select_dataset

    info "Running $TARGET --csv $CSV_FILE"
    "$TARGET" --csv "$CSV_FILE"
}

clean() {
    info "Removing build artifacts in $BUILD_DIR"
    rm -rf "$BUILD_DIR"
    success "Clean complete."
}

# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
menu() {
    while true; do
        echo
        echo -e "${CYAN}=====================================================================${RESET}"
        echo -e "${BOLD}${CYAN}           SystemC-AMS-ML Project Management Menu${RESET}"
        echo -e "${CYAN}=====================================================================${RESET}"
        echo -e "  ${YELLOW}1.${RESET} Build"
        echo -e "  ${YELLOW}2.${RESET} Run  (prompts for dataset)"
        echo -e "  ${YELLOW}3.${RESET} Clean"
        echo -e "  ${YELLOW}4.${RESET} Exit"
        echo -e "${CYAN}=====================================================================${RESET}"

        read -rp "$(echo -e "${BOLD}Select option [1-4]: ${RESET}")" choice

        case "$choice" in
            1) build  ;;
            2) run    ;;
            3) clean  ;;
            4) info "Goodbye!"; exit 0 ;;
            *) echo -e "${RED}Invalid option '$choice'. Enter a number between 1 and 4.${RESET}" ;;
        esac
    done
}

menu