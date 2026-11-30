#!/usr/bin/env bash
# =============================================================================
# install_deps.sh — downloads and builds the C++ dependencies into <repo>/deps/
#
#   deps/systemc       SystemC 2.3.3       (Accellera, Apache-2.0)
#   deps/systemc-ams   SystemC-AMS 2.3.4   (COSEDA proof-of-concept, Apache-2.0)
#   deps/onnxruntime   ONNX Runtime 1.23.2 (Microsoft, MIT, from the NuGet package: headers + Linux x64 lib)
#
# Usage:  bash scripts/install_deps.sh [systemc|systemc-ams|onnxruntime|all]
#
# Requirements: curl, tar, unzip, a C++ compiler, cmake (SystemC) and make.
# Download locations can be overridden with SYSTEMC_URL, SYSTEMC_AMS_URL, ORT_URL.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEPS="${REPO_ROOT}/deps"
SRC="${DEPS}/src"
JOBS="$(nproc 2>/dev/null || echo 4)"

SYSTEMC_URL="${SYSTEMC_URL:-https://github.com/accellera-official/systemc/archive/refs/tags/2.3.3.tar.gz}"
SYSTEMC_AMS_URL="${SYSTEMC_AMS_URL:-https://www.coseda-tech.com/files/Files/Proof-of-Concepts/systemc-ams-2.3.4.tar.gz}"
ORT_VERSION="${ORT_VERSION:-1.23.2}"   # keep in sync with requirements.txt
ORT_URL="${ORT_URL:-https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg}"

mkdir -p "${SRC}"

fetch() {   # fetch <url> <dest-dir>: download and unpack, stripping the top folder
    rm -rf "$2" && mkdir -p "$2"
    echo "[deps] downloading $1"
    curl -fL --retry 3 "$1" | tar -xz -C "$2" --strip-components=1
}

install_systemc() {
    fetch "${SYSTEMC_URL}" "${SRC}/systemc"
    cmake -S "${SRC}/systemc" -B "${SRC}/systemc/build" \
          -DCMAKE_CXX_STANDARD=14 -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
          -DCMAKE_INSTALL_PREFIX="${DEPS}/systemc"
    cmake --build "${SRC}/systemc/build" -j "${JOBS}"
    cmake --install "${SRC}/systemc/build"
}

install_systemc_ams() {
    [[ -f "${DEPS}/systemc/include/systemc.h" ]] || { echo "[deps] install systemc first" >&2; exit 1; }
    fetch "${SYSTEMC_AMS_URL}" "${SRC}/systemc-ams"
    (cd "${SRC}/systemc-ams" &&
        # SYSTEMC_CFLAGS/LIBS are set explicitly: otherwise configure asks pkg-config and
        # links against a system-wide SystemC, which then clashes with deps/systemc at run time.
        ./configure --prefix="${DEPS}/systemc-ams" --with-systemc="${DEPS}/systemc" \
                    --disable-systemc_compile_check CXXFLAGS="-std=c++14" \
                    SYSTEMC_CFLAGS="-I${DEPS}/systemc/include" \
                    SYSTEMC_LIBS="-L${DEPS}/systemc/lib -lsystemc -Wl,-rpath,${DEPS}/systemc/lib" &&
        make -j "${JOBS}" && make install)
}

install_onnxruntime() {
    # The pip wheel has no C++ headers; the NuGet package (a zip) has both.
    local tmp; tmp="$(mktemp -d)"
    echo "[deps] downloading ${ORT_URL}"
    curl -fL --retry 3 -o "${tmp}/ort.nupkg" "${ORT_URL}"
    unzip -q "${tmp}/ort.nupkg" -d "${tmp}/x"
    rm -rf "${DEPS}/onnxruntime" && mkdir -p "${DEPS}/onnxruntime/lib"
    cp -r "${tmp}/x/build/native/include" "${DEPS}/onnxruntime/include"
    cp -a "${tmp}"/x/runtimes/linux-x64/native/*.so* "${DEPS}/onnxruntime/lib/"
    # The package has no versioned file, but the library's soname is libonnxruntime.so.<major>.
    local soname; soname="$(readelf -d "${DEPS}/onnxruntime/lib/libonnxruntime.so" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')"
    [[ -n "${soname}" && ! -e "${DEPS}/onnxruntime/lib/${soname}" ]] &&
        ln -s libonnxruntime.so "${DEPS}/onnxruntime/lib/${soname}"
    rm -rf "${tmp}"
}

case "${1:-all}" in
    systemc)     install_systemc ;;
    systemc-ams) install_systemc_ams ;;
    onnxruntime) install_onnxruntime ;;
    all)         install_systemc; install_systemc_ams; install_onnxruntime ;;
    *) echo "usage: bash scripts/install_deps.sh [systemc|systemc-ams|onnxruntime|all]" >&2; exit 1 ;;
esac
echo "[deps] done → ${DEPS}/"
