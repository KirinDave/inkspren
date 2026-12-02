#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf '%s\n' 'usage: build-iq3-companion.sh OUTPUT_DIRECTORY' >&2
    exit 2
fi
out=$1
source=${INK_GGML_SOURCE:?set INK_GGML_SOURCE to the pinned GGML source tree}
libs=${INK_GGML_LIB_DIR:?set INK_GGML_LIB_DIR to the pinned GGML library directory}
bridge=${INK_IQ3_COMPANION_SOURCE:?set INK_IQ3_COMPANION_SOURCE to the qualified bridge source directory}
rocm=${ROCM_PATH:?enter the pinned ROCm development shell}
here=$(realpath "$(dirname -- "${BASH_SOURCE[0]}")")

(cd "$source" && sha256sum --strict --quiet -c "$here/iq3-ggml-headers.sha256")

(cd "$libs" && sha256sum --strict -c - <<'EOF'
c349ad70abaa319bafb6810ff10508d2991e783e700eccf6dd015edf0061ce80  libggml-base.so.1
3514238932ae166a0a1c58af462168a8b5c96b31ea2816123bb93b936ca82c8d  libggml-hip.so.1
EOF
)
(cd "$bridge" && sha256sum --strict -c - <<'EOF'
2dcc53be421c1905133d42f00e4aa7593bc7b0e10d9ed1c4c85b2b091b45bdb1  bridge.hip
c0002df1d88e37189ff0bbb61b536a4cf7c1d559b0880580ec391ed2e53bae6f  bridge.h
EOF
)

mkdir -p -- "$out"
tmp=$(mktemp -d "$out/.iq3-companion.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cat > "$tmp/abi.hip" <<'EOF'
extern "C" unsigned erisinky_iq3_abi() { return 1; }
EOF
rocm_arch=${INK_ROCM_ARCH:-gfx1201}
offload_args=()
IFS=',' read -ra arch_list <<< "$rocm_arch"
for arch in "${arch_list[@]}"; do
    arch=${arch//[[:space:]]/}
    [[ -n "$arch" ]] && offload_args+=("--offload-arch=$arch")
done
if [[ ${#offload_args[@]} -eq 0 ]]; then
    printf '%s\n' 'INK_ROCM_ARCH must specify at least one ROCm target' >&2
    exit 2
fi
NIX_LDFLAGS= NIX_DONT_SET_RPATH=1 "${HIPCC:-hipcc}" --rocm-path="$rocm" "${offload_args[@]}" -mno-wavefrontsize64 \
    -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -shared \
    -isystem "$source/ggml/include" -isystem "$source/ggml/src" \
    -iquote "$bridge" "$bridge/bridge.hip" "$tmp/abi.hip" -L "$libs" -L "$rocm/lib" \
    -l:libggml-hip.so.1 -l:libggml-base.so.1 -Wl,-z,defs \
    -o "$tmp/liberisinky-iq3-bridge.so"
mv -- "$tmp/liberisinky-iq3-bridge.so" "$out/"
