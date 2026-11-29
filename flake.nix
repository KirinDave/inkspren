{
  description = "erisinky";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";

  outputs = {nixpkgs, ...}: let
    inherit (nixpkgs) lib;
    systems = ["x86_64-linux" "aarch64-darwin"];
    forSystems = f: lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});
    visionBackend = pkgs:
      pkgs.stdenv.mkDerivation {
        pname = "inkling-mtmd";
        version = "b80ec40";
        src = pkgs.fetchzip {
          url = "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/b80ec40d090c71399d9eb42eed17f4575ddef97c";
          extension = "tar.gz";
          hash = "sha256-HFdQcQ/vJUtk6h9ZYzleLUCIcE3voxbZQVqNz5SbN8Q=";
        };
        nativeBuildInputs = [pkgs.cmake];
        cmakeFlags = [
          "-DGGML_NATIVE=OFF"
          "-DGGML_OPENMP=OFF"
          "-DGGML_CCACHE=OFF"
          "-DLLAMA_BUILD_APP=OFF"
          "-DLLAMA_BUILD_COMMON=OFF"
          "-DLLAMA_BUILD_TOOLS=OFF"
          "-DLLAMA_BUILD_MTMD=ON"
          "-DLLAMA_BUILD_SERVER=OFF"
          "-DLLAMA_BUILD_TESTS=OFF"
          "-DLLAMA_BUILD_EXAMPLES=OFF"
        ];
        postInstall = ''
          install -Dm644 "$src/vendor/stb/stb_image.h" "$out/include/stb_image.h"
        '';
        meta.license = lib.licenses.mit;
      };
  in {
    devShells = forSystems (system: pkgs: let
      colab = pkgs.writeShellScriptBin "colab" (
        ''
          export UV_PYTHON_PREFERENCE=only-system
          export UV_PYTHON=${pkgs.python3}/bin/python3
        ''
        + lib.optionalString (system == "x86_64-linux") ''
          export LD_LIBRARY_PATH="${lib.makeLibraryPath [pkgs.stdenv.cc.cc pkgs.zlib]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ''
        + ''
          exec ${pkgs.uv}/bin/uv --no-config tool run --from google-colab-cli==0.8.0 colab "$@"
        ''
      );
    in
      {
        colab = pkgs.mkShell {
          packages = [pkgs.python3 pkgs.git pkgs.openssh colab];
        };
        default = pkgs.mkShell ({
            packages =
              [pkgs.python3 pkgs.uv pkgs.cargo pkgs.rustc colab]
              ++ lib.optionals (system == "x86_64-linux") [pkgs.rocmPackages.hipcc pkgs.rocmPackages.clr];
          }
          // lib.optionalAttrs (system == "x86_64-linux") {
            ROCM_PATH = "${pkgs.rocmPackages.clr}";
          });
      }
      // lib.optionalAttrs (system == "x86_64-linux") (let
        mtmd = visionBackend pkgs;
        iq3Shell = pkgs.mkShell {
          packages = with pkgs.rocmPackages; [pkgs.cargo pkgs.rustc hipcc clr hipblas hipblas-common rocblas];
          ROCM_PATH = "${pkgs.rocmPackages.clr}";
          INK_IQ3_RUNTIME_LIBS = lib.makeLibraryPath [pkgs.stdenv.cc.cc pkgs.rocmPackages.clr];
        };
      in {
        iq3 = iq3Shell;
        iq3-vision = iq3Shell.overrideAttrs (old: {
          nativeBuildInputs = old.nativeBuildInputs ++ [mtmd];
          INK_MTMD_ROOT = "${mtmd}";
        });
      }));
    formatter = forSystems (_: pkgs: pkgs.alejandra);
  };
}
