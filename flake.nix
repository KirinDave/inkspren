{
  description = "erisinky";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";

  outputs = {nixpkgs, ...}: let
    inherit (nixpkgs) lib;
    systems = ["x86_64-linux" "aarch64-darwin"];
    forSystems = f: lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});
  in {
    devShells = forSystems (system: pkgs:
      {
        default = pkgs.mkShell ({
            packages =
              [pkgs.python3 pkgs.uv pkgs.cargo pkgs.rustc]
              ++ lib.optionals (system == "x86_64-linux") [pkgs.rocmPackages.hipcc pkgs.rocmPackages.clr];
          }
          // lib.optionalAttrs (system == "x86_64-linux") {
            ROCM_PATH = "${pkgs.rocmPackages.clr}";
          });
      }
      // lib.optionalAttrs (system == "x86_64-linux") {
        iq3 = pkgs.mkShell {
          packages = with pkgs.rocmPackages; [pkgs.cargo pkgs.rustc hipcc clr hipblas hipblas-common rocblas];
          ROCM_PATH = "${pkgs.rocmPackages.clr}";
          INK_IQ3_ROCM_INCLUDES = lib.makeSearchPath "include" (with pkgs.rocmPackages; [hipblas hipblas-common rocblas]);
          INK_IQ3_RUNTIME_LIBS = lib.makeLibraryPath [pkgs.stdenv.cc.cc pkgs.rocmPackages.clr];
        };
      });
    formatter = forSystems (_: pkgs: pkgs.alejandra);
  };
}
