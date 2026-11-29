{
  description = "Flake for setting up the environment for GPU Programming labs.";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = inputs @ {flake-parts, ...}:
    flake-parts.lib.mkFlake {inherit inputs;} {
      systems = ["x86_64-linux"];

      perSystem = {
        lib,
        pkgs,
        ...
      }: {
        devShells.default = pkgs.mkShell {
          packages = with pkgs;
            [
              clang-tools
              gdb-dashboard
              gnumake
              valgrind
            ]
            ++ (with cudaPackages_12; [
              cuda_cudart
              cuda_gdb
              cuda_nvcc
              cuda_profiler_api
              cuda_sanitizer_api
            ]);

          shellHook = let
            cudart = pkgs.cudaPackages.cuda_cudart;
          in ''
            export CUDA_INCLUDE_PATH='${cudart}/include'
            export CUDA_LIBRARY_PATH='${cudart}/lib'

            exec ${lib.getExe pkgs.nushell}
          '';
        };
      };
    };
}
