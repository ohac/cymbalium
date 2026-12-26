{
  description = "Cymbalium — Physical and Stochastic Cymbal Synthesizer (NixOS Rust development and build environment)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs supportedSystems (system: f (import nixpkgs { inherit system; }));
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            git
            python3
          ];

          # Safe CPU/load limits inherited from cymbal-lab research policy
          CARGO_BUILD_JOBS = "2";
          RAYON_NUM_THREADS = "1";
          OPENBLAS_NUM_THREADS = "1";
          OMP_NUM_THREADS = "1";
          MKL_NUM_THREADS = "1";
          NUMEXPR_NUM_THREADS = "1";
          BLIS_NUM_THREADS = "1";

          shellHook = ''
            echo "Cymbalium dev shell ready (rustc: $(rustc --version), CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS)"
          '';
        };
      });

      packages = forAllSystems (pkgs: {
        default = pkgs.rustPlatform.buildRustPackage {
          pname = "cymbalium";
          version = "0.1.0-cy6a";
          src = ./.;
          cargoLock.lockFile = ./Cargo.lock;
          buildAndTestSubdir = ".";
        };
      });
    };
}
