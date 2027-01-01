{
  description = "Development shell for gorilla-tsc-py";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
    in
    {
      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = [
          pkgs.cargo
          pkgs.rustc
          pkgs.clippy
          pkgs.rustfmt
          pkgs.cargo-deny
          pkgs.cargo-mutants
          pkgs.python313
          pkgs.uv
        ];

        UV_PYTHON = "${pkgs.python313}/bin/python3";

        UV_PYTHON_DOWNLOADS = "never";
      };
    };
}
