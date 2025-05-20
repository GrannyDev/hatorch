{
  description = "Flake for python package HATorch";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { nixpkgs, pyproject-nix, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        project = pyproject-nix.lib.project.loadPyproject {
          # Read & unmarshal pyproject.toml relative to this project root.
          # projectRoot is also used to set `src` for renderers such as buildPythonPackage.
          projectRoot = ./.;
        };

        pkgs-no-cuda = import nixpkgs {
          inherit system;
          config.cudaSupport = false;
        };
        pkgs-cuda = import nixpkgs {
          inherit system;
          config.cudaSupport = true;
          config.allowUnfree = true; # Unfree cause of CUDA
        };
        python-no-cuda = pkgs-no-cuda.python3.override {
          # self = python;
          packageOverrides = pyfinal: pyprev: {
            pytorchcv = pyfinal.callPackage ./pytorchcv.nix { };
          };
        };
        python-cuda = pkgs-cuda.python3.override {
          # self = python;
          packageOverrides = pyfinal: pyprev: {
            pytorchcv = pyfinal.callPackage ./pytorchcv.nix { };
          };
        };
        arg = project.renderers.withPackages {
          python = python-cuda;
          extras = [ "test" ];
        };
        pythonEnv = python-cuda.withPackages arg;
        attrs = project.renderers.buildPythonPackage {
          python = python-cuda;
          extrasAttrMappings = { test = "nativeCheckInputs"; };
        };
        hatorch = python-cuda.pkgs.buildPythonPackage (attrs // {
          doCheck = true;
          checkPhase = "pytest";
        });

      in {
        # Create a development shell containing dependencies from `pyproject.toml`
        devShells.default = pkgs-cuda.mkShell {
          packages = [ pythonEnv python-cuda.pkgs.matplotlib ];
        };

        # Build our package using `buildPythonPackage
        packages.default = hatorch;

        packages."hatorch-no-cuda" = let
          attrs = project.renderers.buildPythonPackage {
            python = python-no-cuda;
            extrasAttrMappings = { test = "nativeCheckInputs"; };
          };
        in python-no-cuda.pkgs.buildPythonPackage (attrs // {
          doCheck = true;
          checkPhase = "pytest";
        });

        packages.runShell = pkgs-cuda.mkShell {
          packages = [ pythonEnv hatorch python-cuda.pkgs.matplotlib ];
        };
      });
}
