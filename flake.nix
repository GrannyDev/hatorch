{
  description = "Flake for python package HATorch";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixpkgs-unstable";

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

        pkgs = import nixpkgs {
          inherit system;
          config.cudaSupport = true;
          # Unfree for CUDA
          config.allowUnfree = true;
        };

        pkgs-no-cuda = import nixpkgs {
          inherit system;
          config.cudaSupport = false;
        };

        python = pkgs.python3.override {
          packageOverrides = pyfinal: pyprev: {
            pytorchcv = pyfinal.callPackage ./pytorchcv.nix { };
          };
        };
        python-no-cuda = pkgs.python3.override {
          packageOverrides = pyfinal: pyprev: {
            pytorchcv = pyfinal.callPackage ./pytorchcv.nix { };
          };
        };
        # Returns a function that can be passed to `python.withPackages`
        arg = project.renderers.withPackages {
          inherit python;
          extras = [ "test" ];
        };

        # Returns a wrapped environment (virtualenv like) with all our packages
        pythonEnv = python.withPackages arg;

        attrs = project.renderers.buildPythonPackage {
          inherit python;
          extrasAttrMappings = { test = "nativeCheckInputs"; };
        };

        hatorch = python.pkgs.buildPythonPackage (attrs // {
          doCheck = true;
          checkPhase = "pytest";
        });
      in {
        # Create a development shell containing dependencies from `pyproject.toml`
        devShells.default =
          pkgs.mkShell { packages = [ pythonEnv python.pkgs.matplotlib ]; };

        # Build our package using `buildPythonPackage
        packages.default = hatorch;

        # NO CUDA version
        packages."hatorch-no-cuda" = let
          # Returns an attribute set that can be passed to `buildPythonPackage`.
          attrs = project.renderers.buildPythonPackage {
            python = python-no-cuda;
            extrasAttrMappings = { test = "nativeCheckInputs"; };
          };
          # Pass attributes to buildPythonPackage.
          # Here is a good spot to add on any missing or custom attributes.
        in python-no-cuda.pkgs.buildPythonPackage (attrs // {
          doCheck = true;
          checkPhase = "pytest";
        });

        packages.runShell = pkgs.mkShell { packages = [ pythonEnv hatorch ]; };
      });
}
