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

  outputs =
    { nixpkgs, pyproject-nix, flake-utils, ... }:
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

        # We are using the default nixpkgs Python3 interpreter & package set.
        #
        # This means that you are purposefully ignoring:
        # - Version bounds
        # - Dependency sources (meaning local path dependencies won't resolve to the local path)
        #
        # To use packages from local sources see "Overriding Python packages" in the nixpkgs manual:
        # https://nixos.org/manual/nixpkgs/stable/#reference
        #
        # Or use an overlay generator such as uv2nix:
        # https://github.com/pyproject-nix/uv2nix
        python = pkgs.python3.override {
          self = python;
          packageOverrides = pyfinal: pyprev: {
            pytorchcv = pyfinal.callPackage ./pytorchcv.nix { };
          };
        };
        python-no-cuda = pkgs-no-cuda.python3.override {
          self = python;
          packageOverrides = pyfinal: pyprev: {
            pytorchcv = pyfinal.callPackage ./pytorchcv.nix { };
          };
        };
      in
      {
        # Create a development shell containing dependencies from `pyproject.toml`
        devShells.default =
          let
            # Returns a function that can be passed to `python.withPackages`
            arg = project.renderers.withPackages { 
              inherit python;
              extras = [ "test" ];  
            };

            # Returns a wrapped environment (virtualenv like) with all our packages
            pythonEnv = python.withPackages arg;

          in
          # Create a devShell like normal.
          pkgs.mkShell { packages = [ pythonEnv ]; };

        # Build our package using `buildPythonPackage
        packages.default =
          let
            # Returns an attribute set that can be passed to `buildPythonPackage`.
            attrs = project.renderers.buildPythonPackage { 
              inherit python;
              extrasAttrMappings = { test = "nativeCheckInputs"; };
            };
          in
          # Pass attributes to buildPythonPackage.
          # Here is a good spot to add on any missing or custom attributes.
          python.pkgs.buildPythonPackage (attrs // { 
            doCheck = true;
            checkPhase = ''pytest'';
          });

        # NO CUDA version
        packages."hatorch-no-cuda" = 
          let
            # Returns an attribute set that can be passed to `buildPythonPackage`.
            attrs = project.renderers.buildPythonPackage { 
              python = python-no-cuda;
              extrasAttrMappings = { test = "nativeCheckInputs"; };
            };
          in
          # Pass attributes to buildPythonPackage.
          # Here is a good spot to add on any missing or custom attributes.
          python-no-cuda.pkgs.buildPythonPackage (attrs // { 
            doCheck = true;
            checkPhase = ''pytest'';
          });

        packages.runShell = 
          let
            arg = project.renderers.withPackages { inherit python; };
            pythonEnv = python.withPackages arg;
            attrs = project.renderers.buildPythonPackage { inherit python; };
            hatorch = python.pkgs.buildPythonPackage (attrs);
          in
          pkgs.mkShell { packages = [ pythonEnv hatorch python.pkgs.matplotlib ]; };
      });
}