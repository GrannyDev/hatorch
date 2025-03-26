# pytorchcv.nix
{
  lib,
  buildPythonPackage,
  fetchPypi,

  # build dependencies
  setuptools,
  
  # dependencies
  numpy, requests, torch, torchvision
}:

buildPythonPackage rec {
  pname = "pytorchcv";
  version = "0.0.73";
  pyproject = true;

  src = fetchPypi {
    inherit pname version;
    hash = "sha256-3/CiTdmCkQA0zgweqv0id/cMKSw6K/+eW5DwnziSEYY=";
  };

  # do not run tests
  doCheck = false;

  # specific to buildPythonPackage, see its reference
  build-system = [
    setuptools
  ];

  dependencies = [
    numpy
    requests
    torch
    torchvision
  ];
}