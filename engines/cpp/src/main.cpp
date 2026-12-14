// Thin binary wrapper: all logic lives in the library sources so it stays unit-testable.

#include "cli.hpp"

int main(int argc, char** argv) { return infer_bench::run_cli(argc, argv); }
