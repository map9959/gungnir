# Standalone GPU Test Suite

All tests are native C++/HIP executables registered with `ctest` in the root
`CMakeLists.txt`. Shared compiled-API test helpers live in `tests/gpu/common/`.

Run under exclusive GPU lock + cgroup teardown:

```sh
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
```

Filter to a single operator during fast iteration:

```sh
scripts/run_gpu.sh -- ctest --test-dir build -R m4-quant --output-on-failure
```
