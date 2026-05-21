"""LP5 benchmarking and profiling helpers."""


def run_benchmarks(*args, **kwargs):
    # Lazy import avoids runpy module re-import warnings for ``python -m bench.run``.
    from bench.run import run_benchmarks as _run_benchmarks

    return _run_benchmarks(*args, **kwargs)


__all__ = ["run_benchmarks"]
