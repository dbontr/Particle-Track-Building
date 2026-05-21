# Logging Policy

This project uses Python's standard `logging` module and follows these rules.

## Rules

1. Library modules should create module loggers with `logging.getLogger(__name__)`.
2. Library code should not call `logging.basicConfig(...)`.
3. The CLI entry point (`trackml_reco.main`) owns global logging configuration.
4. Default runtime level is `INFO`; use `--verbose` for `DEBUG`.
5. Exceptions in recoverable paths should include enough context for debugging, and broad exception swallowing should be avoided in new code.

## Recommended Message Pattern

- Use structured, concise log messages with stable key-value style where possible.
- Include identifiers (event id, brancher, layer key, seed id) in messages that may be used for debugging or profiling.
