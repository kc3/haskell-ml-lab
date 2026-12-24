# Design

This document covers the choices that affect more than one package, or that the code alone doesn't explain. Each package's README describes its ideas, results and limitations.

## Dependencies between packages

| Package | Depends on |
|---|---|
| `ml-core`, `ml-testkit`, `optic-ad`, `stream-etl` | none |
| `typed-nn` | `ml-core`, `optic-ad` |
| `bayes-dsl`, `mcts-lab` | `ml-core` |
| `examples` | `typed-nn`, `stream-etl`, `ml-core` |

- Code belongs in `ml-core` only if at least two packages use it.
- Test suites may use `ml-testkit`, but libraries may not. This keeps QuickCheck out of their dependencies.
- `typed-nn` and `stream-etl` don't know about each other. They meet only in `examples`.

## Reproducibility

- **Randomness is explicit.** Every random computation has the type `Rand` and depends only on a seed.
- **Parallelism doesn't change results.** Independent work runs in parallel, and its order is restored before anything that depends on it. Parallel tasks that need randomness each get their own generator.
- **Dependencies are fixed.** `cabal.project` pins the compiler and the state of the package index, so Cabal always chooses the same versions. A freeze file isn't used, because it would also record platform-specific choices.

## Types

**Hidden constructors and nominal roles.** `Vec n` and `Mat r c` wrap plain arrays, and both protections are needed. Without nominal roles, `coerce` could turn a `Vec 3` into a `Vec 4`. With the constructors in scope, it could do so whatever their roles.

**Complete architectures.** A network's type lists every layer size, and its gradient has the same type. A type that hid the inner sizes would need a check at run time before each update.

**What is guaranteed.** The compiler checks that sizes agree wherever the public API is used. It doesn't check the arithmetic inside the array code, the input data, or whether training converges.

**Testing type errors.** Code that must not compile lives in modules built with `-fdefer-type-errors`, which turns each type error into an exception that a test can check. This needs no separate compiler run. Every rejected expression has an accepted version that differs only in the detail being tested, so an unrelated mistake can't make the test pass.

## Arrays

Arrays are `Data.Vector.Storable`, which needs no system libraries. All numeric loops for `typed-nn` are in `TypedNN.Tensor`, and `Diff` works with any type of value. Together, these leave room for a BLAS or Accelerate backend. Accelerate compiles whole computations, so it would have to replace a complete training step, not single operations.

## Models as interpreters

A `bayes-dsl` model is a free monad stored as its own interpreter (a Church encoding). The usual data structure takes quadratic time for long chains of steps nested to the left.

## Ordered parallelism

`stream-etl` puts an empty slot in a bounded queue for each piece of work, and the consumer takes slots in order. Two alternatives were less suitable:

- **Giving each sensor its own worker** would leave workers idle when a few sensors produce most of the data.
- **Using a library with ordered concurrency**, such as `streamly`, would hide the technique this package is meant to show.

## Checks

CI runs on Linux and checks formatting, lint, compiler warnings, all test suites, documentation, the example programs, and `stream-etl` under a 64 MB heap limit. Benchmarks are built but not timed, because shared machines are too noisy.
