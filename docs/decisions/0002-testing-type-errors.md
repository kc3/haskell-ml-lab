# 2. Test type errors by deferring them

**Date:** 2026-12-23

## Context

Some code must be rejected by the compiler, such as connecting layers of different sizes. Tests need to check that.

## Decision

Put rejected expressions in modules compiled with `-fdefer-type-errors`. GHC finds the same type errors, but reports them as exceptions when the expression is evaluated. Tests check for the exception and its message.

## Alternatives

- **Run GHC on separate files.** This was the original plan, and is closer to what a user sees. But each test must locate GHC and the right package database, which is fragile under `cabal test`.
- **Use `should-not-typecheck`.** It works the same way, but doesn't check what the message says, so an unrelated type error could make a test pass.

## Consequences

- Type-error tests run in the normal test suite, with no extra setup.
- Every rejected expression needs an accepted counterpart that differs only in the detail being tested.
- Types with hidden constructors must be defined in a separate module from the test expressions. Where a newtype's constructor is in scope, `coerce` can unwrap it, even with a nominal role.
