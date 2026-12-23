# 1. Pin GHC 9.6.7

**Date:** 2026-12-23

## Decision

Pin GHC 9.6.7 and a Hackage `index-state` in `cabal.project`.

## Reasons

- Cabal found a compatible set of versions for the main libraries planned for every phase, including `conduit`, `megaparsec`, `ad` and `free`. This checked version bounds; the libraries for later phases haven't been built yet.
- Haskell Language Server supports it.
- With the compiler and package index fixed, Cabal chooses the same dependency versions each time.

## Consequences

- Newer GHC features aren't available.
- There is no `cabal.project.freeze`. Freeze files also record platform-specific choices, and `index-state` already gives repeatable resolution.
- Upgrading means changing the version in `cabal.project`, the CI workflow and the root README, and updating the `base` bounds in each package.
