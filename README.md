# haskell-ml-lab

Machine learning in Haskell, built from small packages: automatic differentiation, shape-typed neural networks, streaming feature engineering, probabilistic programming and game-tree search.

The aim is to show where Haskell's types, purity and concurrency tools help with machine learning code, and to be honest about where they don't.

## Packages

| Package | What it does | Status |
|---|---|---|
| [`typed-nn`](packages/typed-nn) | Neural networks whose layer sizes are checked by the compiler | Ready |
| [`optic-ad`](packages/optic-ad) | Reverse-mode automatic differentiation from composable functions | Ready |
| [`ml-core`](packages/ml-core) | Stable numerics, evaluation metrics and seeded randomness | Ready |
| [`ml-testkit`](packages/ml-testkit) | Test helpers for gradients, random samples and type errors | Ready |
| `stream-etl` | Feature engineering with bounded memory | Next |
| `bayes-dsl` | Probabilistic models with interchangeable inference | Planned |
| `mcts-lab` | Alpha-beta and Monte Carlo tree search for Connect 4 | Planned |

## Try it

You need GHC 9.6.7 and Cabal 3.10 or later, both available through [GHCup](https://www.haskell.org/ghcup/). Development and testing use Linux.

```sh
cabal update
cabal test all
cabal run optic-ad-walkthrough
cabal run typed-nn-train -- spiral
```

The best place to start reading is the [differentiation walkthrough](packages/optic-ad/walkthrough/Main.lhs), which builds reverse-mode differentiation from scratch in one runnable file.

## Design

- [Design document](docs/design.md): goals, architecture and roadmap
- [Decision records](docs/decisions): why particular tools and approaches were chosen

## License

[BSD-3-Clause](LICENSE)
