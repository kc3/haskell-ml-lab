# Design: `haskell-ml-lab`

**Status:** Approved
**Last updated:** 2026-12-23

`haskell-ml-lab` is a set of Haskell packages for machine learning: automatic differentiation, shape-typed neural networks, streaming feature engineering, probabilistic programming and game-tree search. The packages are small enough to read, tested against independent references, and connected where a connection is useful.

---

## 1. Goals and non-goals

### Goals

- **Shape errors at compile time.** Layer sizes are part of a network's type, so mismatched layers don't compile.
- **One differentiation engine.** `typed-nn` gets its gradients from `optic-ad`. Backpropagation is written once.
- **Models separate from inference.** One probabilistic model runs unchanged under several inference algorithms.
- **Bounded-memory streaming.** Memory depends on configuration (window size, key count, queue capacity), not on input length.
- **Reproducible results.** With the same seed, configuration and build, each experiment gives the same output.

### Non-goals

- Competing with PyTorch or JAX on speed or features.
- GPU support in the first release. Section 8 explains how it could be added.
- Publishing to Hackage, or promising a stable API.
- Native Windows support. Development uses WSL2 and CI uses Linux.

### Where Haskell helps, and where it doesn't

| Helps | Doesn't |
|---|---|
| Checking dimensions and architecture before a program runs | GPU kernels and accelerator support |
| Composing derivatives, models and pipelines from small parts | Availability of pretrained models and datasets |
| Making randomness and effects explicit | Raw numeric speed without BLAS or a compiled backend |
| Safe concurrency with STM | Plotting and notebook-style exploration |

Each package README covers this trade-off for its own problem, and compares the package with existing Haskell libraries.

---

## 2. Repository structure

```text
haskell-ml-lab/
├── cabal.project
├── LICENSE
├── README.md                  # Overview, results, how to run the demo
├── .github/workflows/ci.yml
├── docs/
│   ├── design.md
│   └── decisions/             # Short decision records
├── packages/
│   ├── ml-core/               # Numerics, metrics, seeded randomness
│   ├── ml-testkit/            # Shared test helpers
│   ├── optic-ad/              # Reverse-mode automatic differentiation
│   ├── typed-nn/              # Shape-typed neural networks
│   ├── stream-etl/            # Streaming parsing and features
│   ├── bayes-dsl/             # Probabilistic programming
│   └── mcts-lab/              # Alpha-beta and Monte Carlo tree search
└── examples/                  # End-to-end programs using several packages
```

### Library dependencies

| Package | Depends on |
|---|---|
| `ml-core` | none |
| `ml-testkit` | none |
| `optic-ad` | none |
| `typed-nn` | `ml-core`, `optic-ad` |
| `stream-etl` | none |
| `bayes-dsl` | `ml-core` |
| `mcts-lab` | `ml-core` |
| `examples` | `typed-nn`, `stream-etl`, `ml-core` |

The table lists only packages in this repository. Any package's test suite may use `ml-testkit`; no library may. `typed-nn` and `stream-etl` don't know about each other and meet only in `examples`.

### Build configuration

```cabal
packages:
    packages/*/*.cabal
    examples/*.cabal

with-compiler: ghc-9.6.7
index-state: 2026-12-15T23:57:55Z

tests: True
benchmarks: True
```

- `with-compiler` and `index-state` make dependency resolution repeatable.
- Warning flags go in a `common` stanza in each `.cabal` file. A `package *` section would apply them to third-party dependencies too.
- Packages use `-Wall -Wcompat -Widentities`. CI adds `-Werror`; local builds don't.

---

## 3. Shared packages

### `ml-core`

| Module | Contents |
|---|---|
| `ML.Core.Math` | `logSumExp`, `logSigmoid`, `logSoftmax`, and other numerically stable functions |
| `ML.Core.Metrics` | MSE, cross-entropy, accuracy, precision, recall |
| `ML.Core.RNG` | Seeded, splittable generation built on `splitmix` |

Code belongs here only when at least two packages use it.

### `ml-testkit`

- Central finite differences and gradient comparison
- Approximate equality using both relative and absolute tolerance
- Statistical assertions that take a standard error
- Assertions that GHC rejects an expression ([decision 2](decisions/0002-testing-type-errors.md))

It is a separate package so that the libraries don't depend on QuickCheck.

---

## 4. Projects

### 4.1 `optic-ad`: reverse-mode automatic differentiation

**Problem.** Reverse-mode differentiation is often implemented by recording operations on a mutable tape. This package builds it from pure functions that compose.

**Design.** A differentiable function returns its result and a pullback, which maps output sensitivities to input sensitivities:

```haskell
newtype Diff a b = Diff { runDiff :: a -> (b, b -> a) }

instance Category Diff where
  id = Diff (\a -> (a, id))
  Diff g . Diff f = Diff $ \a ->
    let (b, pullF) = f a
        (c, pullG) = g b
    in  (c, pullF . pullG)

class Additive a where
  zero  :: a
  (^+^) :: a -> a -> a

-- Using a value twice means adding its sensitivities.
dup :: Additive a => Diff a (a, a)
```

- `Category` composition is the chain rule.
- `dup`, `fanout` and the projections need `Additive`. `par` doesn't.
- Primitives cover scalar arithmetic and common nonlinearities. Other packages add their own.
- The engine uses no `IORef` or `ST`.
- `Diff` is generic over its value types, so it isn't tied to one array library.

**Limitations to document.**

- `Diff` has the shape of a lens but doesn't generally satisfy the lens laws.
- `Diff` isn't a `Profunctor` or an `Arrow`. Both would have to accept arbitrary functions, which have no known derivative.
- A value and its sensitivity share one type. This is simpler than separate tangent types, but less general.
- Sharing is explicit through `dup`. Recomputing a subexpression repeats its work in both directions.

**Tests.**

- Identity and associativity hold for both results and pullbacks on generated inputs.
- Each primitive matches finite differences. Inputs near non-differentiable points, such as zero for ReLU, are excluded.
- Composite functions match hand-derived gradients.

**Deliverables.** The library, a literate Haskell walkthrough compiled in CI, and a benchmark against finite differences and the `ad` package.

**Prior art.** `ad`, `backprop`; Elliott, *The Simple Essence of Automatic Differentiation*; Fong, Spivak and Tuyéras, *Backprop as Functor*.

### 4.2 `typed-nn`: shape-typed neural networks (flagship)

**Problem.** In most frameworks, a shape mismatch appears only when the faulty line runs.

**Tensors.** Arrays use `Data.Vector.Storable`. Their constructors are hidden, and their size parameters have nominal roles:

```haskell
type role Vec nominal
newtype Vec (n :: Nat) = UnsafeVec (Vector Double)

type role Mat nominal nominal
newtype Mat (r :: Nat) (c :: Nat) = UnsafeMat (Vector Double)
```

Both protections are needed. Without the role annotations, `coerce` could turn a `Vec 3` into a `Vec 4` even with the constructors hidden. With the constructors in scope, it could do so whatever their roles.

**Networks.** The complete list of layer sizes is in the type:

```haskell
data Params (sizes :: [Nat]) where
  Output :: (KnownNat n, 1 <= n) => Params '[n]
  (:&)   :: (KnownNat i, KnownNat o)
         => Dense i o -> Params (o ': rest) -> Params (i ': o ': rest)

infixr 5 :&

-- A classifier with 5 inputs, one hidden layer of 16, and 2 outputs:
type Classifier = Params '[5, 16, 2]
```

Gradients have the same type as parameters, so an update can only combine matching architectures. A GADT that hid the intermediate sizes couldn't guarantee this without runtime checks.

**Requirements.**

- The forward pass and loss are `Diff` values built with `optic-ad`.
- A network has at least one output, so choosing the most likely class always works.
- Softmax and cross-entropy are combined into one stable primitive that takes logits.
- The optimizers are SGD with momentum, and Adam.
- Initialization and shuffling take explicit seeds.
- Parameters can be saved and loaded. Loading checks the stored sizes against the expected type.
- Data whose size is known only at runtime enters through one checked conversion, built on `someNatVal` and `sameNat`.
- Numeric kernels live in one module and work on whole arrays (section 8).

**Attention.** `SequenceModel n i d h o` classifies sequences of `n` positions with one single-head attention block. The sequence length `n` and model size `d` are in its type. It is built from the same tensors and `Diff` values as the fully connected networks, and a `Parameters` class lets one optimizer and training loop serve both.

The type system guarantees that sizes agree inside the library's public API. It doesn't check the kernels themselves, input data, or whether training converges.

**Tests.**

- **Must not compile:** mismatched layers, a gradient from another architecture, and coercion between sizes. Each case has a nearly identical version that must compile, so a typo can't make the test pass.
- **Gradients:** parameter gradients match finite differences within a relative tolerance of `1e-5`, using smooth activations or inputs away from kinks.
- **Kernels:** results match a simple list-based implementation.
- **Attention:** results match a list-based version, and gradients match finite differences.
- **Training:** networks learn XOR, a spiral dataset and a recall task to a fixed accuracy from fixed seeds.

**Deliverables.** The library, a command-line trainer that reports loss and accuracy per epoch, a comparison of attention with a fully connected network, and benchmarks.

**Prior art.** `hasktorch`, `grenade`, `backprop`.

### 4.3 `stream-etl`: bounded-memory feature engineering

**Problem.** Feature pipelines need to handle inputs larger than memory, use several cores and survive malformed rows, without changing the results.

**Design.** The pipeline uses `conduit` for streaming, `megaparsec` for parsing, and `async` with STM for concurrency.

```text
read rows → chunk → parse in parallel → restore order → windowed features → format in parallel → output
                                              └→ rejected rows
```

- **Order.** Rolling features depend on row order, so only parsing runs in parallel. The reader places a handle for each chunk's result in a bounded queue, and the consumer takes handles in input order.
- **Output.** Turning numbers into text costs more than computing the features, so the command-line tool runs a second parallel stage for it.
- **Backpressure.** The queue bound limits the number of chunks in progress. The reader waits when it is full.
- **Evaluation.** Workers fully evaluate their results. Otherwise laziness would move the parsing work to the consumer.
- **Failures.** Rejected rows keep their line number, original text and parse error. An unexpected exception cancels all workers and is reported.
- **Features.** Mean, variance and z-score are computed over a rolling window for each key.
- **Schema.** Input and output record types belong to this package.

**Memory bound.** Memory use is proportional to `window size × number of keys + queue capacity × chunk size`. It is independent of row count only when the number of keys and the maximum row length are bounded. Overlong rows are rejected.

**Tests.**

- One worker and many workers give identical output, including the order of rejected rows.
- Rolling features match a direct recalculation of each window.
- Generated malformed rows are rejected without affecting valid ones.
- A worker exception ends the pipeline without a deadlock.
- CI processes 1M rows under a fixed heap limit (`+RTS -M`).

**Deliverables.** The library, a command-line tool, a table of maximum residency at 100K, 1M and 10M rows, and throughput in rows per second by core count.

**Prior art.** `cassava`, `streamly`, `conduit-extra`.

### 4.4 `bayes-dsl`: probabilistic programming

**Problem.** Statistical models are often written for one inference algorithm, which makes it hard to change or compare methods.

**Design.** A model is a data structure that inference algorithms interpret:

```haskell
data Dist a where
  Normal    :: Double -> Double -> Dist Double
  Beta      :: Double -> Double -> Dist Double
  Gamma     :: Double -> Double -> Dist Double
  Bernoulli :: Double -> Dist Bool

sample  :: Name -> Dist a -> Model a
observe :: Dist a -> a -> Model ()
factor  :: LogWeight -> Model ()

conversionRate :: [Bool] -> Model Double
conversionRate visits = do
  rate <- sample "rate" (Beta 1 1)
  mapM_ (observe (Bernoulli rate)) visits
  pure rate
```

- `Model` is a Church-encoded free monad, which avoids the quadratic cost of left-nested binds.
- Every `sample` has a name, so Metropolis-Hastings can match choices between runs. A repeated name within one run is an error.
- Weights and densities are stored as logarithms.

**Inference algorithms, in build order.**

1. **Prior sampling**, which ignores observations and factors.
2. **Likelihood-weighted importance sampling.**
3. **Single-site trace Metropolis-Hastings.** Each step resamples one site from its prior and reuses the others where possible.
4. **Exact enumeration**, for models whose choices are all yes or no. It gives the other algorithms a reference to be tested against.

The first three share one function that runs a model once, reusing any choices it is given. Enumeration interprets the model in a different way, following every branch.

For Metropolis-Hastings, the log acceptance ratio is the sum of:

- the change in log-likelihood, including factors;
- the change in log prior density at reused sites;
- `log |sites before| − log |sites after|`.

The last term matters when a random choice changes which other sites exist.

**Tests.**

- Beta-Bernoulli posterior means match `(α + k) / (α + β + n)`. Tolerances are multiples of the estimated standard error.
- A Normal-Normal model with known variance matches its closed-form posterior.
- A small model with a varying number of sites matches exact enumeration.
- Sampler moments and densities match known values for every distribution.
- The same model value runs under all of the algorithms.

**Deliverables.** The library, and an A/B conversion-rate example that reports credible intervals, effective sample size and acceptance rate.

**Prior art.** `monad-bayes`; Wingate, Stuhlmüller and Goodman, *Lightweight Implementations of Probabilistic Programming Languages Via Transformational Compilation*.

### 4.5 `mcts-lab`: game-tree search

**Problem.** Search code often mixes game rules, tree traversal and undo logic. Immutable states and lazy trees let them be written separately.

**Design.**

```haskell
class Game s where
  type Move s
  toMove     :: s -> Player
  legalMoves :: s -> [Move s]
  play       :: Move s -> s -> s
  outcome    :: s -> Maybe Outcome
```

- The associated `Move` type avoids the ambiguity of a two-parameter class.
- **Connect 4** is the main game, with each player's pieces stored in a `Word64`. Tic-Tac-Toe is a small test case that can be solved completely.
- **Alpha-beta** explores a lazily generated tree, so pruned branches are never built.
- **MCTS** uses UCB1 and scores each node from the perspective of the player choosing the move. Its statistics are strict, to avoid space leaks.
- Search budgets are iteration counts by default. Time limits are available for interactive play but aren't reproducible.

**Tests.**

- Alpha-beta and plain minimax return the same score on generated positions at limited depth.
- Bitboard win detection matches a simple grid implementation.
- MCTS finds immediate wins and blocks immediate losses in a fixed set of positions.
- MCTS never loses to a perfect Tic-Tac-Toe player at a fixed budget and set of seeds.
- The same seed and iteration budget give the same moves.

**Deliverables.** The library, a terminal interface for human and AI play, and a tournament between random, alpha-beta and MCTS players. Players alternate who moves first, and win rates include confidence intervals.

---

## 5. End-to-end demo

The `examples` package connects `stream-etl` to `typed-nn`:

```text
CSV → stream-etl → features → checked conversion to Vec n → training → evaluation
```

- **Dataset:** UCI Occupancy Detection, which predicts whether a room is occupied from time-ordered sensor readings. It is licensed under CC BY 4.0. A script downloads the data and checks it against a known checksum; the data is not committed.
- **Synthetic data:** a seeded generator produces the large multi-key inputs for memory and throughput tests.
- **Split:** by time, so the model is never evaluated on readings older than its training data. The program refuses files that break this rule.
- **Scaling:** normalization values come from the training set only.
- **Baselines:** results are reported beside a majority-class predictor and logistic regression.

One documented command runs the whole demo.

---

## 6. Quality standards

A package is done when:

- it builds without warnings on the pinned GHC version;
- its tests cover everything listed in section 4;
- every exported symbol has Haddock documentation;
- its benchmarks build in CI, and published results state the hardware, GHC version and command used;
- its README covers the problem, a short example, limitations, prior art, and when Python would be the better choice.

The project uses `tasty`, `QuickCheck` and `tasty-bench`, with `fourmolu` for formatting and `hlint` for linting.

QuickCheck results are described as evidence, not proof. "Proof" and "guarantee" are reserved for properties the type checker enforces.

### Continuous integration

Every pull request runs these checks on Linux:

1. Formatting and lint
2. Build of all libraries, tests, benchmarks and examples with `-Werror`
3. All test suites, including expressions that must not compile
4. Haddock generation
5. The `stream-etl` heap-limit test

CI builds benchmarks but doesn't use their timings, because shared runners are too noisy.

---

## 7. Roadmap

| Phase | Work | Finished when |
|---|---|---|
| **1** | Repository, CI, `ml-core`, `ml-testkit`, `optic-ad` | CI passes and the differentiation walkthrough compiles |
| **2** | `typed-nn` | A typed network learns the spiral dataset using `optic-ad` gradients |
| **3** | `stream-etl` and the end-to-end demo | The demo runs from CSV to evaluation, and memory results are recorded |
| **Public release** | Root README and final review | A new user can clone the repository and run the demo from the instructions |
| **4** | `bayes-dsl` | All of the algorithms pass their reference tests |
| **5** | `mcts-lab` | Tournament results are published |
| **6** | A single-head attention block in `typed-nn` | It learns a small sequence task, and is compared with a fully connected network |

**A possible next step.** A `typed-nn` value network could guide the tree search in `mcts-lab`.

---

## 8. Adding Accelerate later

`vector` runs each operation immediately. Accelerate builds a whole computation, then compiles it, so replacing kernels one by one would perform poorly. The first release keeps the option open by:

- limiting numeric kernels to one module of whole-array operations;
- keeping `optic-ad` generic over value types, so `Diff` can carry Accelerate expressions;
- using `Storable` arrays, which are also suitable for a BLAS binding.

Accelerate support would be an optional `typed-nn-accelerate` package that compiles a full training step. There will be no backend typeclass until a second backend exists.

---

## 9. Risks

| Risk | Response |
|---|---|
| Five projects end up shallow | Release after phase 3, and finish each phase before starting the next |
| Type-level code becomes hard to read | Keep type-level features to sizes and architecture, and show common error messages in the README |
| Plain Haskell kernels are too slow | Use small models and datasets, profile first, then consider BLAS |
| Statistical tests fail at random | Use fixed seeds and tolerances based on standard error |
| Laziness causes memory leaks | Use strict accumulators and enforce a heap limit in CI |
| A dependency doesn't support the chosen GHC version | Check all main dependencies before pinning the version |

---

## 10. Decisions

| Decision | Choice | Main reason |
|---|---|---|
| Array library | `vector` (`Storable`) | No system libraries needed; leaves room for BLAS and Accelerate |
| Gradients in `typed-nn` | Provided by `optic-ad` | Avoids a second implementation of backpropagation |
| Streaming library | `conduit` | Stable, and keeps the concurrency design visible |
| Main game | Connect 4 | Widely known, with a compact board representation |
| Public release | After phase 3 | Shows a complete, connected system early |
| Development environment | WSL2 | Matches Linux CI |
| GHC version | 9.6.7 | Works with the planned libraries ([decision 1](decisions/0001-toolchain.md)) |
| Type-error tests | Deferred type errors | Run in the normal test suite ([decision 2](decisions/0002-testing-type-errors.md)) |
| License | BSD-3-Clause | Common for Haskell libraries |
| Demo dataset | UCI Occupancy Detection | Small, time-ordered data that suits rolling features |
| Stretch goal | Shape-typed attention block | Closest to current AI work |
