# optic-ad

Reverse-mode automatic differentiation built from pure functions, with no mutable tape.

## The idea

A differentiable function returns its output and a *pullback*, which turns a sensitivity to the output into a sensitivity to the input:

```haskell
newtype Diff a b = Diff { runDiff :: a -> (b, b -> a) }
```

Composing two of these runs the functions forwards and the pullbacks backwards. That is the chain rule. The [walkthrough](walkthrough/Main.lhs) develops the idea step by step.

## Example

The gradient of `x + x * y`:

```haskell
import Control.Category ((>>>))
import OpticAD

f :: Diff (Double, Double) Double
f = fanout exl mul >>> add

-- gradient f (3, 4) == (5.0, 3.0)
```

## Performance

Time to compute the gradient of a sum of `tanh x ^ 2` over 64 inputs:

| Method | Time |
|---|---|
| Value only, no gradient | 1.41 μs |
| `optic-ad` | 4.54 μs |
| `ad`, reverse mode | 29.0 μs |
| Finite differences | 194 μs |

These numbers don't show that `optic-ad` is a faster replacement for `ad`. Here the function is written by hand from `Double` combinators over nested pairs, while `ad` differentiates ordinary numeric code over a list, which is much more convenient.

Measured on an Intel Core Ultra 7 155H under WSL2 with GHC 9.6.7 and `-O1`. To reproduce: `cabal bench optic-ad`.

## Limitations

- Functions are built from combinators. You can't differentiate existing numeric code, as you can with `ad`.
- Sharing is explicit. Using a subexpression twice without `dup` or `fanout` computes it twice.
- A value and its sensitivity have the same type.
- There are no higher derivatives.
- `Diff` is shaped like a lens but doesn't generally satisfy the lens laws. It can't be an `Arrow` or a `Profunctor`, since both accept arbitrary functions, whose derivatives are unknown.

## Testing

- The category laws hold exactly on generated functions and inputs.
- Every primitive matches central finite differences.
- Composite functions match hand-derived gradients and the `ad` package.

## Related work

- [`ad`](https://hackage.haskell.org/package/ad) differentiates ordinary polymorphic numeric functions, with several modes.
- [`backprop`](https://hackage.haskell.org/package/backprop) offers reverse-mode differentiation over mixed types, with a more natural syntax.
- Conal Elliott, *The Simple Essence of Automatic Differentiation*
- Brendan Fong, David Spivak and Rémy Tuyéras, *Backprop as Functor*

This package is smaller than both libraries, and is meant to make the structure of backpropagation easy to see.

## Would Python be better here?

For training real models, yes: PyTorch and JAX differentiate ordinary code and run on GPUs. Haskell helps with the structure. Purity means a pullback can't be affected by later mutation, and the types make each combinator's data flow explicit.
