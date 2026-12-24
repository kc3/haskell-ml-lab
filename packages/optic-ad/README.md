# optic-ad

Reverse-mode automatic differentiation built from pure functions, with no mutable tape.

## The idea

A differentiable function returns its output and a *pullback*, which turns a sensitivity to the output into a sensitivity to the input:

```haskell
newtype Diff a b = Diff { runDiff :: a -> (b, b -> a) }
```

Composing two of these runs the functions forwards and the pullbacks backwards. That is the chain rule. The [walkthrough](walkthrough/Main.lhs) builds the library step by step in one runnable file.

## Example

The gradient of `x + x * y`:

```haskell
import Control.Category ((>>>))
import OpticAD

f :: Diff (Double, Double) Double
f = fanout exl mul >>> add

-- gradient f (3, 4) == (5.0, 3.0)
```

## Where the idea comes from

### Derivatives as linear maps

Conal Elliott's [*The Simple Essence of Automatic Differentiation*](https://arxiv.org/abs/1804.00746) treats the derivative of a function at a point as a linear map: a function that takes a small change in the input to the resulting change in the output. Numbers, gradient vectors and Jacobian matrices are all representations of such maps. The chain rule then has one form: the derivative of a composition is the composition of the derivatives.

Composition is associative, so the order of the work can be chosen freely. The order doesn't change the result, but it does change the cost:

- **Forward mode** starts from the input. Getting a full gradient takes one pass per input.
- **Reverse mode** starts from the output. One pass gives the sensitivity to every input, which suits training, where there are many parameters and one loss.

The paper gets reverse mode by representing each linear map by its dual, which runs in the opposite direction. This is the `b -> a` in `Diff`. Duality also explains `dup`: the dual of copying a value is adding, so a value that is used twice receives the sum of two sensitivities.

The paper derives its algorithm from a specification and uses a compiler plugin to differentiate ordinary Haskell. This package uses only the resulting structure, through explicit combinators.

### Learning as composition

[*Backprop as Functor*](https://arxiv.org/abs/1711.10455), by Brendan Fong, David Spivak and Rémy Tuyéras, asks what a layer needs so that trained layers can be connected. Knowing how to update its own parameters isn't enough: the layer before it also needs a training signal. The paper calls the missing part a *request* function, which sends back the input that the layer would have preferred.

They show that gradient descent respects composition, given a fixed step size and a suitable error function: turning each layer into a learner and connecting the learners gives the same result as turning the whole network into one.

`Diff` has the same two parts. The pullback of a layer with type `Diff (parameters, input) output` returns a pair. The first half says how to update the parameters, and the second is passed to the layer before. The difference is that a pullback returns a sensitivity, not a preferred input.

The paper also compares the request function to the `put` half of a lens. `Diff` has the shape of a lens too, but it doesn't generally satisfy the lens laws.

## Performance

Gradient of a sum of `tanh x ^ 2` over 64 inputs:

| Method | Time |
|---|---|
| Value only, no gradient | 1.41 μs |
| `optic-ad` | 4.54 μs |
| `ad`, reverse mode | 29.0 μs |
| Finite differences | 194 μs |

The comparison with `ad` isn't like for like. Here the function is written by hand from `Double` combinators, while `ad` differentiates ordinary numeric code.

To reproduce, run `cabal bench optic-ad`. Measured on an Intel Core Ultra 7 155H under WSL2.

## Limitations

- Functions must be built from combinators. Existing numeric code can't be differentiated.
- Using a subexpression twice without `dup` or `fanout` computes it twice.
- A value and its sensitivity have the same type.
- There are no higher derivatives.
- `Diff` can't be an `Arrow` or a `Profunctor`. Both accept arbitrary functions, whose derivatives are unknown.

## Testing

- The category laws hold exactly on generated functions and inputs.
- Every primitive matches central finite differences.
- Composite functions match hand-derived gradients and the `ad` package.

## Related libraries

- [`ad`](https://hackage.haskell.org/package/ad) differentiates ordinary polymorphic numeric functions, in several modes.
- [`backprop`](https://hackage.haskell.org/package/backprop) offers reverse mode over mixed types, with a more natural syntax.
