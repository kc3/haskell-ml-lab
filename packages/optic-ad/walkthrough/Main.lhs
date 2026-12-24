Reverse-mode differentiation without a tape
===========================================

Training a model means asking how much each input to a computation affected
its result. Reverse-mode automatic differentiation answers that for every
input in one backward pass. Many implementations record each operation on a
mutable tape and then replay it in reverse. This file builds the same thing
from ordinary functions. It is a program: run it with

    cabal run optic-ad-walkthrough

> module Main (main) where
>
> import Control.Category (Category (..), (>>>))
> import OpticAD qualified
> import Prelude hiding (id, (.))

One function, two directions
----------------------------

A differentiable function returns its output and a second function, the
pullback. The pullback runs backwards: tell it how sensitive the final answer
is to this output, and it says how sensitive the answer is to the input.

> newtype Diff a b = Diff (a -> (b, b -> a))

Squaring is a small example. If y = x * x, then a small change in x changes y
by 2 * x times as much:

> square :: Diff Double Double
> square = Diff (\x -> (x * x, \dy -> dy * 2 * x))
>
> sine :: Diff Double Double
> sine = Diff (\x -> (sin x, \dy -> dy * cos x))

The chain rule is composition
-----------------------------

To compose two of these, run the functions forwards and the pullbacks
backwards.

> instance Category Diff where
>   id = Diff (\a -> (a, id))
>   Diff g . Diff f = Diff $ \a ->
>     let (b, pullF) = f a
>         (c, pullG) = g b
>      in (c, pullF . pullG)

The last line is the chain rule. It is also where the tape went: pullF and
pullG are closures that remember the values they need from the forward pass.

Composition is associative and id does nothing, so Diff is a category. Both
facts follow from the same facts about ordinary functions.

To find a gradient, start from the end. The answer's sensitivity to itself is
1, so pull that back to the input.

> gradient :: Diff a Double -> a -> a
> gradient (Diff f) a = let (_, pull) = f a in pull 1

Is this a lens?
---------------

It has the shape of one. A simple lens from a to b can be written as

    a -> (b, b -> a)

which is the type inside Diff, and lenses compose in the same way. The
resemblance ends at the lens laws. One of them says that putting back what you
got changes nothing. A pullback doesn't put anything back: it returns a
sensitivity, not a new input. So Diff is lens-shaped, but not a lawful lens.

Using a value twice
-------------------

Chains are not enough. In x * sin x, the input is used twice, and each use
contributes to the gradient. Copying a value forwards means adding
sensitivities backwards.

> dup :: Diff Double (Double, Double)
> dup = Diff (\x -> ((x, x), \(d1, d2) -> d1 + d2))
>
> par :: Diff a b -> Diff c d -> Diff (a, c) (b, d)
> par (Diff f) (Diff g) = Diff $ \(a, c) ->
>   let (b, pullF) = f a
>       (d, pullG) = g c
>    in ((b, d), \(db, dd) -> (pullF db, pullG dd))
>
> mul :: Diff (Double, Double) Double
> mul = Diff (\(x, y) -> (x * y, \d -> (d * y, d * x)))
>
> xSinX :: Diff Double Double
> xSinX = dup >>> par id sine >>> mul

Haskell's Arrow class has similar combinators, but Diff can't be an Arrow.
Arrow has a method, arr, that accepts any function at all, and there is no way
to find the derivative of an arbitrary function.

Fitting a line
--------------

The library has the same definitions, generalized beyond Double. Here it fits
y = w * x + b to four points by gradient descent. The error is a function of
the parameters, because those are what we want sensitivities for.

> type Line = (Double, Double)
>
> squaredError :: (Double, Double) -> OpticAD.Diff Line Double
> squaredError (x, y) =
>   OpticAD.par (OpticAD.scale x) id
>     >>> OpticAD.add
>     >>> OpticAD.shift (negate y)
>     >>> OpticAD.square
>
> totalError :: OpticAD.Diff Line Double
> totalError = foldr1 plus (map squaredError points)
>   where
>     plus f g = OpticAD.fanout f g >>> OpticAD.add
>     points = [(0, 1), (1, 3), (2, 5), (3, 7)]
>
> descend :: Line -> Line
> descend (w, b) = (w - 0.02 * dw, b - 0.02 * db)
>   where
>     (dw, db) = OpticAD.gradient totalError (w, b)

The points lie exactly on y = 2 * x + 1, so descent should approach w = 2 and
b = 1.

> main :: IO ()
> main = do
>   putStrLn "Gradient of sin (x * x) at 1.5"
>   report (gradient (square >>> sine) 1.5) (2 * 1.5 * cos (1.5 * 1.5))
>   putStrLn "Gradient of x * sin x at 1.5"
>   report (gradient xSinX 1.5) (sin 1.5 + 1.5 * cos 1.5)
>   putStrLn "Slope and intercept fitted to y = 2 * x + 1"
>   putStrLn ("  " <> show (iterate descend (0, 0) !! 1000))
>   where
>     report :: Double -> Double -> IO ()
>     report computed byHand = do
>       putStrLn ("  computed: " <> show computed)
>       putStrLn ("  by hand:  " <> show byHand)

Further reading
---------------

Conal Elliott, "The Simple Essence of Automatic Differentiation"
(https://arxiv.org/abs/1804.00746), treats derivatives as linear maps. The
pullback here is the dual of that map, which runs in the opposite direction.

Brendan Fong, David Spivak and Remy Tuyeras, "Backprop as Functor"
(https://arxiv.org/abs/1711.10455), shows that a layer which can update itself
and pass a request back to the layer before can be composed like a function.
