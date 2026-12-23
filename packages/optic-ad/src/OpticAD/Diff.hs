-- | Differentiable functions and the ways to combine them.
module OpticAD.Diff
  ( -- * Differentiable functions
    Diff (..)
  , evaluate
  , gradient
  , valueAndGradient

    -- * Adding sensitivities
  , Additive (..)

    -- * Combinators
  , par
  , dup
  , fanout
  , exl
  , exr
  , constant
  )
where

import Control.Category (Category (..), (>>>))
import Prelude hiding (id, (.))

-- | A function paired with its derivative. Given an input, it returns the
-- output and a pullback, which turns a sensitivity to the output into a
-- sensitivity to the input.
--
-- The type has the shape of a lens, but it doesn't generally satisfy the lens
-- laws: a pullback returns a sensitivity, not an updated input.
--
-- Composing with '>>>' or '.' is the chain rule.
newtype Diff a b = Diff
  { runDiff :: a -> (b, b -> a)
  -- ^ Compute the output and the pullback.
  }

instance Category Diff where
  id = Diff (\a -> (a, id))
  Diff g . Diff f = Diff $ \a ->
    case f a of
      (b, pullF) -> case g b of
        (c, pullG) -> (c, pullF . pullG)

-- | Compute only the output.
evaluate :: Diff a b -> a -> b
evaluate f = fst . runDiff f

-- | The gradient of a function that returns a number.
gradient :: (Num b) => Diff a b -> a -> a
gradient f = snd . valueAndGradient f

-- | The output and the gradient, sharing the forward computation.
valueAndGradient :: (Num b) => Diff a b -> a -> (b, a)
valueAndGradient f a =
  case runDiff f a of
    (b, pull) -> (b, pull 1)

-- | Types whose values can be added, used to combine sensitivities.
--
-- Addition must be associative and commutative with 'zero' as its identity,
-- up to rounding.
class Additive a where
  -- | The sensitivity of an input that has no effect.
  zero :: a

  -- | Combine the sensitivities from two uses of a value.
  (^+^) :: a -> a -> a

infixl 6 ^+^

instance Additive Double where
  zero = 0
  (^+^) = (+)

instance Additive Float where
  zero = 0
  (^+^) = (+)

instance Additive () where
  zero = ()
  _ ^+^ _ = ()

instance (Additive a, Additive b) => Additive (a, b) where
  zero = (zero, zero)
  (a, b) ^+^ (a', b') = (a ^+^ a', b ^+^ b')

-- | Apply two functions to the two halves of a pair.
par :: Diff a b -> Diff c d -> Diff (a, c) (b, d)
par f g = Diff $ \(a, c) ->
  case (runDiff f a, runDiff g c) of
    ((b, pullF), (d, pullG)) -> ((b, d), \(db, dd) -> (pullF db, pullG dd))

-- | Use a value twice. Its sensitivity is the sum over both uses.
dup :: (Additive a) => Diff a (a, a)
dup = Diff (\a -> ((a, a), uncurry (^+^)))

-- | Apply two functions to the same input.
fanout :: (Additive a) => Diff a b -> Diff a c -> Diff a (b, c)
fanout f g = dup >>> par f g

-- | Take the first element. The second has no effect, so its sensitivity is
-- 'zero'.
exl :: (Additive b) => Diff (a, b) a
exl = Diff (\(a, _) -> (a, \da -> (da, zero)))

-- | Take the second element. The first has no effect, so its sensitivity is
-- 'zero'.
exr :: (Additive a) => Diff (a, b) b
exr = Diff (\(_, b) -> (b, \db -> (zero, db)))

-- | Ignore the input and return a fixed value.
constant :: (Additive a) => b -> Diff a b
constant b = Diff (const (b, const zero))
