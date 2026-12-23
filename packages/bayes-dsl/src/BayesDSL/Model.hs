{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE GADTs #-}

-- | Describing probabilistic models.
--
-- A model says what is random and what was seen. It doesn't say how to work
-- out the consequences; that is the job of "BayesDSL.Inference".
module BayesDSL.Model
  ( -- * Building models
    Model
  , Name
  , sample
  , observe
  , factor
  , LogWeight (..)

    -- * Interpreting models
  , Step (..)
  , interpret
  )
where

import BayesDSL.Distribution (Dist)

-- | Identifies a random choice within a model.
type Name = String

-- | A weight stored as its logarithm. Combining weights with '<>' multiplies
-- them, which can't underflow in this form.
newtype LogWeight = LogWeight {logWeight :: Double}
  deriving stock (Eq, Ord, Show)

instance Semigroup LogWeight where
  LogWeight a <> LogWeight b = LogWeight (a + b)

instance Monoid LogWeight where
  mempty = LogWeight 0

-- | One step of a model, where @r@ is what comes after it.
data Step r where
  -- | Choose a random value and continue with it.
  Sample :: Name -> Dist x -> (x -> r) -> Step r
  -- | Take into account that a value was seen.
  Observe :: Dist x -> x -> r -> Step r
  -- | Multiply the weight of this outcome.
  Factor :: LogWeight -> r -> Step r

-- | A random process that produces an @a@.
--
-- This is a free monad over 'Step', stored as its own interpreter. The usual
-- data structure would take quadratic time for models built from long chains of
-- steps nested to the left.
newtype Model a = Model (forall r. (a -> r) -> (Step r -> r) -> r)

instance Functor Model where
  fmap f (Model run) = Model (\done step -> run (done . f) step)

instance Applicative Model where
  pure a = Model (\done _ -> done a)
  Model runF <*> Model runA =
    Model (\done step -> runF (\f -> runA (done . f) step) step)

instance Monad Model where
  Model run >>= f =
    Model (\done step -> run (\a -> interpret done step (f a)) step)

-- | Give a meaning to a model: one function for its final value, and one for
-- each step.
interpret :: (a -> r) -> (Step r -> r) -> Model a -> r
interpret done step (Model run) = run done step

-- | Choose a random value. Each choice needs a name that isn't used by any
-- other choice in the same run of the model.
sample :: Name -> Dist a -> Model a
sample name dist = Model (\done step -> step (Sample name dist done))

-- | State that a value from this distribution was seen. Outcomes that make the
-- value more likely gain weight.
observe :: Dist a -> a -> Model ()
observe dist x = Model (\done step -> step (Observe dist x (done ())))

-- | Multiply the weight of the current outcome.
factor :: LogWeight -> Model ()
factor weight = Model (\done step -> step (Factor weight (done ())))
