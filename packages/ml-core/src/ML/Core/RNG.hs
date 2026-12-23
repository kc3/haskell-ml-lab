{-# LANGUAGE DerivingStrategies #-}

-- | Random values that depend only on a seed.
module ML.Core.RNG
  ( -- * Generators
    Gen
  , seeded

    -- * Random computations
  , Rand
  , runRand
  , evalRand
  , splitGen

    -- * Sampling
  , uniform
  , uniformInt
  , normal
  , shuffle
  )
where

import Control.Monad (forM, forM_)
import Control.Monad.Trans.State.Strict (State, evalState, runState, state)
import Data.Vector.Generic (Vector)
import Data.Vector.Generic qualified as V
import Data.Vector.Generic.Mutable qualified as M
import Data.Word (Word64)
import GHC.Stack (HasCallStack)
import System.Random.SplitMix qualified as SM

-- | The state of a random number generator.
newtype Gen = Gen SM.SMGen
  deriving stock (Show)

-- | Create a generator. Equal seeds give equal sequences.
seeded :: Word64 -> Gen
seeded = Gen . SM.mkSMGen

-- | A computation that uses random values.
newtype Rand a = Rand (State Gen a)
  deriving newtype (Functor, Applicative, Monad)

-- | Run a computation and return the generator to continue from.
runRand :: Rand a -> Gen -> (a, Gen)
runRand (Rand s) = runState s

-- | Run a computation and discard the final generator.
evalRand :: Rand a -> Gen -> a
evalRand (Rand s) = evalState s

draw :: (SM.SMGen -> (a, SM.SMGen)) -> Rand a
draw f = Rand (state (\(Gen g) -> Gen <$> f g))

-- | Take an independent generator, for example to give to another thread.
splitGen :: Rand Gen
splitGen = draw (\g -> let (a, b) = SM.splitSMGen g in (Gen a, b))

-- | A number drawn uniformly from 0 (inclusive) to 1 (exclusive).
uniform :: Rand Double
uniform = draw SM.nextDouble

-- | An integer drawn uniformly from 0 (inclusive) to a bound (exclusive).
-- The bound must be positive.
uniformInt :: (HasCallStack) => Int -> Rand Int
uniformInt bound
  | bound <= 0 = error ("uniformInt: bound must be positive, got " <> show bound)
  | otherwise =
      fromIntegral <$> draw (SM.bitmaskWithRejection64' (fromIntegral bound - 1))

-- | A number drawn from the standard normal distribution, using the
-- Box-Muller transform.
normal :: Rand Double
normal = do
  u <- uniform
  v <- uniform
  -- 1 - u is never 0, so the logarithm is finite.
  pure (sqrt (-(2 * log (1 - u))) * cos (2 * pi * v))

-- | A uniformly random ordering, using the Fisher-Yates algorithm.
shuffle :: (Vector v a) => v a -> Rand (v a)
shuffle xs = do
  swaps <- forM [V.length xs - 1, V.length xs - 2 .. 1] $ \i ->
    (,) i <$> uniformInt (i + 1)
  pure (V.modify (\mutable -> forM_ swaps (uncurry (M.swap mutable))) xs)
