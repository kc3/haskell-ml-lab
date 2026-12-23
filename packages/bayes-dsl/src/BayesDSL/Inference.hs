{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE LambdaCase #-}

-- | Ways to work out what a model implies. All of them accept any 'Model',
-- except that 'enumerate' needs every choice to be yes or no.
module BayesDSL.Inference
  ( -- * Algorithms
    prior
  , importance
  , metropolisHastings
  , Chain (..)
  , enumerate

    -- * Problems
  , ModelError (..)
  )
where

import BayesDSL.Distribution
import BayesDSL.Model
import Control.Monad (replicateM)
import Data.Map.Strict (Map)
import Data.Map.Strict qualified as Map
import Data.Set (Set)
import Data.Set qualified as Set
import ML.Core.RNG (Rand, uniform, uniformInt)

-- | Why a model could not be run.
data ModelError
  = -- | Two choices in one run have the same name.
    DuplicateName Name
  | -- | A distribution has parameters that are out of range.
    InvalidDistribution String
  | -- | 'enumerate' found a choice with more than two possible values.
    NotEnumerable Name
  | -- | Every outcome that was tried contradicts the observations.
    NoPossibleOutcome
  deriving stock (Eq, Show)

-- | The value given to a random choice.
data Choice = Number Double | Truth Bool

toChoice :: Dist x -> x -> Choice
toChoice dist x = case dist of
  Normal _ _ -> Number x
  Beta _ _ -> Number x
  Gamma _ _ -> Number x
  Bernoulli _ -> Truth x

-- | 'Nothing' if the choice has the wrong type for the distribution.
fromChoice :: Dist x -> Choice -> Maybe x
fromChoice dist choice = case (dist, choice) of
  (Normal _ _, Number x) -> Just x
  (Beta _ _, Number x) -> Just x
  (Gamma _ _, Number x) -> Just x
  (Bernoulli _, Truth x) -> Just x
  _ -> Nothing

-- | A choice made during a run.
data Site = Site
  { choice :: !Choice
  , priorDensity :: !Double
  -- ^ The log-density of the choice, before considering observations.
  , reused :: !Bool
  -- ^ Whether the choice was taken from an earlier run.
  }

-- | One complete run of a model.
data Run a = Run
  { result :: a
  , sites :: !(Map Name Site)
  , likelihood :: !Double
  -- ^ The combined log-weight of observations and factors.
  }

-- | Run a model once. Choices named in the map keep their values, if those
-- have the right type. Others are drawn at random.
execute :: Map Name Choice -> Model a -> Rand (Either ModelError (Run a))
execute previous model = interpret done step model Map.empty 0
  where
    done a !made !weight = pure (Right (Run a made weight))

    step (Sample name dist next) !made !weight
      | not (isValid dist) = invalid dist
      | Map.member name made = pure (Left (DuplicateName name))
      | otherwise = do
          let kept = Map.lookup name previous >>= fromChoice dist
          x <- maybe (draw dist) pure kept
          let site = Site (toChoice dist x) (logDensity dist x) (not (null kept))
          next x (Map.insert name site made) weight
    step (Observe dist x next) !made !weight
      | not (isValid dist) = invalid dist
      | otherwise = next made (weight + logDensity dist x)
    step (Factor (LogWeight w) next) !made !weight = next made (weight + w)

    invalid :: Dist x -> Rand (Either ModelError b)
    invalid dist = pure (Left (InvalidDistribution (show dist)))

-- | Run a model a number of times, ignoring observations and factors. This
-- shows what the model expects before seeing any data.
prior :: Int -> Model a -> Rand (Either ModelError [a])
prior count model = fmap (map result) . sequence <$> replicateM count (execute Map.empty model)

-- | Run a model a number of times, and weight each result by how well it
-- explains the observations.
--
-- This works best when the observations are not very surprising. Otherwise a few
-- results have nearly all the weight, which 'BayesDSL.Summary.weightedSize'
-- can detect.
importance :: Int -> Model a -> Rand (Either ModelError [(a, LogWeight)])
importance count model = fmap (map weighted) . sequence <$> replicateM count (execute Map.empty model)
  where
    weighted run = (result run, LogWeight (likelihood run))

-- | The results of 'metropolisHastings'.
data Chain a = Chain
  { samples :: [a]
  -- ^ Results in the order they were visited. Neighbours are related, so they
  -- hold less information than the same number of independent results.
  , acceptance :: !Double
  -- ^ The fraction of proposed changes that were accepted.
  }

-- | Explore a model's outcomes by changing one random choice at a time, for a
-- number of steps.
--
-- Each step draws a new value for one choice from its distribution and runs the
-- model again, keeping other choices where possible. The change is accepted or
-- undone at random, so that in the long run each outcome is visited in
-- proportion to its probability. See Wingate, Stuhlmüller and Goodman,
-- "Lightweight Implementations of Probabilistic Programming Languages Via
-- Transformational Compilation".
--
-- The chain starts from a random outcome, so discard some early results. Any
-- results before the first possible outcome are left out.
metropolisHastings :: forall a. Int -> Model a -> Rand (Either ModelError (Chain a))
metropolisHastings count model =
  execute Map.empty model >>= either (pure . Left) (go count 0 [])
  where
    go :: Int -> Int -> [a] -> Run a -> Rand (Either ModelError (Chain a))
    go remaining !accepted visited current
      | remaining <= 0 =
          pure $
            if impossible current
              then Left NoPossibleOutcome
              else
                Right (Chain (reverse visited) (fromIntegral accepted / fromIntegral (max 1 count)))
      | otherwise =
          propose current >>= \case
            Left problem -> pure (Left problem)
            Right proposed -> do
              u <- uniform
              let accept = impossible current || log (1 - u) < logAcceptance current proposed
                  !next = if accept then proposed else current
                  !accepted' = if accept then accepted + 1 else accepted
                  visited' = if impossible next then visited else result next : visited
              go (remaining - 1) accepted' visited' next

    propose current
      | Map.null (sites current) = execute Map.empty model
      | otherwise = do
          i <- uniformInt (Map.size (sites current))
          execute (choice <$> Map.deleteAt i (sites current)) model

    impossible run = isInfinite (likelihood run) && likelihood run < 0

-- | The logarithm of the probability of accepting a change, if below 0.
--
-- New choices are drawn from their own distributions, so their densities cancel
-- out. That leaves the observations, the choices that kept their values but
-- whose distributions may have changed, and the chance of picking the same site
-- for the reverse change.
logAcceptance :: Run a -> Run a -> Double
logAcceptance current proposed =
  likelihood proposed
    - likelihood current
    + sum (Map.intersectionWith change (sites current) (Map.filter reused (sites proposed)))
    + siteCount current
    - siteCount proposed
  where
    change before after = priorDensity after - priorDensity before
    siteCount run = log (fromIntegral (max 1 (Map.size (sites run))))

-- | Every possible outcome with its exact weight, for models whose choices are
-- all 'Bernoulli'. The number of outcomes can double with each choice.
enumerate :: Model a -> Either ModelError [(a, LogWeight)]
enumerate model = interpret done step model Set.empty 0
  where
    done a _ weight = Right [(a, LogWeight weight)]

    step
      :: Step (Set Name -> Double -> Either ModelError [b])
      -> Set Name
      -> Double
      -> Either ModelError [b]
    step (Sample name dist next) used weight
      | not (isValid dist) = invalid dist
      | Set.member name used = Left (DuplicateName name)
      | otherwise = case dist of
          Bernoulli _ ->
            concat
              <$> traverse
                (\x -> next x (Set.insert name used) (weight + logDensity dist x))
                [True, False]
          _ -> Left (NotEnumerable name)
    step (Observe dist x next) used weight
      | not (isValid dist) = invalid dist
      | otherwise = next used (weight + logDensity dist x)
    step (Factor (LogWeight w) next) used weight = next used (weight + w)

    invalid :: Dist x -> Either ModelError b
    invalid = Left . InvalidDistribution . show
