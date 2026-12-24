{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DerivingStrategies #-}

-- | Training and evaluating classifiers.
module TypedNN.Train
  ( Example
  , Config (..)
  , Progress (..)
  , train
  , descend
  , lossAndGradient
  , meanGradient
  , withInput
  , accuracyOn
  )
where

import Control.Category ((>>>))
import Data.List (foldl')
import Data.Vector (Vector)
import Data.Vector qualified as V
import GHC.TypeLits (Nat)
import ML.Core.Metrics (MetricError, accuracy)
import ML.Core.RNG (Gen, runRand, shuffle)
import OpticAD (Additive (..), Diff (..), valueAndGradient)
import TypedNN.Loss
import TypedNN.Network
import TypedNN.Optimizer
import TypedNN.Parameters
import TypedNN.Tensor

-- | An input and its true class, with sizes that fit a network.
type Example (sizes :: [Nat]) = (Vec (Input sizes), Label (Final sizes))

-- | How to train.
data Config = Config
  { optimizer :: Optimizer
  -- ^ The update rule.
  , batchSize :: Int
  -- ^ How many examples to use for each update. Values below 1 count as 1.
  }
  deriving stock (Eq, Show)

-- | The result of one pass over the training examples.
data Progress (sizes :: [Nat]) = Progress
  { epoch :: !Int
  -- ^ The number of passes so far.
  , meanLoss :: !Double
  -- ^ The average loss during this pass, while the model was changing.
  , trained :: !(Model sizes)
  -- ^ The model at the end of this pass.
  }
  deriving stock (Eq, Show)

-- | Train a classifier. The result is an endless list with one element per
-- pass, computed on demand, so the caller decides when to stop. It is empty if
-- there are no examples.
--
-- The generator shuffles the examples before each pass.
train
  :: (KnownArch sizes)
  => Config
  -> Vector (Example sizes)
  -> Gen
  -> Model sizes
  -> [Progress sizes]
train config examples gen0 model0 =
  zipWith
    (\n (loss, p) -> Progress n loss model0{params = p})
    [1 ..]
    (descend config (classification (activation model0)) examples gen0 (params model0))

-- | Train any kind of parameters, given the loss for one example. The result is
-- an endless list with the average loss during each pass over the examples, and
-- the parameters at the end of it. It is empty if there are no examples.
descend
  :: (Parameters p)
  => Config
  -> (example -> Diff p Double)
  -> Vector example
  -> Gen
  -> p
  -> [(Double, p)]
descend config loss examples gen0 initial
  | V.null examples = []
  | otherwise = go gen0 (initial, start)
  where
    go gen state = (total / fromIntegral (V.length examples), fst state') : go gen' state'
      where
        (shuffled, gen') = runRand (shuffle examples) gen
        (total, state') = foldl' step (0, state) (batches (batchSize config) shuffled)
    step (!total, state@(current, _)) batch =
      let (batchLoss, gradient) = meanGradient loss batch current
          -- Evaluate both halves, so that unfinished work doesn't build up.
          state'@(!_, !_) = update (optimizer config) gradient state
       in (total + batchLoss * fromIntegral (V.length batch), state')

batches :: Int -> Vector a -> [Vector a]
batches size xs
  | V.null xs = []
  | otherwise = let (now, later) = V.splitAt (max 1 size) xs in now : batches size later

-- | The mean loss over some examples, and its gradient. Both are zero if there
-- are no examples.
lossAndGradient
  :: (KnownArch sizes)
  => Model sizes
  -> Vector (Example sizes)
  -> (Double, Params sizes)
lossAndGradient model examples =
  meanGradient (classification (activation model)) examples (params model)

-- | The loss of a classifier on one example.
classification
  :: (KnownArch sizes) => Activation -> Example sizes -> Diff (Params sizes) Double
classification act (x, true) = withInput x >>> forward act >>> softmaxCrossEntropy true

-- | The mean of a loss over some examples, and its gradient. Both are zero if
-- there are no examples.
meanGradient
  :: (Parameters p) => (example -> Diff p Double) -> Vector example -> p -> (Double, p)
meanGradient loss examples current =
  (totalLoss / count, mapParams (/ count) totalGradient)
  where
    count = fromIntegral (max 1 (V.length examples))
    (totalLoss, totalGradient) = V.foldl' add (0, zero) examples
    add (!total, !gradient) example =
      let (value, gradient') = valueAndGradient (loss example) current
       in (total + value, gradient ^+^ gradient')

-- | Pair parameters with a fixed input, which needs no gradient.
withInput :: x -> Diff p (p, x)
withInput x = Diff (\p -> ((p, x), fst))

-- | The fraction of examples a model classifies correctly.
accuracyOn
  :: (KnownArch sizes)
  => Model sizes
  -> Vector (Example sizes)
  -> Either MetricError Double
accuracyOn model examples =
  accuracy (map (predict model) (V.toList inputs)) (V.toList labels)
  where
    (inputs, labels) = V.unzip examples
