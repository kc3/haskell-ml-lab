{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DerivingStrategies #-}

-- | Rules for turning gradients into better parameters.
module TypedNN.Optimizer
  ( Optimizer (..)
  , adam
  , OptimizerState
  , start
  , update
  )
where

import GHC.TypeLits (Nat)
import OpticAD (zero)
import TypedNN.Network

-- | An update rule and its settings.
data Optimizer
  = -- | Gradient descent with a learning rate and momentum. A momentum of 0
    -- gives plain gradient descent.
    SGD Double Double
  | -- | Adam with a learning rate, the decay rates of its two averages, and a
    -- small number that prevents division by zero.
    Adam Double Double Double Double
  deriving stock (Eq, Show)

-- | Adam with the given learning rate and the usual other settings.
adam :: Double -> Optimizer
adam rate = Adam rate 0.9 0.999 1e-8

-- | What an optimizer remembers between updates.
data OptimizerState (sizes :: [Nat]) = OptimizerState
  { steps :: !Int
  , velocity :: !(Params sizes)
  -- ^ Accumulated gradients.
  , magnitude :: !(Params sizes)
  -- ^ Accumulated squared gradients. Unused by 'SGD'.
  }
  deriving stock (Eq, Show)

-- | The state before any updates.
start :: (KnownArch sizes) => OptimizerState sizes
start = OptimizerState 0 zero zero

-- | Change parameters to reduce the loss, given its gradient.
update
  :: Optimizer
  -> Params sizes
  -- ^ The gradient.
  -> (Params sizes, OptimizerState sizes)
  -- ^ The current parameters and state.
  -> (Params sizes, OptimizerState sizes)
update (SGD rate momentum) gradient (current, state) =
  ( zipParamsWith (\p v -> p - rate * v) current velocity'
  , state{steps = steps state + 1, velocity = velocity'}
  )
  where
    velocity' = zipParamsWith (\v g -> momentum * v + g) (velocity state) gradient
update (Adam rate decay1 decay2 epsilon) gradient (current, state) =
  ( zipParamsWith (-) current (zipParamsWith change velocity' magnitude')
  , OptimizerState count velocity' magnitude'
  )
  where
    count = steps state + 1
    velocity' =
      zipParamsWith (\v g -> decay1 * v + (1 - decay1) * g) (velocity state) gradient
    magnitude' =
      zipParamsWith (\m g -> decay2 * m + (1 - decay2) * g * g) (magnitude state) gradient
    -- The averages start at zero, so early values are too small.
    correction1 = 1 - decay1 ^ count
    correction2 = 1 - decay2 ^ count
    change v m = rate * (v / correction1) / (sqrt (m / correction2) + epsilon)
