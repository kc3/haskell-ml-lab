-- | Neural networks whose layer sizes are checked by the compiler.
--
-- > type Classifier = '[2, 32, 3]
-- >
-- > model :: Model Classifier
-- > model = evalRand (initialize Tanh) (seeded 1)
--
-- "TypedNN.Network" defines models, "TypedNN.Train" trains them and
-- "TypedNN.Serialize" saves them.
module TypedNN
  ( module TypedNN.Loss
  , module TypedNN.Network
  , module TypedNN.Optimizer
  , module TypedNN.Serialize
  , module TypedNN.Tensor
  , module TypedNN.Train
  )
where

import TypedNN.Loss
import TypedNN.Network
import TypedNN.Optimizer
import TypedNN.Serialize
import TypedNN.Tensor
import TypedNN.Train
