-- | Probabilistic models that don't depend on how they are solved.
--
-- > conversionRate :: [Bool] -> Model Double
-- > conversionRate visits = do
-- >   rate <- sample "rate" (Beta 1 1)
-- >   mapM_ (observe (Bernoulli rate)) visits
-- >   pure rate
--
-- "BayesDSL.Model" describes models, "BayesDSL.Inference" runs them and
-- "BayesDSL.Summary" describes the results.
module BayesDSL
  ( module BayesDSL.Distribution
  , module BayesDSL.Inference
  , module BayesDSL.Model
  , module BayesDSL.Summary
  )
where

import BayesDSL.Distribution
import BayesDSL.Inference
import BayesDSL.Model
import BayesDSL.Summary
