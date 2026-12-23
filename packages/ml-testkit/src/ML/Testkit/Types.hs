-- | Checking that GHC rejects ill-typed expressions.
--
-- Put the expressions in a module of their own, compiled with:
--
-- > {-# OPTIONS_GHC -fdefer-type-errors -Wno-deferred-type-errors #-}
-- > {-# OPTIONS_GHC -fno-defer-typed-holes -fno-defer-out-of-scope-variables #-}
--
-- GHC then turns each type error into an exception that is thrown when the
-- expression is evaluated. Misspelled names still stop compilation.
--
-- Give each rejected expression a nearly identical accepted one, so that the
-- test can't pass because of an unrelated mistake.
module ML.Testkit.Types
  ( assertIllTyped
  , assertWellTyped
  )
where

import Control.Exception (TypeError (..), evaluate, try)
import Data.List (isInfixOf)
import Test.Tasty.HUnit (Assertion, assertFailure)

-- | Pass if evaluating the expression raises a deferred type error whose
-- message contains the given text. Whitespace differences are ignored.
--
-- The expression is evaluated only to its outermost constructor, so the error
-- must be reachable from there.
assertIllTyped :: String -> a -> Assertion
assertIllTyped expected expression = do
  result <- try (evaluate expression)
  case result of
    Right _ -> assertFailure "expected a type error, but the expression was accepted"
    Left (TypeError message)
      | squash expected `isInfixOf` squash message -> pure ()
      | otherwise ->
          assertFailure
            ("expected a type error mentioning " <> show expected <> ", got:\n" <> message)
  where
    squash = unwords . words

-- | Pass if evaluating the expression raises no deferred type error.
assertWellTyped :: a -> Assertion
assertWellTyped expression = do
  result <- try (evaluate expression)
  case result of
    Right _ -> pure ()
    Left (TypeError message) -> assertFailure ("unexpected type error:\n" <> message)
