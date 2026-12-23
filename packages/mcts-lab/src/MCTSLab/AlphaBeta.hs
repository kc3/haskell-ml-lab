{-# LANGUAGE DerivingStrategies #-}

-- | Choosing moves by looking a fixed number of turns ahead.
module MCTSLab.AlphaBeta
  ( Score
  , Search (..)
  , minimax
  , alphaBeta
  , bestMove
  , winScore
  )
where

import Data.List (foldl')
import MCTSLab.Game

-- | How good a position is for the player whose turn it is. Higher is better,
-- and 0 is even.
type Score = Int

-- | The result of a search.
data Search = Search
  { score :: !Score
  -- ^ The score with best play by both sides.
  , visited :: !Int
  -- ^ How many positions were looked at.
  }
  deriving stock (Eq, Show)

-- | The smallest score for a certain win. Faster wins score more. Estimates for
-- unfinished games must lie strictly between this and its negation.
winScore :: Score
winScore = 1000000

-- | The score of a position that needs no further search.
settled :: (Game s) => (s -> Score) -> Int -> Tree s -> Maybe Score
settled estimate depth tree = case outcome (position tree) of
  Just Draw -> Just 0
  Just (Win player)
    | player == toMove (position tree) -> Just (winScore + depth)
    | otherwise -> Just (negate (winScore + depth))
  Nothing
    | depth <= 0 -> Just (estimate (position tree))
    | otherwise -> Nothing

-- | Look at every position up to a number of moves ahead, using an estimate for
-- games that aren't finished by then.
--
-- This is the definition of the right answer. 'alphaBeta' finds it faster.
minimax :: (Game s) => (s -> Score) -> Int -> Tree s -> Search
minimax estimate depth tree = case settled estimate depth tree of
  Just s -> Search s 1
  Nothing -> foldl' include (Search minBound 1) (branches tree)
  where
    include (Search best count) (_, next) =
      let Search s n = minimax estimate (depth - 1) next
       in Search (max best (negate s)) (count + n)

-- | The same score as 'minimax', without looking at moves that can't affect it.
-- Since trees are lazy, those positions are never built.
alphaBeta :: (Game s) => (s -> Score) -> Int -> Tree s -> Search
alphaBeta estimate = within estimate lowest (negate lowest)

-- | Below every possible score. Unlike 'minBound', it can be negated.
lowest :: Score
lowest = negate maxBound

-- | Alpha-beta search when only scores between two bounds matter. If the true
-- score is outside them, the result is on the same side but may be inexact.
within :: (Game s) => (s -> Score) -> Score -> Score -> Int -> Tree s -> Search
within estimate low0 high depth tree = case settled estimate depth tree of
  Just s -> Search s 1
  Nothing -> go lowest low0 1 (branches tree)
  where
    go best _ !count [] = Search best count
    go best low !count ((_, next) : rest)
      | low' >= high = Search best' count'
      | otherwise = go best' low' count' rest
      where
        Search s n = within estimate (negate high) (negate low) (depth - 1) next
        best' = max best (negate s)
        low' = max low best'
        count' = count + n

-- | The best move and its score, looking a number of moves ahead. The first of
-- several equally good moves is chosen. 'Nothing' if the game is over.
bestMove :: (Game s) => (s -> Score) -> Int -> s -> Maybe (Move s, Score)
bestMove estimate depth s = foldl' consider Nothing (branches (gameTree s))
  where
    consider best (move, next) =
      let low = maybe lowest snd best
          Search reply _ = within estimate lowest (negate low) (max 1 depth - 1) next
          !value = negate reply
       in if value > low then Just (move, value) else best
