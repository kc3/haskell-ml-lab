{-# LANGUAGE DerivingStrategies #-}

-- | Choosing moves by playing many random games.
--
-- Unlike "MCTSLab.AlphaBeta", this needs no way to estimate how good an
-- unfinished game is.
module MCTSLab.MCTS
  ( -- * Searching
    Node
  , search
  , defaultExploration

    -- * Results
  , mostVisited
  , MoveStatistics (..)
  , statistics
  , visits
  )
where

import Data.List (maximumBy)
import Data.Ord (comparing)
import MCTSLab.Game
import ML.Core.RNG (Gen, Rand, runRand, uniformInt)

-- | What has been learned about a position. Its fields are strict: otherwise,
-- unfinished additions would pile up over thousands of games.
data Node s = Node
  { state :: !s
  , visits :: !Int
  -- ^ How many random games have passed through this position.
  , firstPoints :: !Double
  -- ^ Points won by the first player in those games.
  , children :: ![Child s]
  , untried :: ![Move s]
  }

data Child s = Child !(Move s) !(Node s)

newNode :: (Game s) => s -> Node s
newNode s = Node s 0 0 [] (legalMoves s)

-- | How much to favour moves that have been tried less. This is the usual value
-- for rewards between 0 and 1.
defaultExploration :: Double
defaultExploration = sqrt 2

-- | Think about a position. The result is an endless list of increasingly
-- well-informed answers: element @n@ has used @n@ random games.
--
-- The list is computed on demand, so the caller sets the budget. Taking a fixed
-- element makes the search reproducible. Reading elements until time runs out
-- does not.
search :: (Game s) => Double -> s -> Gen -> [Node s]
search exploration = go . newNode
  where
    go !node gen = node : go (fst improved) gen'
      where
        (improved, gen') = runRand (improve exploration node) gen

-- | Play one more game, and return what the first player got from it.
improve :: (Game s) => Double -> Node s -> Rand (Node s, Double)
improve exploration node
  | Just end <- outcome (state node) = pure (record (points end) node)
  | move : rest <- untried node = do
      let next = play move (state node)
      reward <- playRandomly next
      let (child, _) = record reward (newNode next)
      pure (record reward node{children = Child move child : children node, untried = rest})
  | otherwise = do
      let (before, Child move child, after) = select exploration node
      (child', reward) <- improve exploration child
      let !updated = Child move child'
      pure (record reward node{children = before <> (updated : after)})

record :: Double -> Node s -> (Node s, Double)
record reward node = (node', reward)
  where
    !node' = node{visits = visits node + 1, firstPoints = firstPoints node + reward}

-- | What the first player gets: 1 for a win, a half for a draw and 0 for a loss.
points :: Outcome -> Double
points (Win First) = 1
points (Win Second) = 0
points Draw = 0.5

-- | Finish a game with random moves.
playRandomly :: (Game s) => s -> Rand Double
playRandomly s = case outcome s of
  Just end -> pure (points end)
  Nothing -> do
    let moves = legalMoves s
    i <- uniformInt (length moves)
    playRandomly (play (moves !! i) s)

-- | Pick the child to explore next, with the ones on either side of it. Uses
-- UCB1, which adds a bonus for moves that have been tried less often than their
-- neighbours.
select :: (Game s) => Double -> Node s -> ([Child s], Child s, [Child s])
select exploration node =
  case splitAt best (children node) of
    (before, child : after) -> (before, child, after)
    _ -> error "select: impossible, an unfinished game has a legal move"
  where
    best = fst (maximumBy (comparing snd) (zip [0 ..] (map value (children node))))
    total = log (fromIntegral (visits node))
    value (Child _ child) =
      averageFor (toMove (state node)) child
        + exploration * sqrt (total / fromIntegral (visits child))

-- | The average result for one player, from 0 to 1.
averageFor :: Player -> Node s -> Double
averageFor player node = case player of
  First -> share
  Second -> 1 - share
  where
    share = firstPoints node / fromIntegral (max 1 (visits node))

-- | What was learned about one move.
data MoveStatistics m = MoveStatistics
  { candidate :: m
  -- ^ The move.
  , timesTried :: Int
  -- ^ How many games started with it.
  , averageResult :: Double
  -- ^ The average result for the player making the move, from 0 to 1.
  }
  deriving stock (Eq, Show)

-- | What was learned about each move that was tried.
statistics :: (Game s) => Node s -> [MoveStatistics (Move s)]
statistics node =
  [ MoveStatistics move (visits child) (averageFor (toMove (state node)) child)
  | Child move child <- children node
  ]

-- | The move that was tried most often. This is a more reliable choice than the
-- one with the best average, which may have been tried only a few times.
-- 'Nothing' if no move has been tried.
mostVisited :: (Game s) => Node s -> Maybe (Move s)
mostVisited node = case statistics node of
  [] -> Nothing
  tried -> Just (candidate (maximumBy (comparing rank) tried))
  where
    rank s = (timesTried s, averageResult s)
