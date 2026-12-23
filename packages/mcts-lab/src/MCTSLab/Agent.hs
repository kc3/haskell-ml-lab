{-# LANGUAGE DerivingStrategies #-}

-- | Programs that play games, and ways to compare them.
module MCTSLab.Agent
  ( -- * Agents
    Agent (..)
  , randomAgent
  , alphaBetaAgent
  , mctsAgent

    -- * Playing
  , playGame
  , playPair

    -- * Counting results
  , Tally (..)
  , winRate
  , winRateInterval
  )
where

import MCTSLab.AlphaBeta
import MCTSLab.Game
import MCTSLab.MCTS
import ML.Core.RNG (Rand, splitGen, uniformInt)

-- | A way to choose moves.
data Agent s = Agent
  { agentName :: String
  -- ^ A description for people.
  , chooseMove :: s -> Rand (Maybe (Move s))
  -- ^ Pick a legal move, or 'Nothing' if the game is over.
  }

-- | Picks any legal move.
randomAgent :: (Game s) => Agent s
randomAgent = Agent "random" $ \s -> case legalMoves s of
  [] -> pure Nothing
  moves -> Just . (moves !!) <$> uniformInt (length moves)

-- | Looks a number of moves ahead, using an estimate for unfinished games.
alphaBetaAgent :: (Game s) => (s -> Score) -> Int -> Agent s
alphaBetaAgent estimate depth =
  Agent
    ("alpha-beta, depth " <> show depth)
    (pure . fmap fst . bestMove estimate depth)

-- | Plays a number of random games before each move.
mctsAgent :: (Game s) => Int -> Agent s
mctsAgent games =
  Agent
    ("MCTS, " <> show games <> " games")
    (\s -> mostVisited . (!! max 1 games) . search defaultExploration s <$> splitGen)

-- | Play from a position to the end. The first agent plays for 'First'.
playGame :: (Game s) => Agent s -> Agent s -> s -> Rand Outcome
playGame first second s = case outcome s of
  Just end -> pure end
  Nothing -> do
    move <- chooseMove (if toMove s == First then first else second) s
    -- An agent that gives up on an unfinished game loses it.
    maybe
      (pure (Win (opponent (toMove s))))
      (\m -> playGame first second (play m s))
      move

-- | Wins, draws and losses.
data Tally = Tally
  { wins :: !Int
  -- ^ Games won.
  , draws :: !Int
  -- ^ Games drawn.
  , losses :: !Int
  -- ^ Games lost.
  }
  deriving stock (Eq, Show)

instance Semigroup Tally where
  Tally w d l <> Tally w' d' l' = Tally (w + w') (d + d') (l + l')

instance Monoid Tally where
  mempty = Tally 0 0 0

-- | Play two games from the same random opening, with each agent going first
-- once. The result counts games for the first agent.
--
-- Random openings give variety to agents that always play the same way. Using
-- each opening twice makes up for any advantage it gives to one side.
playPair :: (Game s) => Int -> s -> Agent s -> Agent s -> Rand Tally
playPair openingMoves start a b = do
  opening <- randomMoves openingMoves start
  one <- playGame a b opening
  two <- playGame b a opening
  pure (count First one <> count Second two)
  where
    count player result = case result of
      Draw -> Tally 0 1 0
      Win winner
        | winner == player -> Tally 1 0 0
        | otherwise -> Tally 0 0 1

    randomMoves n s
      | n <= 0 = pure s
      | otherwise =
          chooseMove randomAgent s >>= maybe (pure s) (\m -> randomMoves (n - 1) (play m s))

-- | Points per game, counting a draw as half a win. 0 if there were no games.
winRate :: Tally -> Double
winRate tally = (fromIntegral (wins tally) + fromIntegral (draws tally) / 2) / games
  where
    games = fromIntegral (max 1 (wins tally + draws tally + losses tally))

-- | A 95% confidence interval for 'winRate', using Wilson's method. Unlike the
-- simplest method, it gives a sensible range even when every game is won.
--
-- It treats games as independent and draws as half a win each, so it is
-- approximate.
winRateInterval :: Tally -> (Double, Double)
winRateInterval tally = (center - margin, center + margin)
  where
    n = fromIntegral (max 1 (wins tally + draws tally + losses tally))
    p = winRate tally
    z = 1.96
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    margin = z * sqrt (p * (1 - p) / n + z * z / (4 * n * n)) / scale
