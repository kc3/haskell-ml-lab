-- | Search for two-player games.
--
-- "MCTSLab.Game" describes games, "MCTSLab.AlphaBeta" and "MCTSLab.MCTS" choose
-- moves, and "MCTSLab.Agent" plays complete games. The games themselves are in
-- "MCTSLab.Connect4" and "MCTSLab.TicTacToe".
module MCTSLab
  ( module MCTSLab.Agent
  , module MCTSLab.AlphaBeta
  , module MCTSLab.Game
  , module MCTSLab.MCTS
  )
where

import MCTSLab.Agent
import MCTSLab.AlphaBeta
import MCTSLab.Game
import MCTSLab.MCTS
