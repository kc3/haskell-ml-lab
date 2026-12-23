-- | Parallel feature engineering in bounded memory.
--
-- "StreamETL.Pipeline" is the place to start. The other modules hold the
-- parts it is built from.
module StreamETL
  ( module StreamETL.Lines
  , module StreamETL.Parallel
  , module StreamETL.Parse
  , module StreamETL.Pipeline
  , module StreamETL.Window
  )
where

import StreamETL.Lines
import StreamETL.Parallel
import StreamETL.Parse
import StreamETL.Pipeline
import StreamETL.Window
