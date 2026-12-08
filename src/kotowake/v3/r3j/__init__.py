"""R3-J: why R3-I could not read query depth (exploratory, train/dev_tune only).

Two explanations were compared on the R2 small worlds. One was the training
budget every R3 run inherited from the R2 resource probe (500 updates). The
other was structural: the encoder is never told which quoted mentions denote
the same individual, and depth is read from one masked mean.

Measured outcome (docs/v3/tasks/R3-J-slot-binding-result.md): the budget was
the cause. The slot-binding model defined here did not beat the R3 model and
is kept as the comparison arm, not as a recommended architecture. What did
matter beyond the budget was training data that breaks the positional
regularities of the R2 recipe; ``worlds`` generates it inside the training
families and also builds the unseen-family tests.

Nothing in this package reads ``dev_eval`` or any frozen/blind/internal split.
"""
