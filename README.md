# Positive-Pair Distance Schedules Temperature in Contrastive Learning Without a Grid Search

**[Read the paper (PDF)](main.pdf)**

Contrastive learning usually depends on a temperature chosen by grid search.
This work treats that temperature as the scale at which InfoNCE reads the
embedding geometry, then sets it from the distance between two augmented views
of the same image. The resulting schedule adapts as representations become more
structured, avoiding a separate temperature sweep while remaining competitive
with well-tuned static choices.
