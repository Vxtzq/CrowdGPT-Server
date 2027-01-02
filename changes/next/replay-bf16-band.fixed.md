A replay evaluator that returns one loss now gets the margin widened by its bf16 band when no margin is set, and the cross-check log shows the margin that was really used.
