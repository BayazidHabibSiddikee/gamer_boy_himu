# GGA Strong Generalist Candidate V1

This is a separately prepared Kaggle inference candidate based on the public notebook [ozertuu/gga-agent-0-429](https://www.kaggle.com/code/ozertuu/gga-agent-0-429). Its original source credits and experiment notes are preserved inside the notebook.

The source author reported a public score of 0.429. That is not Bayazid's score and is not a top-three guarantee. The candidate is designed for hidden games through a Qwen3.8-Flash-Next general agent; four credited pixel solvers are routed only to the four public practice games. Final rank uses the hidden-game private leaderboard.

This does not use the V12 action-training checkpoints: those were trained from a small four-game set and did not establish hidden-game gains. V12 artifacts remain backed up separately on Google Drive.

Status: prepared locally; not pushed or run on Kaggle yet. It requests an RTX Pro 6000. Run only after the currently queued `GGA Reactive Qwen V2` kernel completes, so the Kaggle jobs do not compete for a slot.
