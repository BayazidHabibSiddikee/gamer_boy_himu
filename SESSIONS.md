
---

## 2026-12-12 — Repository purpose separation clarified

**Done:**
- Updated `README.md` to explicitly state: gamer_boy_himu is the Kaggle Generalist Gaming Agent competition agent ONLY — NOT the Cupcake companion app.
- Added explicit "Two separate projects" section: gamer_boy_himu plays 32 unseen browser games via screen reading; commentary is NOT part of this competition. CupCake_VM is the Android + computer companion app with commentary, emotions, ESP32, chat, snacks, mini-games.
- Pushed to `origin/main` (commit `a1efb52`).

**Decided:**
- gamer_boy_himu = Kaggle competition agent ONLY; no commentary, no emotions, no ESP32, no Android UI, no chat
- CupCake_VM = companion app with real-time commentary as core feature
- Models stay in CupCake_VM; gamer_boy_himu references them but does not move or modify them

**Bugs found:** None.

**Pending:** None.

