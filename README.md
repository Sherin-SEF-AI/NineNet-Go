# NineNet Go

AlphaZero-style 9x9 Go engine with wxPython desktop UI, MCTS search, and PyTorch policy/value network. Play human vs AI, AI vs AI, review games, visualize policy heatmaps, territory overlays, score/value history, and export analyses.

![ninenet-go](https://github.com/user-attachments/assets/73c27427-0741-40ee-9714-6bcd4e521273)

## Key Features
- 9x9 Go engine with komi, ko, suicide checks, and territory scoring
- AlphaZero-like CNN + MCTS (configurable simulations, CUDA if available)
- wxPython GUI: heatmaps, territory shading, review mode, hints, analysis export
- Self-play data generation, training pipeline, and model evaluation scripts
- SGF save/load, move log with captures, AI vs AI auto-play

## Quickstart
1) Install deps (inside your venv):  
`python -m pip install torch numpy wxPython`

2) Generate data (optional):  
`python self_play.py`

3) Train:  
`python train.py --data data/self_play.npz --out models/last_model.pt`

4) Launch GUI:  
`python gui_app.py`  
Load `models/last_model.pt` from the GUI if desired.

## Scripts
- `self_play.py` — create replay data with MCTS + current model
- `train.py` — train policy/value network on replay data
- `evaluate.py` — pit models vs models or baseline
- `gui_app.py` — desktop app for play, review, visualization

## Tech Stack
- Python 3.10+, PyTorch, NumPy, wxPython
- Monte Carlo Tree Search (PUCT) with policy/value guidance
- CUDA acceleration when available

## Author — Sherin Joseph Roy
- Co-founder & Head of Products, DeepMost AI — Bangalore, India (Asia/Kolkata)
- Building enterprise AI systems that connect data, automation, and intelligence to solve real-world challenges; focused on scalable, human-centered AI that bridges research and application.
- Interests: entrepreneurship, startups, artificial intelligence, business
- Web: https://sherinjosephroy.link
- X: https://x.com/SherinSEF
- LinkedIn: https://www.linkedin.com/in/sherin-roy-deepmost
- Mastodon: https://mastodon.social/@sherinjoesphroy
- GitHub: https://github.com/Sherin-SEF-AI
- Contact: https://sherinjosephroy.link/contact

## SEO/Discovery Snapshot
- Keywords: NineNet Go, AlphaZero Go, 9x9 Go AI, MCTS Go engine, PyTorch Go AI, wxPython Go GUI, self-play training Go, DeepMost AI
- Summary: NineNet Go is an AlphaZero-inspired 9x9 Go engine with a desktop UI, MCTS search, heatmap/territory visuals, review/export tools, and end-to-end self-play + training pipeline.
