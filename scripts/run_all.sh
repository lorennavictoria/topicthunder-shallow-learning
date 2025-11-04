#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_phase_corpora.py   --train 2017_English_final/GOLD/Subtasks_BD/twitter-2016train-BD.txt   --dev   2017_English_final/GOLD/Subtasks_BD/twitter-2016dev-BD.txt   --devtest 2017_English_final/GOLD/Subtasks_BD/twitter-2016devtest-BD.txt   --out_dir data/phase_corpora   --unlabeled_size 200000   --weak_size 50000
python scripts/pretrain_embeddings.py   --input data/phase_corpora/unlabeled_corpus.txt   --output outputs/embeddings/emb.vec   --size 200
python scripts/distant_supervision_warmstart.py   --input data/phase_corpora/weak_corpus.txt   --output_dir outputs/distant   --min_samples 5000
python -m src.run_experiment --config configs/config_tfidf.yaml
python -m src.run_experiment --config configs/config_avgemb_warm.yaml
