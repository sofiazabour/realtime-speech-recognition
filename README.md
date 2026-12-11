# Reconnaissance vocale en temps réel : précision, latence et robustesse

Projet d'équipe du **M2 ISD (Université Paris-Saclay), Data science**, groupe DZ : Sofia ZABOUR, Reda HADDADI,
Massinissa SMAIL. Dépôt d'origine : [msmail723/recvoc-groupeDZ](https://github.com/msmail723/recvoc-groupeDZ).
Le code de départ (banc de mesure, démo, tests) a été fourni par l'enseignant ; les cours et le sujet ne sont pas
republiés ici.

**La question :** que gagne-t-on à ajouter des connaissances sur la langue à ce que « entend » un modèle acoustique,
à quel coût, et quel système déployer sur un ordinateur portable (sans GPU) pour un assistant vocal ?
Chaque choix est **mesuré** (taux d'erreur contre latence, sous forme de fronts de Pareto) et **justifié** dans
[`DECISIONS.md`](DECISIONS.md) : alternatives testées, protocole, preuves, et ce qui ferait changer d'avis.

## Résultats clés

| Étape | Résultat |
|---|---|
| Reconnaisseur classique (MFCC + GMM-HMM), 12 configurations × 4 dégradations | 99,7 % de précision pour 11,6 ms par mot (budget 300 ms) |
| Modèle de langage bigramme, audio bruité à 20 dB | taux d'erreur sur les mots de 25,7 % → **9,4 %** |
| 6 modèles neuronaux comparés sur CPU (Whisper, wav2vec2, Moonshine…) | wav2vec2 : 3,3 % d'erreurs, seul modèle sous le budget de 1 s |
| wav2vec2 + 3-gramme (beam search) | 6,0 % → **3,7 %** d'erreurs pour ~8 ms de plus par phrase |
| Système déployé en streaming (transducteur fastconformer) | 2,1 % d'erreurs, 0,205 s d'attente après la fin de la parole, le plus robuste au bruit |

Détails : [`REPORT.md`](REPORT.md) (rapport), [`slides.pdf`](slides.pdf) (soutenance), `results/` (mesures et figures).

## Ma contribution (Sofia ZABOUR)

- **Reconnaisseur classique** : banc d'essai de 12 configurations GMM-HMM (2 à 8 états × 1 à 4 gaussiennes),
  testées sur audio propre et sous 4 dégradations (bruit blanc, brouhaha, réverbération, téléphone) ; front de
  Pareto précision / latence.
- **Modèles de langage n-grammes** : choix de l'ordre par perplexité, décodage des chiffres enchaînés avec un
  bigramme, réglage du poids du modèle de langage et de la pénalité d'insertion, domaine identique ou différent.
- **Débogage** : diagnostic d'un bug du code fourni (une gaussienne vide produisait des NaN, d'où 100 % d'erreurs),
  corrigé par `_repair_dead_components`.
- Décisions D1 et D2, conception des slides et présentation de la partie classique.

**Stack :** Python · NumPy · librosa · hmmlearn · PyTorch · Hugging Face Transformers · KenLM / pyctcdecode ·
pytest · FastAPI / uvicorn (démo)

---

## Members and contributions
| Member | Contributions |
|---|---|
| Sofia ZABOUR | Day 1, classical recogniser: isolated digits with GMM-HMMs (12 configurations, 4 degradations), n-gram language models (perplexity), connected digits with a bigram (λ, β, matched vs mismatched domain); decisions D1-D2; the slides (`slides.pdf`); presents the classical part. |
| Reda HADDADI | Day 2, neural models: the model zoo benchmark (`bench_model`: 6 models, batch 1 vs 16, the padding problem), CTC greedy decoding and the 3-gram sweep (`greedy_ctc`, `sweep`); decisions D3-D4; presents the neural part. |
| Massinissa SMAIL | Day 3, streaming: LocalAgreement-2 and the streaming clock (`local_agreement`, `simulate_streaming`, `stream_native`, `LocalAgreementSession`), our demo backends (`my_backends.py`), the streaming benchmark, replays and live demo; decision D5; final tag: day-1 beam pruning and `gmm_beam` benchmark (D6), noise limits study (D7), `REPORT.md`; presents the streaming part and the demo. |

## How to run
```bash
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "uvicorn[standard]" hypothesis pygtrie
pip install --no-deps pyctcdecode && pip install https://github.com/kpu/kenlm/archive/master.zip
python scripts/fetch_data.py                      # FSDD, LibriSpeech test-clean, 3-gram, demo models
pytest -m "d1 or d2 or d3 or stretch"             # 35 tests
bash run_smoke.sh                                 # small end-to-end pipeline, < 10 min (outputs in results/smoke/)
```
Set the milestone before every benchmark: `export DSP_MILESTONE=d1` (PowerShell: `$env:DSP_MILESTONE = "d1"`).
- **Day 1**: `python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part {isolated,lm,connected,beam,plot}`
- **Day 2**: `python -m speech.asr_benchmark --librispeech data/LibriSpeech --device cpu --batch 1 16 --models ...`; `python -m speech.ctc_lm --librispeech data/LibriSpeech --model facebook/wav2vec2-base-100h --arpa data/lm/3-gram.pruned.1e-7.arpa --device cpu`
- **Day 3**: `python -m speech.streaming_sim` (7 rows), then `--models student/ctc+3gram student/w2v2-960h+3gram student/zipformer-20M+lead1s reference/zipformer-20M-int8`; `python -m asr_demo.replay --librispeech data/LibriSpeech --n 8 --realtime --backends ...`; live demo: `python -m asr_demo.server`, then http://localhost:8000
- **Final** (limits study, `DSP_MILESTONE=final`): `python -m speech.limits_noise --librispeech data/LibriSpeech`, then `python -m speech.limits_noise --plot`
- Our demo systems: `my_backends.py`. Decisions: `DECISIONS.md` (D1 to D7). Report: `REPORT.md`. Slides: `slides.pdf`. Results: `results/results.jsonl`, `results/figures/`, `results/pareto.yaml`.
- Machine for every measurement: Linux cloudtop, Intel Xeon 2.2 GHz, 24 vCPU, no GPU (Python 3.12.16, torch 2.15.0).
