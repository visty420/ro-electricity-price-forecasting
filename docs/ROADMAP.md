# Plan de lucru

## Faza 0: Research + prototip minim (până pe 17 decembrie 2026)

Obiectiv: un prim lucru care merge cap-coadă, oricât de simplu.

- [x] Repo creat, structura inițială
- [x] Cererea pentru cheia API ENTSO-E trimisă
- [x] Primele scripturi: MLP (`baseline_mlp.py`) și LEAR (`baseline_lear.py`) pe seturile publice
- [x] Scripturile rulate local pe Nord Pool (MLP sklearn: rMAE 0,535 pe 2 ani; LEAR: rMAE 0,544 pe 30 de zile)
- [x] Modele PyTorch (MLP, LSTM) și ARIMAX: `train_torch.py`, `baseline_arima.py`
- [x] MLP, LSTM și ARIMAX rulate pe Nord Pool, rezultatele notate
- [x] Optuna pentru MLP și LSTM (`tune_optuna.py`)
- [x] Optuna rulat pe Nord Pool, parametrii aplicați în rețele (MLP: 1 strat × 314, val MAE 1,00; LSTM: 3 straturi × 222, 7 zile, val MAE 1,07)
- [x] MLP, LSTM și ARIMAX evaluate pe testul Nord Pool (vezi `docs/RESULTS.md`)
- [ ] Cheia API ENTSO-E obținută și pusă în `.env`
- [ ] `scripts/fetch_ro_prices.py` rulează și salvează prețurile din România
- [ ] epftoolbox instalat și rulând local (LEAR pe un set public, de ex. Nord Pool)
- [ ] LEAR rulat pe datele din România: prima predicție + MAE
- [ ] Context formulat: „prezic prețul pentru ziua următoare pentru un trader”

## Faza 1: Reproducere

- [ ] Rezultatele LEAR și DNN din Lago et al. reproduse pe un set epftoolbox
- [ ] Totul rulează identic în Docker

## Faza 2: Datele pentru România

- [ ] Prețuri, prognoză de consum, prognoză eolian/solar din ENTSO-E
- [ ] Vremea din Open-Meteo (câteva orașe reprezentative)
- [ ] Preprocesare: UTC, schimbarea orei, goluri, transformare asinh, sărbători legale
- [ ] Decizie: orar pe tot istoricul vs. model separat la 15 minute (din oct. 2025)
- [ ] Set de date versionat în `data/processed/`

## Faza 3: Modele și evaluare

- [ ] LEAR și DNN pe România
- [ ] NBEATSx, LSTM, un Transformer (iTransformer sau PatchTST)
- [ ] Împărțire strict cronologică + recalibrare pe fereastră glisantă
- [ ] Metrici MAE, RMSE, sMAPE, rMAE + test Diebold-Mariano

## Faza 4: Aplicația

- [ ] FastAPI + PostgreSQL
- [ ] Frontend: predicția de mâine, compararea modelelor, backtest
- [ ] Job zilnic: date noi → predicție → eroare după publicarea prețurilor reale

## Faza 5: AWS

- [ ] Imagini în ECR, GitHub Actions pentru CI/CD
- [ ] ECS Fargate (sau EC2 cu docker-compose), RDS, S3, EventBridge, CloudWatch
- [ ] Câteva săptămâni de rulare reală pentru statisticile de eroare

## Faza 6: Redactare

- [ ] Capitolele lucrării

---

## Idei de finisaj (spre final, nu acum)

1. **Integrare MCP cu doi traderi simulați** care reproduc situația din România: fără stocare suficientă, energia se cumpără la suprapreț în orele de vârf. Poate înlocui chatbotul.
2. **Chatbot**, ca alternativă, pus într-un context clar: cui i se adresează și la ce îl folosește.
3. **Modele „lite”**, mai mici și mai rapide, ușor de rulat în AWS.
4. **Explainable AI**: de ce a dat modelul o anumită predicție (de ex. SHAP sau descompunerea trend/sezonalitate din NBEATSx).
