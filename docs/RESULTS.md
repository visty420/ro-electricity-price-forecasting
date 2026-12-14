# Rezultate

## Nord Pool (epftoolbox), test 27.12.2016 – 24.12.2018 (728 de zile)

Toate modelele noastre sunt evaluate pe aceeași perioadă de test, cu aceleași metrici. rMAE e raportat la reperul naiv (prețul de acum o săptămână, la aceeași oră); sub 1 înseamnă mai bine decât reperul.

| Model | MAE (€/MWh) | RMSE | sMAPE | rMAE | Observații |
| --- | --- | --- | --- | --- | --- |
| MLP (PyTorch, Optuna) | **1,79** | 3,44 | 5,24% | **0,433** | 1 strat × 314; antrenat o singură dată, fără recalibrare |
| ARIMAX | 2,12 | 3,91 | 6,23% | 0,513 | 24 de modele ARIMA(2,1,2), câte unul pe oră, cu exogene |
| LSTM (PyTorch, Optuna) | 2,21 | 3,79 | 6,10% | 0,536 | 3 straturi × 222, 7 zile; oprit la epoca 55 |
| MLP (scikit-learn, fără Optuna) | 2,21 | 3,82 | 6,37% | 0,535 | Primul experiment |
| Naiv (D-7) | 4,12 | 7,01 | 11,66% | 1,000 | Reper |

LEAR (epftoolbox, recalibrat zilnic) a fost rulat doar pe primele 30 de zile de test: MAE 1,95, rMAE 0,544. Nu se compară direct cu tabelul.

## Referință din literatură, aceeași piață și perioadă de test

Valori raportate în Olivares et al. (2023), NBEATSx, International Journal of Forecasting: LEAR 1,74 · DNN 1,68 · NBEATSx 1,58 €/MWh (MAE). Modelele din articol sunt recalibrate zilnic.

## Observații

- MLP-ul optimizat cu Optuna ajunge aproape de LEAR din articol (1,79 vs. 1,74), deși e antrenat o singură dată.
- LSTM-ul s-a oprit devreme (epoca 55) și pierde față de MLP: probabil supraînvață pe cei aproximativ 4 ani de antrenare. Căutarea Optuna pentru LSTM nu pare încheiată (cea mai bună încercare: 47 din 50).
- Pași următori: recalibrare periodică, medie pe mai multe inițializări (ansamblu, ca DNN-ul din articol), LEAR pe tot testul de 2 ani.
