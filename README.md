# Predicția prețului energiei electrice day-ahead în România

Proiect de dizertație: un sistem care prezice prețurile pentru ziua următoare de pe piața day-ahead din România, folosind modele de învățare automată, și le pune la dispoziție printr-o aplicație web găzduită în AWS.

## Contextul

**Pentru cine:** un trader de energie care trebuie să-și trimită ofertele pe piața pentru ziua următoare înainte de închiderea licitației (12:00 CET).

**Ce prezicem:** cele 24 de prețuri orare (sau 96 de prețuri la 15 minute, din octombrie 2025) pentru ziua de mâine, în EUR/MWh.

**De ce contează:** fără stocare suficientă, energia nu poate fi păstrată din orele ieftine pentru orele scumpe, așa că un trader care nu anticipează vârfurile ajunge să cumpere la suprapreț.

## Ce aduce nou

1. Un benchmark riguros pe piața din România, cu protocolul din Lago et al. (2021): perioadă lungă de test, recalibrare, test Diebold-Mariano.
2. Predicție la rezoluția de 15 minute, introdusă în SDAC pe 1 octombrie 2025.
3. Un set de date românesc reproductibil, construit automat din ENTSO-E și Open-Meteo.
4. O aplicație care rulează zilnic, nu doar un experiment offline.

## Structura

```
├── data/              # raw/ și processed/ (nu intră în git)
├── docs/              # ROADMAP.md: planul de lucru
├── notebooks/         # explorare și experimente
├── scripts/           # scripturi rulabile din linia de comandă
└── src/
    ├── data/          # descărcare și preprocesare
    ├── models/        # LEAR, DNN, NBEATSx, LSTM, Transformer
    ├── evaluation/    # metrici și teste statistice
    └── api/           # FastAPI (mai târziu)
```

## Pornire rapidă

### 1. Cheia ENTSO-E

1. Îți faci cont pe [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/).
2. Trimiți un email la transparency@entsoe.eu cu subiectul „Restful API access” și adresa contului în corpul mesajului.
3. După aprobare, generezi tokenul din *My Account Settings*.
4. Copiezi `.env.example` în `.env` și pui tokenul acolo. Fișierul `.env` nu intră niciodată în git.

### 2. Rulare locală (Python 3.10)

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_ro_prices.py --start 2024-01-01 --end 2025-01-01 --hourly
```

### 3. Rulare cu Docker

```bash
docker compose build
docker compose run --rm app python scripts/fetch_ro_prices.py --start 2024-01-01 --end 2025-01-01 --hourly
```

Fișierele descărcate ajung în `data/raw/`.

### 4. Primele experimente (fără cheie ENTSO-E)

Seturile publice din epftoolbox (Nord Pool, PJM, BE, FR, DE) se descarcă automat la prima rulare, în `data/epftoolbox/`.

```bash
# Rețea neuronală simplă (MLP, 24 de ore odată) pe date fictive: rulează în câteva secunde
python scripts/baseline_mlp.py --synthetic

# Aceeași rețea pe Nord Pool
python scripts/baseline_mlp.py --dataset NP

# LEAR din epftoolbox, recalibrat zilnic, pe 30 de zile de test
python scripts/baseline_lear.py --dataset NP --days 30
```

Modele PyTorch și ARIMA, pe aceleași seturi:

```bash
# Perceptron multistrat (PyTorch): 24 de ore odată, oprire timpurie pe validare
python scripts/train_torch.py --model mlp --dataset NP

# LSTM (PyTorch): citește ultimele 7 zile oră cu oră + prognozele pentru ziua D
python scripts/train_torch.py --model lstm --dataset NP

# ARIMAX: 24 de modele statistice, câte unul pe oră
python scripts/baseline_arima.py --dataset NP
```

Toate acceptă și `--synthetic`. Modelele PyTorch se salvează în `models/`, iar predicțiile pe test în `data/processed/`.

Fiecare script afișează MAE, RMSE, sMAPE și rMAE.

### 5. Optimizarea hiperparametrilor cu Optuna

Optuna alege hiperparametrii doar după MAE-ul pe validare (ultimele 10% din zilele de antrenare). Setul de test nu e folosit la căutare, ci o singură dată, la final.

```bash
python scripts/tune_optuna.py --model mlp --dataset NP --trials 100
python scripts/tune_optuna.py --model lstm --dataset NP --trials 50

# Antrenarea finală cu parametrii găsiți, evaluată pe test
python scripts/train_torch.py --model mlp --dataset NP --params-file configs/best_params_mlp_NP.json
```

Studiul se salvează în `models/optuna.db`: dacă oprești scriptul (Ctrl+C), îl rulezi din nou și continuă de unde a rămas. Cei mai buni parametri ajung în `configs/best_params_<model>_<set>.json`, care intră în git.

### 6. Demo la consolă

Alegi o zi din perioada de test. Toate modelele antrenate primesc aceleași date de intrare, iar scriptul afișează prețul prezis de fiecare, oră cu oră, lângă prețul real, plus eroarea pe ziua aleasă.

```bash
python scripts/demo.py                    # o zi aleatoare din test
python scripts/demo.py --date 2017-06-15  # o zi anume
```

MLP și LSTM se încarcă din `models/`; ARIMAX și LEAR apar din predicțiile salvate în `data/processed/`, dacă au fost rulate pe ziua respectivă.

### 7. Antrenare pe GPU (NVIDIA)

`pip install torch` instalează pe Windows varianta doar pentru CPU. Pentru o placă NVIDIA (de ex. RTX 3060):

```bash
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Dacă linkul nu merge, comanda actuală e pe [pytorch.org/get-started](https://pytorch.org/get-started/locally/). Scripturile folosesc automat GPU-ul când e disponibil și afișează `Dispozitiv: cuda`. rMAE sub 1 înseamnă că modelul bate reperul naiv (prețul de acum o săptămână).

## Surse

- Lago, Marcjasz, De Schutter, Weron (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark.* Applied Energy. [arXiv:2008.08004](https://arxiv.org/abs/2008.08004)
- [epftoolbox](https://github.com/jeslago/epftoolbox): repo-ul oficial al articolului, punctul de pornire.
- Olivares et al. (2023). *NBEATSx.* International Journal of Forecasting. [arXiv:2104.05522](https://arxiv.org/abs/2104.05522)
- [entsoe-py](https://github.com/EnergieID/entsoe-py): clientul Python pentru ENTSO-E.

Planul complet și ideile de finisaj sunt în [docs/ROADMAP.md](docs/ROADMAP.md).
