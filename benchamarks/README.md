# Benchmarki transferu między kapsułką a endoskopią klasyczną

| Benchmark | Pytanie badawcze | Uruchomienie z głównego katalogu repozytorium |
|---|---|---|
| [1. Zamrożony ekspert](frozen_expert/README.md) | Czy translacja klatki testowej poprawia wynik gotowego eksperta? | `python -m benchamarks.frozen_expert` |
| [2. Transfer danych treningowych](training_transfer/README.md) | Czy dodanie przetłumaczonych klatek pomaga wytrenować eksperta domeny docelowej? | `python -m benchamarks.training_transfer` |

Każdy katalog benchmarku zawiera własną implementację protokołu, konfigurację `experiment.yaml` i instrukcję. Przy użyciu dołączonych konfiguracji wyniki trafiają do `outputs/` w katalogu wybranego benchmarku. Oba obsługują segmentację polipów, klasyfikację anatomii i oba kierunki transferu.

### Przygotowanie danych i środowiska

Podział pacjentów i format CSV są wspólne. [Instrukcja splitów dla zespołu danych](SPLITY.md)

```powershell
python -m benchamarks split benchamarks/data/inventory.csv benchamarks/data/splits.csv --seed 42
python -m benchamarks check benchamarks/data/splits.csv --files
```

Jeśli masz już manifest z przydziałami grup, zacznij od polecenia `check`. Zależności są w [requirements.txt](requirements.txt). Adapter starszego CUT wymaga też pakietów repozytorium, które można zainstalować przez `python -m pip install -e .`. Modele, translatory i sposób liczenia metryk opisuje [instrukcja wspólna](shared/README.md).

### Wspólne uruchomienie i testy

Dotychczasowe polecenie pozwala wykonać oba protokoły z jedną konfiguracją oraz współdzielić wytrenowany checkpoint jednodomenowy dla danego seeda. Używa ono [konfiguracji w katalogu głównym pakietu](experiment.yaml).

```powershell
python -m benchamarks run benchamarks/experiment.yaml --protocol both
python -m unittest discover -v -s benchamarks/tests -t .
```
