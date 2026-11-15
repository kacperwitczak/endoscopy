# Benchmark 2 · Transfer danych podczas treningu

Czy dane z drugiej domeny poprawiają wynik na rzeczywistych obrazach domeny docelowej i ile wnosi ich translacja? Dla każdej architektury, domeny docelowej i seeda trenujemy trzy warianty eksperta.

| Wariant | Dane do treningu eksperta kapsułkowego |
|---|---|
| `native` | Oryginalne obrazy kapsułkowe |
| `raw_mix` | Obrazy kapsułkowe i oryginalne obrazy klasyczne |
| `translated_mix` | Obrazy kapsułkowe i te same obrazy klasyczne po translacji do domeny kapsułkowej |

Dla eksperta klasycznego zamieniamy role domen. W obu wariantach mieszanych proporcja domen w batchu wynosi 1:1. Losujemy najpierw grupę, potem klatkę. Modele mają tę samą inicjalizację dla danego seeda, równą liczbę aktualizacji i ten sam budżet walidacji. Każdy wariant wybiera swój najlepszy checkpoint na oryginalnym `expert_val`. Wszystkie trzy oceniamy na identycznym, oryginalnym teście docelowym.

Pilotaż na Kvasir-Capsule i HyperKvasir porównuje rozpoznawanie okolicy odźwiernika i okolicy krętniczo-kątniczej. [Instrukcja dla modelu wykonawczego](PILOT_KAPSULKA.md)

### Uruchomienie

Z głównego katalogu repozytorium uruchom:

```powershell
python -m benchamarks.training_transfer
```

Moduł czyta swój [experiment.yaml](experiment.yaml) i zapisuje wyniki w `benchamarks/training_transfer/outputs/`. Pierwszy opcjonalny argument to własny YAML, a `--output` wskazuje katalog wyników. Przy własnym YAML-u domyślny katalog to `outputs/` obok pliku konfiguracji.

Ustaw `task` na `anatomy` lub `segmentation`. W `targets` wybierz domeny docelowe. W `training` określ wspólny budżet treningu, a w `translator.kind` metodę stosowaną do dodatkowych danych w wariancie `translated_mix`. Szczegóły metod i checkpointów opisuje [instrukcja wspólna](../shared/README.md).

### Wynik

W `results.json` różnica `translated_mix_minus_raw_mix` mierzy wpływ przetłumaczenia dodatkowych klatek. `raw_mix_minus_native` mierzy wpływ dodania oryginalnych danych drugiej domeny. `translated_mix_minus_native` mierzy całkowitą zmianę względem treningu jednodomenowego. Przebieg trzech treningów i porównań znajduje się w [benchmark.py](benchmark.py).
