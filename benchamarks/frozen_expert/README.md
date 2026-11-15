# Benchmark 1 · Transfer zamrożonego eksperta

Czy translacja obrazu podczas inferencji pomaga ekspertowi wytrenowanemu w drugiej domenie? Dla testu kapsułkowego ekspert klasyczny ocenia każdą klatkę dwa razy. Najpierw dostaje oryginał, a następnie tę samą klatkę przetłumaczoną na wygląd klasycznej endoskopii. Obie predykcje porównujemy z tą samą adnotacją. Przy teście klasycznym zamieniamy role domen.

### Uruchomienie

Z głównego katalogu repozytorium uruchom:

```powershell
python -m benchamarks.frozen_expert
```

Moduł czyta swój [experiment.yaml](experiment.yaml) i zapisuje wyniki w `benchamarks/frozen_expert/outputs/`. Możesz też przekazać ścieżkę do własnego YAML-a jako pierwszy argument i wskazać katalog wyników przez `--output`. Własny YAML domyślnie zapisuje wyniki w `outputs/` obok siebie.

- `targets` wybiera domeny **testowe**. `task: anatomy` włącza klasyfikację, a `task: segmentation` segmentację polipów.
- `translator.kind` wybiera metodę przetwarzania wejścia. Szczegóły metod i checkpointów opisuje [instrukcja wspólna](../shared/README.md).
- `experts.classic` i `experts.capsule` wskazują opcjonalne wagi ekspertów. Domyślnie benchmark przygotowuje eksperta na `expert_train` w jego domenie i wybiera checkpoint na `expert_val`. Wagi są zamrożone podczas obu przejść testowych. Dla własnego checkpointu jednodomenowego użyj `kind: trained` i `checkpoint` wskazującego plik `*_native.pt` z tego samego manifestu.

Dla eksperta Polyp-PVT z gałęzi `testing-pipeline` wybierz segmentację i podaj ścieżki względem konfiguracji w tym katalogu.

```yaml
experts:
  classic:
    kind: polyp_pvt
    implementation_root: ../../tests/experts/segmentation/polyp_pvt/Polyp-PVT
    checkpoint: ../../tests/experts/segmentation/polyp_pvt/PolypPVT.pth
```

### Wynik

W `results.json` pola `raw` i `translated` opisują te same klatki, a `effects` zawiera sparowaną różnicę. Pole `home` podaje wynik kontrolny na teście własnej domeny eksperta. Przy braku tego zbioru ma wartość `null`. Dla segmentacji `panel_limit` ustala liczbę porównań wizualnych z oryginałem, wejściem eksperta i nakładką błędów. Przebieg porównania znajduje się w [benchmark.py](benchmark.py).
