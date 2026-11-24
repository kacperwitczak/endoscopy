# Benchmark 2 · Transfer danych podczas treningu

Czy dane z drugiej domeny poprawiają wynik na rzeczywistych obrazach domeny docelowej i ile wnosi ich translacja? Dla każdej architektury, domeny docelowej i seeda trenujemy trzy warianty eksperta.

| Wariant | Dane do treningu eksperta kapsułkowego |
|---|---|
| `native` | Oryginalne obrazy kapsułkowe |
| `raw_mix` | Obrazy kapsułkowe i oryginalne obrazy klasyczne |
| `translated_mix` | Obrazy kapsułkowe i te same obrazy klasyczne po translacji do domeny kapsułkowej |

Dla eksperta klasycznego zamieniamy role domen. W obu wariantach mieszanych proporcja domen w batchu wynosi 1:1. Losujemy najpierw grupę, potem klatkę. Modele mają tę samą inicjalizację dla danego seeda, równą liczbę aktualizacji i ten sam budżet walidacji. Każdy wariant wybiera swój najlepszy checkpoint na oryginalnym `expert_val`. Wszystkie trzy oceniamy na identycznym, oryginalnym teście docelowym.

Pilotaż na Kvasir-Capsule i HyperKvasir porównuje rozpoznawanie okolicy odźwiernika i okolicy krętniczo-kątniczej. Zaczynamy od **ResNet-50 z wagami ImageNet `IMAGENET1K_V2`** i uczymy cały model wraz z nową warstwą wyjściową. Wszystkie warianty startują niezależnie od tych samych wag; `raw_mix` nie kontynuuje treningu `native`. Kolejne architektury dodajemy później. [Pełny protokół](PILOT_KAPSULKA.md)

### Struktura eksperymentów

```text
benchamarks/
├── data/                         # wspólny manifest i lokalizacje danych
│   └── pilot_capsule_sources.yaml
├── weights/<metoda>/<checkpoint>/  # opcjonalne lokalne wagi translatorów i ich pochodzenie
├── shared/
│   └── models.py                 # wybór architektury i inicjalizacji
└── training_transfer/
    ├── PILOT_KAPSULKA.md
    ├── benchmark.py              # jeden protokół dla wszystkich architektur
    ├── configs/capsule/
    │   └── resnet50/
    │       ├── baselines.yaml     # native + raw_mix, bez translatora
    │       └── cut.example.yaml   # szablon pełnego porównania; wymaga prawdziwych wag
    ├── adapters/                 # integracja metod rozwijanych w innych projektach
    ├── outputs/capsule/<architektura>/<inicjalizacja>/<metoda>/<run>/
    │   ├── config.yaml
    │   ├── results.json
    │   └── seed_42/              # analogicznie seed_43 i seed_44
    │       ├── capsule_native.pt
    │       ├── capsule_native.validation.json
    │       ├── capsule_native.json
    │       └── ...               # raw_mix i, jeśli wybrany, translated_mix
    └── reports/                  # opracowane porównania architektur i metod
```

Katalogi wyników powstają przy uruchomieniu. Nie kopiujemy obrazów do katalogów
eksperymentów. Lokalizacje danych na `des01` zapisano w
[`pilot_capsule_sources.yaml`](../data/pilot_capsule_sources.yaml). To inwentarz
ścieżek, a nie gotowy manifest. Przed treningiem trzeba przygotować wspólny podział
i sprawdzić go względem wskazanych tam splitów translatorów z `SRC2`.

### Uruchomienie

Po przygotowaniu `benchamarks/data/pilot_capsule_splits.csv`, z głównego katalogu repozytorium:

```sh
python -m benchamarks check benchamarks/data/pilot_capsule_splits.csv --files
python -m benchamarks.training_transfer benchamarks/training_transfer/configs/capsule/resnet50/baselines.yaml
```

Ten etap wykonuje po dwa treningi dla seedów 42, 43 i 44. Wagi ImageNet są pobierane
przy pierwszej inicjalizacji, jeśli nie ma ich w cache PyTorch. Cały model podlega
optymalizacji. Preprocessing zachowuje dotychczasowe skalowanie całego kadru do
224×224 i normalizację ImageNet; nie dodajemy centralnego cropu.

Dla każdej gotowej metody dodaj YAML obok `baselines.yaml`, korzystając z
`cut.example.yaml` jako szablonu: uzupełnij adapter, checkpoint, grupy i `output_root`.
Pełne porównanie ustawia `variants: [native, raw_mix, translated_mix]`.
Brak `variants` również oznacza komplet trzech wariantów. Każdy run raportuje tylko
porównania wariantów wykonanych razem. Runner obecnie powtarza `native` i `raw_mix`
przy każdej metodzie; ich wyniki traktujemy jako wspólne punkty odniesienia po
sprawdzeniu zgodności konfiguracji i wyników.

`model.architecture` wybiera architekturę, a `model.weights` jawnie określa
inicjalizację. `null` oznacza trening od zera i powinien mieć osobny katalog
`scratch` w wynikach. Wybór zapisuje się również w checkpointach i raporcie.
Obsługę kolejnego modelu dodajemy w `shared/models.py`, a jego konfiguracje w osobnym
podkatalogu `configs/capsule/`. Kod protokołu i manifest pozostają wspólne.

`output_root` w YAML-u jest względny wobec pliku konfiguracji. `--output` nadpisuje
ten katalog i jest względny wobec bieżącego katalogu pracy. Każde uruchomienie
tworzy podkatalog z datą i unikalnym identyfikatorem. Starsze konfiguracje bez
`output_root` zapisują `outputs/` obok YAML-a; wywołanie bez argumentu nadal czyta
ogólny [experiment.yaml](experiment.yaml).

Ustaw `task` na `anatomy` lub `segmentation`. W `targets` wybierz domeny docelowe. W `training` określ wspólny budżet treningu, a w `translator.kind` metodę stosowaną do dodatkowych danych w wariancie `translated_mix`. Szczegóły metod i checkpointów opisuje [instrukcja wspólna](../shared/README.md).

### Wynik

W `results.json` różnica `translated_mix_minus_raw_mix` mierzy wpływ przetłumaczenia dodatkowych klatek. `raw_mix_minus_native` mierzy wpływ dodania oryginalnych danych drugiej domeny. `translated_mix_minus_native` mierzy całkowitą zmianę względem treningu jednodomenowego. Przebieg trzech treningów i porównań znajduje się w [benchmark.py](benchmark.py).
