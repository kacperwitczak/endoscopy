# SRC4 · Restauracja CE → ENDO

Polecenia uruchamiaj z głównego katalogu repozytorium w środowisku z PyTorch, torchvision, Pillow, NumPy i PyYAML. DiT korzysta też ze środowiska RAE z SRC2 oraz lokalnych wag GastroNet i dekodera wskazanych w `models/dit.py`.

Użyj wspólnego CSV w [formacie benchmarku](../benchamarks/SPLITY.md). Restauratory potrzebują klasycznych klatek z `translator_train` i `translator_val`. Benchmark potrzebuje etykiet dla klasycznych `expert_train`, `expert_val` i `test` oraz kapsułkowych `expert_train` i `test`. Identyfikatory grup powinny pochodzić z rzeczywistych badań lub nagrań.

```powershell
python -B -m src4 prepare PATH_DO_INWENTARZA.csv --audit-images
python -B -m src4 prepare-telea
python -B -m src4 train gan
python -B -m src4 train fastcut
python -B -m src4 train unet
python -B -m src4 train dit
```

Domyślny profil GAN, FastCUT i U-Neta to `configs/train_hyperkvasir_90_10.yaml`. Każdy z tych modeli trenuje przez 20 epok na HyperKvasir 90/10 po wykluczeniu klas `dyed-lifted-polyps` i `dyed-resection-margins`. Profil używa 128 × 128, losuje siłę z zakresu 0,5–1,0 i stosuje każdą z sześciu degradacji na klatkę z niezależnym prawdopodobieństwem 90%. Klatki wybrane do downsamplingu korzystają ze wspólnego współczynnika co najmniej 2. Walidacja U-Neta używa siły 0,45 i 40 kroków DDIM. DiT domyślnie trenuje przez 20 epok według `configs/train.yaml`, również z wykluczeniem obu klas barwionych.

Przy własnym podziale przekaż ten sam `--manifest` do `prepare-telea` i `train`. Telea używa OpenCV i zapisuje kopie klatek ENDO z wykrytą nakładką w lewym dolnym rogu. Trener wczytuje kopie przed skalowaniem i losowaniem degradacji. Wznowienie wcześniejszego treningu na surowych klatkach używa `--no-telea` razem z `--resume`.

`configs/train.yaml` ustala wspólną degradację i proporcjonalne skalowanie klatek z dopełnieniem do kwadratu. Walidacja korzysta z tych samych par w każdej epoce. `best.pt` wybiera RGB L1 na syntetycznej walidacji. `latest.pt` pozwala wznowić trening po ostatniej pełnej epoce przez `--resume`.

`--config src4/configs/train_stronger.yaml` włącza mocniejsze degradacje i zapisuje treningi w `outputs/training_stronger`. GAN i U-Net trenują po 20 epok, a FastCUT przez 30.

`--config src4/configs/train_all_degradations.yaml` włącza wszystkie sześć degradacji dla każdej klatki, ze wspólną siłą losowaną jednostajnie z zakresu 0,7–1,0. Redukcja rozdzielczości ma w tym trybie współczynnik co najmniej 2. Profil zapisuje nowe treningi po 15 epok w `outputs/training_all_degradations`.

`--config src4/configs/train_june_control.yaml` używa kwadratowego skalowania bicubic do 128 px, batcha 8 i czerwcowych degradacji 0,5–1,0 wykonywanych na całym batchu. U-Net używa FP16 ze skalowaniem gradientów oraz 80 kroków DDIM i `img2img_strength: 0.45`. FastCUT i GAN używają BF16. Profil trenuje każdy model przez 15 epok na bieżącym manifeście z oczyszczonym ENDO.

`python -B -m src4.june_reproduction --device cuda:0` uruchamia oryginalny czerwcowy trener od zera na 17 712 batchach, z zapisami w `src4/outputs/training_unet_june_reproduction`. Korzysta z archiwalnej konfiguracji i oryginalnych klatek ENDO. `--preview-run KATALOG_TRENINGU` generuje porównywalne podglądy CE po dwie klatki na klasę z checkpointów każdej epoki.

Manifest HyperKvasir 90/10 obejmuje wszystkie 10 662 dostępne klatki. Po wykluczeniu obu klas barwionych wspólny profil wykorzystuje 7 804 klatki treningowe i 867 walidacyjnych. Podział jest stratyfikowany według katalogu klasy z seedem 42. Lokalny manifest identyfikuje poszczególne klatki. Rozłączności po pacjencie lub badaniu nie można na jego podstawie potwierdzić. Plansze U-Neta pokazują te same klatki CE przy obu siłach 0,45 i 0,65. Konfiguracja `train_unet_hyperkvasir_90_10.yaml` odpowiada wcześniejszemu uruchomieniu U-Neta z oryginalnym czerwcowym downsamplingiem.

```powershell
python -B -m src4.prepare_hyperkvasir
python -B -m src4 prepare-telea
```

`validation_*.png` pokazuje syntetyczne pary ENDO. `validation_ce_*.png` pokazuje oryginalne klatki kapsułkowe i wynik restauracji, z tym samym wyborem klatek w każdej epoce. Wspólny profil U-Neta pokazuje po dwie klatki z każdej klasy CE spoza testu, z różnych nagrań, jeśli są dostępne. Starsze profile wybierają stałą liczbę klatek z walidacji. Rozszerzony podgląd trwającego treningu można generować poleceniem `python -B -m src4.validation_ce KATALOG_TRENINGU --follow --per-class 2`. Dla najlepszej zapisanej epoki użyj `--best` zamiast `--follow`.

Podczas treningu translacji `horizontal_flip` i `vertical_flip` pozwalają odbijać każdą klatkę poziomo i pionowo z niezależnym prawdopodobieństwem 50% na oś. Odbicie jest losowane przed degradacją, więc dotyczy obu obrazów w parze. Walidacja i podglądy CE zachowują orientację źródłową.

Przy wznowieniu starszego treningu użyj `--enable-vertical-flip-on-resume` razem z `--resume`, aby włączyć odbicia pionowe od kolejnej epoki.

Profil czerwcowych degradacji pozwala ustawić `training.degradation_probability` osobno dla treningu. Wartość dotyczy każdej z sześciu operacji z osobna. Walidacja używa `data.degradation.probabilities`. Przy zmianie tego parametru we wznowionym treningu podaj nowy katalog przez `--resume-output`.

### Starsze eksperymenty

`frozen_expert` ocenia surowe i odtworzone klatki CE zamrożonym ekspertem ENDO. Metadane GastroNet/RAE są zapisywane osobno od grup użytych do treningu restauratora.

`training_transfer` ocenia klasyfikatory na oryginalnych klatkach kapsułkowych. `native` uczy na CE, a `raw_mix` na CE i surowym ENDO. Dodaj `--reverse-cache PATH_DO_MAPPING.json`, aby uruchomić także `translated_mix` z tymi samymi klatkami ENDO przetłumaczonymi na CE. Plik musi mieć format cache pilota kolegi, kierunek `ENDO_TO_CE` i wyjścia dla wszystkich oznaczonych klatek ENDO używanych jako dawcy. Flaga `--checkpoint` dotyczy modeli CE → ENDO używanych przez `frozen_expert`.

`python -B -m src4.capsule_pilot` porównuje cztery osobne treningi klasyfikatora na tych samych klatkach CE i z seedem 42. Zmienia się wyłącznie reprezentacja klatek treningowych. Walidacja i test używają oryginalnego CE. Argumentami `--gan`, `--fastcut` i `--unet` wskaż checkpointy CE → ENDO. Opcjonalne `--gan-cache` przyjmuje zgodny `mapping.json` z wcześniejszego benchmarku. Wspólny budżet treningu klasyfikatorów pochodzi z `configs/benchmark.yaml`, a `results.json` zapisuje testowe macro-F1 oraz różnicę względem oryginalnego CE.

`--matched-from KATALOG_PIERWSZEGO_PILOTA` wykorzystuje jego klatki treningowe i wynik `native`. Trzy pozostałe klasyfikatory są trenowane ponownie z checkpointem wybieranym na przetłumaczonej walidacji. Każdy trafia na ten sam test CE w wersji przetłumaczonej jego metodą oraz w wersji oryginalnej.

`--matched` wykonuje pojedynczy benchmark z dopasowaną walidacją i testem. Dla `native` oba zbiory pozostają w oryginalnym CE.

`--k-fold` włącza pięć stratyfikowanych foldów na nagraniach CE z `expert_train` i `expert_val`. Oryginalny `test` CE pozostaje poza CV. W każdej iteracji trzy foldy służą do treningu klasyfikatora, jeden do wyboru checkpointu, a jeden do oceny. Wszystkie cztery warianty używają tych samych podziałów i wspólnej translacji klatek dla danej metody. Połącz `--k-fold` z `--matched`, by oceniać przetłumaczoną walidację i test dla wariantów translacji. Tryb wymaga `scikit-learn`. Raport zapisuje grupy i wyniki poszczególnych foldów, średnią i odchylenie standardowe macro‑F1 oraz macro‑F1 po połączeniu predykcji ze wszystkich foldów testowych.

### Klasyfikacja patologii w CE

```powershell
python -B -m src4.capsule_pathology --fastcut-grid src4/outputs/fastcut_grid_20261125T230432Z --output src4/outputs/pathology_pilot
```

ResNet‑50 rozróżnia klatki oznaczone jako `Normal clean mucosa` od klatek oznaczonych etykietą `Angiectasia`, `Blood - fresh`, `Blood - hematin`, `Erosion`, `Erythema`, `Lymphangiectasia`, `Polyp` lub `Ulcer`. Zadanie dotyczy klatek z tymi adnotacjami. Etykiety pochodzą z katalogów klas Kvasir‑Capsule.

Benchmark tworzy podział po całych nagraniach z seedem 42. Rozdziela nagrania do pięciu części z uwzględnieniem występowania etykiet, wybiera po jednej części do walidacji i testu, a trzy pozostałe przeznacza na trening. Wybór uwzględnia liczbę niezależnych nagrań z patologią i zachowuje w treningu dostępne rodzaje patologii. `results.json` zapisuje identyfikatory nagrań i pokrycie etykiet w każdym zbiorze.

Pięć klasyfikatorów dostaje te same klatki źródłowe i etykiety. Punkt odniesienia używa oryginalnego CE. Każdy z czterech pozostałych używa klatek przetłumaczonych przez jeden z gotowych modeli FastCUT. Checkpoint wybiera walidacyjne macro‑F1. Raport zawiera macro‑F1, average precision dla patologii, czułość, swoistość i macierz pomyłek. Osobna ocena na wspólnym oryginalnym CE pozwala porównać wszystkie klasyfikatory na identycznych obrazach testowych. Każde nagranie ma tę samą wagę przy agregacji metryk. Macierz pomyłek podaje też surowe liczby klatek.

### Benchmark translacji Kvasir‑Capsule → AIIMS

Trening każdego klasyfikatora stosuje niezależne odbicia poziome i pionowe z prawdopodobieństwem 50% na oś, zarówno dla oryginalnego CE, jak i dla wariantów po translacji. Walidacja i test AIIMS zachowują orientację źródłową.

ResNet‑50 trenuje na wszystkich 14 klasach lokalnego Kvasir‑Capsule. Trening i walidacja są rozłączne po nagraniach. Klasy z jednego nagrania trafiają do treningu. Raport zapisuje pokrycie klas i listę pominiętych klatek z wieloma etykietami. Checkpoint wybiera macro-F1 na klasach AIIMS obecnych w walidacji Kvasir‑Capsule. Early stopping kończy trening po 10 epokach bez poprawy przy limicie 100 epok. Jeśli walidacja nie zawiera żadnej klasy AIIMS, klasyfikator używa ostatniego checkpointu. Domyślny batch treningu klasyfikatorów wynosi 64.

Zewnętrzny test [Capsule Vision 2024](https://figshare.com/articles/dataset/Testing_Dataset_of_Capsule_Vision_2024_Challenge/27200664) obejmuje 4 358 klatek z 9 dopasowanych klas, w tym polipy. Klasyfikator przewiduje wszystkie 14 etykiet. Predykcje spoza klas testowych są błędami i trafiają do osobnej kolumny macierzy pomyłek. Dla 27 klatek `Worms` raport podaje rozkład predykcji jako osobną diagnostykę.

```powershell
.\.venv\Scripts\python.exe -B -m src4.capsule_external `
  --aiims src4/data/aiims_cv2024 `
  --translator gan PATH_DO_GAN.pt `
  --translator fastcut PATH_DO_FASTCUT.pt `
  --translator unet PATH_DO_UNET.pt `
  --output src4/outputs/capsule_external_14_9
```

Użyj `--prepare-only` z osobnym katalogiem wyjściowym do zapisania list i liczebności przed treningiem. Domyślny pilot używa seedu 42. Pełne porównanie uruchamia `--seeds 41 42 43`.

Parametry inferencji dla nazwanego U-Neta można ustawić np. przez `--unet-sampling unet 0.25 20`, gdzie ostatnie dwie wartości oznaczają siłę szumu i liczbę kroków DDIM. Polecenie `python -B -m src4.evaluate_unet CHECKPOINT --output KATALOG` porównuje ustawienia na sparowanych klatkach ENDO i zapisuje plansze dla tych samych klatek CE.

Podaj `--first-fastcut ŚCIEŻKA_DO_BEST.PT`, żeby uwzględnić pierwszy FastCUT jako dodatkowy wariant. Raport zapisuje go pod nazwą `fastcut_first`, z sumą kontrolną checkpointu i parametrami degradacji.

`--fastcut-variant fastcut_256_weak` uruchamia pojedynczy wariant z siatki. Z `--reuse-from KATALOG_POPRZEDNIEGO_WYNIKU` i nowym `--output` można użyć gotowego wyniku `native` i ukończonych wariantów przy tym samym podziale oraz konfiguracji.

Benchmark ocenia cztery kombinacje oryginalnych i przetłumaczonych klatek przy treningu i teście. Raport zawiera macro‑F1, MCC, balanced accuracy i accuracy, różnice względem oryginalnego pipeline’u, precision, recall, F1 i liczebność każdej klasy oraz predykcje dla każdej klatki. Test AIIMS z katalogów klas jest oceniany po klatkach.

### Seria treningów FastCUT

`python -B -m src4.fastcut_grid --output src4/outputs/NAZWA_SERII` trenuje FastCUT w układzie 2×2. Każda z rozdzielczości 128 i 256 px jest połączona z zakresem siły 0,50–0,70 oraz 0,70–1,00. Wszystkie warianty używają tego samego czerwcowego przepisu degradacji, skalowania bicubic, batcha 8 i budżetu 15 epok. Po treningach jeden benchmark na seedzie 42 porównuje cztery najlepsze checkpointy z oryginalnym CE, używając dopasowanej walidacji i testu. `status.json` zapisuje postęp, a `benchmark/results.json` zapisuje macro‑F1 i różnice między wariantami.
