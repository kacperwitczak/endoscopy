# FastCUT, Telea i benchmark AIIMS na serwerze

## 1. Repozytorium i środowisko

Instrukcja zakłada Linux, dostęp do repozytorium GitHub, GPU NVIDIA, Python 3.11 lub nowszy oraz programy `git`, `curl` i `unzip`. Uruchamiaj polecenia z katalogu repozytorium. Do kolejki potrzebne są pliki kodu z repozytorium i zewnętrzne zbiory danych.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch codex/fastcut-clean-server https://github.com/kacperwitczak/endoscopy.git
cd endoscopy
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
nvidia-smi

# Dostosuj indeks CUDA do sterownika i GPU serwera, jeśli trzeba.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'Pillow>=10.1' numpy scipy scikit-learn scikit-image opencv-python-headless PyYAML tqdm
python -c 'import torch, torchvision, cv2; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))'
```

W razie braku zgodnej wersji CUDA użyj polecenia dla swojej konfiguracji z [instalatora PyTorch](https://pytorch.org/get-started/locally/). ResNet-50 pobiera wagi ImageNet przy pierwszym treningu. Jeżeli węzeł treningowy nie ma internetu, wykonaj poniższe polecenie na węźle z dostępem do sieci i widocznym tym samym katalogiem domowym:

```bash
mkdir -p src4/outputs/torch_hub
python -c 'from pathlib import Path; import torch; from torchvision.models import resnet50, ResNet50_Weights; torch.hub.set_dir(str(Path("src4/outputs/torch_hub").resolve())); resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)'
```

## 2. Dane

```bash
bash src4/download_fastcut_data.sh
source src4/data/fastcut_clean/paths.env
```

Skrypt pobiera archiwa etykietowanych zdjęć [HyperKvasir](https://datasets.simula.no/downloads/hyper-kvasir/) i [Kvasir-Capsule](https://datasets.simula.no/downloads/kvasir-capsule/) oraz dwa osobne wydania Capsule Vision 2024: [trening i walidację](https://figshare.com/articles/dataset/Training_and_Validation_Dataset_of_Capsule_Vision_2024_Challenge/26403469) i [test AIIMS](https://figshare.com/articles/dataset/Testing_Dataset_of_Capsule_Vision_2024_Challenge/27200664). Artykuły Figshare są też podlinkowane w [repozytorium organizatorów](https://github.com/misahub2023/Capsule-Vision-2024-Challenge).

Jeśli Figshare wymaga pobrania ręcznego, pobierz programem lub przeglądarką `Dataset.zip` oraz ZIP zawierający test AIIMS w osobnych folderach klas. Skopiuj je na serwer i podaj ich ścieżki:

```bash
CV_ZIP=/mnt/datasets/Dataset.zip AIIMS_ZIP=/mnt/datasets/aiims.zip bash src4/download_fastcut_data.sh
source src4/data/fastcut_clean/paths.env
```

Jeśli zbiory są już rozpakowane, ustaw samodzielnie cztery zmienne. `FASTCUT_CV2024` wskazuje katalog zawierający jednocześnie `training` i `validation`. `FASTCUT_AIIMS` wskazuje katalog z folderami klas albo ich katalog nadrzędny. `FASTCUT_KVASIR` wskazuje `labelled_images` z oryginalnego Kvasir-Capsule, a `FASTCUT_HYPERKVASIR` wskazuje `labeled-images` z HyperKvasir.

Zostaw miejsce na archiwa, zdjęcia, checkpointy i cache PNG. Cache powstaje raz dla każdej kombinacji translatora i klatek. W kolejnych etapach jest używany ponownie.

## 3. Sprawdzenie i uruchomienie

```bash
data_args=(
  --cv2024 "$FASTCUT_CV2024" --aiims "$FASTCUT_AIIMS"
  --kvasir "$FASTCUT_KVASIR" --hyperkvasir "$FASTCUT_HYPERKVASIR"
)

python -B -m src4.fastcut_clean_queue "${data_args[@]}" --check-data
python -B -m src4.fastcut_clean_queue "${data_args[@]}" --dry-run

# Użyj tmux, sesji interaktywnej lub skryptu batch w systemie kolejkowym serwera.
CUDA_VISIBLE_DEVICES=0 python -B -u -m src4.fastcut_clean_queue "${data_args[@]}" \
  --output src4/outputs/fastcut_clean_v6 --epochs 3 --batch 16 \
  --classifier-batch 16 --seeds 42 43 44 --run
```

`--check-data` czyta zbiory oraz liczy hashe do kontroli duplikatów. `--dry-run` wypisuje wszystkie polecenia bez odczytu zdjęć. Właściwe uruchomienie wymaga `--run` i świeżego katalogu wynikowego. Jeśli FastCUT przekroczy dostępną pamięć GPU, użyj mniejszego wspólnego batcha, np. `--batch 8`, i świeżej nazwy katalogu. Log poprzedniego uruchomienia zachowa się w jego katalogu.

### Uruchom od nowa tylko benchmark

Jeśli gotowe wagi FastCUT są w `fastcut_clean_v5`, zostaw tam checkpointy i `kvasir_inventory.csv`. Ustaw `--epochs` na numer zapisanego checkpointu. Tryb korzysta ze starych wag translatorów i wyznacza nowy benchmark od początku. Walidacja z przywróconym limitem zdrowych klatek wybiera nowe checkpointy klasyfikatorów i progi.

```bash
python -B -m src4.fastcut_clean_queue "${data_args[@]}" \
  --reuse-fastcut-from src4/outputs/fastcut_clean_v5 \
  --output src4/outputs/fastcut_clean_v6_benchmark \
  --epochs 3 --classifier-batch 16 --seeds 42 43 44 --dry-run

python -B -u -m src4.fastcut_clean_queue "${data_args[@]}" \
  --reuse-fastcut-from src4/outputs/fastcut_clean_v5 \
  --output src4/outputs/fastcut_clean_v6_benchmark \
  --epochs 3 --classifier-batch 16 --seeds 42 43 44 --run
```

## 4. Protokół i wyniki

1. Kolejka od zera trenuje cztery FastCUT-y przy 256 px, bez sztucznych degradacji. Trzy warianty mają wspólne źródło: Kvasir-Capsule, SEE-AI, KID oraz pełny dostępny AIIMS, czyli unikalne klatki rozwojowe i wszystkie klatki z oficjalnego testu. Cele to pełny etykietowany HyperKvasir po wyłączeniu sztucznie barwionych klas, wybrane klatki HyperKvasir i treningowe nagrania Kvasir-Capsule jako referencja kapsułkowa.
2. Wszystkie cztery translatory korzystają z klatek źródłowych i docelowych po preprocessingu Teleą. Telea wypełnia maski historycznego detektora `endo_pipeline` dla turkusowych i jednolicie czarnych prostokątów w obu dolnych rogach. Może objąć również podobnie zabarwione narzędzie przy krawędzi. Klatki bez wykrytej maski trafiają do treningu bez korekty. Wybór klatek HyperKvasir opiera się na ostrości, oświetleniu i palecie oczyszczonych podglądów. Benchmark bierze checkpoint z ostatniej zaplanowanej epoki.
3. Kontrola **`fastcut_full_hyperkvasir_telea_no_aiims`** używa tego samego celu i konfiguracji co pełny HyperKvasir z AIIMS. Z jej źródła usuwane są wszystkie klatki AIIMS i ich dokładne kopie. Przy tej samej liczbie epok większa pula z AIIMS oznacza więcej kroków treningowych. Wyniki trzech wariantów z pełnym AIIMS mierzą adaptację z dostępem translatora do obrazów testowych bez etykiet.
4. CIELAB pozostaje analitycznym punktem odniesienia z profilem oryginalnego HyperKvasir. `native` trenuje po jednym razie dla każdego seedu i zadania. Podział klasyfikatora rozdziela nagrania Kvasir na train i val, używa SEE-AI w treningu, KID w walidacji i AIIMS w teście. To ten sam podział dla wszystkich wariantów. Translatory korzystają z pełnej puli rozwojowej, która może obejmować klatki walidacyjne klasyfikatora.
5. W mieszance 25% walidacja jest oryginalna. W wariancie 100% jest przetłumaczona tą samą metodą co trening. W walidacji i teście zachowujemy wszystkie klatki z punktowanych klas patologii. Liczbę zdrowych ograniczamy do liczebności najczęstszej klasy patologii oddzielnie dla każdego splitu. Limit działa przed złożeniem etykiet w klasę `pathology`, więc reguła jest wspólna dla zadań binarnego i wieloklasowego. AIIMS ma 334 zdrowe i 832 patologiczne klatki. Każdy klasyfikator jest testowany na oryginalnym i przetłumaczonym AIIMS z tymi samymi identyfikatorami klatek.
6. Klasyfikator to ResNet-50 z wejściem 128 px, maksymalnie 100 epok i early stopping po 10 epokach. Binarne zadanie wybiera checkpoint po AP patologii i próg po MCC na walidacji. Wieloklasowe wybiera checkpoint po macro-F1.

W katalogu `--output`:

- `queue.json` pokazuje stan wszystkich etapów, a `logs/` zawiera ich logi.
- `inputs.json`, `environment.json` i `benchmark.yaml` zapisują dane oraz ustawienia uruchomienia.
- `binary_mix25/results.json`, `binary_translated100/results.json`, `multiclass_mix25/results.json` i `multiclass_translated100/results.json` zawierają szczegóły per seed, per klasa i macierze pomyłek.
- `comparison.csv` podsumowuje średnie i odchylenia standardowe dla obu widoków testowych. Kolumna `translator_fit_included_aiims_test` oznacza wyniki wykorzystujące translator z dostępem do oficjalnych obrazów AIIMS.
- `telea/` i `telea_capsule/` zawierają mapowania, liczby napraw według narożnika oraz plansze przed i po dla HyperKvasir i źródeł kapsułkowych.
- `aiims_comparison.csv` podaje zmianę metryk po dodaniu całego AIIMS do treningu FastCUT-a kierowanego na pełny HyperKvasir. Dodatnia różnica oznacza wyższą wartość dla wariantu z pełnym AIIMS.
