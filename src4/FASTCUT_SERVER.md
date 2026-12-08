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
  --output src4/outputs/fastcut_clean_v4 --epochs 3 --batch 16 \
  --classifier-batch 16 --seeds 42 43 44 --run
```

`--check-data` czyta zbiory oraz liczy hashe do kontroli duplikatów. `--dry-run` wypisuje wszystkie polecenia bez odczytu zdjęć. Właściwe uruchomienie wymaga `--run` i świeżego katalogu wynikowego. Jeśli FastCUT przekroczy dostępną pamięć GPU, użyj mniejszego wspólnego batcha, np. `--batch 8`, i świeżej nazwy katalogu. Log poprzedniego uruchomienia zachowa się w jego katalogu.

## 4. Protokół i wyniki

1. Kolejka od zera trenuje sześć FastCUT-ów przy 256 px, bez sztucznych degradacji. Pięć wariantów bazowych korzysta z Kvasir-Capsule, SEE-AI, KID i **AIIMS z folderów `training` i `validation` Capsule Vision 2024**. Oficjalny test AIIMS pochodzi z osobnego archiwum. Identyczne pliki wykrywamy po SHA-256 i wykluczamy z puli bazowej. Zgodność pacjentów i nagrań między paczkami AIIMS pozostaje niezweryfikowana.
2. Cele FastCUT to pełny etykietowany HyperKvasir po wyłączeniu sztucznie barwionych klas, wyselekcjonowany HyperKvasir i nagrania treningowe Kvasir-Capsule jako referencja kapsułkowa. Powstają dwie wersje każdego celu HyperKvasir, **bez Telei i z Teleą**. Obie używają tych samych identyfikatorów klatek w tej samej kolejności. Selekcja łączy ostrość, oświetlenie i paletę, a dla naprawionych zdjęć analizuje oczyszczony podgląd. Telea wypełnia maski historycznego detektora `endo_pipeline`, który wykrywa turkusowe i jednolicie czarne prostokąty w obu dolnych rogach. Może objąć też podobnie zabarwione narzędzie przy krawędzi. Benchmark bierze checkpoint z ostatniej zaplanowanej epoki.
3. Wariant **`fastcut_full_hyperkvasir_aiims_test_exposed`** dodaje cały oficjalny AIIMS do źródła FastCUT-a. Celem jest pełny HyperKvasir bez Telei, tak jak w bazowym `fastcut_full_hyperkvasir`. Klasyfikator zachowuje ten sam split. Translator widział obrazy testowe bez użycia etykiet, więc wynik jest pomiarem adaptacji na dostępnej domenie testowej. Przy tej samej liczbie epok większa pula oznacza też więcej kroków treningowych.
4. Ten sam kod CIELAB co w poprzednim benchmarku wyznacza profil z oryginalnego etykietowanego HyperKvasir. `native` trenuje po jednym razie dla każdego seedu i zadania. Testy to klasyfikacja binarna i wieloklasowa. Podział klasyfikatora rozdziela nagrania Kvasir na train i val, używa SEE-AI w treningu, a KID w walidacji. AIIMS trafia tylko do treningu translatora. Translator korzysta bez etykiet z pełnej puli rozwojowej, która może obejmować klatki walidacyjne klasyfikatora.
5. W mieszance 25% walidacja jest oryginalna. W wariancie 100% jest przetłumaczona tą samą metodą co trening. Każdy klasyfikator jest testowany na oryginalnym i odpowiednio przetłumaczonym AIIMS z zachowaniem tych samych identyfikatorów klatek i bez limitu klasy zdrowej.
6. Klasyfikator to ResNet-50 z wejściem 128 px, maksymalnie 100 epok i early stopping po 10 epokach. Binarne zadanie wybiera checkpoint po AP patologii i próg po MCC na walidacji. Wieloklasowe wybiera checkpoint po macro-F1.

W katalogu `--output`:

- `queue.json` pokazuje stan wszystkich etapów, a `logs/` zawiera ich logi.
- `inputs.json`, `environment.json` i `benchmark.yaml` zapisują dane oraz ustawienia uruchomienia.
- `binary_mix25/results.json`, `binary_translated100/results.json`, `multiclass_mix25/results.json` i `multiclass_translated100/results.json` zawierają szczegóły per seed, per klasa i macierze pomyłek.
- `comparison.csv` podsumowuje średnie i odchylenia standardowe dla obu widoków testowych. Kolumna `translator_fit_included_aiims_test` oznacza wyniki wykorzystujące translator z dostępem do oficjalnych obrazów AIIMS.
- `telea/mapping.json` podaje liczby skorygowanych klatek według narożnika i wynik ponownej detekcji po naprawie. `telea/original_then_telea.png` pokazuje pary przed i po, a `curation/selection.json` podaje liczbę wybranych klatek objętych korektą.
- `telea_comparison.csv` podaje zmianę metryk po Telei dla tej samej puli i seedu klasyfikatora. Dodatnia różnica oznacza wyższą wartość po Telei.
