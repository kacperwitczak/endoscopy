# Endo Pipeline

Nowa, modularna implementacja eksperymentów translacji obrazów endoskopowych.
Poprzednie pakiety pozostają dostępne jako `legacy`:

- `endo_translate` — jednokierunkowy GAN,
- `endo_cut_translate` — CUT/FastCUT,
- `endo_diffusion_translate` — wcześniejsza dyfuzja.

## Uruchomienie

Z katalogu repozytorium:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r endo_pipeline/requirements.txt
python -m pip install -e endo_pipeline
$env:PYTHONPATH="$PWD\endo_pipeline\src"

python -m endo_pipeline list-models
python -m endo_pipeline train --config endo_pipeline/configs/experiments/gan.yaml
```

Na RTX 5070 należy użyć aktualnego buildu PyTorch z obsługą architektury
Blackwell. Wersję PyTorch warto instalować zgodnie z aktualnym selektorem na
stronie PyTorch, a pozostałe pakiety z `requirements.txt`.

Dostępne przykłady znajdują się w `endo_pipeline/configs/experiments/`, a
wyniki są zapisywane w `endo_pipeline/runs/`.

Jeżeli pojawi się błąd `No module named endo_pipeline.__main__`, ustaw
`PYTHONPATH` przed uruchomieniem:

```powershell
$env:PYTHONPATH="$PWD\endo_pipeline\src"
python -m endo_pipeline list-models
```

W PowerShell wielolinijkowe polecenia łączymy znakiem backtick `` ` ``, a nie
odwrotnym ukośnikiem ``\``.

## Model danych

Dataset jest niezależny od nazw domen. Każda domena ma własny katalog, filtr
klas, rozmiar obrazu i pipeline transformacji. Syntetyczna degradacja może
być włączona osobno dla source i target. Dla `gan`, `cut` i `fastcut` loadery
obu domen działają niezależnie; epoka ma długość większego loadera, a mniejszy
jest cyklicznie restartowany. Dyfuzja target-only ładuje wyłącznie target.

Transformacje można składać w YAML:

```yaml
source:
  transforms:
    - name: resize_square
      size: 256
    - name: hflip
      probability: 0.5
  filters:
    - contains: polyp
    - min_bytes: 4096
```

Nową transformację można dopisać przez `register_transform`, a dataset o
niestandardowej strukturze przez `register_dataset_adapter`.

### Prostokątne nakładki w obrazie

Eksperymenty z Hyper-Kvasir włączają `data.target.artifact_removal`. Opcja
wykrywa turkusowe lub jednolicie czarne prostokąty w dolnych narożnikach,
wypełnia ich obszar interpolacją z sąsiednich krawędzi i oznacza go maską
wiarygodności. Obrazy pozostają w zbiorze. Maska nie jest przekazywana do
generatora: pomija ten obszar w stratach PatchGAN/PatchNCE, rekonstrukcji,
dyfuzji i w metrykach ewaluacyjnych. Ewaluacja zapisuje też liczbę
wykrytych nakładek w próbkowanych obrazach.

Ustawienie jest przypisane do domeny, więc można je włączyć również dla
Capsule przez `data.source.artifact_removal`. Domyślnie wyłączone dla innych
konfiguracji. Przykład:

```yaml
data:
  target:
    artifact_removal:
      enabled: true
      detect_teal: true
      detect_black: true
      padding_fraction: 0.01
```

Detekcja i wypełnianie są wykonywane offline, a nie w każdej epoce. Preprocessing
ma własny config, niezależny od konfiguracji modelu:

```powershell
python -m endo_pipeline preprocess-artifacts --config endo_pipeline/configs/preprocessing/hyperkvasir_artifacts.yaml
```

Wspólny cache znajduje się domyślnie w `endo_pipeline/cache/artifact_removal`.
Oryginały nie są zmieniane; dla obrazów z wykrytym prostokątem cache zawiera
oczyszczony PNG i maskę. Obrazy bez nakładek są nadal czytane z oryginalnych
plików. Ponowne uruchomienie pomija aktualne wpisy, a `--force` wymusza ich
przeliczenie. Jeśli zmieni się obraz źródłowy lub progi detektora, trening
poprosi o ponowny preprocessing. Losowe augmentacje i syntetyczne degradacje
pozostają wykonywane podczas treningu.

Cache nie jest przypisany do nazwy modelu. GAN i FastCUT współdzielą go, jeśli
ich konfiguracje wskazują ten sam root zbioru, katalog cache i progi detekcji.
Do preprocessingu można dodać kolejne datasety w mapie `datasets`; opcja
`--dataset nazwa` pozwala ograniczyć uruchomienie do wybranej pozycji.

Przykładowy pełny start paired GAN na zdegradowanym Hyper-Kvasir (najpierw
wspólny cache, potem trening):

```powershell
python -m endo_pipeline preprocess-artifacts --config endo_pipeline/configs/preprocessing/hyperkvasir_artifacts.yaml
python -m endo_pipeline train --config endo_pipeline/configs/experiments/gan_synthetic_paired.yaml
```

Detektor jest heurystyczny i celowo działa tylko w dolnych narożnikach.
Raport z ewaluacji pokazuje, ile nakładek rozpoznał w wylosowanej próbce;
przed długim treningiem warto obejrzeć zapisane obrazy i sprawdzić zarówno
fałszywe detekcje, jak i pominięte prostokąty.

Wspólne prawdopodobieństwa degradacji są zapisane w jednym pliku:
`endo_pipeline/configs/degradation_defaults.yaml`. Wszystkie konfiguracje
eksperymentów dziedziczą go przez `extends: ../degradation_defaults.yaml`.
Loader wykonuje głębokie scalanie konfiguracji, więc eksperyment może
nadpisać tylko wybraną wartość, np.:

```yaml
extends: ../degradation_defaults.yaml

data:
  target:
    degradation:
      probabilities:
        noise: 0.8
```

Degradacja ma trzy praktyczne tryby: `augment` modyfikuje obraz przy odczycie,
`paired` tworzy parę `degraded -> clean`, a `off` ją wyłącza. `synthetic_only`
jest aliasem wariantu augmentacyjnego przeznaczonym do eksperymentów, w których
chcemy jawnie zaznaczyć, że obraz wejściowy pochodzi z degradacji syntetycznej.
Każdy z trybów można ustawić niezależnie dla `source` i `target`.

`degradation.probability` określa globalną szansę uruchomienia pipeline'u dla
danego obrazu. Dodatkowe `degradation.probabilities` określa niezależne szanse
poszczególnych operacji. Flagi `fisheye`, `capsule_fov`, `blur`, `noise`,
`color_cast` i `downsample` nadal włączają lub wyłączają dane operacje. Brak
wpisu w mapie `probabilities` oznacza szansę `0.5`.

Przykład zawartości pliku bazowego: pipeline uruchomi się dla każdego obrazu,
ale blur wystąpi średnio w 60% przypadków, a downsampling w 30%. Decyzje są
losowane osobno dla każdego obrazu i każdej operacji, więc nie trzeba nakładać
wszystkich degradacji naraz:

```yaml
# endo_pipeline/configs/degradation_defaults.yaml
data:
  source:
    degradation:
      probabilities:
        fisheye: 0.35
        capsule_fov: 0.25
        blur: 0.60
        noise: 0.50
        color_cast: 0.40
        downsample: 0.30
  target:
    degradation:
      probabilities:
        fisheye: 0.35
        capsule_fov: 0.25
        blur: 0.60
        noise: 0.50
        color_cast: 0.40
        downsample: 0.30
```

Nie ma parametru `steps_per_epoch`: w trybie unpaired epoka ma długość
większego loadera, a mniejszy jest cyklicznie restartowany. `drop_last` jest
domyślnie wyłączone, więc ostatni niepełny batch również należy do epoki.

## Eksperymenty

Poniższe konfiguracje są pełnymi eksperymentami. Nie mają ustawionego
`max_images`, więc korzystają ze wszystkich obrazów znalezionych w domenach.
Domyślny podział danych to 80% train, 10% validation i 10% test.

Wszystkie komendy uruchamiaj z katalogu głównego repozytorium. Przed
treningiem ustaw ścieżkę do nowego pakietu:

```powershell
$env:PYTHONPATH="endo_pipeline\src"
```

Każdy trening zapisuje `config.yaml`, statystyki danych, próbki PNG oraz
`checkpoints/latest.pt` w `endo_pipeline/runs/endo_pipeline/<nazwa_eksperymentu>/`.
Ścieżka do konkretnego katalogu eksperymentu jest wypisywana po zakończeniu
treningu.

### GAN unpaired — Capsule do Hyper-Kvasir

Konfiguracja: `endo_pipeline/configs/experiments/gan.yaml`.

Model otrzymuje niezależnie wylosowany obraz Capsule i obraz Hyper-Kvasir.
Nie istnieją pary odpowiadających sobie obrazów. Generator tłumaczy source do
stylu targetu, a PatchGAN sprawdza lokalny realizm wyniku. Straty dodatkowe
pilnują krawędzi, koloru, identity mappingu dla targetu oraz ograniczenia
artefaktów.

W tej konfiguracji nie ma syntetycznej degradacji. Jest to podstawowy
eksperyment translacji unpaired.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\gan.yaml
```

Ewaluacja po podstawieniu ścieżki wypisanej przez trening:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\gan_baseline\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\gan `
  --samples-per-class 8
```

### GAN paired z syntetyczną degradacją

Konfiguracja: `endo_pipeline/configs/experiments/gan_synthetic_paired.yaml`.

Trening korzysta z Hyper-Kvasir. Z jednego czystego obrazu tworzony jest
syntetycznie zdegradowany input, a oryginał pozostaje targetem:

```text
degraded Hyper-Kvasir -> generator -> clean Hyper-Kvasir
```

Włączone mogą być fisheye, pole widzenia Capsule, blur, szum, zmiana koloru i
downsampling. Jest to eksperyment paired/restoration, a nie bezpośrednia
translacja Capsule do domeny klasycznej. Katalog source nie jest używany przez
trening w tym trybie.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\gan_synthetic_paired.yaml
```

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\gan_synthetic_paired\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\gan_synthetic_paired `
  --samples-per-class 8
```

### CUT

CUT jest modelem unpaired korzystającym z adversarial loss oraz PatchNCE.
PatchNCE porównuje lokalne cechy source i obrazu wygenerowanego, dzięki czemu
model ma zachowywać strukturę anatomiczną podczas zmiany stylu.

W repozytorium nie ma jeszcze osobnego pliku `cut.yaml`. CUT można uruchomić
na konfiguracji FastCUT, zmieniając nazwę modelu w pamięci:

```powershell
python -c "from pathlib import Path; from endo_pipeline.config import load_config; from endo_pipeline.training import GANTrainer; c=load_config(Path('endo_pipeline/configs/experiments/fastcut_synthetic.yaml')); c.model.name='cut'; GANTrainer(c).train()"
```

Ta komenda używa Capsule i Hyper-Kvasir oraz syntetycznej degradacji source.
Aby CUT różnił się od FastCUT także dodatkową stratą identity, należy ustawić
`nce_idt_weight: 1.0` w konfiguracji.

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\fastcut_synthetic\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\cut `
  --samples-per-class 8
```

### FastCUT z syntetyczną degradacją Capsule

Konfiguracja: `endo_pipeline/configs/experiments/fastcut_synthetic.yaml`.

FastCUT korzysta z Capsule jako source i Hyper-Kvasir jako target. Dane są
unpaired. Source jest syntetycznie degradowany z prawdopodobieństwem 25%, a
target pozostaje czysty. Model używa PatchGAN oraz PatchNCE, ale nie używa
dodatkowej straty identity NCE. Architektura generatora jest wspólna z CUT;
różnica wynika z konfiguracji strat.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\fastcut_synthetic.yaml
```

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\fastcut_synthetic\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\fastcut `
  --samples-per-class 8
```

### FastCUT unpaired bez syntetycznej degradacji

Konfiguracja: `endo_pipeline/configs/experiments/fastcut_unpaired.yaml`.

To podstawowy wariant translacji Capsule → Hyper-Kvasir bez syntetycznej
degradacji: oba zbiory są używane jako niezależne, niepowiązane domeny, a
`degradation.enabled` jest wyłączone zarówno dla source, jak i target. Offline
może być nadal używane usuwanie/ignorowanie prostokątnych artefaktów
Hyper-Kvasir — nie jest ono syntetyczną degradacją obrazu.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\fastcut_unpaired.yaml
```

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\fastcut_unpaired\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\fastcut_unpaired `
  --samples-per-class 8
```

### FastCUT paired restoration Hyper-Kvasir

Konfiguracja: `endo_pipeline/configs/experiments/fastcut_hyperkvasir_restoration.yaml`.

Jest to paired wariant FastCUT. Model nie tłumaczy Capsule do Hyper-Kvasir,
tylko odtwarza czysty obraz Hyper-Kvasir z jego syntetycznie zdegradowanej
wersji. Trening korzysta z PatchNCE, adversarial loss oraz dodatkowej straty
rekonstrukcji L1 między wynikiem a czystym targetem.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\fastcut_hyperkvasir_restoration.yaml
```

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\fastcut_hyperkvasir_restoration\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\fastcut_hyperkvasir_restoration `
  --samples-per-class 8
```

### Diffusion target-only

Konfiguracja: `endo_pipeline/configs/experiments/diffusion_target.yaml`.

Podczas treningu model widzi wyłącznie czyste obrazy Hyper-Kvasir. Capsule nie
bierze udziału w funkcji straty. Denoiser uczy się przewidywać szum dodany do
obrazów targetu. Podczas inferencji obraz Capsule może być użyty jako punkt
startowy SDEdit/DDIM, ale model nie uczył się bezpośrednich par Capsule–target.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\diffusion_target.yaml
```

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\diffusion_target\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\diffusion_target `
  --samples-per-class 8
```

### Diffusion restoration

Konfiguracja: `endo_pipeline/configs/experiments/diffusion_restoration.yaml`.

Model uczy się na parach tworzonych z Hyper-Kvasir:

```text
syntetycznie zdegradowany Hyper-Kvasir -> czysty Hyper-Kvasir
```

Oprócz zaszumionego obrazu dostaje condition zawierający RGB, krawędzie i
maskę pola widzenia. Capsule nie jest używany podczas treningu. Jest to model
restauracji, a nie model bezpośredniej translacji dwóch rzeczywistych domen.

Trening:

```powershell
python -m endo_pipeline train `
  --config endo_pipeline\configs\experiments\diffusion_restoration.yaml
```

Ewaluacja:

```powershell
$CHECKPOINT="endo_pipeline\runs\endo_pipeline\diffusion_restoration\<timestamp>\checkpoints\latest.pt"
python -m endo_pipeline evaluate `
  --checkpoint $CHECKPOINT `
  --output-dir endo_pipeline\runs\eval\diffusion_restoration `
  --samples-per-class 8
```

Raport ewaluacyjny zawiera między innymi `edge_consistency` i `input_l1`.
Dla eksperymentów unpaired nie są to metryki jakości translacji względem
prawdziwego targetu, ponieważ nie istnieje obraz referencyjny sparowany z
source. Służą głównie do kontroli zachowania struktury i działania pipeline'u.

## Rozszerzanie

Nowy standardowy dataset wymaga wyłącznie wpisu YAML. Nietypowy format można
obsłużyć przez nowy adapter w `endo_pipeline.data`. Nowy model rejestruje się
w `endo_pipeline.models.registry` i dodaje odpowiedni trainer lub krok modelu.
