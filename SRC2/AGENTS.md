# Ustalony zakres projektu — 2026-10-07



Ten plik jest instrukcją dla agentów pracujących nad SRC2. Utrzymuj poniższe

ustalenia, dopóki użytkownik jawnie nie zmieni zakresu. Jego nowsze polecenia

mają pierwszeństwo. Nie przywracaj pierwotnego szerokiego planu badawczego

automatycznie — projekt został świadomie uproszczony.



## Zakres i organizacja



- Pracuj w SRC2. Kod i dane w pozostałej części repozytorium pozostaw bez zmian,

  chyba że użytkownik zleci ich zmianę.

- Zachowaj CycleGAN, CUT, FastCUT, RAE i GastroNet/DINOv2 oraz potrzebne im

  przygotowanie danych, straty, rekonstrukcję, inference i diagnostykę.

- Korzystaj z przypiętych oficjalnych implementacji w third_party. Rozszerzenia

  realizuj w lokalnych adapterach; zachowany kod autorów pozostaw bez zmian.

- Nie przywracaj DINOv3, PraNet, benchmarków modeli, FID/KID, ewaluatorów

  patologii/segmentacji, automatycznego ablation study ani grid search bez

  nowego polecenia użytkownika. Schrödinger Bridge nie należy

  do obecnej implementacji.

- Rozszerzenie autoryzowane 2026-10-13: niezależny CycleDiff-RAE do CE -> ENDO
  z dwiema dyfuzjami DiT, translatorami i dyskryminatorami w latentach GastroNet.
  Nie myl CycleDiff (2508.06625) z CycleDiffusion (2210.05559). Lokalna adaptacja
  używa przypiętych źródeł CycleDiff i RAE bez modyfikowania third_party.
  Config cyclediff_gastronet.yaml nie zmienia dotychczasowego treningu dekodera.
  Encoder/decoder pozostają zamrożone w pretrain/joint; decoder robustness jest
  osobnym, ręcznie uruchamianym treningiem L1+LPIPS i osobnym eksportem.
  Latenty 768x16x16 zachowują kontrakt wyuczonego dekodera. Nie obcinaj ich
  do [-1,1], nie stosuj statystyk ImageNet ani osobnej normalizacji domen.
  Jednorazowy cache zawiera cztery faktycznie zakodowane orientacje train,
  tylko oryginały validation/test. Trening cache nie generuje. Splity i wybór
  train pochodzą z rekonstrukcji, ENDO wyklucza dwie klasy dyed zgodnie z YAML.
  Zapis cache latentów jest sekwencyjny, bez mmap całego wyjścia: synchronizacja
  co 32 obrazy i build_progress.json po zapisie danych. Wznawiaj tylko zgodny
  kontrakt; stary cache bez postępu wymaga jawnego --recover-partial, skanu
  porcjami i sprawdzenia zakodowanych przykładów kontrolnych. Nie uznawaj
  pełnego rozmiaru pliku za dowód poprawnego ukończenia. Przygotowanie cache
  zwalnia niewykorzystywany dekoder z pamięci; nie zmienia jego zapisanych wag.
  Niesparowane obrazy CE i ENDO nie są celami wzajemnego L1/LPIPS.
  Jawne --phase joint --initialize <checkpoint> może przejąć wagi i EMA
  również z wcześniejszego pretrain (co najmniej jedna ukończona aktualizacja).
  To nowy eksperyment z nowymi optymalizatorami i harmonogramem; zapisz
  initialization.json z pochodzeniem i liczbą aktualizacji źródła. Sprawdzaj
  konfigurację, dane, foundation i środowisko; zmiana source_digest jest
  dozwolona tylko dla tej inicjalizacji, nie dla ścisłego --resume.
  Przy nowym --initialize dozwolone są też ustawienia podglądów i wyłączenie
  EMA (wtedy przejmij live weights, bez przywracania jej kopii). Decyzja
  2026-10-14: CycleDiff ema_decay: 0.0, sample_per_class: 2 ze stałej walidacji,
  bez globalnego limitu próbek; preferuj różne znane nagrania. Klasy z jednym
  obrazem pokaż raz, bez duplikowania ani pobierania przykładów z train/test.
  Zachowaj pełny przepływ gradientów z translacji do obu DiT-ów, izolację
  kroków dyskryminatorów oraz rzeczywiste accumulation. Loss struktury latentów
  zastępuje obrazowy VGG; przesunięty czas i poprawny Euler z delta-t są jawnymi
  adaptacjami, nie deklaracją bitowej zgodności z eksperymentem autorów.

- Zachowuj rozdzielenie danych, modeli, lossów, treningu, ewaluacji i narzędzi.

  Nie dodawaj duplikujących się klas, modułów zgodności ani wrapperów bez potrzeby.



## Konfiguracje i komendy



- Konfiguracje eksperymentów zapisuj wyłącznie w YAML. JSON może służyć do

  metadanych, manifestów i wyników; nie dodawaj obsługi konfiguracji JSON.

- Jeden edytowalny config na eksperyment. Nie twórz kolejnych wariantów pliku

  tylko z powodu zmiany batch size, seeda, liczby epok lub wagi lossu.

- Obecne konfiguracje w configs/experiments:

  cut.yaml, fastcut.yaml, cyclegan.yaml, fastcut_gastronet.yaml,

  gastronet_reconstruction.yaml, rae.yaml.

- Obecne publiczne komendy w scripts:

  train.py, inference.py, evaluate.py, prepare_data.py, setup.py, check.py,

  notebook.py. Rozszerzaj odpowiednią komendę zamiast mnożyć publiczne skrypty.

- Użytkownik uruchamia zwykłe `python scripts/...` w PowerShell z aktywnym

  venv. Nie dodawaj launcherów run.ps1 ani nie wymagaj runtime Codexa w jego

  komendach. Polecenia wykonuj z SRC2.



## Wyniki, wagi i dane



- Zachowaj osobne katalogi wyników z datą dla kolejnych uruchomień. Użytkownik

  chce porównywać runy, także uruchomione z tego samego edytowalnego YAML-a.

- Każdy run zapisuje kopię faktycznej konfiguracji, seed, metadane kodu,

  historię, metryki, sample i checkpointy odpowiednie do danego zadania.

- Nie nadpisuj ani nie aktualizuj historycznych kopii konfiguracji przy

  porządkowaniu bieżących configów.

- Wagi przechowuj w assets, nie w notebooks. GastroNet/DINOv2 znajduje się

  w assets/weights/dinov2.pth. Notebooki służą eksploracji.

- Zachowaj kontrolę hashy wag, danych i zgodności checkpointów. Nie wyłączaj

  kontroli wersji kodu przy resume, aby ominąć niezgodność starego runu.

- Chroń surowe dane i używane checkpointy. Usuwanie wyników wykonuj w zakresie

  zleconym przez użytkownika; nie traktuj prośby o refaktoryzację jako polecenia

  skasowania całej historii eksperymentów.

- Runtime metadane danych są w data/protocol. Nie odtwarzaj katalogu reports.

- Kopia kodu sprzed refaktoryzacji i zapisy prac porządkowych są w .archive.



- Eksperyment gastronet_reconstruction.yaml zaczyna NOWY trening od oficjalnych

  wag dekodera RAE, bez decoder_checkpoint. Poszerzona walidacja reconstruction.json

  obejmuje nagrania poprzedniego treningu; nie używaj starego dekodera jako czystej

  inicjalizacji tego eksperymentu. Oryginalne splity GAN pozostają niezależne.

- Trening rekonstrukcji używa wyłącznie streaming. Porzucony trener buforujący

  cały zbiór/latenty w RAM usunięto; nie przywracaj równoległego pipeline'u.

  Zachowany wcześniejszy DinoGenerator umożliwia odczyt historycznych modeli.

- Zbiór treningowy rekonstrukcji ogranicza trzy dominujące klasy CE przez

  jednorazowy manifest data/protocol/reconstruction_diverse_train.json.

  `prepare_data.py --action diversity --config configs/experiments/gastronet_reconstruction.yaml`

  tworzy wybór tylko raz i odmawia nadpisania istniejącego manifestu. Trening

  wyłącznie go wczytuje; brak manifestu ma być błędem, nie sygnałem do regeneracji.

  Limity, próg podobieństwa i ścieżka znajdują się w train_selection w YAML.

  Dobór opiera się na miniaturach RGB i odległości RMS wewnątrz nagrań, z równym

  dostępem nagrań do kolejnych rund wyboru. To proxy wyglądu, nie gwarancja

  różnorodności semantycznej; podobieństwo między różnymi nagraniami nie jest filtrowane.

  Nie dodawaj powtórzeń tych trzech klas w balanced_extra_fraction. Nie zmieniaj

  walidacji, testu, oryginalnego splitu GAN ani plików źródłowych.

- Wybór dekodera streaming opiera się na średniej validation RGB L1 z równą wagą

  CE i ENDO, z wagami EMA, jeśli EMA jest włączone. Rozróżniaj od metryk per obraz

  i macro po klasach. Klasy bez niezależnych grup walidacyjnych pozostają jawne.

- Optymalizacja dekodera zachowuje klucze i wartości oficjalnych wag: SDPA jest

  instalowane na instancjach attention w naszym adapterze, z oryginalnym fallbackiem

  dla masek głów i map attention. Nie modyfikuj plików third_party.

- CPU EMA kolejkuje transfery do buforów pinned RAM i synchronizuje stream przed

  odczytem na CPU; nadal aktualizuje średnią po każdej aktualizacji optymalizatora.

  Bufory robocze nie należą do checkpointu. Zachowaj kolejność i wzór EMA.

- Sample rekonstrukcji zapisuj z pełnego przebiegu walidacji, wybierając stałą

  galerię po ścieżkach; nie uruchamiaj drugiego przebiegu encodera/dekodera dla

  tej samej galerii. Zgodnie z decyzją użytkownika nie licz SHA256 przy każdym

  pobraniu obrazu w loaderze rekonstrukcji (trening i walidacja). Zachowaj hashe

  audytu, duplikatów pikseli i manifestów oraz kontrolę przypiętych wag.

  Jeżeli ewaluacja sprawdza obraz względem zapisanego mappingu inference,

  weryfikuj bajty dekodowane przez Pillow jednym odczytem pliku.

- `check.py --kind batch --config configs/experiments/gastronet_reconstruction.yaml`
  mierzy izolowany trening dekodera, osobno compute/data, optimizer i EMA.

  Używa tego samego samplera, schedulera i ważenia gradient accumulation co trener.
  Dwie pierwsze aktualizacje pomija w średniej czasu; warmup LR pozostaje zgodny z YAML.
  Nie obejmuje walidacji i nie eksportuje wytrenowanych wag.
- Podgląd rekonstrukcji w trakcie epoki sterowany jest przez sample_every_updates
  i sample_count: domyślnie 32 stałe obrazy walidacyjne co 100 aktualizacji.
  Używa EMA, jeśli włączone, eval/no_grad i zachowuje RNG oraz tryby modelu.
  Nie uruchamia pełnej walidacji ani LPIPS i nie wybiera checkpointów.
  initial_validation: preview zastępuje pełną walidację przy starcie tym małym
  podglądem, bez zapisu dużego checkpointu kroku zero. Pierwsza pełna walidacja
  ustanawia wynik best i zapisuje best.pt; nie porównuj metryk małego podglądu
  z metrykami całej walidacji. initial_validation: full zachowuje pełny baseline.


## Zachowana funkcjonalność



- Unpaired CE -> ENDO: wspólne splity, RGB preprocessing, augmentacje,

  DataLoader i kontrole danych. Zachowaj istniejące informacje o ograniczeniach

  identyfikatorów pacjentów/nagrań; nie deklaruj potwierdzonego braku leakage,

  jeśli metadane go nie pozwalają sprawdzić.

- CUT/FastCUT: opcjonalne edge, identity i feature loss. Feature loss wymaga

  jawnie podłączonego zamrożonego enkodera. CycleGAN zachowuje straty autorów.

- GastroNet/RAE: zamrożony enkoder DINOv2, trenowany dekoder ViTXL;

  rekonstrukcja może używać L1, SSIM, edge i LPIPS. Dekoder może być dalej

  trenowany w FastCUT. Gotowy RAE z enkoderem Meta pozostaje odrębnym,

  zamrożonym modelem rekonstrukcyjnym.

- Inference: obraz, katalog albo zapisany split; mapowanie wejście -> wynik.

- Prosta ocena content: SSIM, pixel L1, edge L1, opcjonalnie LPIPS;

  rekonstrukcja dodatkowo PSNR. Nie przedstawiaj tych metryk jako dowodu

  zachowania patologii. Biblioteczna metryka cech nie oznacza pełnego benchmarku.

- Zachowaj seedy, wznowienie, wykrywanie NaN/Inf i nieprawidłowych gradientów,

  rzadszą historię, stałe sample co epoki/kroki oraz checkpointy latest/best/epok.

- Wybór checkpointu GAN opiera się obecnie na validation edge L1, a dekodera

  rekonstrukcyjnego na validation RGB L1. Test nie służy wyborowi checkpointu.

- Zachowaj notebook GastroNet: reprezentacje pośrednie i finalne, PCA,

  podobieństwo patchy i galerie obrazów.



## Sposób pracy



- Rozszerzenie autoryzowane 2026-10-07: zamrożony evaluator segmentacji polipów

  SSL4GIE (HyperKvasir MoCo v3 -> Kvasir-SEG), bez treningu/dostrajania modeli

  klasyfikacji ani segmentacji. Komendy: setup.py --component segmentation oraz

  evaluate.py --task polyp --config configs/evaluation/polyp_segmentation.yaml.

  Zachowaj osobne obrazy CE/RAE/FastCUT, maski, prawdopodobieństwa i kontrole ENDO.

  Predykcje na klasach innych niż polipy są wyłącznie eksploracyjne; zgodność

  masek nie jest dokładnością względem GT. Nie dodawaj szerokiego benchmarku.



- Użytkownik nie czyta dokumentacji .md. Nie generuj kolejnych README,

  raportów ani planów Markdown. Ten AGENTS.md jest instrukcją dla agentów;

  dokumenty/licencje zachowanych zależności pozostają częścią ich dystrybucji.

- Wyjaśniaj zmiany krótko po polsku; dostępne opcje komend opisuj przez --help.

- Nie uruchamiaj pełnego treningu tylko w celu sprawdzenia refaktoryzacji.

  Dobieraj testy i krótkie próby do rzeczywiście zmienionego zachowania.

- Po refaktoryzacji z 2026-10-07 przeszło 71 testów oraz próby GPU CUT,

  FastCUT, CycleGAN, rekonstrukcji i integracji GastroNet/RAE. To historyczny

  wynik weryfikacji, a nie gwarancja dla późniejszych zmian.



- Od 2026-10-09 CUT, CycleGAN i oba FastCUT-y korzystają z pełnego splitu

  data/splits/splits.json i wspólnej, jednorazowej selekcji

  data/protocol/gan_diverse_train.json. FastCUT nie jest już domyślnie pilotem.

  Polityka limitów i różnorodności jest taka sama jak w rekonstrukcji, ale

  manifest jest osobny ze względu na niezależne splity. Walidacja i test

  pozostają oryginalne. Trening tylko wczytuje manifest, nie generuje go.

  W GAN limity dotyczą liczby unikalnych obrazów w puli; niezależne losowanie

  z powtórzeniami w obu domenach pozostaje zachowane.


- Korekta 2026-10-09: gastronet_reconstruction.yaml trenuje WYŁĄCZNIE dekoder
  z zamrożonym encoderem i stratami L1 + LPIPS. Nie ma sekcji adversarial w konfiguracji.
  Nie dodawaj treningu dyskryminatora ani późniejszej fazy GAN do tego eksperymentu.
  Osobne eksperymenty CUT/FastCUT/CycleGAN pozostają niezależne.
- Trener rekonstrukcji jest odizolowany: usunięto lokalną ścieżkę Stage1Adversarial.
  Usunięto również konfigurację i walidację tej opcji oraz pobieranie wag
  dyskryminatora w setupie dekodera. Optymalizator może obejmować wyłącznie parametry dekodera RAE.
  Enkoderem jest zamrożony GastroNet DINOv2; LPIPS pozostaje zamrożoną stratą.
- Profilowanie zwykłego treningu dekodera zapisuje performance.jsonl. Domyślnie
  mierzy trzy pierwsze aktualizacje jako warmup oraz co 50 aktualizacji.
  Synchronizacje CUDA występują tylko przy profilowanych aktualizacjach;
  wyniki etapów są pomiarem z wyłączonym overlapem, nie idealnym czasem zwykłego kroku.
  Osobno zapisuje koszty walidacji, podglądów i checkpointów. Rozróżniaj update,
  microbatch i liczbę obrazów. profiling.enabled: false wyłącza pomiary.
- Decyzja użytkownika 2026-10-09: gastronet_reconstruction.yaml zachowuje CAŁY
  obraz w treningu i walidacji. Używaj geometry: pad: proporcjonalny bicubic resize
  do pola 256 i czarne dopełnienie do kwadratu. Bez losowego/centralnego cropu,
  usuwania czarnych brzegów ani fractional crop. To świadoma adaptacja
  preprocessingu autorów RAE do pełnych kadrów endoskopowych. Encoder dostaje
  ten sam obraz 256 zmniejszony bicubic do 224 (align_corners=False, bez antialias).
  Siatka 16x16 i patch wyjściowy 16 dają rekonstrukcję 256 bez końcowego resize.
  Enkoder pozostaje GastroNet, trening pozostaje decoder-only L1 + LPIPS.
  Starsze modele i osobne GAN-y zachowują wcześniejsze jawne/defaultowe opcje.
- Rekonstrukcja używa losowego horizontal_flip z prawdopodobieństwem 0.5,
  oraz niezależnego augmentation.vertical_flip z prawdopodobieństwem 0.5,
  zastosowanego do całego gotowego kadru 256 w treningu (wejście i cel wspólne).
  Walidacja i test pozostają deterministyczne. Bez cropu i zmian koloru.
- preprocessed_cache wskazuje jednorazowy cache RGB uint8 images.npy + manifest
  pod data/cache. prepare_data.py --action preprocess --config <experiment.yaml>
  tworzy go lub weryfikuje i ponownie używa, nigdy nie nadpisuje zasobów.
  Trening nie generuje cache. Wczytuje obrazy przez mmap, bez dekodowania surowych
  plików, resize i hashy obrazów przy każdym fetchu. Flip pozostaje losowy online.
  Cache obejmuje wybraną pulę train oraz validation/test; nie zmienia splitów.
  Sprawdzaj zgodność preprocessingu, kodu, rekordów i nagłówka tablicy przy starcie.
  Losowy crop nie jest zgodny z tym cache. Raw dane, manifest selekcji i modele
  pozostają zachowane; przygotowanie cache nie oznacza treningu ani oceny na teście.
