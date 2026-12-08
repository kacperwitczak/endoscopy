# Pilot segmentacji czerwonych zmian

Test dotyczy prawdziwych klatek kapsułkowych INESC TEC Set 1. FCN z ResNet-50
startuje od losowych wag. A używa kapsułki, B dodaje oryginalny ERS, a C
dodaje te same klatki ERS po translacji CycleDiff D. B i C losują grupy
i klatki w proporcji 1:1 między domenami. Weryfikujemy skróty kolejności
identyfikatorów w batchach dla B i C. Wyboru modeli dokonuje Dice na
oryginalnej walidacji kapsułkowej. Obowiązuje wspólny próg 0,5.

## Dane i split

Poniższe polecenia uruchom z katalogu głównego repozytorium i ze środowiska
zależności benchmarku oraz CycleDiff. Ścieżki wejściowe możesz podmienić.
Katalogi etapów przygotowania, kontroli i treningu mają unikalne nazwy.

```bash
py=SRC2/.venv/bin/python
out=benchamarks/training_transfer/outputs/red_lesion
data=/home/macierz/s193066/data
mkdir -p "$out/source"
curl --fail --location --output "$out/source/inesc.zip" \
  https://rdm.inesctec.pt/dataset/4b80534a-a8f7-472e-8ff7-f35d046c0f62/resource/e060aa66-fc99-4bf0-be59-92355d7ef73e/download/dataset.zip
unzip -n "$out/source/inesc.zip" 'Set 1/*' -d "$out/source"
"$py" -m benchamarks.training_transfer.red_lesion prepare \
  --ers "$data/ers_red_lesion_pilot" --henry "$data/henrys_data" \
  --inesc "$out/source/Set 1" --output "$out/prepared" \
  --exposure SRC2/data/splits/reconstruction.json \
  --decoder-checkpoint SRC2/outputs/checkpoints/gastronet_rae_decoder_mixed_overnight/best.pt \
  --decoder-selection SRC2/data/protocol/reconstruction_diverse_train.json
```

Hasło do ZIP podaje [karta INESC TEC](https://rdm.inesctec.pt/dataset/nis-2018-003).
`prepare` odtwarza ścieżki do dodatnich i pustych masek, sprawdza zgodność
oryginalnych zdjęć z eksportem Henry’ego, normalizuje maski i testuje pliki
walidatorem benchmarku. Identyczne klatki z tym samym obrysem liczymy raz.
Przy różnych maskach tej samej klasy odrzucamy cały konflikt. Przy dwóch
klasach na tej samej klatce zachowujemy oba identyfikatory źródłowe i
pokazujemy osobne obrysy. Wspólna maska jest sumą obu. Jeśli tylko jedna
adnotacja kwalifikuje się semantycznie, pomiń tę klatkę w bieżącym pilocie.

Kapsułka używa grup przybliżonych z eksportu kolegi. Algorytm równoważy
dodatnie i ujemne klatki, w tym w bloku `png320`, przy stałym ziarnie i
pełnych grupach w jednym splicie. `audit.json` zapisuje też wynik porównania
testu z obrazami z dostępnych splitów translatora. Można wskazać więcej
plików `--exposure`, np. split dekodera, jeśli jest dostępny. Wynik audytu
zależy od kompletności list treningu i walidacji. Listę wejściową dekodera
odtwarzamy z pliku selekcji i sprawdzamy jej skrót z checkpointem. Pacjent
i nagranie pozostają niepotwierdzone dla grup INESC.

## Translacja i decyzje o maskach

Najpierw obejrzyj `prepared/source_masks.png`. W krótkim przebiegu użyj
`shortlist` z wybranymi ID. W pełnym przebiegu ustaw zmienną `manifest` na
`"$out/prepared/candidates.csv"` i użyj świeżego katalogu cache.

```bash
"$py" -m benchamarks.training_transfer.red_lesion shortlist \
  --manifest "$out/prepared/candidates.csv" --output "$out/smoke_candidates.csv" \
  --donor ers:0680_samples_000002 --donor ers:0811_samples_000001 \
  --donor ers:0858_samples_000008 --donor ers:0559_samples_000003
manifest="$out/smoke_candidates.csv"
cache="$out/smoke_cache"
runtime="$PWD/benchamarks/training_transfer/outputs/runtime/cyclediff_D/SRC2"
checkpoint=SRC2/outputs/cyclediff/cyclediff_image_signal_D_20261027T113458146818Z/checkpoints/best.pt
PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}" "$py" \
  -m benchamarks.training_transfer.cache_cyclediff --manifest "$manifest" \
  --checkpoint "$checkpoint" --output "$cache" --device cuda:0
"$py" -m benchamarks.training_transfer.red_lesion review --manifest "$manifest" \
  --cache "$cache/mapping.json" --output "$out/smoke_review"
```

Użyj tego samego przypiętego runtime co w pilocie anatomii, rewizja
`572a0f2` SRC2. Na maszynie bez CUDA krótki cache można wygenerować z
`--device cpu --threads 8`. Używamy 100 kroków zapisanych w checkpointcie.
Pełny cache na A100 można liczyć z `--inference-batch-size 16`.
Rozmiar partii jest zapisywany w kontrakcie cache.

W `decisions.csv` zatwierdź lub wyklucz każdą próbkę, wpisując `include`
albo `exclude` i uzasadnienie w `reason`. Sprawdź zgodność rodzaju i
zakresu adnotacji z INESC, a w `panels/` położenie oraz widoczność zmiany
po translacji. Skrypt odtwarza translację w oryginalnych współrzędnych.
Gdy część maski wypada poza pole po kadrowaniu albo znika podczas skalowania,
próbka jest automatycznie wykluczana. `finalize` sprawdza skróty
przejrzanych translacji i buduje jedną listę klatek dla B i C.

```bash
"$py" -m benchamarks.training_transfer.red_lesion finalize --manifest "$manifest" \
  --cache "$cache/mapping.json" --decisions "$out/smoke_review/decisions.csv" \
  --output "$out/smoke_final.csv"
"$py" -m benchamarks.training_transfer.red_lesion run --manifest "$out/smoke_final.csv" \
  --cache "$cache/mapping.json" --output "$out/smoke_runs" --smoke --device cpu
```

`--smoke` wykonuje po dwie aktualizacje przy pierwszym ziarnie. Wybiera
osobne grupy weryfikacyjne z walidacji. Zablokowany test służy wyłącznie
do pełnego przebiegu. Dla zatwierdzonego pełnego manifestu wywołaj `run`
bez `--smoke`, z jego cache i nowym katalogiem wyjścia. Domyślne ziarna
to 42, 43 i 44. Premię C względem B odczytaj z `abc.csv` jako `C-B`.
Dice liczymy na dodatnich klatkach, z równą wagą grup. Raport zawiera
sparowany bootstrap grup, odsetek klatek z fałszywym alarmem liczony na
negatywach oraz jego wersję z równą wagą grup. Pliki `seed_*/capsule_*.json`
zawierają metryki per obraz.

## Pełny przebieg na trzech ziarnach

```bash
manifest="$out/prepared/candidates.csv"
cache="$out/full_cache_batched"
PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}" "$py" \
  -m benchamarks.training_transfer.cache_cyclediff --manifest "$manifest" \
  --checkpoint "$checkpoint" --output "$cache" --device cuda:0 --inference-batch-size 16
"$py" -m benchamarks.training_transfer.red_lesion review --manifest "$manifest" \
  --cache "$cache/mapping.json" --output "$out/full_review"
# Zapisz decyzje po przeglądzie w "$out/full_review/reviewed.csv".
"$py" -m benchamarks.training_transfer.red_lesion finalize --manifest "$manifest" \
  --cache "$cache/mapping.json" --decisions "$out/full_review/reviewed.csv" \
  --output "$out/full_final.csv"
"$py" -m benchamarks.training_transfer.red_lesion run --manifest "$out/full_final.csv" \
  --cache "$cache/mapping.json" --output "$out/full_runs" --device cuda:0 --threads 6
```

W zrealizowanym pilocie po kontroli geometrii wybieraliśmy reprezentatywne
klatki według powierzchni maski i badania, z dodatkowym przeglądem małych
zmian naczyniowych. Włączaliśmy najwyżej jedną klatkę z badania ERS. W
`reviewed.csv` osobno zapisaliśmy wykluczenia z powodu geometrii,
adnotacji i widoczności zmiany oraz przypadki spoza kohorty przeglądu.
Taki dobór definiuje pytanie o transfer dla zmian z zachowaną adnotacją.
