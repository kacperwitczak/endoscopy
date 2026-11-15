# Pilot benchmarku 2 — klasyfikacja anatomii na rzeczywistych obrazach kapsułkowych

**Zadanie dla modelu wykonawczego.** Pracuj na serwerze z obrazami. Przygotuj jeden manifest, wytrenuj klasyfikatory i porównaj ich wyniki na jednym zamkniętym teście kapsułkowym. Użyj modułu `benchamarks.training_transfer`. Zmierz, o ile zmienia się macro-F1 na kapsułce, gdy te same klasyczne obrazy treningowe zastępujesz ich wersjami przetłumaczonymi przez nasze modele.

## 1. Wybierz obrazy dwóch okolic anatomicznych

| Wartość `anatomy` w CSV | Kvasir-Capsule (`capsule`) | HyperKvasir (`classic`) | Kvasir v2, jeśli używasz tego wydania |
|---|---|---|---|
| `pyloric_region` | `Pylorus` | `pylorus` | `normal-pylorus` |
| `ileocecal_region` | `Ileo-cecal valve` / `Ileocecal valve` | `cecum` | `normal-cecum` |

Ekspert klasyfikuje klatki przedstawiające jedną z tych dwóch okolic. W drugiej klasie kapsułka pokazuje zastawkę krętniczo-kątniczą, a klasyczne obrazy przedstawiają kątnicę i mogą pokazywać np. ujście wyrostka. Rozdzielczość etykiety to **okolica anatomiczna**. W raporcie zachowaj oryginalne nazwy klas, żeby można było odtworzyć to mapowanie. Pozostałe etykiety zostaw poza treningiem eksperta. [Definicje HyperKvasir](https://www.nature.com/articles/s41597-020-00622-y) · [Kvasir-Capsule](https://pmc.ncbi.nlm.nih.gov/articles/PMC8160146/)

Zacznij od Kvasir-Capsule i HyperKvasir. Punkty kontrolne przed deduplikacją to 1 529 klatek odźwiernika z 32 nagrań i 4 189 klatek zastawki z 34 nagrań w obu oficjalnych plikach Kvasir-Capsule łącznie. Jedno nagranie może zawierać obie klasy. Lokalny `image-labels.csv` HyperKvasir ma 999 wpisów `pylorus` i 1 009 `cecum`. Policz faktycznie dostępne obrazy na serwerze. Przy połączeniu z Kvasir v2 dodaj wyłącznie potwierdzone nowe ujęcia i podaj ich liczbę. Zbiory masek polipów są zbędne w tym pilocie. [Oficjalne podziały Kvasir-Capsule](https://github.com/simula/kvasir-capsule/tree/master/official_splits)

## 2. Przygotuj i zamroź podział

1. Odszukaj obrazy, etykiety, metadane oraz używane wcześniej podziały translatorów. Powiąż kapsułkowe pliki z `video_id` i numerem klatki z metadanych lub oficjalnych CSV. Dopasuj po identyfikatorze nagrania i klatki również wtedy, gdy archiwum ma rozszerzenie PNG, a CSV podaje JPG. W HyperKvasir sprawdź kolumnę `Finding` i kategorię `anatomical-landmarks`. Ujednolić trzeba jedynie zapis nazw, np. wielkość liter i łączniki.
2. Stosuj istniejący globalny przydział grup, jeśli jest na serwerze. W przeciwnym razie przygotuj podział według [protokołu grup i ról](../SPLITY.md). Grupuj po pacjencie, a przy braku takiego identyfikatora po badaniu lub nagraniu. Duplikaty i bliskie kopie między wydaniami rozwiąż przed przydziałem. UUID pojedynczego zdjęcia HyperKvasir sam nie identyfikuje badania. Jeśli brakuje powiązań dla klasycznych zdjęć, można użyć nieprzypisanej kolekcji wyłącznie jako dawcy w `expert_train`, z jednym jawnym identyfikatorem zbiorczym dla nieznanego pochodzenia. Odnotuj ten poziom grupowania i sprawdź pochodzenie danych translatora.
3. Przygotuj `benchamarks/data/pilot_capsule_splits.csv` z nagłówkiem poniżej. Jeden wiersz odpowiada jednej oryginalnej klatce. Pole `mask` jest puste. W kapsułkowych `expert_train`, `expert_val` i `test` oraz klasycznym `expert_train` potrzebne są obie klasy. Obrazy przeznaczone dla translatorów zachowują osobne role. Jeśli używasz niewybranych klas do uczenia translatora, pozostaw im puste `anatomy`.

   ```csv
   sample_id,group_id,study_id,dataset,domain,image,mask,anatomy,split
   ```

4. Jeśli zaczynasz od nowego inwentarza, pierwszy przydział możesz wygenerować poleceniem `python -m benchamarks split benchamarks/data/pilot_capsule_inventory.csv benchamarks/data/pilot_capsule_splits.csv --seed 42`. Przy istniejącym podziale przejdź bezpośrednio do kontroli poniżej. Zapisz liczby klatek i grup według domeny, klasy i roli, liczbę odrzuconych kopii i SHA-256 manifestu. Przy brakującej klasie popraw przydział całych grup przed treningiem, zachowując przydziały wykorzystane już przez translatory. Ten sam manifest obowiązuje dla wszystkich metod i seedów.

   ```sh
   python -m benchamarks check benchamarks/data/pilot_capsule_splits.csv --files
   ```

## 3. Przygotuj translację klasyczna endoskopia → kapsułka

Na serwerze zinwentaryzuj nasze checkpointy i ich konfiguracje. Dla każdej dostępnej metody wybierz generator wytrenowany w kierunku `classic_to_capsule` albo odpowiednią gałąź modelu dwukierunkowego. Zapisz nazwę metody, kierunek, skrót wag i grupy użyte do treningu, dostrajania i wyboru checkpointu. Sprawdź ich rozłączność z kapsułkową walidacją i testem eksperta. Przy nieznanym pochodzeniu wag oznacz wynik jako `unverified_external`. Przy potwierdzonym przecieku przygotuj czysty checkpoint na grupach translatora.

- Dla CUT/FastCUT w formacie `endo_cut_translate` użyj istniejącego adaptera. Lokalny starszy trening CUT opisuje kierunek kapsułka → klasyczna. Samo przypisanie takich wag pod klucz `classic_to_capsule` nie odwraca działania generatora.
- Dla CycleDiff z `SRC2` istnieje ścieżka `ENDO_TO_CE`. Skorzystaj z właściwej konfiguracji, kodowania i dekodowania obrazów w [implementacji inferencji](../../SRC2/scripts/inference.py). Dla tej i innych metod o własnym formacie wag podłącz rzeczywistą inferencję przez `kind: plugin` według [kontraktu translatora](../shared/README.md). Model ładuj raz. Jeśli danej metodzie brakuje wag we właściwym kierunku, wykorzystaj zgodną metodę lub wytrenuj brakujący kierunek na wydzielonych danych. Dopasowanie koloru Lab może służyć jako dodatkowa kontrola.
- Przed treningiem sprawdź po kilka par oryginał–translacja z obu **treningowych** klas klasycznych. Sprawdź kierunek stylu, zachowanie kadru i widoczność anatomii. Ustal listę metod, checkpointy i parametry przed otwarciem testu. Translator jest zamrożony podczas treningu klasyfikatora.

## 4. Uruchom trzy warianty benchmarku

| Wariant | Batch 8 obrazów |
|---|---|
| `native` | 8 oryginalnych klatek kapsułkowych |
| `raw_mix` | 4 oryginalne kapsułkowe + 4 oryginalne klasyczne |
| `translated_mix` dla każdej metody | 4 oryginalne kapsułkowe + te same 4 klasyczne po translacji do kapsułki, z pierwotną etykietą |

Uruchom polecenia z głównego katalogu repozytorium. W środowisku serwera zainstaluj brakujące zależności z `benchamarks/requirements.txt`. Adapter starszego CUT/FastCUT korzysta również z pakietu projektu (`python -m pip install -e .`). Zapisz osobny YAML dla każdej metody obok [konfiguracji benchmarku 2](experiment.yaml). W przykładzie `pilot_cut.yaml` zastąp ścieżki wag i deklaracji grup rzeczywistymi ścieżkami względem YAML. Jeśli pochodzenie wag jest nieznane, pomiń opcjonalne `fit_groups` i odnotuj ograniczenie w raporcie. Dla innego adaptera zmień sekcję `translator`.

```yaml
manifest: ../data/pilot_capsule_splits.csv
task: anatomy
classes: [pyloric_region, ileocecal_region]
targets: [capsule]
seeds: [42, 43, 44]
device: auto
image_size: 224
bootstrap_repeats: 1000
translator:
  kind: cut
  checkpoints:
    classic_to_capsule: ../weights/cut_endo_ce.pt
  fit_groups:
    classic_to_capsule: ../weights/cut_endo_ce.groups.json
training:
  batch_size: 8
  epochs: 10
  steps_per_epoch: 100
  lr: 0.0003
```

```sh
python -m benchamarks.training_transfer benchamarks/training_transfer/pilot_cut.yaml --output benchamarks/training_transfer/outputs/pilot_cut
```

Użyj obecnego ResNet-50 z losową inicjalizacją, cross-entropy i AdamW. Każdy wariant startuje od tej samej inicjalizacji dla danego seeda i wykonuje 1 000 aktualizacji. W obu mieszankach zachowaj tę samą kolejność losowań klatek źródłowych i kapsułkowych. Przy translatorze stochastycznym użyj osobnego generatora losowości. Każdy wariant wybiera swój checkpoint według macro-F1 na tym samym oryginalnym `capsule/expert_val`. Polecenie wykonuje komplet trzech treningów dla każdego seeda. Przy wielu metodach kontroluj zgodność powtarzanych `native` i `raw_mix` i w zestawieniu traktuj je jako wspólne punkty odniesienia.

## 5. Przekaż wynik

Oceń wszystkie warianty na identycznych, oryginalnych klatkach `capsule/test`. Podaj tabelę per seed oraz średnią po seedach dla macro-F1, accuracy i czułości obu klas. Benchmark nadaje równą wagę grupom. Głównym wynikiem jest **`translated_mix − raw_mix` w macro-F1** dla każdej metody. Podaj też `raw_mix − native` i `translated_mix − native` oraz sparowane 95% przedziały bootstrapowe po grupach liczone przez runner dla każdego seeda. Przy interpretacji `raw_mix − native` uwzględnij, że przy stałym budżecie połowę przykładów kapsułkowych w batchu zastąpiono klasycznymi.

Dołącz mapowanie etykiet i liczebności, ścieżkę i skrót manifestu, konfiguracje, identyfikatory translatorów, ścieżki do `results.json` i najlepszych checkpointów. Wskaż, czy obserwowany efekt powtarza się między seedami i której klasy dotyczy. Jeśli na serwerze brakuje danych lub wag, podaj dokładną brakującą kolekcję lub kierunek, wykonane warianty i wyniki faktycznie uzyskane.
