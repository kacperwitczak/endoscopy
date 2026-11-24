# Wspólne dane, modele i metryki

Oba protokoły czytają ten sam zatwierdzony manifest i korzystają z tej samej definicji zadania. Ustawienia uruchomienia edytuj w pliku YAML wybranego benchmarku. Ścieżki w konfiguracji są względne wobec tego pliku albo absolutne. Ścieżki obrazów i masek w CSV są względne wobec manifestu albo absolutne.

### Dane i modele

Podział grup, znaczenie pól i proporcje opisuje [instrukcja dla zespołu danych](../SPLITY.md). Po wygenerowaniu manifestu sprawdź liczbę grup dla każdej klasy i roli. Komenda `check --files` odczytuje pliki, sprawdza duplikaty zdekodowanych obrazów oraz rozmiary masek i liczy grupy z klatkami dodatnimi i ujemnymi. Ponownie zakodowane ujęcia i sąsiadujące klatki wymagają identyfikacji na etapie przygotowania inwentarza.

`task: anatomy` używa architektury wybranej w `model.architecture` (obecnie `resnet50`), a `classes` ustala kolejność klas. `model.weights: IMAGENET1K_V2` inicjalizuje ResNet-50 wagami ImageNet i zastępuje jego warstwę wyjściową warstwą dla wybranych klas. Cały model jest trenowany. `model.weights: null` oznacza losową inicjalizację; brak sekcji `model` zachowuje wcześniejsze zachowanie (ResNet-50 od zera). Pilot kapsułkowy jawnie wybiera ImageNet. Architektura i inicjalizacja są zapisane w checkpointach i `results.json`; przy odczycie sprawdzamy ich zgodność. Odczyt wytrenowanego checkpointu nie pobiera ponownie wag ImageNet.

`task: segmentation` używa FCN z ResNet-50 i jednym logitem polipa, z losową inicjalizacją. Maski muszą być w geometrii oryginału. Domyślny próg segmentacji wynosi 0,5. Parametry treningu są punktem wyjścia do strojenia na walidacji.

### Translatory

`translator.kind` wybiera metodę. `identity` przepuszcza oryginał, `resize` skaluje go do `size` (domyślnie 256) i z powrotem. `lab` dopasowuje średnie i odchylenia CIE-Lab do obrazów referencyjnych z `translator_train` domeny oczekiwanego wyglądu. Każda klatka referencyjna ma równą wagę.

Adapter `cut`/`fastcut` wczytuje checkpointy w formacie `endo_cut_translate`. Wagi muszą odpowiadać deklarowanemu kierunkowi. Przykład dla wag przechowywanych w `benchamarks/weights/`:

```yaml
translator:
  kind: cut
  checkpoints:
    capsule_to_classic: ../weights/cut_ce_endo.pt
    classic_to_capsule: ../weights/cut_endo_ce.pt
  fit_groups:
    capsule_to_classic: ../weights/cut_ce_endo.groups.json
    classic_to_capsule: ../weights/cut_endo_ce.groups.json
```

Opcjonalny JSON `fit_groups` wymienia wykorzystane grupy w poszczególnych rolach, np. `{"translator_train":["site/p01"],"translator_posttrain":["site/p03"],"translator_val":["site/p07"]}`. Runner sprawdza tę deklarację względem manifestu. Przy zewnętrznych wagach bez deklaracji w raporcie pojawia się `unverified_external`.

Własny translator podłącz przez `kind: plugin` i `factory: pakiet.modul:funkcja`. Fabryka przyjmuje argumenty nazwane `source`, `destination`, `reference`, `device`, `config_dir` i `options`. Zwraca funkcję przetwarzającą RGB `[1,3,H,W]` w zakresie `[0,1]` z zachowaniem geometrii, urządzenia i znaczenia adnotacji. Przy metodach stochastycznych użyj generatora losowości odrębnego od treningu eksperta.

### Raportowanie

Każde uruchomienie zapisuje kopię konfiguracji, skrót SHA-256 manifestu, wyniki per klatka i końcowy `results.json`. Dla trenowanych ekspertów zapisuje także najlepszy checkpoint i historię walidacji.

Segmentacja raportuje Dice i IoU dla dodatnich klatek, precyzję, czułość, swoistość i odsetek ujemnych klatek z fałszywym alarmem. Najpierw uśredniamy po klatkach grupy, potem po grupach. Dla anatomii sumujemy macierze pomyłek znormalizowane licznością grup i wyliczamy macro-F1, accuracy oraz czułość każdej klasy. Każdy kierunek i seed ma własny wynik. Przedział 95% dla głównej różnicy estymujemy bootstrapem sparowanych grup. Przy jednej grupie lub niezdefiniowanej metryce odpowiednie pole ma wartość `null`.
