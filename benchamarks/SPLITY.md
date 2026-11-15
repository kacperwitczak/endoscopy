# Podział danych do benchmarków endoskopii

Potrzebujemy **sześciu rozłącznych zbiorów pacjentów lub badań**. Jeden globalny manifest obsługuje kapsułkę i endoskopię klasyczną, segmentację polipów i klasyfikację anatomii oraz oba kierunki transferu. Najpierw przypisujemy grupę do splitu, potem wybieramy z niej klatki do konkretnego zadania.

| Split w CSV | Badania bez adnotacji | Badania z adnotacjami | Zastosowanie |
|---|---:|---:|---|
| `translator_train` | 95% | 0% | Uczenie translatora na niesparowanych obrazach obu domen. Stąd również pochodzą obrazy referencyjne dla metod statystycznych. |
| `translator_posttrain` | 0% | 10% | Nadzorowane dostrajanie translatora. Przekazujemy dostępne maski i klasy anatomiczne. |
| `translator_val` | 5% | 5% | Wybór checkpointu i parametrów translatora. Część oznaczona służy m.in. do sprawdzenia zachowania zmiany po post-treningu. |
| `expert_train` | 0% | 55% | Trening ekspertów. W benchmarku 1 służy do przygotowania eksperta jednodomenowego. W benchmarku 2 z tych pul powstają wszystkie trzy warianty treningu. |
| `expert_val` | 0% | 10% | Wybór checkpointu eksperta na oryginalnych obrazach domeny, dla której go uczymy. Tutaj można ustalić próg, jeśli protokół wymaga kalibracji. |
| `test` | 0% | 20% | Wspólny zamknięty test. Każdy kierunek i każdy wariant danej procedury korzystają z tych samych klatek wybranego zadania w danej domenie. |

**Każda kolumna procentowa sumuje się do 100%.** Liczymy osobno w każdej domenie, po niezależnych grupach. Przykładowo 1000 nieoznaczonych i 100 oznaczonych grup w jednej domenie daje kolejno **950, 10, 55, 55, 10 i 20** grup w sześciu splitach. Wśród 55 grup walidacyjnych translatora jest 50 bez adnotacji i 5 z adnotacjami. Badanie z choć jedną użyteczną maską lub etykietą anatomiczną zaliczamy do puli oznaczonej. Pozostałe klatki tego badania dziedziczą jego split. Nie trzeba ich wszystkich oznaczać.

### Jednostka podziału

- Użyj pseudonimowego identyfikatora pacjenta jako `group_id`, jeśli jest dostępny. Wszystkie jego badania i obie modalności mają wtedy jeden przydział. Gdy znane jest wyłącznie badanie lub nagranie, użyj jego identyfikatora jako grupy i odnotuj tę granicę identyfikacji. Z pojedynczego losowego identyfikatora obrazu nie można wywnioskować niezależności pacjentów.
- Przed przydziałem połącz wydania pochodne z materiałem źródłowym, duplikaty i bliskie kopie; obejmuje to również sąsiadujące klatki, warianty po eksporcie i kadrowaniu. Klatka z dodatkową maską dostaje jedną pozycję z maską. W razie potrzeby połącz odpowiadające sobie grupy przed nadaniem ostatecznego `group_id`. Prefiksy placówki lub kolekcji pozwalają rozróżnić lokalne numery z różnych źródeł.
- Pilnuj pokrycia **osobno dla domeny, zadania, klasy i ośrodka**. Dla segmentacji policz grupy z polipami oraz grupy z potwierdzonymi klatkami bez polipa. Dla anatomii policz grupy z każdą wybraną klasą. Gdy klasa jest rzadka, pierwszeństwo mają niezależne przypadki w treningu, walidacji i teście. Procenty są wartościami orientacyjnymi. Jedna grupa nigdy nie trafia do dwóch ról.
- Benchmark 1 z ekspertem klasycznym korzysta z kapsułkowego `test` i klasycznego `test` jako kontroli rodzimej. W stronę przeciwną role domen zamieniają się. Benchmark 2 korzysta z tego samego `test` docelowej domeny we wszystkich trzech wariantach. Oryginał i translacja wskazują zawsze tę samą adnotację. Przed obejrzeniem wyników testowych zamrażamy metody, hiperparametry, próg i manifest.

### Plik do przekazania

Jeden CSV w UTF-8. Jeden wiersz oznacza jedną oryginalną klatkę. Nagłówek:

```csv
sample_id,group_id,study_id,dataset,domain,image,mask,anatomy,split
```

`sample_id`, `group_id` i `study_id` są globalnie jednoznacznymi identyfikatorami swoich jednostek. `domain` przyjmuje `capsule` lub `classic`. Ścieżki są absolutne lub względne wobec pliku CSV. Pierwszy wariant anatomii używa klas `stomach` i `colon`. Puste pole oznacza brak adnotacji danego typu. Dla potwierdzonego braku polipa dostarcz jawną, pustą maskę binarną w geometrii oryginału. Dla oznaczonej zmiany dostarcz maskę 0/1 lub 0/255. Jeden wiersz może zawierać obie adnotacje.

Możesz przekazać od razu zatwierdzony przydział w kolumnie `split` lub inwentarz bez tej kolumny do polecenia `split`. Po zatwierdzeniu wersjonujemy manifest. Nowe dane dopisujemy z poszanowaniem dotychczasowego przypisania grup. Zewnętrzny test z osobnego ośrodka można wydzielić później jako dodatkową kohortę.
