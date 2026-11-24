# Zestawienia benchmarku kapsułkowego

Tutaj trzymamy opracowane raporty, tabele i wykresy porównujące architektury.
Surowe metryki, checkpointy i historie walidacji znajdują się w `../outputs/`.

W tabeli każdy wiersz identyfikuje architekturę, inicjalizację, metodę translacji,
wariant treningu, seed i SHA-256 manifestu oraz wskazuje źródłowy `results.json`.
Raportujemy macro-F1, accuracy, czułości obu klas i sparowane różnice z bootstrapem
po grupach. Główny efekt: `translated_mix − raw_mix` w obrębie tej samej architektury.

`native` i `raw_mix` są wspólnymi punktami odniesienia dla translatorów danej
architektury. Obecny runner powtarza je w każdym uruchomieniu; przed połączeniem
raportów sprawdzamy zgodność konfiguracji i wyników. Nie liczymy tych powtórzeń
jako dodatkowych seedów. Lista architektur i metod jest zamrażana przed oceną testu.
