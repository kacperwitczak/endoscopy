# Adaptery translacji

Tutaj dodajemy cienkie adaptery do metod rozwijanych w innych częściach repozytorium.
Kod uczenia translatorów i ich konfiguracje pozostają przy tamtych projektach.
Istniejące adaptery CUT/FastCUT i Lab są w `benchamarks/shared/translators.py`.

Nowa metoda może udostępnić np. fabrykę
`benchamarks.training_transfer.adapters.cyclediff:build_translator`, podłączaną przez
`translator.kind: plugin`. Ten moduł jest przykładem przyszłej lokalizacji;
adapter CycleDiff nie został jeszcze zaimplementowany.

Fabryka ładuje zamrożony generator raz, obsługuje kierunek `classic_to_capsule`
i zwraca funkcję zgodną z [kontraktem](../../shared/README.md).
Dla stochastycznej inferencji używamy osobnego generatora losowości, aby translacja
nie zmieniała losowości treningu klasyfikatora. Geometria i etykieta obrazu pozostają zachowane.
