# Manifesty benchmarków

Wspólne manifesty dla wszystkich architektur, translatorów i seedów trzymamy tutaj.
Obrazy pozostają w katalogach źródłowych zbiorów; CSV wskazuje ich ścieżki.

Pilot kapsułkowy używa następujących plików, tworzonych po inwentaryzacji danych:

- `pilot_capsule_inventory.csv` — oryginalne klatki przed przydziałem ról.
- `pilot_capsule_splits.csv` — zatwierdzony podział po pacjencie/badaniu/nagraniu.
- `pilot_capsule_audit.json` — liczebności klas i grup, deduplikacja, mapowanie
  oryginalnych etykiet i SHA-256 zatwierdzonego manifestu.

Nie tworzymy osobnych splitów dla architektur ani translatorów. Translacja dziedziczy
etykietę, `sample_id` i grupę oryginału. Manifest zawiera oryginalne klatki, a
`translated_mix` tłumaczy wyłącznie klasyczny `expert_train`.

Format i zasady przydziału: [SPLITY.md](../SPLITY.md).
Przed treningiem: `python -m benchamarks check benchamarks/data/pilot_capsule_splits.csv --files`.
