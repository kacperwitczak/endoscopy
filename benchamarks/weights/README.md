# Checkpointy translatorów

Wagi przechowywane poza repozytorium można wskazać bezpośrednio w YAML-u.
Jeśli kopiujemy je lokalnie, używamy struktury:

```text
weights/<method>/<checkpoint_id>/
    classic_to_capsule.pt
    classic_to_capsule.groups.json
    provenance.json
```

`groups.json` deklaruje grupy użyte do treningu, dostrajania i wyboru checkpointu
zgodnie z [kontraktem translatora](../shared/README.md). W `provenance.json` zapisujemy
pochodzenie, konfigurację, kierunek i SHA-256 wag. Nazwa pliku nie zmienia kierunku
generatora. Nie kopiujemy tutaj wag klasyfikatorów: pozostają w wynikach treningu.
