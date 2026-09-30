# Architektura `endo_pipeline`

`endo_pipeline` jest nową implementacją obok pakietów legacy. Główne elementy
to:

- `data` — datasety, split, transformatory, warunki i degradacja;
- `models` — GAN, CUT/FastCUT i diffusion denoisers;
- `losses` — niezależne, testowalne funkcje strat;
- `training` — wspólny cykl epoch, AMP, checkpoint i logowanie;
- `evaluation` i `inference` — jednolity dostęp do wyników.

Modele nie zakładają nazw `capsule` ani `hyperkvasir`. Są konfigurowane jako
source i target, dzięki czemu nowy dataset standardowego typu wymaga zmiany
YAML, a dataset o nietypowym formacie może dostać własny adapter.
