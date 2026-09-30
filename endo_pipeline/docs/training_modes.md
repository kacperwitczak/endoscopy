# Tryby treningu

## GAN, CUT i FastCUT

Trening używa dwóch niezależnych loaderów. Source dostarcza obrazy wejściowe,
a target obrazy domeny realistycznej. Epoka ma długość większego loadera;
mniejszy loader jest restartowany cyklicznie. To pozwala wykonywać pełne kroki
unpaired bez losowania targetu z replacement w pojedynczym datasetcie.

## Diffusion target-only

Denoiser uczy się wyłącznie przewidywać szum na czystych obrazach targetu.
Obrazy source są potrzebne dopiero w inferencji SDEdit-style.

## Diffusion restoration

Z jednego czystego obrazu budowana jest para `degraded -> clean`. Warunek może
zawierać RGB, edge i maskę pola widzenia. Ten sam mechanizm może być użyty dla
source albo target, ponieważ degradacja nie jest związana z nazwą datasetu.
