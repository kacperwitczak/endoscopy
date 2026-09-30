# Dane i degradacja

Każdy dataset domeny opisuje `root`, rozmiar obrazu, filtr klas oraz pipeline
degradacji. Obrazy są konwertowane do RGB i zakresu `[-1, 1]`.

Filtry `classes`, `exclude_classes`, `contains` i `min_bytes` są nakładane
wspólnie także na ścieżki zwrócone przez własny adapter datasetu. Dzięki temu
adapter odpowiada wyłącznie za znalezienie plików, a reguły eksperymentu
pozostają w YAML.

Domyślnie obrazy są deterministycznie dzielone na train/validation/test przez
`validation_fraction`, `test_fraction` i `seed`. Przy braku metadanych pacjenta
jest to split plikowy; dla datasetów z metadanymi można dodać adapter grupujący.

Degradacja może działać niezależnie dla source i target. Wspiera fisheye,
downsampling, blur, szum, color cast oraz maskę pola widzenia. W trybie paired
oryginał pozostaje czystym targetem, a transformacja jest stosowana tylko do
wejścia. W trybie augment jest stosowana przy odczycie obrazu; `off` ją
wyłącza. `synthetic_only` zachowuje się jak augment, ale pozwala jawnie
oznaczyć eksperyment korzystający wyłącznie z obrazu zdegradowanego
syntetycznie.
