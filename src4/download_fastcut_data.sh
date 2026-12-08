#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
data_dir="$PWD/src4/data/fastcut_clean"
download_dir="$data_dir/archives"
mkdir -p "$download_dir"

download() {
    local url="$1" destination="$2"
    if [[ ! -f "$destination" ]]; then
        curl --fail --location --retry 4 --continue-at - --output "$destination.part" "$url"
        mv "$destination.part" "$destination"
    fi
}

extract() {
    local archive="$1" destination="$2"
    mkdir -p "$destination"
    if [[ ! -f "$destination/.extracted" ]]; then
        unzip -oq "$archive" -d "$destination"
        touch "$destination/.extracted"
    fi
}

download 'https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-labeled-images.zip' "$download_dir/hyperkvasir.zip"
download 'https://datasets.simula.no/downloads/kvasir-capsule/kvasir-capsule-labeled-images.zip' "$download_dir/kvasir_capsule.zip"
cv_zip=${CV_ZIP:-"$download_dir/cv2024.zip"}
aiims_zip=${AIIMS_ZIP:-"$download_dir/aiims.zip"}
download 'https://ndownloader.figshare.com/files/48018562' "$cv_zip"
download 'https://ndownloader.figshare.com/files/50650962' "$aiims_zip"

extract "$download_dir/hyperkvasir.zip" "$data_dir/hyperkvasir"
extract "$download_dir/kvasir_capsule.zip" "$data_dir/kvasir_capsule"
extract "$cv_zip" "$data_dir/cv2024"
extract "$aiims_zip" "$data_dir/aiims"

hyper=$(find "$data_dir/hyperkvasir" -type d -name labeled-images -print -quit)
kvasir=$(find "$data_dir/kvasir_capsule" -type d \( -name labelled_images -o -name labeled_images \) -print -quit)
cv_train=$(find "$data_dir/cv2024" -type d -name training -print -quit)
if [[ -z "$hyper" || -z "$kvasir" || -z "$cv_train" || ! -d "$(dirname "$cv_train")/validation" ]]; then
    printf 'Could not locate dataset folders in %s\n' "$data_dir" >&2
    exit 1
fi

{
    printf 'export FASTCUT_HYPERKVASIR=%q\n' "$hyper"
    printf 'export FASTCUT_KVASIR=%q\n' "$kvasir"
    printf 'export FASTCUT_CV2024=%q\n' "$(dirname "$cv_train")"
    printf 'export FASTCUT_AIIMS=%q\n' "$data_dir/aiims"
} > "$data_dir/paths.env"
printf 'Dataset paths saved to %s\n' "$data_dir/paths.env"
