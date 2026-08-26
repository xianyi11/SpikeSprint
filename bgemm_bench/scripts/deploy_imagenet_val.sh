#!/usr/bin/env bash
set -euo pipefail

archive=${1:-/home/icrg/ILSVRC2012_img_val.tar}
target=${2:-/home/icrg/spikesprint_orin_20260815/data/imagenet/val}
labels=${3:-/home/icrg/spikesprint_orin_20260815/data/imagenet_prefix_1k/meta/imagenet_2012_validation_synset_labels.txt}

expected_bytes=6744924160
expected_md5=29b22e2961454d5413ddabcf34fc5622
expected_sha256=c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0

archive=$(realpath "$archive")
target=$(realpath -m "$target")
labels=$(realpath "$labels")
target_parent=$(dirname "$target")
stage="${target}.deploying"
metadata="$target_parent/meta"

if [[ ! -f "$archive" ]]; then
  echo "archive does not exist: $archive" >&2
  exit 1
fi
if [[ ! -f "$labels" ]]; then
  echo "validation labels do not exist: $labels" >&2
  exit 1
fi
if [[ -e "$target" ]]; then
  echo "target already exists; refusing to overwrite: $target" >&2
  exit 1
fi
if [[ -e "$stage" ]]; then
  echo "staging path already exists; inspect it before retrying: $stage" >&2
  exit 1
fi

actual_bytes=$(stat -c '%s' "$archive")
if [[ "$actual_bytes" -ne "$expected_bytes" ]]; then
  echo "archive size mismatch: expected $expected_bytes, got $actual_bytes" >&2
  exit 1
fi

label_count=$(wc -l < "$labels")
class_count=$(sort -u "$labels" | wc -l)
if [[ "$label_count" -ne 50000 || "$class_count" -ne 1000 ]]; then
  echo "label contract mismatch: lines=$label_count classes=$class_count" >&2
  exit 1
fi

echo "verifying official ImageNet validation MD5"
actual_md5=$(md5sum "$archive" | awk '{print $1}')
if [[ "$actual_md5" != "$expected_md5" ]]; then
  echo "archive MD5 mismatch: expected $expected_md5, got $actual_md5" >&2
  exit 1
fi

echo "verifying ImageNet validation SHA256"
actual_sha256=$(sha256sum "$archive" | awk '{print $1}')
if [[ "$actual_sha256" != "$expected_sha256" ]]; then
  echo "archive SHA256 mismatch: expected $expected_sha256, got $actual_sha256" >&2
  exit 1
fi

echo "checking tar member contract"
member_count=$(tar -tf "$archive" | wc -l)
if [[ "$member_count" -ne 50000 ]]; then
  echo "expected 50000 tar members, got $member_count" >&2
  exit 1
fi

mkdir -p "$stage/flat" "$stage/val" "$metadata"
echo "extracting flat validation archive"
tar -xf "$archive" -C "$stage/flat"
extracted_count=$(find "$stage/flat" -maxdepth 1 -type f -name '*.JPEG' | wc -l)
if [[ "$extracted_count" -ne 50000 ]]; then
  echo "expected 50000 extracted images, got $extracted_count" >&2
  exit 1
fi

while IFS= read -r synset; do
  mkdir -p "$stage/val/$synset"
done < <(sort -u "$labels")

mapfile -t validation_synsets < "$labels"
echo "placing validation images into canonical synset directories"
for image_path in "$stage"/flat/ILSVRC2012_val_*.JPEG; do
  image=${image_path##*/}
  number=${image#ILSVRC2012_val_}
  number=${number%.JPEG}
  index=$((10#$number - 1))
  synset=${validation_synsets[$index]}
  mv "$image_path" "$stage/val/$synset/$image"
done

deployed_images=$(find "$stage/val" -mindepth 2 -maxdepth 2 -type f -name '*.JPEG' | wc -l)
deployed_classes=$(find "$stage/val" -mindepth 1 -maxdepth 1 -type d | wc -l)
bad_classes=$(
  find "$stage/val" -mindepth 2 -maxdepth 2 -type f -name '*.JPEG' -printf '%h\n' \
    | sort | uniq -c | awk '$1 != 50 { bad += 1 } END { print bad + 0 }'
)
if [[ "$deployed_images" -ne 50000 || "$deployed_classes" -ne 1000 || "$bad_classes" -ne 0 ]]; then
  echo "deployed dataset contract mismatch: images=$deployed_images classes=$deployed_classes bad_classes=$bad_classes" >&2
  exit 1
fi

rmdir "$stage/flat"
mv "$stage/val" "$target"
rmdir "$stage"

cp "$labels" "$metadata/imagenet_2012_validation_synset_labels.txt"
printf '%s  %s\n' "$actual_sha256" "$archive" > "$metadata/ILSVRC2012_img_val.tar.sha256"
printf '%s  %s\n' "$actual_md5" "$archive" > "$metadata/ILSVRC2012_img_val.tar.md5"

echo "ImageNet validation deployed: $target"
echo "images=$deployed_images classes=$deployed_classes images_per_class=50"
