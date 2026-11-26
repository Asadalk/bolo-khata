#!/usr/bin/env bash
# Download IndicPhotoOCR 2.0 weights into models/ocr/ (GitHub release assets stall here
# intermittently, so: curl with stall detection + retries; SHA-256 checked where published).
#   scripts/ocr_weights.sh            # detector + EfficientNetV2-L SI + hindi recogniser + English PARSeq
#   scripts/ocr_weights.sh all        # + recognisers for the other 10 Indic scripts
set -u
cd "$(dirname "$0")/.."
D=models/ocr
mkdir -p "$D/parseq" "$D/torch/hub/checkpoints"

fetch() {  # url dest [sha256]
  local url=$1 dest=$2 sha=${3:-}
  if [ -s "$dest" ]; then
    if [ -z "$sha" ] || echo "$sha  $dest" | sha256sum -c --quiet - 2>/dev/null; then echo "ok   $dest"; return 0; fi
    echo "bad checksum, re-downloading $dest"; rm -f "$dest"
  fi
  for try in 1 2 3 4 5 6 7 8; do
    echo "get  $dest (try $try)"
    # abort if < 20 KB/s for 30 s (the stall mode), resume partial file with -C -
    if curl -fL --connect-timeout 15 --speed-limit 20000 --speed-time 30 -C - -o "$dest.part" "$url"; then
      if [ -n "$sha" ] && ! echo "$sha  $dest.part" | sha256sum -c --quiet - ; then
        echo "checksum mismatch"; rm -f "$dest.part"; continue
      fi
      mv "$dest.part" "$dest"; echo "done $dest ($(du -h "$dest" | cut -f1))"; return 0
    fi
    sleep 3
  done
  echo "FAILED $url"; return 1
}

rc=0
fetch https://github.com/Asadalk/IndicPhotoOCR/releases/download/yolo11n-bstd-mist-v2.0/yolo11n_bstd_mist_1920.pt \
      $D/yolo11n_bstd_mist_1920.pt 027951606ab3307653b532b8094eba38783723221d8683bd4ff2e11b8db49e2d || rc=1
fetch https://github.com/dikshant-sharma05/IndicPhotoOCR/releases/download/efficientnetv2-l-v1.0-test/efficientnetv2_l_script_id.pth \
      $D/efficientnetv2_l_script_id.pth 74b6f6e8f7f77b0d2dc1c6f0684bac718ac2b82247bcc393dad804fa4ea15709 || rc=1
# English recogniser = upstream PARSeq via torch.hub (TORCH_HOME=models/ocr/torch)
fetch https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt \
      $D/torch/hub/checkpoints/parseq-bb5792a6.pt || rc=1
langs="hindi"
[ "${1:-}" = all ] && langs="hindi bengali tamil telugu kannada malayalam marathi gujarati punjabi odia assamese"
for l in $langs; do
  fetch https://github.com/anikde/STocr/releases/download/V2.0.0/$l.ckpt $D/parseq/$l.ckpt || rc=1
done
exit $rc
