#!/bin/zsh
# Download LocaRDS subsets 3-8 (Zenodo record 4739276) and verify MD5.
# Resumes with -C - from an outer loop only; curl's own --retry would restart
# the transfer and truncate the partial file.
mkdir -p "$(dirname "$0")/../data/raw/locards/zips"
cd "$(dirname "$0")/../data/raw/locards/zips"
typeset -A MD5
MD5=(subset_3 950319a9b6791f3111bf4cb01a510846 subset_4 2d1a788ee8fca8550e8bb758b11824c5 subset_5 8cbd3f3af5f341e0dd65baad9066f05a subset_6 bbea4a6e777d35d2bd5c1f54394586b6 subset_7 e312d2e974173220ee4d0887374ec0c7 subset_8 45413ab8ee02db6dc43f75e5bebcadd7)
typeset -A SIZE
SIZE=(subset_3 460399765 subset_4 448089665 subset_5 426054356 subset_6 440840860 subset_7 442703368 subset_8 437080284)
for s in subset_3 subset_4 subset_5 subset_6 subset_7 subset_8; do
  if [[ -f "$s.zip" && "$(md5 -q $s.zip)" == "${MD5[$s]}" ]]; then echo "OK $s"; continue; fi
  for try in {1..200}; do
    have=$(stat -f%z "$s.zip" 2>/dev/null || echo 0)
    if (( have >= ${SIZE[$s]} )); then break; fi
    curl -sS -L -C - --connect-timeout 30 --speed-time 60 --speed-limit 1000 -o "$s.zip" "https://zenodo.org/api/records/4739276/files/$s.zip/content"
    sleep 3
  done
  got=$(md5 -q "$s.zip")
  if [[ "$got" != "${MD5[$s]}" ]]; then echo "MD5 MISMATCH $s $got"; exit 1; fi
  echo "OK $s"
done
echo ALL_DONE
