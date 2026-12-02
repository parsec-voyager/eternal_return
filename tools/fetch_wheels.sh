#!/bin/zsh
# fetch_wheels.sh: download the wheels blender_manifest.toml lists that aren't in eternal_return/wheels yet. The wheels
# aren't kept in git (each core release added ~4 MB a platform to every clone): they're fetched by name, the Eternal
# Return core's from its GitHub release (tag v<version>), PySDL2's and pysdl2-dll's from PyPI (checked against PyPI's
# SHA-256). A wheel that's there already is left as it is, so update_core_wheel.sh's own build stays the one installed.
# install.sh and build_release.sh run it first. Exits 1 if one can't be fetched.
repo=${0:A:h:h}
wheels=$repo/eternal_return/wheels
mkdir -p $wheels
failed=0
for name in ${(f)"$(python3 -c '
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print("\n".join(w.removeprefix("./wheels/") for w in tomllib.load(f).get("wheels", [])))
' $repo/eternal_return/blender_manifest.toml)"}; do
  [[ -f $wheels/$name ]] && continue
  echo "fetching $name"
  if [[ $name == eternal_return_core-* ]]; then
    version=${${name#eternal_return_core-}%%-*}
    url=https://github.com/parsec-voyager/eternal_return_core/releases/download/v$version/$name
    curl -sfL -o $wheels/$name.part $url && mv $wheels/$name.part $wheels/$name || { echo "  not found: $url"; failed=1; }
  else
    # PyPI's JSON for the project and version in the wheel's name: the file's URL and its SHA-256
    project=${name%%-*}
    version=${${name#*-}%%-*}
    found=$(curl -sf https://pypi.org/pypi/${project//_/-}/$version/json | python3 -c '
import json, sys
for u in json.load(sys.stdin)["urls"]:
    if u["filename"] == sys.argv[1]:
        print(u["url"], u["digests"]["sha256"])
' $name)
    if [[ -z $found ]]; then
      echo "  not on PyPI: $name"; failed=1; continue
    fi
    url=${found% *}; sha=${found#* }
    if curl -sfL -o $wheels/$name.part $url && [[ $(shasum -a 256 $wheels/$name.part | cut -d' ' -f1) == $sha ]]; then
      mv $wheels/$name.part $wheels/$name
    else
      rm -f $wheels/$name.part; echo "  download failed or its SHA-256 differs: $url"; failed=1
    fi
  fi
done
exit $failed
