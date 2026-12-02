#!/bin/zsh
src=${0:A:h}
out=${src:h}/eternal_return.zip
bb=/Applications/Blender.app/Contents/MacOS/Blender

# The wheels the manifest lists, fetched if they aren't here (they aren't kept in git: tools/fetch_wheels.sh); --enable
# also installs them: a reinstall without it leaves out wheels new since the last install
${src:h}/tools/fetch_wheels.sh && \
$bb -b --factory-startup --command extension build --source-dir $src --output-filepath $out && \
$bb -b --command extension install-file -r user_default --enable $out
