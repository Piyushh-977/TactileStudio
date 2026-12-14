#!/bin/zsh
set -eu
cd -- "$(dirname -- "$0")"
url=http://127.0.0.1:8765/
running() {
  /usr/bin/curl --silent --max-time 1 "$url" | /usr/bin/grep -q '<title>Tactile Studio'
}
if running; then
  /usr/bin/open "$url"
  exit 0
fi
if [[ -x .venv/bin/python ]]; then
  py=.venv/bin/python
elif [[ -x ../../work/venv/bin/python && -f ../../work/.tactile-studio-env ]]; then
  py=../../work/venv/bin/python
else
  export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
  python3 -m venv .venv
  py=.venv/bin/python
fi
if ! "$py" -c 'import cv2, flask, numpy, PIL, skimage, waitress, sklearn' 2>/dev/null; then
  "$py" -m pip install -r requirements.txt
fi
(
  for i in {1..120}; do
    if running; then
      /usr/bin/open "$url"
      break
    fi
    sleep 1
  done
) &
echo "Keep this terminal open while using the app. Press Control-C to stop."
exec "$py" -B app.py
