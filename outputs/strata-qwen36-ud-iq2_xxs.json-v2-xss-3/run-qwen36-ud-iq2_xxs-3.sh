#!/bin/sh
cd "/home/mzimmermann/software/ai/mini_strata/terminal"
exec "/home/mzimmermann/software/ai/mini_strata/terminal/.venv/bin/python" "/home/mzimmermann/software/ai/mini_strata/terminal/serve/server.py" "--engine" "strata" "--config" "/home/mzimmermann/software/ai/mini_strata/terminal/strata-qwen36-ud-iq2_xxs.json" "--port" "8080" "--open"
