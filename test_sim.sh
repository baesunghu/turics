#!/bin/sh
# Run communicate.py with the simulated Arduino in scan mode (no Arduino needed).
#   sh test_sim.sh            -> scan mode, commands printed, log in sim_log.txt
#   sh test_sim.sh fixed      -> fixed mode instead of scan
# communicate.py itself is not changed; a temporary copy test_sim.py is used.
cd "$(dirname "$0")" || exit 1
MODE_SET="${1:-scan}"
[ -f venv/bin/activate ] && . venv/bin/activate

sed -e "s/^MODE = .*/MODE = \"$MODE_SET\"/" \
    -e 's#^SERIAL_PORT = .*#SERIAL_PORT = "sim"#' \
    -e 's/^LINK_ECHO = .*/LINK_ECHO = True/' \
    communicate.py > test_sim.py || exit 1

echo "== settings"
grep -E '^(MODE|SERIAL_PORT|LINK_ECHO) =' test_sim.py
echo "== starting (Ctrl+C to stop, log: sim_log.txt)"
python3 -u test_sim.py 2>&1 | tee sim_log.txt
rm -f test_sim.py
