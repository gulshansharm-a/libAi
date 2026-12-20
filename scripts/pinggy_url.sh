#!/bin/bash
# Print the currently active public HTTPS URL from the PM2-managed Pinggy tunnel.
pm2 logs libai-pinggy --lines 60 --nostream 2>/dev/null \
  | grep -oE 'https://[-a-zA-Z0-9]+\.(free\.pinggy\.net|run\.pinggy-free\.link)' \
  | tail -1
