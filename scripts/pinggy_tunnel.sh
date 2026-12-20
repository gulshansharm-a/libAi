#!/bin/bash
# Temporary HTTPS tunnel for the demo (free Pinggy tunnel).
# The generated public URL is printed to stdout; read it with:
#   pm2 logs libai-pinggy --lines 40 --nostream
exec ssh -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null \
        -o ServerAliveInterval=30 \
        -o ExitOnForwardFailure=yes \
        -p 443 -R0:localhost:10100 a.pinggy.io
