#!/bin/sh
# Sleeps: the plain long-running child, for the ladder's TERM rung. The
# sleep is exec'd, so the child IS the sleeper (one pid).
exec sleep 3600