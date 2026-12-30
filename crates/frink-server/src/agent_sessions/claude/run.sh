#!/bin/sh
# Claude Code runs each command through this (CLAUDE_CODE_SHELL_PREFIX), as
# $1. The number names the process group that the command is in, for the
# server to end it with the session. Claude Code has the command read a copy
# of the user's aliases and functions first, with which it could be another
# than the one that was shown: the copy goes. Its environment is the one a
# session's program was started with, without what Claude Code itself needs.
printf '%s\n' "$$" >> __STARTED__
rm -f __COPIES__/*
exec /usr/bin/env -i __ENV__ bash --noprofile --norc -c "$1"
