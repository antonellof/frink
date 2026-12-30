#!/bin/sh
# Speaks pi's RPC as the tests need it. What a message says decides what it
# does. It leaves its arguments, environment and folder beside itself.
here=$(dirname "$0")/..
printf '%s\n' "$@" > "$here/args"
env > "$here/env"
pwd -P > "$here/cwd"
gate= kept= old=
while [ $# -gt 0 ]; do
  case $1 in
    -e) gate=$2 ;;
    --session-dir) kept=$2 ;;
    --session) old=$2 ;;
  esac
  shift
done
nonce=$(sed -n 's/.*"nonce":"\([0-9a-f]*\)".*/\1/p' "$gate")
cwd=$(pwd -P)
mode=$(cat "$here/mode" 2>/dev/null)
[ "$mode" = silent ] && exec sleep 60
[ "$mode" = stubborn ] && trap '' TERM

say() { printf '%s\n' "$1"; }
ask() { # id tool real input, the last two as JSON within a JSON text
  say "{\"type\":\"tool_execution_start\",\"toolCallId\":\"c$1\",\"toolName\":\"$2\",\"args\":{}}"
  say "{\"type\":\"extension_ui_request\",\"id\":\"$1\",\"method\":\"confirm\",\"title\":\"frink-ask\",\"message\":\"{\\\"nonce\\\":\\\"$nonce\\\",\\\"call\\\":\\\"c$1\\\",\\\"tool\\\":\\\"$2\\\",\\\"real\\\":$3,\\\"input\\\":$4}\"}"
}
settled() { say "{\"type\":\"agent_settled\",\"aborted\":$1}"; }

say "{\"type\":\"extension_ui_request\",\"id\":\"h\",\"method\":\"setStatus\",\"statusKey\":\"frink-hello\",\"statusText\":\"{\\\"nonce\\\":\\\"$nonce\\\",\\\"tools\\\":[\\\"read\\\",\\\"bash\\\",\\\"edit\\\",\\\"write\\\"],\\\"cwd\\\":\\\"$cwd\\\"}\"}"
waiting=0
while IFS= read -r line; do
  case $line in
    *'"get_state"'*)
      say "{\"type\":\"response\",\"command\":\"get_state\",\"success\":true,\"data\":{\"sessionFile\":\"${old:-$kept/s.jsonl}\"}}" ;;
    *'"prompt"'*)
      mkdir -p "$kept"
      say '{"type":"response","command":"prompt","success":true}'
      case $line in
        *RUN*) waiting=1; ask 1 bash null '{\"command\":\"touch ran\"}' ;;
        *TWO*) waiting=2
          ask 1 bash null '{\"command\":\"one\"}'
          ask 2 bash null '{\"command\":\"two\"}' ;;
        *LONG*) waiting=1; ask 1 bash null "{\\\"command\\\":\\\"echo $(printf '%0400d' 0)\\\"}" ;;
        *INSIDE*) waiting=1; ask 1 read "\\\"$cwd/a\\\"" "{\\\"path\\\":\\\"$cwd/a\\\"}" ;;
        *OUTSIDE*) waiting=1; ask 1 read '\"/etc/hosts\"' '{\"path\":\"/etc/hosts\"}' ;;
        *DIE*) echo "it went wrong" >&2; exit 3 ;;
        *CHILD*) sh -c "trap '' TERM; echo \$\$ > '$here/child'; while :; do sleep 1; done" >/dev/null 2>&1 &
          settled false ;;
        *) echo kept >> "$kept/s.jsonl"
          say '{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hel"}}'
          say '{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"lo"}}'
          settled false ;;
      esac ;;
    *'"extension_ui_response"'*)
      printf '%s\n' "$line" >> "$here/answers"
      case $line in *'"confirmed":true'*) echo x >> "$here/ran" ;; esac
      waiting=$((waiting - 1))
      if [ $waiting -eq 0 ] && [ "$mode" != stubborn ]; then settled false; fi ;;
    *'"abort"'*) [ "$mode" = stubborn ] || settled true ;;
  esac
done
