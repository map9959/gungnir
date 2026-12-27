#!/bin/bash
# Run against an idle Qwen4 chat server. Do not log reasoning text.
set -euo pipefail
url=${1:-http://127.0.0.1:18476/v1/chat/completions}
request() {
    jq -nc --argjson stream "$1" --argjson opts "$2" --argjson limit "$3" \
        '{model:"qwen",temperature:0,stream:$stream,max_tokens:$limit,
          messages:[{role:"user",content:"Give only the sum of 12 and 23 in digits."}]} + $opts' |
        curl -fsSm90 "$url" -H 'Content-Type: application/json' --data-binary @-
}
for opts in '{}' '{"enable_thinking":false}' '{"reasoning_effort":"low"}' \
            '{"chat_template_kwargs":{"enable_thinking":true}}'; do
    for limit in 1 512; do
        plain=$(request false "$opts" "$limit")
        streamed=$(request true "$opts" "$limit" | sed -n 's/^data: \({.*}\)$/\1/p' |
            jq -sc '[.[].choices[0]] | {content:map(.delta.content//"")|join(""),
                reasoning_content:map(.delta.reasoning_content//"")|join(""),
                stop:last.finish_reason}')
        jq -en --argjson opts "$opts" --argjson limit "$limit" \
            --argjson normal "$plain" --argjson stream "$streamed" '
            $normal.choices[0] as $c |
            ($c.message.content == $stream.content) and
            (($c.message.reasoning_content//"") == $stream.reasoning_content) and
            ($c.finish_reason == $stream.stop) and
            (if $opts.reasoning_effort or $opts.chat_template_kwargs.enable_thinking then
                ($c.message | has("reasoning_content")) and
                (if $limit==1 then $stream.content=="" and $stream.stop=="length"
                 else $stream.content!="" and $stream.reasoning_content!="" and $stream.stop=="stop" end)
             else ($c.message | has("reasoning_content")|not) end)' >/dev/null
    done
done
echo "Qwen4 thinking: 8 ordinary/streamed pairs passed"
